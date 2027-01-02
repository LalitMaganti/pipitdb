//! Aggregation: grouping rows by their keys and computing aggregates, such as
//! `COUNT(*)` and `SUM(x)`, over each group, as Perfetto's `HashAggregate`
//! does.
//!
//! A plan's aggregation is an `AggregateOp`: the keys to group by, and an
//! `AggregateCall` for each aggregate, a function and the column it reads.
//! Lowering makes it a `HashAggregate`, a breaker. For each batch, the
//! breaker finds each row's group in a `GroupTable`, then gives each
//! function its column's values with their groups, `GroupedValues`, to add to
//! its `Accumulators`, a running value for each group. Once every batch is
//! read, each function turns its accumulators into a column of results.
//!
//! In order: the interface a function implements, `DynAggregate`, the plan's
//! `AggregateOp`, the breaker, and what the breaker keeps for `DISTINCT`. The
//! built-in functions are in `aggregate_builtin`.

use core::marker::PhantomData;

use crate::algorithms::murmur_hash;
use crate::algorithms::ordered::canonical;
use crate::allocator::AllocError;
use crate::buffer::Buffer;
use crate::column::{ColumnView, DataType, Forms, gathered};
use crate::containers::{BitSlice, ErasedBox, FlatHashMap, Key, SmallVec};
use crate::context::{Context, EvalContext};
use crate::env::Env;
use crate::erase::{AggregateTable, Erased, Opaque};
use crate::error::Error;
use crate::estimate::{Estimate, RowEstimate};
use crate::expression::Exprs;
use crate::group_table::{GroupTable, Interned, KEYS_MAX, load_string_words};
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::plan::{ColumnId, DynOp, Op, PlanNode, Scope};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::scannable::Key as ScanKey;
use crate::selection::Selection;
use crate::step::{Breaker, DynSource, Values};
use crate::string_pool::CACHED_SLOTS;

// =============================================================================
// The interface of an aggregate function
// =============================================================================

/// An aggregate function, such as `COUNT`, `SUM`, or `STRING_AGG`.
///
/// The engine creates one `State` per aggregation operator via `open`, feeds
/// batches of rows with dense group IDs (`0..group_count`) via `update`, and
/// requests output columns for slices of group IDs via `finalize`.
pub trait Aggregate {
    /// Per-operator state, created via `open` and dropped when the operator
    /// finishes.
    type State;

    /// Facts about the function that don't depend on the data.
    fn info(&self) -> AggregateInfo;

    /// Allocates initial per-operator state from `env`.
    fn open(&self, env: &Env) -> Result<Self::State, AllocError>;

    /// Adds the rows kept by `selection` in `arguments` to their groups'
    /// accumulators.
    ///
    /// `group_count` is the total number of groups seen so far (`>= 1` when
    /// `groups` is `None`). When `groups` is `None`, all kept rows belong to
    /// group `0`. When `groups` is `Some(g)`, `g.len() == selection.len() as usize`
    /// and `g[i]` is the group ID (`< group_count`) of the `i`-th kept row.
    fn update(
        &self,
        context: &mut EvalContext,
        state: &mut Self::State,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<(), Error>;

    /// Adds to each of the first `group_count` groups but those in `starts`,
    /// in order, the rows of the group before it, as it is by then: so each
    /// has those of every group since the last of `starts`. What a running
    /// window needs; by default, it isn't supported.
    fn accumulate(
        &self,
        state: &mut Self::State,
        group_count: u32,
        starts: &[u32],
    ) -> Result<(), Error> {
        let _ = (state, group_count, starts);
        Err(Error::Unsupported)
    }

    /// The result of each group in `groups`, in order. May be called multiple
    /// times (such as at peer-group boundaries in a running window), so it
    /// must not destroy accumulated state.
    fn finalize(
        &self,
        context: &mut EvalContext,
        state: &mut Self::State,
        groups: &[u32],
    ) -> Result<ColumnView, Error>;
}

/// Facts about an aggregate function that don't depend on the data.
#[derive(Clone, Copy)]
pub struct AggregateInfo {
    /// The type of the results.
    pub output: DataType,
    /// Whether a result can be null.
    pub nullable: bool,
    /// Whether `DISTINCT` never changes the result, so it can be skipped.
    pub ignores_distinct: bool,
    /// Which value of a table's summary equals the result over the whole
    /// table, if any, so it can be answered without reading rows.
    pub from_summary: Option<SummaryValue>,
}

/// A value a table's summary holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SummaryValue {
    /// How many rows there are.
    Rows,
    /// The least value of a column.
    Min,
    /// The greatest value of a column.
    Max,
}

// =============================================================================
// A function of any type: DynAggregate
// =============================================================================

/// An `Aggregate` of any type, owned in memory from an `Env`, with its table
/// of functions.
pub struct DynAggregate(Erased<'static, AggregateTable<Opaque>>);

/// Holds `T`'s table of functions.
struct Aggregates<T>(PhantomData<T>);

impl<T: Aggregate> Aggregates<T> {
    const TABLE: AggregateTable<T> = AggregateTable::<T>::of();
}

impl DynAggregate {
    pub fn new<T: Aggregate + 'static>(
        env: &Env,
        aggregate: T,
    ) -> Result<DynAggregate, AllocError> {
        Ok(DynAggregate(Erased::with_table(env, aggregate, &Aggregates::<T>::TABLE)?))
    }

    pub fn info(&self) -> AggregateInfo {
        self.0.info()
    }

    pub(crate) fn open(&self, env: &Env) -> Result<ErasedBox, AllocError> {
        self.0.open(env)
    }

    pub(crate) fn update(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<(), Error> {
        self.0.update(context, state, group_count, groups, selection, arguments)
    }

    pub(crate) fn accumulate(
        &self,
        state: &mut ErasedBox,
        group_count: u32,
        starts: &[u32],
    ) -> Result<(), Error> {
        self.0.accumulate(state, group_count, starts)
    }

    pub(crate) fn finalize(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, state, groups)
    }
}

// =============================================================================
// The plan: AggregateOp
//
// A plan's aggregation is one `AggregateOp`: the keys its child's rows are
// grouped by, and an `AggregateCall` for each aggregate. Planning prunes and
// estimates it, and answers it from its child's summary when it can, without
// reading any rows. Lowering makes it a `HashAggregate`.
// =============================================================================

/// One aggregate: a function, the column it reads (`None` only for
/// `COUNT(*)`), whether only distinct values count, and the column its
/// results go to. In a plan, `input` is a plan column. Once lowered, it's that
/// column's position in batches.
#[derive(Clone, Copy)]
pub struct AggregateCall {
    pub function: u32,
    pub info: AggregateInfo,
    pub input: Option<u32>,
    pub distinct: bool,
    pub binding: ColumnId,
}

/// Groups its child's rows by `keys`, and outputs a row for each group: its
/// keys, then each aggregate's result, in the order groups first appeared.
/// With no keys, all rows are one group, and there's an output row even if
/// there are no input rows.
pub struct AggregateOp {
    /// The columns to group by: integers or strings.
    pub keys: SmallVec<ColumnId>,
    /// The aggregates to compute for each group.
    pub aggregates: SmallVec<AggregateCall>,
    /// The aggregates' results, if the child's summary gives them without
    /// reading any rows. Then the op has no child, and outputs one row of
    /// these.
    pub from_summary: Option<SmallVec<i64>>,
}

impl AggregateOp {
    /// The forms it reads a column of `data_type` in: those of a key that
    /// isn't also an input, if `key`.
    fn forms(data_type: DataType, key: bool) -> Forms {
        match data_type {
            DataType::String if key => Forms::FLAT | Forms::DICTIONARY | Forms::CONSTANT,
            DataType::String => Forms::FLAT | Forms::DICTIONARY,
            DataType::Int64 | DataType::Float64 => Forms::FLAT,
        }
    }
}

impl<'c> Op<'c> for AggregateOp {
    /// Drops the aggregates nothing reads, keeping one if there are no keys:
    /// a batch with no columns has no rows.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        let any = self.aggregates.iter().any(|aggregate| needed.is_needed(aggregate.binding));
        let keep_first = !any && self.keys.is_empty();
        let mut first = true;
        self.aggregates.retain(|aggregate| {
            let keep = needed.is_needed(aggregate.binding) || (keep_first && first);
            first = false;
            keep
        });
        self.reads(needed);
        Pruned::Keep
    }

    /// Its keys, then its aggregates.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for &key in self.keys.iter() {
            scope.read(0, key)?;
            scope.make(key);
        }
        for aggregate in self.aggregates.iter() {
            if let Some(input) = aggregate.input {
                scope.read(0, input)?;
            }
            scope.make(aggregate.binding);
        }
        Ok(())
    }

    fn reads(&self, reads: &mut Needed) {
        if self.from_summary.is_some() {
            return;
        }
        for &key in self.keys.iter() {
            reads.need(key);
        }
        for input in self.aggregates.iter().filter_map(|aggregate| aggregate.input) {
            reads.need(input);
        }
    }

    /// A string key's dictionaries and constants, as the group table looks
    /// each entry up once rather than each row's, and a string input's
    /// dictionaries, as `MIN` and `MAX` compare each entry once. Every other
    /// column flat, as dictionaries of numbers save nothing. A key that's also
    /// an input takes no constants, which `MIN` and `MAX` don't read.
    fn accepts(&self, _: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        let key = self.keys.contains(&column);
        let input = self.aggregates.iter().any(|aggregate| aggregate.input == Some(column));
        AggregateOp::forms(data_type, key && !input)
    }

    /// False for every column: what comes out is one row per group, and any
    /// column it doesn't output is gone.
    fn passes_through(&self, _: ColumnId) -> bool {
        false
    }

    /// With no keys, and only `COUNT(*)`, `MIN` and `MAX`: from what `child`
    /// knows of its rows without reading them, if it knows enough.
    fn use_summary(&mut self, env: &Env, child: &DynOp<'c>) -> Result<bool, AllocError> {
        if !self.keys.is_empty() {
            return Ok(false);
        }
        let mut values = SmallVec::fixed(env, self.aggregates.len())?;
        for aggregate in self.aggregates.iter() {
            // A summary's bounds are the least and greatest values. With no
            // rows, there are none, and MIN and MAX are null: scanned.
            let Some(summary) = child.summary(aggregate.input) else { return Ok(false) };
            let value = match aggregate.info.from_summary {
                Some(SummaryValue::Rows) => Some(summary.rows),
                Some(SummaryValue::Min) => summary.bounds.map(|b| b.min),
                Some(SummaryValue::Max) => summary.bounds.map(|b| b.max),
                None => None,
            };
            let Some(value) = value else { return Ok(false) };
            values.push(value)?;
        }
        self.from_summary = Some(values);
        Ok(true)
    }

    /// A condition on a group key can be applied to the input rows instead:
    /// a group passes it exactly when its rows do.
    fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        (self.from_summary.is_none() && self.keys.contains(&column)).then_some(0)
    }

    /// With no keys, it makes one row. With one key, it makes a row per
    /// value of the key, so the key is unique in its output.
    fn estimate(&self, _: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        let input = inputs.first().map_or(RowEstimate::UNKNOWN, |input| input.rows);
        let mut out = Estimate::of(input);
        match *self.keys {
            [] => out.rows = RowEstimate::exactly(1),
            [key] => out.add_key(key, ScanKey::Unique),
            _ => {}
        }
        Some(out)
    }

    /// A row per group: its keys, then its aggregates. Groups are output in
    /// the order first seen, so if the input is sorted by the keys, the
    /// output is too. Its keys can be of any type, and each aggregate's
    /// function was bound to its input's type.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        check!(self.keys.len() <= KEYS_MAX);
        let mut out = OutputProperties::none(c.scoped())?;
        for &key in self.keys.iter() {
            out.push_column(c.column_of(key))?;
        }
        for aggregate in self.aggregates.iter() {
            out.push_column(c.column_of(aggregate.binding))?;
        }
        if self.from_summary.is_none() {
            let sorted = c.input(0).sorted_by(&self.keys);
            if !sorted.is_empty() {
                out.arrangements.push(&[], sorted);
            }
        }
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        let env = lowering.env();
        if let Some(values) = &self.from_summary {
            let values = SmallVec::from_slice(env, values)?;
            lowering.set_source(DynSource::new(env, Values { values })?);
            return Ok(());
        }
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)?;
        let (mut string_keys, mut nullable_keys) = (0, 0);
        for (k, &key) in self.keys.iter().enumerate() {
            string_keys |= u64::from(lowering.query_rows().type_of(key) == DataType::String) << k;
            nullable_keys |= u64::from(lowering.query_rows().nullable_of(key)) << k;
        }
        let keys = self.keys.iter().map(|&key| lowering.query_position(key));
        let key_columns = SmallVec::fixed_from(env, keys)?;
        let aggregates = self.aggregates.iter().map(|aggregate| AggregateCall {
            input: aggregate.input.map(|input| lowering.query_position(input)),
            ..*aggregate
        });
        let aggregates = SmallVec::fixed_from(env, aggregates)?;
        lowering.add_breaker(HashAggregate::new(
            key_columns,
            string_keys,
            nullable_keys,
            aggregates,
        ))
    }
}

// =============================================================================
// The breaker: HashAggregate
//
// For each batch, it finds each row's group in the `GroupTable`, then for each
// aggregate reads its column as its function asks and adds the rows to the
// groups' accumulators (`AggregateCall::update`). Columns arrive in the forms
// `AggregateOp::accepts` asked for. Serving writes each group's keys, then
// each aggregate's results.
// =============================================================================

/// Groups rows by their keys and outputs a row for each group: its keys,
/// then one column for each aggregate, in the order groups were first seen.
///
/// Input rows are not stored. Each row is added to its group's accumulator
/// for each aggregate, which is stored next to the group's keys, so memory
/// grows with the groups, not the rows.
pub struct HashAggregate {
    /// Where the keys are in batches. With none, all rows are one group,
    /// output even if there are no rows.
    key_columns: SmallVec<u32>,
    /// Bit `k` set if key `k` is a string, rather than an `Int64`. Perfetto
    /// learns this from the first batch, but a group-by here serves a batch
    /// with its keys' types even if none came.
    string_keys: u64,
    /// Bit `k` set if key `k` can be null. A table of keys that can't be
    /// keeps no null bits.
    nullable_keys: u64,
    /// Each aggregate, its input where it is in batches.
    aggregates: SmallVec<AggregateCall>,
}

/// What a `HashAggregate` keeps as it runs.
pub struct HashAggregateState {
    /// The groups, by their keys (`None` when ungrouped).
    groups: Option<GroupTable>,
    /// Per-aggregate state, created via `Aggregate::open`.
    states: SmallVec<ErasedBox>,
    /// For each `DISTINCT` aggregate, the values it has already counted.
    distinct: SmallVec<Option<DistinctValues>>,
    /// How many groups have been output so far.
    emitted: usize,
    /// Each row's group in the batch being read. Kept between batches, so it
    /// isn't allocated for each.
    numbers: SmallVec<u32>,
}

impl HashAggregate {
    pub(crate) fn new(
        key_columns: SmallVec<u32>,
        string_keys: u64,
        nullable_keys: u64,
        aggregates: SmallVec<AggregateCall>,
    ) -> HashAggregate {
        check!(key_columns.len() <= KEYS_MAX);
        HashAggregate { key_columns, string_keys, nullable_keys, aggregates }
    }

    fn keyed(&self) -> bool {
        !self.key_columns.is_empty()
    }

    fn group_count(state: &HashAggregateState) -> usize {
        match &state.groups {
            Some(groups) => groups.len(),
            None => 1,
        }
    }

    /// Writes the group of each of `batch`'s `rows` rows to `state.numbers`,
    /// adding groups not seen before. Groups are numbered in the order they
    /// first appear.
    fn number_rows(
        &self,
        context: &mut Context,
        state: &mut HashAggregateState,
        batch: &RowBatch,
        rows: usize,
    ) -> Result<(), Error> {
        let Some(groups) = state.groups.as_mut() else { failed!() };
        if state.numbers.len() < rows {
            state.numbers.extend_zeroed(rows - state.numbers.len())?;
        }
        let numbers = at_mut!(state.numbers, ..rows);
        groups.find_or_create_batch(context, batch, &self.key_columns, numbers)
    }
}

impl Breaker for HashAggregate {
    const NAME: &'static str = "HashAggregate";
    type State = HashAggregateState;

    fn new_state(&self, context: &mut Context) -> Result<HashAggregateState, Error> {
        let env = context.env();
        let (keys, strings, nullable) =
            (self.key_columns.len(), self.string_keys, self.nullable_keys);
        let groups = if self.keyed() {
            Some(GroupTable::new(env, keys, strings, nullable, 0)?)
        } else {
            None
        };
        let mut states = SmallVec::fixed(env, self.aggregates.len())?;
        let mut distinct = SmallVec::fixed(env, self.aggregates.len())?;
        for call in self.aggregates.iter() {
            check!(!call.distinct || call.input.is_some());
            states.push(context.aggregate(call.function).open(env)?)?;
            distinct.push(if call.distinct { Some(DistinctValues::new(env)?) } else { None })?;
        }
        let numbers = SmallVec::new(env, BATCH_ROWS_MAX as usize)?;
        Ok(HashAggregateState { groups, states, distinct, emitted: 0, numbers })
    }

    fn consume(
        &self,
        context: &mut Context,
        state: &mut HashAggregateState,
        input: &RowBatch,
    ) -> Result<(), Error> {
        let rows = input.selection().len() as usize;
        if rows == 0 {
            return Ok(());
        }
        if self.keyed() {
            self.number_rows(context, state, input, rows)?;
        }
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        let group_count = Self::group_count(state) as u32;
        let HashAggregateState { states, distinct, numbers, .. } = state;
        // Without keys, every row is in group 0.
        let numbers = self.keyed().then(|| at!(numbers, ..rows));
        for (a, call) in self.aggregates.iter().enumerate() {
            let agg = context.aggregate(call.function);
            let agg_state = at_mut!(states, a);
            let column = call.input.map(|position| input.column(position));
            if let Some(column) = column {
                check!(column.is_in(AggregateOp::forms(column.data_type(), false)));
            }
            if let Some(distinct) = at_mut!(distinct, a).as_mut() {
                let Some(column) = column else { failed!() };
                let mut filtered_sel = Selection::all(0);
                let mut filtered_groups = SmallVec::new(context.env(), BATCH_ROWS_MAX as usize)?;
                distinct.filter(
                    context,
                    column,
                    input.selection(),
                    numbers,
                    &mut filtered_sel,
                    &mut filtered_groups,
                )?;
                if filtered_sel.is_empty() {
                    continue;
                }
                let groups_slice = numbers.map(|_| &*filtered_groups);
                agg.update(
                    context.eval(),
                    agg_state,
                    group_count,
                    groups_slice,
                    &filtered_sel,
                    &[column],
                )?;
            } else {
                let args: &[&ColumnView] = match &column {
                    Some(col) => core::slice::from_ref(col),
                    None => &[],
                };
                agg.update(
                    context.eval(),
                    agg_state,
                    group_count,
                    numbers,
                    input.selection(),
                    args,
                )?;
            }
        }
        Ok(())
    }

    fn finalize(&self, _: &mut Context, _: &mut HashAggregateState) -> Result<(), Error> {
        Ok(())
    }

    /// Outputs up to a batch of groups: their keys, then their aggregates.
    fn serve(
        &self,
        context: &mut Context,
        state: &mut HashAggregateState,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let groups = Self::group_count(state);
        let first = state.emitted;
        let count = (groups - first).min(BATCH_ROWS_MAX as usize);
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
        output.reset(count as u32);
        if let Some(table) = state.groups.as_ref() {
            for k in 0..self.key_columns.len() {
                let column = table.write_keys(context, k, first..first + count)?;
                output.push_column(context.env(), column)?;
            }
        }
        let mut numbers = context.indices::<u32>(count)?;
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        numbers.extend((first..).map(|group| group as u32));
        let numbers = numbers.written();
        for (a, call) in self.aggregates.iter().enumerate() {
            let agg = context.aggregate(call.function);
            let col = agg.finalize(context.eval(), at_mut!(state.states, a), numbers)?;
            output.push_column(context.env(), col)?;
        }
        state.emitted += count;
        Ok(state.emitted < groups)
    }
}

// =============================================================================
// What the breaker keeps for a `DISTINCT` aggregate: the values each group
// has already counted (`DistinctValues`).
// =============================================================================

/// The values a `DISTINCT` aggregate has already counted, for each group.
pub(crate) struct DistinctValues {
    /// Each (group, value) pair counted.
    set: FlatHashMap<(u32, i64), ()>,
    /// For strings: the pool words of the last dictionary's entries, so each
    /// entry is looked up once.
    interned: Option<Interned>,
}

/// A `DistinctValues` key: a group, and one of its values.
impl Key for (u32, i64) {
    fn hash(&self) -> u64 {
        murmur_hash::mix(self.1.cast_unsigned() ^ murmur_hash::mix(u64::from(self.0)))
    }
}

impl DistinctValues {
    /// How many rows ahead `filter` prefetches a row's slot in the set.
    const PREFETCH_AHEAD: usize = 16;

    fn new(env: &Env) -> Result<DistinctValues, AllocError> {
        Ok(DistinctValues { set: FlatHashMap::for_len(env, 0)?, interned: None })
    }

    /// Narrows `selection` into `out_selection` (and matching group IDs into
    /// `out_groups` when `groups` is `Some`) to only the rows whose value in
    /// `column` is non-null and new to its group.
    #[inline(never)]
    fn filter(
        &mut self,
        context: &mut Context,
        column: &ColumnView,
        selection: &Selection,
        groups: Option<&[u32]>,
        out_selection: &mut Selection,
        out_groups: &mut SmallVec<u32>,
    ) -> Result<(), Error> {
        let select = selection.indices();
        let rows = selection.len() as usize;
        let valid_buf = column.valid_rows(context.eval(), select, rows)?;
        let valid = valid_buf.as_ref().map(Buffer::as_slice::<u64>);
        let mut copy = None;
        let raw_values: &[i64] = if column.data_type() == DataType::String {
            let words = load_string_words(context, &mut self.interned, column, select, rows)?;
            at!(copy.insert(words).as_slice::<i64>(), ..rows)
        } else {
            gathered(context.eval(), select, column.values().words(), &mut copy)?
        };
        let mut canonicals = None;
        let all: &[i64] = if column.data_type() == DataType::Float64 {
            let words = canonicals.insert(context.values::<i64>(rows)?);
            words.extend(raw_values.iter().map(|&value| canonical(value)));
            words.written()
        } else {
            raw_values
        };
        let set = &mut self.set;
        let ahead = cfg!(target_arch = "x86_64") && set.capacity() > CACHED_SLOTS;
        let group_of = |row: usize| groups.map_or(0, |groups| *at!(groups, row));
        let mut marked = [0u8; BATCH_ROWS_MAX as usize];
        for (row, &value) in all.iter().enumerate() {
            if ahead && let Some(&next) = all.get(row + Self::PREFETCH_AHEAD) {
                let key = (group_of(row + Self::PREFETCH_AHEAD), next);
                set.prefetch(key.hash());
            }
            let group = group_of(row);
            let is_valid = valid.is_none_or(|valid| BitSlice::of(valid).get(row));
            if is_valid && set.insert(context.env(), (group, value), ())?.1 {
                *at_mut!(marked, row) = 1;
                if groups.is_some() {
                    out_groups.push(group)?;
                }
            }
        }
        out_selection.clone_from(selection);
        let mut i = 0_usize;
        out_selection.retain(|_| {
            let keep = *at!(marked, i) != 0;
            i += 1;
            keep
        });
        Ok(())
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use crate::pipeline::tests::after_breaker;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::DataType;
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::statement::Statement;
    use crate::step::{DynSource, Source};

    /// Minimal test aggregate counting rows (`rows = true`) or non-null values.
    #[derive(Clone, Copy)]
    pub(crate) struct TestCount(pub(crate) bool);

    impl Aggregate for TestCount {
        type State = SmallVec<i64>;

        fn info(&self) -> AggregateInfo {
            AggregateInfo {
                output: DataType::Int64,
                nullable: false,
                ignores_distinct: false,
                from_summary: self.0.then_some(SummaryValue::Rows),
            }
        }

        fn open(&self, env: &Env) -> Result<SmallVec<i64>, AllocError> {
            SmallVec::new(env, 1 << 20)
        }

        fn update(
            &self,
            _: &mut EvalContext,
            counts: &mut SmallVec<i64>,
            group_count: u32,
            groups: Option<&[u32]>,
            selection: &Selection,
            arguments: &[&ColumnView],
        ) -> Result<(), Error> {
            let need = group_count as usize;
            if counts.len() < need {
                counts.extend_zeroed(need - counts.len())?;
            }
            let col = (!self.0).then(|| arguments[0]);
            let kept = selection.kept();
            for i in 0..selection.len() {
                let row = kept.row(i);
                let ok = col.is_none_or(|c| !c.is_null(row));
                let g = groups.map_or(0, |gs| gs[i as usize]) as usize;
                counts[g] += i64::from(ok);
            }
            Ok(())
        }

        fn accumulate(
            &self,
            counts: &mut SmallVec<i64>,
            group_count: u32,
            starts: &[u32],
        ) -> Result<(), Error> {
            for g in (1..group_count).filter(|g| !starts.contains(g)) {
                counts[g as usize] += counts[g as usize - 1];
            }
            Ok(())
        }

        fn finalize(
            &self,
            context: &mut EvalContext,
            counts: &mut SmallVec<i64>,
            groups: &[u32],
        ) -> Result<ColumnView, Error> {
            let mut out = context.values::<i64>(groups.len())?;
            for &g in groups {
                out.push(counts.get(g as usize).copied().unwrap_or(0));
            }
            Ok(ColumnView::new(context, DataType::Int64, out.finish(), None)?)
        }
    }

    /// Minimal test aggregate summing non-null `Int64` values (nullable).
    #[derive(Clone, Copy)]
    pub(crate) struct TestSum;

    impl Aggregate for TestSum {
        type State = (SmallVec<i64>, SmallVec<u8>);

        fn info(&self) -> AggregateInfo {
            AggregateInfo {
                output: DataType::Int64,
                nullable: true,
                ignores_distinct: false,
                from_summary: None,
            }
        }

        fn open(&self, env: &Env) -> Result<Self::State, AllocError> {
            Ok((SmallVec::new(env, 1 << 20)?, SmallVec::new(env, 1 << 20)?))
        }

        fn update(
            &self,
            _: &mut EvalContext,
            (sums, seen): &mut Self::State,
            group_count: u32,
            groups: Option<&[u32]>,
            selection: &Selection,
            arguments: &[&ColumnView],
        ) -> Result<(), Error> {
            let need = group_count as usize;
            if sums.len() < need {
                let extra = need - sums.len();
                sums.extend_zeroed(extra)?;
                seen.extend_zeroed(extra)?;
            }
            let col = arguments[0];
            let words = col.int64s();
            let kept = selection.kept();
            for i in 0..selection.len() {
                let row = kept.row(i);
                if !col.is_null(row) {
                    let g = groups.map_or(0, |gs| gs[i as usize]) as usize;
                    let (s, o) = sums[g].overflowing_add(words[row as usize]);
                    if o {
                        return Err(Error::Overflow);
                    }
                    sums[g] = s;
                    seen[g] = 1;
                }
            }
            Ok(())
        }

        fn accumulate(
            &self,
            (sums, seen): &mut Self::State,
            group_count: u32,
            starts: &[u32],
        ) -> Result<(), Error> {
            for g in (1..group_count).filter(|g| !starts.contains(g)).map(|g| g as usize) {
                sums[g] = sums[g].checked_add(sums[g - 1]).ok_or(Error::Overflow)?;
                seen[g] |= seen[g - 1];
            }
            Ok(())
        }

        fn finalize(
            &self,
            context: &mut EvalContext,
            (sums, seen): &mut Self::State,
            groups: &[u32],
        ) -> Result<ColumnView, Error> {
            let mut out = context.values::<i64>(groups.len())?;
            let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(groups.len()))?;
            valid.fill(0);
            let mut nulls = false;
            let bits = BitSlice::of_mut(valid.written_mut());
            for (i, &g) in groups.iter().enumerate() {
                if seen.get(g as usize).copied().unwrap_or(0) != 0 {
                    out.push(sums[g as usize]);
                    bits.set(i);
                } else {
                    out.push(0);
                    nulls = true;
                }
            }
            Ok(ColumnView::new(
                context,
                DataType::Int64,
                out.finish(),
                nulls.then(|| valid.finish()),
            )?)
        }
    }

    /// Minimal test aggregate declaring a `SummaryValue` hint.
    #[derive(Clone, Copy)]
    pub(crate) struct TestSummary(pub(crate) SummaryValue);

    impl Aggregate for TestSummary {
        type State = ();

        fn info(&self) -> AggregateInfo {
            AggregateInfo {
                output: DataType::Int64,
                nullable: true,
                ignores_distinct: true,
                from_summary: Some(self.0),
            }
        }

        fn open(&self, _: &Env) -> Result<(), AllocError> {
            Ok(())
        }

        fn update(
            &self,
            _: &mut EvalContext,
            (): &mut (),
            _: u32,
            _: Option<&[u32]>,
            _: &Selection,
            _: &[&ColumnView],
        ) -> Result<(), Error> {
            Ok(())
        }

        fn finalize(
            &self,
            context: &mut EvalContext,
            (): &mut (),
            groups: &[u32],
        ) -> Result<ColumnView, Error> {
            let mut out = context.values::<i64>(groups.len())?;
            out.fill(0);
            Ok(ColumnView::new(context, DataType::Int64, out.finish(), None)?)
        }
    }

    /// Binds a test aggregate to what it reads.
    type Bind = fn(&Env, Option<DataType>) -> Option<DynAggregate>;

    #[expect(clippy::unnecessary_wraps, reason = "a `Bind`")]
    fn count(env: &Env, input: Option<DataType>) -> Option<DynAggregate> {
        Some(DynAggregate::new(env, TestCount(input.is_none())).unwrap())
    }

    #[expect(clippy::unnecessary_wraps, reason = "a `Bind`")]
    fn sum(env: &Env, _: Option<DataType>) -> Option<DynAggregate> {
        Some(DynAggregate::new(env, TestSum).unwrap())
    }

    /// A call of `bind` of what `input` names, at `column`.
    fn call(
        stmt: &mut Statement,
        bind: Bind,
        input: Option<DataType>,
        column: u32,
        distinct: bool,
    ) -> AggregateCall {
        let env = Env::current();
        let agg = bind(env, input).unwrap();
        let info = agg.info();
        let function = stmt.add_aggregate(env, agg).unwrap().unwrap();
        AggregateCall { function, info, input: input.map(|_| column), distinct, binding: 0 }
    }

    /// An `Int64` column of `values`, null where `None`.
    fn column(values: &[Option<i64>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        ColumnView::from_int64s(context.eval(), values.iter().copied()).unwrap()
    }

    /// Batches of a key `k` and a value `x`, each a list of rows, keeping
    /// all but those in `dropped`.
    struct Rows {
        batches: Vec<Vec<(Option<i64>, Option<i64>)>>,
        dropped: Vec<u16>,
    }

    impl Source for Rows {
        const NAME: &'static str = "Rows";
        type State = usize;

        fn new_state(&self, _: &mut Context) -> Result<usize, Error> {
            Ok(0)
        }

        fn next(
            &self,
            _: &mut Context,
            i: &mut usize,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let Some(rows) = self.batches.get(*i) else { return Ok(false) };
            *i += 1;
            batch.reset(u32::try_from(rows.len()).unwrap());
            let keys: Vec<_> = rows.iter().map(|row| row.0).collect();
            let values: Vec<_> = rows.iter().map(|row| row.1).collect();
            assert!(batch.push_column(Env::current(), column(&keys)).is_ok());
            assert!(batch.push_column(Env::current(), column(&values)).is_ok());
            batch.selection_mut().retain(|row| !self.dropped.contains(&row));
            Ok(true)
        }
    }

    /// A string column of `values`, null where `None`.
    fn strings(values: &[Option<String>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        let value = |i: usize| values[i].as_deref().map(str::as_bytes);
        ColumnView::from_strings(context.eval(), values.len(), value).unwrap()
    }

    /// `Rows`, with its key `k` as a string column, of each key's digits:
    /// flat, or, if there are dictionaries, as indices into its batch's.
    struct StringKeys(Rows, Vec<ColumnView>);

    impl Source for StringKeys {
        const NAME: &'static str = "StringKeys";
        type State = usize;

        fn new_state(&self, context: &mut Context) -> Result<usize, Error> {
            self.0.new_state(context)
        }

        fn next<'s>(
            &'s self,
            context: &mut Context,
            i: &mut usize,
            batch: &mut RowBatch<'s>,
        ) -> Result<bool, Error> {
            let env = Env::current();
            if !self.0.next(context, i, batch)? {
                return Ok(false);
            }
            let keys = batch.column(0);
            let digits = |row: u32| format!("{}", keys.int64s()[row as usize]);
            let texts: Vec<_> = (0..keys.row_count())
                .map(|row| (!keys.is_null(row)).then(|| digits(row)))
                .collect();
            let Some(entries) = self.1.get(*i - 1) else {
                batch.set_column(0, strings(&texts));
                return Ok(true);
            };
            let found = |text: &Option<String>, e: u32| match text {
                None => entries.is_null(e),
                Some(text) => {
                    !entries.is_null(e)
                        && entries.values().strings().get(e as usize) == text.as_bytes()
                }
            };
            let mut indices = Buffer::allocate(env, texts.len() * 4).unwrap();
            for (index, text) in indices.as_mut_slice::<u32>().iter_mut().zip(&texts) {
                *index = (0..entries.row_count()).find(|&e| found(text, e)).unwrap();
            }
            batch.set_column(0, ColumnView::dictionary(context.eval(), entries, indices).unwrap());
            Ok(true)
        }
    }

    /// One batch of a column of the doubles it holds.
    struct Doubles(&'static [f64]);

    impl Source for Doubles {
        const NAME: &'static str = "Doubles";
        type State = bool;

        fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            context: &mut Context,
            done: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            if core::mem::replace(done, true) {
                return Ok(false);
            }
            let mut values = Buffer::allocate(context.env(), 8 * self.0.len())?;
            values.as_mut_slice::<f64>().copy_from_slice(self.0);
            batch.reset(u32::try_from(self.0.len()).unwrap());
            let column = ColumnView::new(context.eval(), DataType::Float64, values, None)?;
            batch.push_column(context.env(), column)?;
            Ok(true)
        }
    }

    /// By the columns at `keys`, `COUNT(*)`, `COUNT(x)`, and `SUM(x)` of
    /// column 1.
    fn spec(keys: &[u32]) -> (HashAggregate, Statement) {
        let env = Env::current();
        let mut stmt = Statement::default();
        let int = Some(DataType::Int64);
        let functions = [(count as Bind, None), (count, int), (sum, int)];
        let aggregates =
            functions.into_iter().map(|(bind, input)| call(&mut stmt, bind, input, 1, false));
        let breaker = HashAggregate::new(
            SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
            0,
            u64::MAX,
            SmallVec::fixed_from(env, aggregates).unwrap(),
        );
        (breaker, stmt)
    }

    /// Each row out, its columns as integers, or floats' bits, or strings'
    /// digits, or `None` if null, sorted.
    fn run<S: Source + 'static>(
        rows: S,
        (spec, stmt): (HashAggregate, Statement),
    ) -> Result<Vec<Vec<Option<i64>>>, Error> {
        let env = Env::current();
        let input = Pipeline::with_dependencies(
            DynSource::new(env, rows).unwrap(),
            SmallVec::new(env, 1).unwrap(),
            SmallVec::fixed(env, 0).unwrap(),
        );
        let (sinks, pipeline) = after_breaker(input, spec, []);
        let mut execution = pipeline.start_with_sinks(env, Some(&stmt), &sinks, None, &[])?;
        let mut batch = RowBatch::new();
        let mut out = Vec::new();
        while execution.next(&mut batch)? {
            for row in 0..batch.row_count() {
                let values = (0..batch.column_count()).map(|i| {
                    let column = batch.column(i);
                    (!column.is_null(row)).then(|| match column.data_type() {
                        DataType::Float64 => {
                            column.values().float64s()[row as usize].to_bits().cast_signed()
                        }
                        DataType::String => {
                            let digits = column.values().strings().get(row as usize);
                            core::str::from_utf8(digits).unwrap().parse().unwrap()
                        }
                        DataType::Int64 => column.int64s()[row as usize],
                    })
                });
                out.push(values.collect());
            }
        }
        out.sort();
        Ok(out)
    }

    #[test]
    fn aggregates_each_group_of_rows_kept() {
        // Row 1 of each batch is dropped.
        let rows = Rows {
            batches: alloc::vec![
                alloc::vec![
                    (Some(1), Some(10)),
                    (Some(1), Some(1000)),
                    (None, Some(5)),
                    (Some(2), None)
                ],
                alloc::vec![(Some(1), Some(30)), (None, None), (Some(2), None)],
                // No key is null, so the batch has no null words.
                alloc::vec![(Some(1), Some(60)), (Some(1), Some(1000))],
            ],
            dropped: alloc::vec![1],
        };
        let expected = [
            // `k` null: one row, of 5.
            alloc::vec![None, Some(1), Some(1), Some(5)],
            // `k` = 1: 10, 30 and 60.
            alloc::vec![Some(1), Some(3), Some(3), Some(100)],
            // `k` = 2: only nulls, so `SUM` is null.
            alloc::vec![Some(2), Some(2), Some(0), None],
        ];
        assert_eq!(run(rows, spec(&[0])).unwrap(), expected);
    }

    #[test]
    fn keeps_which_groups_have_values_as_groups_are_added() {
        // A null in the first batch, then groups enough to grow where it
        // keeps which have values.
        let rows = Rows {
            batches: alloc::vec![
                alloc::vec![(Some(1), Some(5)), (Some(2), None)],
                alloc::vec![(Some(3), Some(7)), (Some(4), Some(8))],
            ],
            dropped: Vec::new(),
        };
        let expected = [
            alloc::vec![Some(1), Some(1), Some(1), Some(5)],
            alloc::vec![Some(2), Some(1), Some(0), None],
            alloc::vec![Some(3), Some(1), Some(1), Some(7)],
            alloc::vec![Some(4), Some(1), Some(1), Some(8)],
        ];
        assert_eq!(run(rows, spec(&[0])).unwrap(), expected);
    }

    #[test]
    fn groups_keys_that_cant_be_null_without_null_bits() {
        let rows = || Rows {
            batches: alloc::vec![alloc::vec![
                (Some(1), Some(1)),
                (Some(1), Some(2)),
                (Some(2), Some(1)),
                (Some(1), Some(1)),
            ]],
            dropped: Vec::new(),
        };
        let mut by_both = spec(&[0, 1]);
        by_both.0.aggregates.retain(|call| call.input.is_none());
        let nullable = run(rows(), by_both).unwrap();
        let mut by_both = spec(&[0, 1]);
        by_both.0.aggregates.retain(|call| call.input.is_none());
        by_both.0.nullable_keys = 0;
        assert_eq!(run(rows(), by_both).unwrap(), nullable);
    }

    #[test]
    fn groups_by_two_keys() {
        let rows = Rows {
            // Mostly runs of one key, which are found once each.
            batches: alloc::vec![alloc::vec![
                (Some(1), Some(1)),
                (Some(1), Some(1)),
                (Some(1), Some(2)),
                (Some(1), Some(1)),
                (None, Some(1)),
                (None, Some(1)),
                (None, None),
                (None, None),
            ]],
            dropped: Vec::new(),
        };
        let mut by_both = spec(&[0, 1]);
        by_both.0.aggregates.retain(|call| call.input.is_none());
        let expected = [
            alloc::vec![None, None, Some(2)],
            alloc::vec![None, Some(1), Some(2)],
            alloc::vec![Some(1), Some(1), Some(3)],
            alloc::vec![Some(1), Some(2), Some(1)],
        ];
        assert_eq!(run(rows, by_both).unwrap(), expected);
    }

    #[test]
    fn groups_by_strings_as_by_the_integers_they_spell() {
        let rows = || Rows {
            batches: alloc::vec![
                alloc::vec![(Some(1), Some(1)), (Some(12), Some(2)), (None, Some(1))],
                alloc::vec![(Some(12), Some(4)), (None, None), (Some(-3), Some(1))],
                Vec::new(),
                alloc::vec![(Some(12), Some(7)), (Some(-3), Some(2)), (None, Some(5))],
            ],
            dropped: alloc::vec![1],
        };
        // The first three batches share a dictionary, and the last has its
        // own, with entries in another order.
        let first = strings(&[Some("1".into()), Some("12".into()), None, Some("-3".into())]);
        let last = strings(&[Some("-3".into()), None, Some("12".into()), Some("x".into())]);
        let dictionaries = [Vec::new(), alloc::vec![first.clone(), first.clone(), first, last]];
        for (keys, groups) in [(&[0][..], 4), (&[0, 1], 6), (&[1, 0], 6)] {
            let expected = run(rows(), spec(keys)).unwrap();
            assert_eq!(expected.len(), groups);
            for dictionaries in &dictionaries {
                let rows = StringKeys(rows(), dictionaries.clone());
                let mut by_strings = spec(keys);
                by_strings.0.string_keys = 1 << keys.iter().position(|&key| key == 0).unwrap();
                assert_eq!(run(rows, by_strings).unwrap(), expected);
            }
        }
        let mut by_strings = spec(&[0]);
        by_strings.0.string_keys = 1;
        let none = StringKeys(Rows { batches: Vec::new(), dropped: Vec::new() }, Vec::new());
        assert!(run(none, by_strings).unwrap().is_empty());
    }

    #[test]
    fn tables_sharing_a_pool_number_their_own_groups() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut tables = [(); 2].map(|()| GroupTable::new(env, 1, 1, u64::MAX, 0).unwrap());
        let column = |texts: &[Option<&str>]| {
            strings(&texts.iter().map(|text| text.map(String::from)).collect::<Vec<_>>())
        };
        let mut groups = [0; 5];
        let first = column(&[Some("a"), Some("b"), Some("c")]);
        tables[0].find_or_create(&mut context, &[&first], &[], &mut groups[..3]).unwrap();
        assert_eq!(groups[..3], [0, 1, 2]);
        // The pool numbered "a" and "c" for the first table, and numbers "d"
        // after them.
        let second = column(&[Some("c"), None, Some("a"), Some("c"), Some("d")]);
        tables[1].find_or_create(&mut context, &[&second], &[], &mut groups).unwrap();
        assert_eq!(groups, [0, 1, 2, 0, 3]);
        let keys = tables[1].write_keys(&mut context, 0, 0..4).unwrap();
        let key =
            |row: u32| (!keys.is_null(row)).then(|| keys.values().strings().get(row as usize));
        assert_eq!(
            (0..4).map(key).collect::<Vec<_>>(),
            [Some(&b"c"[..]), None, Some(b"a"), Some(b"d")]
        );
    }

    #[test]
    fn aggregates_all_rows_without_keys() {
        let rows = Rows { batches: Vec::new(), dropped: Vec::new() };
        // With no rows, `COUNT` is 0 and `SUM` is null.
        assert_eq!(run(rows, spec(&[])).unwrap(), [alloc::vec![Some(0), Some(0), None]]);
        let rows = Rows { batches: Vec::new(), dropped: Vec::new() };
        assert!(run(rows, spec(&[0])).unwrap().is_empty());
        let half = i64::MAX / 2;
        let rows = Rows {
            batches: alloc::vec![
                alloc::vec![(None, Some(-7)), (None, None), (None, Some(half))],
                alloc::vec![(None, Some(-half)), (None, Some(3))],
            ],
            dropped: Vec::new(),
        };
        let expected = [alloc::vec![Some(5), Some(4), Some(-4)]];
        assert_eq!(run(rows, spec(&[])).unwrap(), expected);
    }

    #[test]
    fn reads_each_groups_distinct_values() {
        let env = Env::current();
        // `COUNT(DISTINCT x)`, `SUM(DISTINCT x)`, `COUNT(*)` and `SUM(x)`, by
        // the key and not.
        let int = Some(DataType::Int64);
        let calls =
            [(count as Bind, int, true), (sum, int, true), (count, None, false), (sum, int, false)];
        let spec = |keys: &[u32]| {
            let mut stmt = Statement::default();
            let calls =
                calls.map(|(bind, input, distinct)| call(&mut stmt, bind, input, 1, distinct));
            let breaker = HashAggregate::new(
                SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
                0,
                u64::MAX,
                SmallVec::fixed_from(env, calls.into_iter()).unwrap(),
            );
            (breaker, stmt)
        };
        // Repeats within and across batches, a null, row 3 of each batch
        // dropped, and key 2's only value null.
        let rows = || Rows {
            batches: alloc::vec![
                alloc::vec![
                    (Some(1), Some(5)),
                    (Some(1), Some(5)),
                    (Some(1), None),
                    (Some(1), Some(9))
                ],
                alloc::vec![
                    (Some(1), Some(7)),
                    (Some(1), Some(5)),
                    (Some(2), None),
                    (Some(3), Some(5))
                ],
            ],
            dropped: alloc::vec![3],
        };
        assert_eq!(
            run(rows(), spec(&[])).unwrap(),
            [alloc::vec![Some(2), Some(12), Some(6), Some(22)]]
        );
        assert_eq!(
            run(rows(), spec(&[0])).unwrap(),
            [
                alloc::vec![Some(1), Some(2), Some(12), Some(5), Some(22)],
                alloc::vec![Some(2), Some(0), None, Some(1), None],
            ]
        );
    }

    /// `COUNT(DISTINCT x)` of doubles counts -0 as 0, and every NaN as one.
    #[test]
    fn counts_distinct_doubles_as_filters_compare_them() {
        const OTHER_NAN: f64 = f64::from_bits(f64::NAN.to_bits() | 1);
        let env = Env::current();
        let mut stmt = Statement::default();
        let call = call(&mut stmt, count, Some(DataType::Float64), 0, true);
        let spec = HashAggregate::new(
            SmallVec::fixed(env, 0).unwrap(),
            0,
            u64::MAX,
            SmallVec::fixed_from(env, [call].into_iter()).unwrap(),
        );
        let rows = Doubles(&[0.0, -0.0, f64::NAN, OTHER_NAN, -f64::NAN, 1.5]);
        assert_eq!(run(rows, (spec, stmt)).unwrap(), [alloc::vec![Some(3)]]);
    }

    #[test]
    fn sums_fail_past_int64() {
        for keys in [&[][..], &[0]] {
            // The least `Int64` fits; one less doesn't.
            let rows = Rows {
                batches: alloc::vec![
                    alloc::vec![(Some(1), Some(i64::MIN)), (Some(1), Some(0))],
                    alloc::vec![(Some(1), Some(-1))],
                ],
                dropped: Vec::new(),
            };
            assert_eq!(run(rows, spec(keys)), Err(Error::Overflow));
        }
    }
}
