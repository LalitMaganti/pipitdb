//! Aggregation: grouping rows by their keys and computing aggregates, such as
//! `COUNT(*)` and `SUM(x)`, over each group, as Perfetto's `HashAggregate`
//! does. In order:
//!
//! - The interface an aggregate function implements, `AggregateFunction`, and
//!   `DynAggregate`, one of any type. The built-ins are in
//!   `aggregate_builtin`.
//! - The plan's aggregation, `AggregateOp`.
//! - The breaker that runs it, `HashAggregate`.
//! - What the breaker keeps for each aggregate besides its states.

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::buffer::{Buffer, Unwritten};
use crate::column::{ColumnView, DataType, Forms, gathered};
use crate::containers::{BitSlice, Blocks, Prefix, Records, SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::env::Env;
use crate::erase::{AggregateTable, Copied, Opaque};
use crate::error::Error;
use crate::estimate::{Estimate, RowEstimate};
use crate::expression::Exprs;
use crate::flat_hash_map::{FlatHashMap, Key};
use crate::group_table::{GroupTable, Interned, KEYS_MAX, load_string_words};
use crate::lower::{LowerError, Lowering};
use crate::murmur_hash;
use crate::optimize::{Needed, Pruned};
use crate::ordered::{canonical, double, mask};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::plan::{ColumnId, DynOp, Op, PlanNode, Scope};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::scannable::Key as ScanKey;
use crate::selection::Kept;
use crate::step::{Breaker, DynSource};
use crate::string_pool::CACHED_SLOTS;
use crate::values::Values;

// =============================================================================
// The interface of an aggregate function
//
// A function says what it is (`AggregateInfo`), adds a batch's rows to its
// groups' states (`update`, given an `AggregateBatch` and `AggregateStates`),
// and turns its states into a column of results (`finalize`, usually through
// `AggregateStates::finish` and `AggregateResults`). A batch with no groups is
// one group, which a function can fold before touching its state once, rather
// than load and store the same state a row.
// =============================================================================

/// An aggregate function, such as `SUM`. The breaker that runs it keeps a
/// state for each group, starting zeroed, of as many words as `info` says,
/// and adds each batch's rows to it with `update`, then outputs every
/// group's result with `finalize`. Each call takes a whole batch, so it costs
/// once a batch rather than once a row.
pub trait AggregateFunction {
    fn info(&self) -> AggregateInfo;

    /// Adds `input`'s rows to their groups' `states`.
    fn update(
        &self,
        context: &mut Context,
        input: &AggregateBatch,
        states: AggregateStates,
    ) -> Result<(), Error>;

    /// Each of `groups`' results, from its state.
    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error>;
}

/// What's known of an aggregate function without running it, which planning
/// and the breaker read.
#[derive(Clone, Copy)]
pub struct AggregateInfo {
    /// The type of what it makes.
    pub output: DataType,
    /// Whether what it makes can be null: a count's never is.
    pub nullable: bool,
    /// Whether it's the same of each group's distinct values as of all its
    /// values, as `MIN` and `MAX` are.
    pub ignores_distinct: bool,
    /// Which value of an input's summary it is, for a whole input, if any.
    pub from_summary: Option<SummaryValue>,
    /// How many words of state each group keeps.
    pub(crate) state_words: usize,
    /// What `update` reads of the function's column.
    pub(crate) reads: AggregateReads,
    /// Whether `update` and `finalize` need `AggregateStates::seen`.
    pub(crate) tracks_seen: bool,
}

/// A value of an input's summary, which an aggregate of the whole input is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SummaryValue {
    Rows,
    Min,
    Max,
}

/// What an aggregate function reads of its column.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AggregateReads {
    /// Nothing, as `COUNT(*)`.
    Nothing,
    /// Only which rows are null, as `COUNT(x)`.
    Nulls,
    /// Its values, each a word: an integer, or a double's bits.
    Values,
    /// The column itself, as `MIN` and `MAX` of strings.
    Strings,
}

/// A batch's rows, as an aggregate function reads them: each row's group,
/// and what it `AggregateReads` of its column.
#[derive(Clone, Copy)]
pub struct AggregateBatch<'a> {
    /// How many rows there are.
    pub(crate) rows: usize,
    /// Each row's group, or `None` if every row is in group 0, as without
    /// keys.
    pub(crate) groups: Option<&'a [u32]>,
    /// A value a row, if it reads `Values`.
    pub(crate) values: &'a [i64],
    /// Bit `r` set if row `r` holds a value, or `None` if every row does.
    pub(crate) valid: Option<&'a [u64]>,
    /// If it reads `Strings`, the column, and the rows of it read, in turn:
    /// the first `rows` if empty.
    pub(crate) strings: Option<(&'a ColumnView, &'a [u16])>,
}

impl<'a> AggregateBatch<'a> {
    /// `rows` rows, each in its group of `groups`, reading nothing of a
    /// column.
    pub(crate) fn rows(rows: usize, groups: Option<&'a [u32]>) -> AggregateBatch<'a> {
        AggregateBatch { rows, groups, values: &[], valid: None, strings: None }
    }

    /// The values, as far as there are rows.
    pub(crate) fn values(&self) -> &[i64] {
        at!(self.values, ..self.rows)
    }

    /// Whether row `row` holds a value.
    pub(crate) fn is_valid(&self, row: usize) -> bool {
        self.valid.is_none_or(|valid| BitSlice::of(valid).get(row))
    }

    /// How many rows hold a value.
    pub(crate) fn count_valid(&self) -> i64 {
        let Some(valid) = self.valid else { return i64::try_from(self.rows).unwrap_or(0) };
        let words = at!(valid, ..BitSlice::<u64>::words_for(self.rows)).iter().enumerate();
        let counts = words.map(|(w, &word)| {
            let n = (self.rows - w * 64).min(64);
            let mask = if n == 64 { u64::MAX } else { (1 << n) - 1 };
            (word & mask).count_ones()
        });
        i64::from(counts.sum::<u32>())
    }

    /// The sum of the values that aren't null, exactly. The high and low 32
    /// bits of the values are summed apart, which can't overflow for a batch
    /// and vectorizes, unlike checking each addition.
    pub(crate) fn sum(&self) -> i128 {
        check!(self.rows <= BATCH_ROWS_MAX as usize);
        let values = self.values();
        let (mut high, mut low) = (0_i64, 0_u64);
        match self.valid {
            None => {
                for &value in values {
                    high += value >> 32;
                    low += value.cast_unsigned() & 0xffff_ffff;
                }
            }
            // A word of validity at a time, rather than a bit for each row.
            Some(valid) => {
                for (values, &valid) in values.chunks(64).zip(valid) {
                    for (i, &value) in values.iter().enumerate() {
                        let value = value & mask(valid >> i & 1 != 0);
                        high += value >> 32;
                        low += value.cast_unsigned() & 0xffff_ffff;
                    }
                }
            }
        }
        (i128::from(high) << 32) + i128::from(low)
    }

    /// The sum of the values that aren't null, as doubles, added in order.
    pub(crate) fn double_sum(&self) -> f64 {
        let values = self.values().iter().enumerate();
        values.fold(0.0, |sum, (row, &value)| sum + double(value, self.is_valid(row)))
    }
}

/// One aggregate function's states, each its words of its group's record,
/// and, if it tracks it, whether each group has had a value: its byte of
/// `seen` is 1 once it has, or `seen` is `None` if every group has.
pub struct AggregateStates<'a> {
    pub(crate) words: Records<'a, i64>,
    pub(crate) seen: Option<Records<'a, u8>>,
}

impl AggregateStates<'_> {
    /// The first word of `group`'s state.
    pub(crate) fn word(&self, group: u32) -> i64 {
        *at!(self.words.get(group as usize), 0)
    }

    pub(crate) fn word_mut(&mut self, group: u32) -> &mut i64 {
        at_mut!(self.words.get_mut(group as usize), 0)
    }

    /// Marks `group` seen if `valid`.
    pub(crate) fn mark(&mut self, group: u32, valid: bool) {
        if let Some(seen) = &mut self.seen {
            *at_mut!(seen.get_mut(group as usize), 0) |= u8::from(valid);
        }
    }

    /// Calls `add` with the first `words` words of the state of each row of
    /// `input`'s group, of `groups`, its value, and whether it holds one, and
    /// marks the group seen if it does and `SEEN`. Its bounds are checked
    /// once, so the loop reads without checks.
    #[inline]
    pub(crate) fn scatter<const SEEN: bool>(
        self,
        input: &AggregateBatch,
        groups: &[u32],
        words: usize,
        mut add: impl FnMut(&mut [i64], i64, bool),
    ) {
        let rows = input.rows;
        let groups = at!(groups, ..rows);
        let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(rows));
        let values = input.values().iter().enumerate();
        let rows =
            values.map(move |(row, &value)| (value, valid.is_none_or(|valid| valid.get(row))));
        let AggregateStates { words: mut states, seen } = self;
        states.each_mut(groups, words, rows, |state, (value, valid)| add(state, value, valid));
        // Seen bytes are marked after, as they're kept only once a null has
        // arrived.
        if SEEN && let Some(seen) = seen {
            AggregateStates::mark_seen(seen, groups, valid);
        }
    }

    /// Marks each row's group in `seen` if the row holds a value, as `valid`
    /// says, all if it's `None`. Out of line, as it's shared, and runs only
    /// once a null has arrived.
    #[inline(never)]
    fn mark_seen(mut seen: Records<u8>, groups: &[u32], valid: Option<Prefix<u64>>) {
        let rows = (0..groups.len()).map(move |row| valid.is_none_or(|valid| valid.get(row)));
        seen.each_mut(groups, 1, rows, |seen, valid| *at_mut!(seen, 0) |= u8::from(valid));
    }

    /// Each of `groups`' results, of type `output`: its state's first word,
    /// once `result` has turned the states into results.
    #[inline(never)]
    pub(crate) fn finish(
        &self,
        context: &mut Context,
        output: DataType,
        groups: &[u32],
        result: &dyn Fn(&mut AggregateResults),
    ) -> Result<ColumnView, Error> {
        let rows = groups.len();
        let mut values = context.values::<i64>(rows)?;
        let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        valid.fill(u8::MAX);
        if let Some(seen) = &self.seen {
            let valid = BitSlice::of_mut(valid.written_mut());
            for (i, byte) in seen.each(groups, 1).enumerate() {
                if *at!(byte, 0) == 0 {
                    valid.clear(i);
                }
            }
        }
        // A state of a word is its result's place, so it needs no copy.
        let width = self.words.width();
        if width == 1 {
            self.gather(groups, 1, &mut values);
            result(&mut AggregateResults {
                words: values.written_mut(),
                valid: valid.written_mut(),
            });
        } else {
            let mut words = context.values::<i64>(rows * width)?;
            self.gather(groups, width, &mut words);
            result(&mut AggregateResults {
                words: words.written_mut(),
                valid: valid.written_mut(),
            });
            values.extend_from_slice(at!(words.written(), ..rows));
        }
        let bits = valid.written();
        let (whole, last) = (rows / 8, rows % 8);
        let all = at!(bits, ..whole).iter().all(|&byte| byte == u8::MAX)
            && (last == 0 || !*at!(bits, whole) & ((1 << last) - 1) == 0);
        let validity = (!all).then(|| valid.finish());
        Ok(ColumnView::new(context, output, values.finish(), validity)?)
    }

    /// Writes the first `width` words of the state of each of `groups` to
    /// `words`, in turn.
    #[inline(never)]
    pub(crate) fn gather(&self, groups: &[u32], width: usize, words: &mut Unwritten<i64>) {
        // Most states are a word, which is copied without a loop of its own.
        if width == 1 {
            words.extend(self.words.each(groups, 1).map(|state| *at!(state, 0)));
            return;
        }
        for state in self.words.each(groups, width) {
            words.extend(state.iter().copied());
        }
    }
}

/// Groups' states, in turn, as `AggregateStates::finish` turns them into results:
/// state `i`'s result goes to word `i`, and its bit of `valid` says whether
/// it holds one.
pub(crate) struct AggregateResults<'a> {
    words: &'a mut [i64],
    valid: &'a mut [u8],
}

impl AggregateResults<'_> {
    /// Clears the bit of each state, `width` words each, whose last word, a
    /// count of values, is 0.
    pub(crate) fn clear_empty(&mut self, width: usize) {
        let valid = BitSlice::of_mut(self.valid);
        for (i, state) in self.words.chunks_exact(width).enumerate() {
            if *at!(state, width - 1) == 0 {
                valid.clear(i);
            }
        }
    }

    /// Replaces each state, `N` words each, by `result` of it, in turn, so
    /// each is read before it's written over.
    pub(crate) fn map<const N: usize>(&mut self, result: impl Fn([i64; N]) -> i64) {
        for i in 0..self.words.len() / N {
            let state = *at!(self.words.as_chunks::<N>().0, i);
            *at_mut!(self.words, i) = result(state);
        }
    }
}

// =============================================================================
// A function of any type: DynAggregate
// =============================================================================

/// An `AggregateFunction` of any type, held in place, and the functions that
/// know its type.
pub type DynAggregate = Copied<'static, AggregateTable<Opaque>>;

/// Holds `T`'s table.
struct Aggregates<T>(PhantomData<T>);

impl<T: AggregateFunction> Aggregates<T> {
    const TABLE: AggregateTable<T> = AggregateTable {
        info: |function| function.info(),
        update: |function, context, batch, states| function.update(context, batch, states),
        finalize: |function, context, states, groups| function.finalize(context, states, groups),
    };
}

impl<T: AggregateFunction + Copy + 'static> From<T> for DynAggregate {
    fn from(function: T) -> DynAggregate {
        Copied::with_table(function, &Aggregates::<T>::TABLE)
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

/// One aggregate: a function, the column it reads, `None` only for
/// `COUNT(*)`, whether it reads only each group's distinct values, and the
/// column it makes. In a plan, `input` is a plan column; once lowered, it's
/// where that column is in batches.
#[derive(Clone, Copy)]
pub struct AggregateCall {
    pub function: DynAggregate,
    pub input: Option<u32>,
    pub distinct: bool,
    pub binding: ColumnId,
}

/// Outputs a row for each group: its keys, then its aggregates, in the order
/// groups were first seen. With no keys, all rows are one group, and there's
/// a row even if there are none.
pub struct AggregateOp {
    /// The `Int64` and string columns rows are grouped by.
    pub keys: SmallVec<ColumnId>,
    /// What each group's rows make.
    pub aggregates: SmallVec<AggregateCall>,
    /// Each aggregate's value, if known from its child's summary without
    /// reading any rows: then it has no child, and outputs one row of them.
    pub from_summary: Option<SmallVec<i64>>,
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

    /// Its keys in dictionaries and constants too, and what aggregates read
    /// in dictionaries: a string key's entries are each interned once,
    /// rather than each row's, and `MIN` and `MAX` compare each once. Only
    /// strings come in them; other columns are made flat.
    fn accepts(&self, _: &Exprs, column: ColumnId) -> Forms {
        if self.keys.contains(&column) {
            Forms::FLAT | Forms::DICTIONARY | Forms::CONSTANT
        } else {
            Forms::FLAT | Forms::DICTIONARY
        }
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
            let value = match aggregate.function.info().from_summary {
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
    fn derive(&self, c: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
        check!(self.keys.len() <= KEYS_MAX);
        let mut out = OutputProperties::none(c.env());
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
        lowering: &mut Lowering<'_, 'c>,
    ) -> Result<(), LowerError> {
        let env = lowering.env();
        if let Some(values) = &self.from_summary {
            let values = SmallVec::fixed_from(env, values.iter().copied())?;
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
        let spec = HashAggregateSpec { key_columns, string_keys, nullable_keys, aggregates };
        lowering.add_breaker(HashAggregate::new(spec))
    }
}

// =============================================================================
// The breaker: HashAggregate
//
// For each batch, it makes the columns it reads flat (`FlatBatch`), finds each
// row's group in the `GroupTable`, then for each aggregate reads its column as
// its function asks and adds the rows to the groups' states
// (`AggregateCall::update`). Serving writes each group's keys, then each
// aggregate's results.
// =============================================================================

/// What a breaker that aggregates is given, once lowered, as Perfetto's
/// `HashAggregateSpec`.
pub struct HashAggregateSpec {
    /// Where the keys are in batches. With none, all rows are one group,
    /// output even if there are no rows.
    pub key_columns: SmallVec<u32>,
    /// Bit `k` set if key `k` is a string, rather than an `Int64`. Perfetto
    /// learns this from the first batch, but a group-by here serves a batch
    /// with its keys' types even if none came.
    pub string_keys: u64,
    /// Bit `k` set if key `k` can be null. A table of keys that can't be
    /// keeps no null bits.
    pub nullable_keys: u64,
    /// Each aggregate, its input where it is in batches.
    pub aggregates: SmallVec<AggregateCall>,
}

/// Groups rows by their keys and outputs a row for each group: its keys,
/// then one column for each aggregate, in the order groups were first seen.
///
/// Input rows are not stored. Each row is added to its group's state for
/// each aggregate, which is stored next to the group's keys, so memory grows
/// with the groups, not the rows.
pub struct HashAggregate {
    /// Its keys and aggregates.
    spec: HashAggregateSpec,
    /// How many words of state a group keeps: each aggregate's, one after
    /// another.
    state_words: usize,
}

pub struct HashAggregateState {
    /// The groups, by their keys.
    groups: GroupTable,
    /// With no keys, the state of the single group.
    total: Blocks<i64>,
    /// Whether any input row was read.
    consumed: bool,
    /// For each aggregate, which groups have had a value.
    seen: SmallVec<SeenGroups>,
    /// For each `DISTINCT` aggregate, what it's read.
    distinct: SmallVec<Option<DistinctValues>>,
    /// How many groups have been output.
    emitted: usize,
    /// Each row's group, for the batch being read: kept between batches,
    /// so it's written before it's read without being allocated for each.
    numbers: SmallVec<u32>,
}

impl HashAggregate {
    pub(crate) fn new(spec: HashAggregateSpec) -> HashAggregate {
        check!(spec.key_columns.len() <= KEYS_MAX);
        let state_words = spec.aggregates.iter().map(|call| call.function.info().state_words).sum();
        HashAggregate { spec, state_words }
    }

    fn keyed(&self) -> bool {
        !self.spec.key_columns.is_empty()
    }

    fn group_count(&self, state: &HashAggregateState) -> usize {
        if self.keyed() { state.groups.len() } else { 1 }
    }

    /// Where the columns it reads are in batches: the keys, then the
    /// aggregates'.
    fn read(&self) -> impl Iterator<Item = u32> + '_ {
        let inputs = self.spec.aggregates.iter().filter_map(|call| call.input);
        self.spec.key_columns.iter().copied().chain(inputs)
    }

    /// Each aggregate, with its function's info and where its state starts
    /// in a group's.
    fn calls(&self) -> impl Iterator<Item = (&AggregateCall, AggregateInfo, usize)> + '_ {
        self.spec.aggregates.iter().scan(0, |offset, call| {
            let (info, start) = (call.function.info(), *offset);
            *offset += info.state_words;
            Some((call, info, start))
        })
    }

    /// Each group's states: its record's payload, or `total`'s one record,
    /// without keys.
    fn state_base<'s>(
        &self,
        groups: &'s mut GroupTable,
        total: &'s mut Blocks<i64>,
    ) -> Records<'s, i64> {
        if self.keyed() { groups.payloads() } else { total.records().fields(0, self.state_words) }
    }

    /// Writes each of `batch`'s `rows` rows' group to `state.numbers`,
    /// adding the groups not seen before. Groups are numbered in the order
    /// first seen.
    fn number_rows(
        &self,
        context: &mut Context,
        state: &mut HashAggregateState,
        batch: &FlatBatch,
        rows: usize,
    ) -> Result<(), Error> {
        let mut keys = [batch.column(0); KEYS_MAX];
        for (key, &column) in keys.iter_mut().zip(self.spec.key_columns.iter()) {
            *key = batch.column(column);
        }
        let keys = at!(keys, ..self.spec.key_columns.len());
        if state.numbers.len() < rows {
            state.numbers.extend_zeroed(rows - state.numbers.len())?;
        }
        let numbers = at_mut!(state.numbers, ..rows);
        state.groups.find_or_create(context, keys, batch.select(), numbers)
    }
}

impl Breaker for HashAggregate {
    const NAME: &'static str = "HashAggregate";
    type State = HashAggregateState;

    fn new_state(&self, context: &mut Context) -> Result<HashAggregateState, Error> {
        let env = context.env();
        let spec = &self.spec;
        let (keys, strings, nullable) =
            (spec.key_columns.len(), spec.string_keys, spec.nullable_keys);
        let groups = GroupTable::new(env, keys, strings, nullable, self.state_words)?;
        // One record, of every aggregate's state, as a group's payload is.
        let total = Blocks::one(env, self.state_words.max(1))?;
        let mut seen = SmallVec::fixed(env, spec.aggregates.len())?;
        let mut distinct = SmallVec::fixed(env, spec.aggregates.len())?;
        for call in spec.aggregates.iter() {
            check!(!call.distinct || call.input.is_some());
            seen.push(SeenGroups::new(env)?)?;
            distinct.push(if call.distinct { Some(DistinctValues::new(env)?) } else { None })?;
        }
        let numbers = SmallVec::new(env, BATCH_ROWS_MAX as usize)?;
        let (consumed, emitted) = (false, 0);
        Ok(HashAggregateState { groups, total, consumed, seen, distinct, emitted, numbers })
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
        state.consumed = true;
        let batch = FlatBatch::new(context, input, self.read(), self.spec.key_columns.len())?;
        if self.keyed() {
            self.number_rows(context, state, &batch, rows)?;
        }
        let group_count = self.group_count(state);
        let HashAggregateState { groups, total, seen, distinct, numbers, .. } = state;
        // Without keys, every row is in the one group.
        let numbers = self.keyed().then(|| at!(numbers, ..rows));
        let mut base = self.state_base(groups, total);
        for (a, (call, info, offset)) in self.calls().enumerate() {
            let column = call.input.map(|input| batch.column(input));
            let nulls = info.tracks_seen && column.is_some_and(|c| c.values().validity().is_some());
            let seen = at_mut!(seen, a).get(context.env(), info.tracks_seen, group_count, nulls)?;
            let words = base.reborrow().fields(offset, info.state_words);
            let distinct = at_mut!(distinct, a).as_mut();
            call.update(context, &batch, numbers, distinct, AggregateStates { words, seen })?;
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
        let groups = self.group_count(state);
        let first = state.emitted;
        let count = (groups - first).min(BATCH_ROWS_MAX as usize);
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
        output.reset(count as u32);
        for k in 0..self.spec.key_columns.len() {
            let column = state.groups.write_keys(context, k, first..first + count)?;
            output.push_column(context.env(), column)?;
        }
        let mut numbers = context.indices::<u32>(count)?;
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        numbers.extend((first..).map(|group| group as u32));
        let numbers = numbers.written();
        let HashAggregateState { groups: table, total, seen, consumed, .. } = state;
        let mut base = self.state_base(table, total);
        for (a, (call, info, offset)) in self.calls().enumerate() {
            // Without keys there is a group even with no rows, which has no
            // value.
            let seen = at_mut!(seen, a).get(context.env(), info.tracks_seen, groups, !*consumed)?;
            let words = base.reborrow().fields(offset, info.state_words);
            let states = AggregateStates { words, seen };
            output.push_column(context.env(), call.function.finalize(context, states, numbers)?)?;
        }
        state.emitted += count;
        Ok(state.emitted < groups)
    }
}

/// A batch whose columns this reads are flat, but for strings: they're in
/// whatever form the first op to read them takes, so those that aren't are
/// made flat.
struct FlatBatch<'b, 'r> {
    /// The batch, whose columns that are flat are read as they are.
    batch: &'b RowBatch<'r>,
    /// A flat copy of each column that isn't, with its position: often
    /// none, which allocates nothing.
    copies: SmallVec<(u32, ColumnView)>,
}

impl<'b, 'r> FlatBatch<'b, 'r> {
    /// The first `keys` of `read` are keys: a string one can be a constant,
    /// as the group table interns it once a batch. Other strings can be in a
    /// dictionary.
    fn new(
        context: &mut Context,
        batch: &'b RowBatch<'r>,
        read: impl Iterator<Item = u32>,
        keys: usize,
    ) -> Result<FlatBatch<'b, 'r>, Error> {
        let mut flat = FlatBatch { batch, copies: SmallVec::new(context.env(), SMALL_VEC_MAX)? };
        for (i, position) in read.enumerate() {
            let column = batch.column(position);
            let forms = match column.data_type() {
                DataType::String if i < keys => Forms::FLAT | Forms::DICTIONARY | Forms::CONSTANT,
                DataType::String => Forms::FLAT | Forms::DICTIONARY,
                _ => Forms::FLAT,
            };
            if !column.is_in(forms) && flat.copy(position).is_none() {
                let mut copy = column.clone();
                copy.make_in(context, forms)?;
                flat.copies.push((position, copy))?;
            }
        }
        Ok(flat)
    }

    /// The flat copy of the column at `position`, if one was made.
    fn copy(&self, position: u32) -> Option<&ColumnView> {
        self.copies.iter().find(|(at, _)| *at == position).map(|(_, copy)| copy)
    }

    fn column(&self, position: u32) -> &ColumnView {
        self.copy(position).unwrap_or_else(|| self.batch.column(position))
    }

    /// How many rows are kept.
    fn rows(&self) -> usize {
        self.batch.selection().len() as usize
    }

    /// The rows kept, by index, or none if all are.
    fn select(&self) -> &[u16] {
        match self.batch.selection().kept() {
            Kept::Select(select) => select,
            Kept::Prefix | Kept::None => &[],
        }
    }
}

impl AggregateCall {
    /// Adds `batch`'s rows, each in its group of `groups`, all in group 0 if
    /// `None`, to `states`: every row, or if `distinct`, only those whose
    /// value their group hasn't had before. Reads what the function asks of
    /// its column: nothing, which rows are null, their values, or the column
    /// itself.
    #[inline(never)]
    fn update(
        &self,
        context: &mut Context,
        batch: &FlatBatch,
        groups: Option<&[u32]>,
        distinct: Option<&mut DistinctValues>,
        states: AggregateStates,
    ) -> Result<(), Error> {
        let (select, rows) = (batch.select(), AggregateBatch::rows(batch.rows(), groups));
        let reads = self.function.info().reads;
        let column = self.input.map(|position| batch.column(position));
        let Some(column) = column.filter(|_| reads != AggregateReads::Nothing) else {
            return self.function.update(context, &rows, states);
        };
        if reads == AggregateReads::Strings {
            let rows = AggregateBatch { strings: Some((column, select)), ..rows };
            return self.function.update(context, &rows, states);
        }
        let valid = column.valid_rows(context, select, rows.rows)?;
        let rows = AggregateBatch { valid: valid.as_ref().map(Buffer::as_slice), ..rows };
        let mut copy = None;
        let Some(distinct) = distinct else {
            let values = if reads == AggregateReads::Values {
                gathered(context, select, column.values().words(), &mut copy)?
            } else {
                &[]
            };
            return self.function.update(context, &AggregateBatch { values, ..rows }, states);
        };
        let values = distinct.words(context, column, select, rows.rows, &mut copy)?;
        let rows = AggregateBatch { values, ..rows };
        self.update_distinct(context, column, rows, distinct, states)
    }

    /// Adds only the rows of `rows` whose value their group hasn't had
    /// before, as if the batch were only those.
    fn update_distinct(
        &self,
        context: &mut Context,
        column: &ColumnView,
        rows: AggregateBatch,
        distinct: &mut DistinctValues,
        states: AggregateStates,
    ) -> Result<(), Error> {
        let float = column.data_type() == DataType::Float64;
        let (values, firsts) = distinct.first_values(context, &rows, float)?;
        let (values, firsts) = (values.written(), firsts.written());
        let firsts = rows.groups.map(|_| firsts);
        let rows = AggregateBatch { values, ..AggregateBatch::rows(values.len(), firsts) };
        self.function.update(context, &rows, states)
    }
}

// =============================================================================
// What the breaker keeps for an aggregate, besides its states: which groups
// have had a value (`SeenGroups`), and the values each group has had, for
// `DISTINCT` (`DistinctValues`).
// =============================================================================

/// Keeps `AggregateStates::seen` for one aggregate. A group exists only because a row
/// of it arrived, so while no input row has been null every group has had a
/// value and nothing is kept. From the first null, a byte a group: a byte
/// rather than a bit, so neighbouring groups' updates don't wait on each
/// other.
struct SeenGroups {
    /// A byte a group, once tracking.
    bytes: Blocks<u8>,
    /// Whether an input row has been null.
    tracking: bool,
    /// How many groups there were when last asked.
    groups: usize,
}

impl SeenGroups {
    fn new(env: &Env) -> Result<SeenGroups, AllocError> {
        Ok(SeenGroups { bytes: Blocks::new(env, 1)?, tracking: false, groups: 0 })
    }

    /// What to pass as `AggregateStates::seen`, if the function `tracks`
    /// it, for a batch with `groups` groups in all, whose input holds nulls
    /// if `nulls`.
    fn get(
        &mut self,
        env: &Env,
        tracks: bool,
        groups: usize,
        nulls: bool,
    ) -> Result<Option<Records<'_, u8>>, AllocError> {
        if !tracks {
            return Ok(None);
        }
        if !self.tracking && !nulls {
            self.groups = groups;
            return Ok(None);
        }
        // New groups' bytes start zeroed.
        self.bytes.reserve(env, groups)?;
        let mut bytes = self.bytes.records();
        if !self.tracking {
            // Every group so far had only values.
            self.tracking = true;
            for group in 0..self.groups {
                *at_mut!(bytes.get_mut(group), 0) = 1;
            }
        }
        self.groups = groups;
        Ok(Some(bytes))
    }
}

/// What a `DISTINCT` aggregate has read.
struct DistinctValues {
    /// The values of each group.
    set: FlatHashMap<DistinctKey, ()>,
    /// If it reads strings, the words of their last dictionary's entries.
    interned: Option<Interned>,
}

/// A value of a group, as `DistinctValues` keeps the ones it's read.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DistinctKey {
    group: u32,
    value: i64,
}

impl Key for DistinctKey {
    fn hash(&self) -> u64 {
        murmur_hash::mix(self.value.cast_unsigned() ^ murmur_hash::mix(u64::from(self.group)))
    }
}

/// How many rows ahead `DistinctValues::first_values` fetches a row's slot.
const SLOT_AHEAD: usize = 16;

impl DistinctValues {
    fn new(env: &Env) -> Result<DistinctValues, AllocError> {
        Ok(DistinctValues { set: FlatHashMap::for_len(env, 0)?, interned: None })
    }

    /// The words of `column` at the `rows` rows `select` keeps: its values,
    /// or a string's word in the run's string pool, which is the same for
    /// the same string in every batch.
    fn words<'a>(
        &mut self,
        context: &mut Context,
        column: &'a ColumnView,
        select: &[u16],
        rows: usize,
        copy: &'a mut Option<Buffer>,
    ) -> Result<&'a [i64], Error> {
        if column.data_type() != DataType::String {
            return Ok(gathered(context, select, column.values().words(), copy)?);
        }
        let words = load_string_words(context, &mut self.interned, column, select, rows)?;
        Ok(at!(copy.insert(words).as_slice::<i64>(), ..rows))
    }

    /// The values of `input`'s rows that aren't null and that their group
    /// hadn't had before, adding them to the set; and each one's group. If
    /// `float`, the values are doubles' bits, which are made `canonical`
    /// first, so -0 is 0 and every NaN is one value.
    #[inline(never)]
    fn first_values(
        &mut self,
        context: &mut Context,
        input: &AggregateBatch,
        float: bool,
    ) -> Result<(Unwritten<i64>, Unwritten<u32>), Error> {
        let set = &mut self.set;
        // A set too big for the cache misses it a row, so each row's slot
        // is fetched ahead. `prefetch` does nothing on other targets, so
        // they don't.
        let ahead = cfg!(target_arch = "x86_64") && set.capacity() > CACHED_SLOTS;
        let mut values = context.values::<i64>(input.rows)?;
        let mut firsts = context.indices::<u32>(input.rows)?;
        let mut all = at!(input.values, ..input.rows);
        let mut canonicals = None;
        if float {
            let words = canonicals.insert(context.values::<i64>(input.rows)?);
            words.extend(all.iter().map(|&value| canonical(value)));
            all = words.written();
        }
        let valid = input.valid;
        let group_of = |row: usize| input.groups.map_or(0, |groups| *at!(groups, row));
        for (row, &value) in all.iter().enumerate() {
            if ahead && let Some(&next) = all.get(row + SLOT_AHEAD) {
                let key = DistinctKey { group: group_of(row + SLOT_AHEAD), value: next };
                set.prefetch(key.hash());
            }
            let group = group_of(row);
            let is_valid = valid.is_none_or(|valid| BitSlice::of(valid).get(row));
            if is_valid && set.insert(context.env(), DistinctKey { group, value }, ())?.1 {
                values.push(value);
                firsts.push(group);
            }
        }
        Ok((values, firsts))
    }
}
#[cfg(test)]
mod tests {
    use crate::pipeline::tests::after_breaker;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::DataType;
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::step::{DynSource, Source};

    use crate::aggregate_builtin::{Avg, Count, Max, Min, Sum};

    /// Binds a built-in aggregate to what it reads.
    type Bind = fn(Option<DataType>) -> Option<DynAggregate>;

    #[expect(clippy::unnecessary_wraps, reason = "a `Bind`")]
    fn count(input: Option<DataType>) -> Option<DynAggregate> {
        Some(Count::new(input).into())
    }

    fn sum(input: Option<DataType>) -> Option<DynAggregate> {
        Some(Sum::new(input?)?.into())
    }

    fn avg(input: Option<DataType>) -> Option<DynAggregate> {
        Some(Avg::new(input?)?.into())
    }

    fn min(input: Option<DataType>) -> Option<DynAggregate> {
        Some(Min::new(input?).into())
    }

    fn max(input: Option<DataType>) -> Option<DynAggregate> {
        Some(Max::new(input?).into())
    }

    /// A call of `bind` of what `input` names, at `column`.
    fn call(bind: Bind, input: Option<DataType>, column: u32, distinct: bool) -> AggregateCall {
        let function = bind(input).unwrap();
        AggregateCall { function, input: input.map(|_| column), distinct, binding: 0 }
    }

    /// An `Int64` column of `values`, null where `None`.
    fn column(values: &[Option<i64>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        ColumnView::from_int64s(context, values.iter().copied()).unwrap()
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
        ColumnView::from_strings(context, values.len(), value).unwrap()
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
            batch.set_column(0, ColumnView::dictionary(context, entries, indices).unwrap());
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
            let column = ColumnView::new(context, DataType::Float64, values, None)?;
            batch.push_column(context.env(), column)?;
            Ok(true)
        }
    }

    /// By the columns at `keys`, `COUNT(*)`, then `COUNT`, `SUM`, `MIN` and
    /// `MAX` of the column at 1.
    fn spec(keys: &[u32]) -> HashAggregateSpec {
        let env = Env::current();
        let int = Some(DataType::Int64);
        let functions = [(count as Bind, None), (count, int), (sum, int), (min, int), (max, int)];
        let aggregates = functions.into_iter().map(|(bind, input)| call(bind, input, 1, false));
        HashAggregateSpec {
            key_columns: SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
            string_keys: 0,
            nullable_keys: u64::MAX,
            aggregates: SmallVec::fixed_from(env, aggregates).unwrap(),
        }
    }

    /// Each row out, its columns as integers, or floats' bits, or strings'
    /// digits, or `None` if null, sorted.
    fn run<S: Source + 'static>(
        rows: S,
        spec: HashAggregateSpec,
    ) -> Result<Vec<Vec<Option<i64>>>, Error> {
        let env = Env::current();
        let input =
            Pipeline::new(DynSource::new(env, rows).unwrap(), SmallVec::new(env, 1).unwrap());
        let (sinks, pipeline) = after_breaker(input, HashAggregate::new(spec), []);
        let mut execution = pipeline.start_with_sinks(env, None, &sinks, None)?;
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
            alloc::vec![None, Some(1), Some(1), Some(5), Some(5), Some(5)],
            // `k` = 1: 10, 30 and 60.
            alloc::vec![Some(1), Some(3), Some(3), Some(100), Some(10), Some(60)],
            // `k` = 2: only nulls, so `SUM`, `MIN` and `MAX` are null.
            alloc::vec![Some(2), Some(2), Some(0), None, None, None],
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
            alloc::vec![Some(1), Some(1), Some(1), Some(5), Some(5), Some(5)],
            alloc::vec![Some(2), Some(1), Some(0), None, None, None],
            alloc::vec![Some(3), Some(1), Some(1), Some(7), Some(7), Some(7)],
            alloc::vec![Some(4), Some(1), Some(1), Some(8), Some(8), Some(8)],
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
        by_both.aggregates.retain(|call| call.input.is_none());
        let nullable = run(rows(), by_both).unwrap();
        let mut by_both = spec(&[0, 1]);
        by_both.aggregates.retain(|call| call.input.is_none());
        by_both.nullable_keys = 0;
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
        by_both.aggregates.retain(|call| call.input.is_none());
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
                by_strings.string_keys = 1 << keys.iter().position(|&key| key == 0).unwrap();
                assert_eq!(run(rows, by_strings).unwrap(), expected);
            }
        }
        let mut by_strings = spec(&[0]);
        by_strings.string_keys = 1;
        let none = StringKeys(Rows { batches: Vec::new(), dropped: Vec::new() }, Vec::new());
        assert!(run(none, by_strings).unwrap().is_empty());
    }

    #[test]
    fn finds_the_least_and_greatest_strings_by_their_bytes() {
        let env = Env::current();
        // By the integer at 1, `MIN` and `MAX` of the string at 0, the
        // digits of the integer there, so "100" is less than "9".
        let rows = || Rows {
            batches: alloc::vec![
                alloc::vec![
                    (Some(9), Some(1)),
                    (Some(10), Some(1)),
                    (None, Some(1)),
                    (Some(5), Some(2))
                ],
                alloc::vec![(Some(100), Some(1)), (Some(7), Some(2)), (None, Some(3))],
            ],
            dropped: alloc::vec![1],
        };
        let spec = |keys: &[u32]| {
            let calls = [min as Bind, max].map(|bind| call(bind, Some(DataType::String), 0, false));
            HashAggregateSpec {
                key_columns: SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
                string_keys: 0,
                nullable_keys: u64::MAX,
                aggregates: SmallVec::fixed_from(env, calls.into_iter()).unwrap(),
            }
        };
        let digits = ["9", "10", "5", "100", "7"].map(|text| Some(String::from(text)));
        let entries = strings(&[digits.as_slice(), &[None]].concat());
        for dictionaries in [Vec::new(), alloc::vec![entries.clone(), entries]] {
            let rows = || StringKeys(rows(), dictionaries.clone());
            assert_eq!(
                run(rows(), spec(&[1])).unwrap(),
                [
                    alloc::vec![Some(1), Some(100), Some(9)],
                    alloc::vec![Some(2), Some(5), Some(5)],
                    alloc::vec![Some(3), None, None],
                ]
            );
            assert_eq!(run(rows(), spec(&[])).unwrap(), [alloc::vec![Some(100), Some(9)]]);
        }
        let none = StringKeys(Rows { batches: Vec::new(), dropped: Vec::new() }, Vec::new());
        assert_eq!(run(none, spec(&[])).unwrap(), [alloc::vec![None, None]]);
    }

    /// `MIN` and `MAX` of doubles order them as filters do, every NaN above
    /// every number, its sign aside.
    #[test]
    fn finds_the_least_and_greatest_doubles_as_filters_order_them() {
        let env = Env::current();
        let calls = [min as Bind, max].map(|bind| call(bind, Some(DataType::Float64), 0, false));
        let spec = HashAggregateSpec {
            key_columns: SmallVec::fixed(env, 0).unwrap(),
            string_keys: 0,
            nullable_keys: 0,
            aggregates: SmallVec::fixed_from(env, calls.into_iter()).unwrap(),
        };
        let out = run(Doubles(&[-f64::NAN, 1.0, -0.0, -1.0, 0.0]), spec).unwrap();
        let [min, max] =
            [out[0][0], out[0][1]].map(|bits| f64::from_bits(bits.unwrap().cast_unsigned()));
        assert!(min.to_bits() == (-1.0_f64).to_bits() && max.is_nan());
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
        // With no rows, `COUNT` is 0 and the rest are null.
        assert_eq!(
            run(rows, spec(&[])).unwrap(),
            [alloc::vec![Some(0), Some(0), None, None, None]]
        );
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
        let expected = [alloc::vec![Some(5), Some(4), Some(-4), Some(-half), Some(half)]];
        assert_eq!(run(rows, spec(&[])).unwrap(), expected);
    }

    #[test]
    fn averages_exactly_past_int64() {
        let env = Env::current();
        // Keyed and not, with a null, a dropped row, and a sum past `Int64`
        // whose mean isn't.
        let big = i64::MAX - 1;
        for keys in [&[][..], &[0]] {
            let rows = Rows {
                batches: alloc::vec![
                    alloc::vec![(Some(1), Some(big)), (Some(1), Some(7)), (Some(1), None)],
                    alloc::vec![(Some(1), Some(big))],
                ],
                dropped: alloc::vec![1],
            };
            let functions = [(avg as Bind, Some(DataType::Int64)), (count, None)];
            let aggregates = functions.into_iter().map(|(bind, input)| call(bind, input, 1, false));
            let spec = HashAggregateSpec {
                key_columns: SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
                string_keys: 0,
                nullable_keys: u64::MAX,
                aggregates: SmallVec::fixed_from(env, aggregates).unwrap(),
            };
            let out = run(rows, spec).unwrap();
            let mean = out[0][keys.len()].map(|bits| f64::from_bits(bits.cast_unsigned()));
            #[expect(clippy::cast_precision_loss, reason = "the mean expected")]
            let expected = big as f64;
            assert_eq!((mean, out[0][keys.len() + 1]), (Some(expected), Some(3)));
        }
        // With no rows, the mean is null.
        let rows = Rows { batches: Vec::new(), dropped: Vec::new() };
        let call = call(avg, Some(DataType::Int64), 1, false);
        let spec = HashAggregateSpec {
            key_columns: SmallVec::fixed_from(env, [].into_iter()).unwrap(),
            string_keys: 0,
            nullable_keys: u64::MAX,
            aggregates: SmallVec::fixed_from(env, [call].into_iter()).unwrap(),
        };
        assert_eq!(run(rows, spec).unwrap(), [alloc::vec![None]]);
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
            let calls = calls.map(|(bind, input, distinct)| call(bind, input, 1, distinct));
            HashAggregateSpec {
                key_columns: SmallVec::fixed_from(env, keys.iter().copied()).unwrap(),
                string_keys: 0,
                nullable_keys: u64::MAX,
                aggregates: SmallVec::fixed_from(env, calls.into_iter()).unwrap(),
            }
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
        let call = call(count, Some(DataType::Float64), 0, true);
        let spec = HashAggregateSpec {
            key_columns: SmallVec::fixed(env, 0).unwrap(),
            string_keys: 0,
            nullable_keys: u64::MAX,
            aggregates: SmallVec::fixed_from(env, [call].into_iter()).unwrap(),
        };
        let rows = Doubles(&[0.0, -0.0, f64::NAN, OTHER_NAN, -f64::NAN, 1.5]);
        assert_eq!(run(rows, spec).unwrap(), [alloc::vec![Some(3)]]);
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
