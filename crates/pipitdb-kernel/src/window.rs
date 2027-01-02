//! Window functions: `WindowFunction`, `DynWindowFunction`, `WindowOp`, and
//! the partition-streaming `Window` operator.

use core::marker::PhantomData;

use crate::aggregate::DynAggregate;
use crate::allocator::AllocError;
use crate::column::{ColumnView, DataType};
use crate::containers::{ErasedBox, SMALL_VEC_MAX, SmallVec};
use crate::context::{Context, EvalContext};
use crate::env::Env;
use crate::erase::{Erased, Opaque, WindowTable};
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Arranged, DeriveContext, InputNeeds, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope, SortKey};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
pub use crate::row_store::GatheredRow;
use crate::row_store::{CellValue, RowStore};
use crate::scalar::{BoundCount, CountSpec};
use crate::selection::Selection;
use crate::step::{DynOperator, Operator, Progress, Step};

/// Facts about a window function that don't depend on the data.
#[derive(Clone, Copy)]
pub struct WindowInfo {
    /// The type of the results.
    pub output: DataType,
    /// Whether a result can be null.
    pub nullable: bool,
    /// Whether the function reads peer-group boundaries (`ties`).
    pub needs_ties: bool,
}

/// A window function evaluated over partitioned, optionally ordered rows.
pub trait WindowFunction {
    /// State for a run of whole partitions, created via `open` for each run.
    type State;

    /// Facts about the function that don't depend on the data.
    fn info(&self) -> WindowInfo;

    /// Allocates initial state for a run of partitions from `env`.
    fn open(&self, env: &Env) -> Result<Self::State, AllocError>;

    /// Emits this function's output column for the current batch of
    /// `partitions`.
    fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut Self::State,
        partitions: &mut WindowPartitions<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error>;
}

/// A run of whole partitions, and the rows of it in the current output batch.
pub struct WindowPartitions<'a> {
    rows: &'a mut RowStore,
    ties: &'a [u32],
    starts: &'a [u32],
    bounds: &'a [(u32, u32)],
    first: u32,
    total: u32,
}

impl<'a> WindowPartitions<'a> {
    /// How many rows the output batch has.
    #[must_use]
    pub fn count(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
        let count = self.bounds.len() as u32;
        count
    }

    /// The output batch's first row's place in the run.
    #[must_use]
    pub fn first(&self) -> u32 {
        self.first
    }

    /// Where in the run each output row's partition starts and ends.
    #[must_use]
    pub fn bounds(&self) -> &'a [(u32, u32)] {
        self.bounds
    }

    /// Each row of the run's peer group, numbered from 0 across partitions,
    /// if the function needs them.
    #[must_use]
    pub fn ties(&self) -> &'a [u32] {
        self.ties
    }

    /// Gathers `column` for the current output batch, reading each row from
    /// `column`, `fallback`, or null as `pick(i)` says.
    pub fn gather_column(
        &mut self,
        context: &mut EvalContext,
        column: u32,
        fallback: Option<u32>,
        pick: &dyn Fn(u32) -> GatheredRow,
    ) -> Result<ColumnView, Error> {
        let count = self.count();
        self.rows.gather_column(context, column, fallback, count, pick)
    }
}

/// Per-call arguments passed to [`WindowFunction::emit`].
#[derive(Clone, Copy)]
pub struct WindowArgs {
    inputs: [Option<u32>; 2],
    offset: Option<u64>,
}

impl WindowArgs {
    #[must_use]
    pub fn input(&self, index: usize) -> Option<u32> {
        *at!(self.inputs, index)
    }

    /// Resolved offset argument, if one was specified. `Some(u64::MAX)`
    /// indicates a SQL `NULL` offset.
    #[must_use]
    pub fn offset(&self) -> Option<u64> {
        self.offset
    }
}

/// A [`WindowFunction`] of any type, owned in memory from an `Env`, with its
/// table of functions.
pub struct DynWindowFunction(Erased<'static, WindowTable<Opaque>>);

struct Windows<T>(PhantomData<T>);

impl<T: WindowFunction> Windows<T> {
    const TABLE: WindowTable<T> = WindowTable::<T>::of();
}

impl DynWindowFunction {
    pub fn new<T: WindowFunction + 'static>(
        env: &Env,
        function: T,
    ) -> Result<DynWindowFunction, AllocError> {
        Ok(DynWindowFunction(Erased::with_table(env, function, &Windows::<T>::TABLE)?))
    }

    /// Lifts an aggregate into a running window function over each partition's
    /// peer groups.
    pub fn from_aggregate(
        env: &Env,
        aggregate: DynAggregate,
    ) -> Result<DynWindowFunction, AllocError> {
        DynWindowFunction::new(env, WindowAggregate { function: aggregate })
    }

    pub fn info(&self) -> WindowInfo {
        self.0.info()
    }

    pub(crate) fn open(&self, env: &Env) -> Result<ErasedBox, AllocError> {
        self.0.open(env)
    }

    pub(crate) fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        partitions: &mut WindowPartitions<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error> {
        self.0.emit(context, state, partitions, args)
    }
}

// =============================================================================
// Logical plan operation (`WindowOp`) and physical operator (`Window`)
// =============================================================================

/// Buffers each partition in a `RowStore` (and may sort its input), so it
/// uses the default `Op::reads` to require every input column flat.
pub(crate) struct WindowOp {
    pub(crate) keys: SmallVec<SortKey>,
    pub(crate) partition_count: u16,
    pub(crate) function: u32,
    pub(crate) inputs: [Option<ColumnId>; 2],
    pub(crate) scalar: Option<CountSpec>,
    pub(crate) output: ColumnId,
}

impl<'c> Op<'c> for WindowOp {
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        if !needed.is_needed(self.output) {
            return Pruned::Child(0);
        }
        for key in self.keys.iter() {
            needed.need(key.column);
        }
        for col in self.inputs.into_iter().flatten() {
            needed.need(col);
        }
        Pruned::Keep
    }

    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for key in self.keys.iter() {
            scope.read(0, key.column)?;
        }
        for col in self.inputs.into_iter().flatten() {
            scope.read(0, col)?;
        }
        scope.make(self.output);
        scope.pass(0);
        Ok(())
    }

    fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        at!(self.keys, ..self.partition_count as usize)
            .iter()
            .any(|k| k.column == column)
            .then_some(0)
    }

    fn estimate(&self, _: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        inputs.first().copied()
    }

    fn needs(&self, _: u32) -> InputNeeds<'_> {
        let arranged = (!self.keys.is_empty()).then_some(Arranged {
            grouped: self.partition_count as usize,
            keys: &self.keys,
            publish: None,
        });
        InputNeeds { arranged }
    }

    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = c.input(0).try_clone(c.scoped())?;
        out.open_sort = None;
        out.push_column(c.column_of(self.output))?;
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)?;
        let env = lowering.env();
        let scalar = match self.scalar {
            Some(spec) => Some(BoundCount::lower(lowering, spec)?),
            None => None,
        };
        let keys =
            SmallVec::fixed_from(env, self.keys.iter().map(|k| lowering.query_position(k.column)))?;
        let mut inputs = [None; 2];
        for i in 0..2 {
            if let Some(id) = *at!(self.inputs, i) {
                *at_mut!(inputs, i) = Some(lowering.query_position(id));
            }
        }
        let window = Window {
            keys,
            partition_count: self.partition_count,
            function: self.function,
            inputs,
            scalar,
        };
        lowering.add_operator(Step::Operator(DynOperator::new(env, window)?))
    }
}

struct Window {
    keys: SmallVec<u32>,
    partition_count: u16,
    function: u32,
    inputs: [Option<u32>; 2],
    scalar: Option<BoundCount>,
}

impl Window {
    fn partition_by(&self) -> &[u32] {
        at!(self.keys, ..self.partition_count as usize)
    }

    fn order_by(&self) -> &[u32] {
        at!(self.keys, self.partition_count as usize..)
    }
}

struct WindowState {
    /// The rows of whole partitions, then those of one not ended yet.
    rows: RowStore,
    /// Where `rows` are moved to, once the whole partitions are output.
    spare: RowStore,
    /// The input batch before, for its last row.
    before: RowBatch<'static>,
    /// Each of `rows`' peer group, if the function needs them.
    ties: SmallVec<u32>,
    tie_count: u32,
    /// Where each partition in `rows` starts.
    starts: SmallVec<u32>,
    /// The bounds of each output row's partition.
    bounds: SmallVec<(u32, u32)>,
    fn_state: Option<ErasedBox>,
    /// Whether the input batch is in `rows` already.
    taken: bool,
    /// How many of `rows` are of partitions known to have ended.
    whole: u32,
    /// How many of them are output, and how many of `starts` are of those.
    emitted: u32,
    partition: usize,
}

impl Operator for Window {
    const NAME: &'static str = "Window";

    type State = WindowState;

    fn new_state(&self, context: &mut Context) -> Result<WindowState, Error> {
        let env = context.env();
        Ok(WindowState {
            rows: RowStore::new(env)?,
            spare: RowStore::new(env)?,
            before: RowBatch::new(),
            ties: SmallVec::new(env, SMALL_VEC_MAX)?,
            tie_count: 0,
            starts: SmallVec::new(env, SMALL_VEC_MAX)?,
            bounds: SmallVec::new(env, SMALL_VEC_MAX)?,
            fn_state: None,
            taken: false,
            whole: 0,
            emitted: 0,
            partition: 0,
        })
    }

    /// Takes the batch in, and once partitions of a batch's rows or more
    /// have ended, outputs them: small partitions share output batches.
    fn execute(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if !state.taken {
            if input.selection().is_empty() {
                return Ok(Progress::NeedInput);
            }
            self.take(context, state, input)?;
            state.taken = true;
            let ended = state.starts.last().copied().unwrap_or(0);
            state.whole = if ended < BATCH_ROWS_MAX { 0 } else { ended };
        }
        if state.emitted < state.whole {
            self.emit(context, state, output)?;
            return Ok(Progress::MoreOutput);
        }
        if state.whole > 0 {
            state.drop_whole(context)?;
        }
        state.taken = false;
        Ok(Progress::NeedInput)
    }

    fn finish(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        state.whole = state.rows.len();
        if state.emitted == state.whole {
            return Ok(Progress::Done);
        }
        self.emit(context, state, output)?;
        let more = state.emitted < state.whole;
        Ok(if more { Progress::MoreOutput } else { Progress::Done })
    }
}

impl WindowState {
    /// Drops the whole partitions, all output, and keeps the rest.
    fn drop_whole(&mut self, context: &mut Context) -> Result<(), Error> {
        let (whole, len) = (self.whole, self.rows.len());
        self.spare.clear();
        let mut batch = RowBatch::new();
        for first in (whole..len).step_by(BATCH_ROWS_MAX as usize) {
            let count = (len - first).min(BATCH_ROWS_MAX);
            self.rows.gather_range(context, &mut batch, first, count)?;
            self.spare.append(context.eval(), &batch)?;
        }
        core::mem::swap(&mut self.rows, &mut self.spare);
        self.spare.clear();
        if !self.ties.is_empty() {
            let first = at!(self.ties, whole as usize..).first().copied().unwrap_or(0);
            let kept = (len - whole) as usize;
            for i in 0..kept {
                *at_mut!(self.ties, i) = *at!(self.ties, whole as usize + i) - first;
            }
            self.ties.truncate(kept);
            self.tie_count -= first;
        }
        self.starts.truncate(0);
        self.starts.push(0)?;
        self.fn_state = None;
        (self.whole, self.emitted, self.partition) = (0, 0, 0);
        Ok(())
    }
}

/// Sets `changed` for each row `input` keeps, by its place among them, that
/// differs from the one before in one of `columns`: the first from the last
/// of `before`, and always if that's empty.
fn mark_changes(input: &RowBatch, before: &RowBatch, columns: &[u32], changed: &mut [bool]) {
    let (selection, last) = (input.selection(), before.selection());
    let row = |i: usize| {
        #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
        let i = i as u32;
        selection.kept().row(i)
    };
    let first = last.is_empty()
        || columns.iter().any(|&c| {
            CellValue::from_batch(before, c, last.kept().row(last.len() - 1))
                != CellValue::from_batch(input, c, row(0))
        });
    *at_mut!(changed, 0) |= first;
    for &c in columns {
        let column = input.column(c);
        let flat = column.data_type() == DataType::Int64
            && column.is_in(crate::column::Forms::FLAT)
            && !column.has_nulls();
        if flat && selection.is_prefix() {
            let words = at!(column.int64s(), ..changed.len());
            for (changed, pair) in at_mut!(changed, 1..).iter_mut().zip(words.windows(2)) {
                *changed |= at!(pair, 0) != at!(pair, 1);
            }
        } else if flat {
            let words = column.int64s();
            let mut held = *at!(words, row(0) as usize);
            for (i, changed) in changed.iter_mut().enumerate().skip(1) {
                let word = *at!(words, row(i) as usize);
                *changed |= word != held;
                held = word;
            }
        } else {
            let mut held = CellValue::from_batch(input, c, row(0));
            for (i, changed) in changed.iter_mut().enumerate().skip(1) {
                let cell = CellValue::from_batch(input, c, row(i));
                *changed |= cell != held;
                held = cell;
            }
        }
    }
}

impl Window {
    /// Adds the rows `input` keeps to `state`, and finds where partitions,
    /// and peer groups, if the function needs them, start among them.
    fn take(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        input: &RowBatch,
    ) -> Result<(), Error> {
        let env = context.env();
        let (held, count) = (state.rows.len(), input.selection().len());
        state.rows.append(context.eval(), input)?;
        let mut starts = [false; BATCH_ROWS_MAX as usize];
        let starts = at_mut!(starts, ..count as usize);
        mark_changes(input, &state.before, self.partition_by(), starts);
        for (row, _) in (held..).zip(starts.iter()).filter(|&(_, &starts)| starts) {
            state.starts.push(row)?;
        }
        if context.window(self.function).info().needs_ties {
            mark_changes(input, &state.before, self.order_by(), starts);
            for &starts in starts.iter() {
                state.tie_count += u32::from(starts);
                state.ties.push(state.tie_count - 1)?;
            }
        }
        state.before.copy_from(env, input)?;
        Ok(())
    }

    #[inline(never)]
    fn emit(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        output: &mut RowBatch,
    ) -> Result<(), Error> {
        let env = context.env();
        let (first, total) = (state.emitted, state.whole);
        let count = (total - first).min(BATCH_ROWS_MAX);
        state.rows.gather_range(context, output, first, count)?;
        let offset = match self.scalar {
            Some(bound) => Some(bound.read(context, u64::MAX)?),
            None => None,
        };
        state.bounds.truncate(0);
        let mut row = first;
        while row < first + count {
            let start = *at!(state.starts, state.partition);
            let end = state.starts.get(state.partition + 1).copied().unwrap_or(total);
            let until = end.min(first + count);
            for _ in row..until {
                state.bounds.push((start, end))?;
            }
            state.partition += usize::from(until == end);
            row = until;
        }
        let ended = state.starts.partition_point(|&start| start < total);
        let func = context.window(self.function);
        let fn_state = match &mut state.fn_state {
            Some(s) => s,
            None => state.fn_state.insert(func.open(env)?),
        };
        let mut partitions = WindowPartitions {
            rows: &mut state.rows,
            ties: &state.ties,
            starts: at!(state.starts, ..ended),
            bounds: &state.bounds,
            first,
            total,
        };
        let args = WindowArgs { inputs: self.inputs, offset };
        let column = func.emit(context.eval(), fn_state, &mut partitions, args)?;
        output.push_column(env, column)?;
        state.emitted += count;
        Ok(())
    }
}

/// Lifts any [`DynAggregate`] into a [`WindowFunction`].
struct WindowAggregate {
    function: DynAggregate,
}

struct WindowAggregateState {
    /// A group for each peer group, of the rows up to its end.
    agg: ErasedBox,
    found: bool,
}

impl WindowFunction for WindowAggregate {
    type State = WindowAggregateState;

    fn info(&self) -> WindowInfo {
        let info = self.function.info();
        WindowInfo { output: info.output, nullable: info.nullable, needs_ties: true }
    }

    fn open(&self, env: &Env) -> Result<WindowAggregateState, AllocError> {
        Ok(WindowAggregateState { agg: self.function.open(env)?, found: false })
    }

    fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut WindowAggregateState,
        partitions: &mut WindowPartitions<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error> {
        let ties = partitions.ties;
        if !state.found {
            let total = partitions.total;
            for first in (0..total).step_by(BATCH_ROWS_MAX as usize) {
                let count = (total - first).min(BATCH_ROWS_MAX);
                let groups = at!(ties, first as usize..(first + count) as usize);
                let column = match args.input(0) {
                    Some(column) => {
                        let row = |i| GatheredRow::Primary(first + i);
                        Some(partitions.rows.gather_column(context, column, None, count, &row)?)
                    }
                    None => None,
                };
                let column = column.as_ref();
                let arguments = column.as_slice();
                let groups_so_far = groups.last().map_or(0, |&last| last + 1);
                let all = Selection::all(count);
                let agg = &mut state.agg;
                self.function.update(context, agg, groups_so_far, Some(groups), &all, arguments)?;
            }
            let mut starts = SmallVec::new(context.env(), SMALL_VEC_MAX)?;
            for &start in partitions.starts {
                starts.push(*at!(ties, start as usize))?;
            }
            let count = at!(ties, ..total as usize).last().map_or(0, |&last| last + 1);
            self.function.accumulate(&mut state.agg, count, &starts)?;
            state.found = true;
        }
        let first = partitions.first() as usize;
        let groups = at!(ties, first..first + partitions.count() as usize);
        self.function.finalize(context, &mut state.agg, groups)
    }
}
#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use crate::aggregate::DynAggregate;
    use crate::aggregate::tests::{TestCount, TestSum};
    use crate::allocator::AllocError;
    use crate::buffer::Buffer;
    use crate::column::{ColumnView, DataType};
    use crate::containers::{BitSlice, SmallVec};
    use crate::context::{Context, EvalContext, ScanContext};
    use crate::env::Env;
    use crate::error::Error;
    use crate::ops::{Nulls, Order};
    use crate::query::{Binary, Builder, Column, Expr, Named, Relation};
    use crate::row_batch::BATCH_ROWS_MAX;
    use crate::scannable::DynScannable;
    use crate::session::{Prepared, Session};
    use crate::table::Table;
    use crate::window::{
        DynWindowFunction, GatheredRow, WindowArgs, WindowFunction, WindowInfo, WindowPartitions,
    };

    /// Minimal test window returning 1-based row number within the partition.
    struct TestRowNum;
    impl WindowFunction for TestRowNum {
        type State = ();
        fn info(&self) -> WindowInfo {
            WindowInfo { output: DataType::Int64, nullable: false, needs_ties: false }
        }
        fn open(&self, _: &Env) -> Result<(), AllocError> {
            Ok(())
        }
        fn emit(
            &self,
            ctx: &mut EvalContext,
            (): &mut (),
            part: &mut WindowPartitions<'_>,
            _: WindowArgs,
        ) -> Result<ColumnView, Error> {
            let mut out = ctx.values::<i64>(part.count() as usize)?;
            for (row, &(start, _)) in (part.first()..).zip(part.bounds()) {
                out.push(i64::from(row - start) + 1);
            }
            Ok(ColumnView::new(ctx, DataType::Int64, out.finish(), None)?)
        }
    }

    /// Minimal test window testing `gather_column` and `WindowArgs::offset`.
    struct TestLag;
    impl WindowFunction for TestLag {
        type State = ();
        fn info(&self) -> WindowInfo {
            WindowInfo { output: DataType::Int64, nullable: true, needs_ties: false }
        }
        fn open(&self, _: &Env) -> Result<(), AllocError> {
            Ok(())
        }
        fn emit(
            &self,
            ctx: &mut EvalContext,
            (): &mut (),
            part: &mut WindowPartitions<'_>,
            args: WindowArgs,
        ) -> Result<ColumnView, Error> {
            let step = args.offset().unwrap_or(1);
            let (first, bounds) = (part.first(), part.bounds());
            let fallback = (step != u64::MAX).then_some(args.input(1)).flatten();
            part.gather_column(ctx, args.input(0).unwrap(), fallback, &|i| {
                let row = first + i;
                let start = u64::from(bounds[i as usize].0);
                if let Some(t) = u64::from(row).checked_sub(step).filter(|&t| t >= start) {
                    #[expect(clippy::cast_possible_truncation, reason = "below total")]
                    GatheredRow::Primary(t as u32)
                } else if fallback.is_some() {
                    GatheredRow::Fallback(row)
                } else {
                    GatheredRow::Null
                }
            })
        }
    }

    fn i64_col(env: &Env, values: &[Option<i64>]) -> ColumnView {
        let mut ctx = Context::new(env, None);
        let mut data = Buffer::allocate(env, values.len() * 8).unwrap();
        let has_null = values.iter().any(Option::is_none);
        let mut valid = has_null
            .then(|| Buffer::allocate(env, BitSlice::<u8>::words_for(values.len())).unwrap());
        for (i, &v) in values.iter().enumerate() {
            data.as_mut_slice::<i64>()[i] = v.unwrap_or(0);
            if let Some(valid) = valid.as_mut()
                && v.is_some()
            {
                BitSlice::of_mut(valid.as_mut_slice::<u8>()).set(i);
            }
        }
        ColumnView::new(ctx.eval(), DataType::Int64, data, valid).unwrap()
    }

    fn named_out(b: &mut Builder<'_>, cols: &[(&str, Column)]) -> SmallVec<Named> {
        let mut out = SmallVec::fixed(b.env, cols.len()).unwrap();
        for &(name, column) in cols {
            let name = b.names_mut().add(name).unwrap();
            out.push(Named { name, column }).unwrap();
        }
        out
    }

    fn add_win(
        b: &mut Builder<'_>,
        rel: Relation,
        parts: &[Column],
        orders: &[(Column, Order, Nulls)],
        func: DynWindowFunction,
        inputs: [Option<Column>; 2],
        scalar: Option<Expr>,
    ) -> (Relation, Column) {
        let mut w = b.window(parts.len() + orders.len(), func).unwrap();
        for &p in parts {
            w.partition_by(p).unwrap();
        }
        for &(c, o, n) in orders {
            w.order_by(c, o, n).unwrap();
        }
        if let Some(inp) = inputs[0] {
            w.input(inp);
        }
        if let Some(def) = inputs[1] {
            w.default(def);
        }
        if let Some(off) = scalar {
            w.offset(off);
        }
        b.windowed(rel, w).unwrap()
    }

    fn run_i64s(session: &mut Session<'_>, prepared: &Prepared<'_>) -> Vec<Vec<Option<i64>>> {
        let mut rows = prepared.run(session).unwrap();
        let mut out: Vec<Vec<Option<i64>>> =
            (0..prepared.columns().len()).map(|_| Vec::new()).collect();
        while let Some(batch) = rows.next().unwrap() {
            for i in 0..batch.selection().len() {
                let r = batch.selection().kept().row(i);
                for (c, col_out) in out.iter_mut().enumerate() {
                    let col = batch.column(prepared.columns()[c].position);
                    let val = (!col.is_null(r)).then(|| col.int64s()[r as usize]);
                    col_out.push(val);
                }
            }
        }
        out
    }

    fn win(env: &Env, f: impl WindowFunction + 'static) -> DynWindowFunction {
        DynWindowFunction::new(env, f).unwrap()
    }

    fn win_agg(env: &Env, a: impl crate::aggregate::Aggregate + 'static) -> DynWindowFunction {
        DynWindowFunction::from_aggregate(env, DynAggregate::new(env, a).unwrap()).unwrap()
    }

    #[test]
    fn partitions_ties_and_window_aggregates() {
        let env = Env::current();
        let cols_in = [
            i64_col(env, &[2, 1, 1, 1, 2, 1, 2].map(Some)),
            i64_col(env, &[20, 10, 20, 10, 10, 30, 10].map(Some)),
            i64_col(env, &[Some(100), Some(5), Some(10), Some(7), None, Some(3), Some(50)]),
        ];
        let schema = [("p", DataType::Int64), ("o", DataType::Int64), ("v", DataType::Int64)];
        let table = DynScannable::new(env, Table::new(env, &schema, &[&cols_in]).unwrap()).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (part, ord, val) = (cols[0], cols[1], cols[2]);
        let order = [(ord, Order::Ascending, Nulls::Last)];
        let (rel, rn) =
            add_win(&mut b, rel, &[part], &order, win(env, TestRowNum), [None; 2], None);
        let (rel, rsum) =
            add_win(&mut b, rel, &[part], &order, win_agg(env, TestSum), [Some(val), None], None);
        let (rel, rcnt) = add_win(
            &mut b,
            rel,
            &[part],
            &order,
            win_agg(env, TestCount(false)),
            [Some(val), None],
            None,
        );
        let (rel, psum) =
            add_win(&mut b, rel, &[part], &[], win_agg(env, TestSum), [Some(val), None], None);
        let mut sorting = b.sort(3).unwrap();
        for c in [part, ord, rn] {
            sorting.by_nulls(c, Order::Ascending, Nulls::First).unwrap();
        }
        let rel = b.sorted(rel, sorting).unwrap();
        let out = named_out(
            &mut b,
            &[("p", part), ("rn", rn), ("rsum", rsum), ("rcnt", rcnt), ("psum", psum)],
        );
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [1, 1, 1, 1, 2, 2, 2].map(Some));
        assert_eq!(res[1], [1, 2, 3, 4, 1, 2, 3].map(Some));
        assert_eq!(res[2], [12, 12, 22, 25, 50, 50, 150].map(Some));
        assert_eq!(res[3], [2, 2, 3, 4, 1, 1, 2].map(Some));
        assert_eq!(res[4], [25, 25, 25, 25, 150, 150, 150].map(Some));
    }

    #[test]
    fn gather_column_offsets_and_negative_offset() {
        let env = Env::current();
        let table = Table::new(
            env,
            &[("o", DataType::Int64), ("v", DataType::Int64), ("d", DataType::Int64)],
            &[&[
                i64_col(env, &[1, 2, 3].map(Some)),
                i64_col(env, &[10, 20, 30].map(Some)),
                i64_col(env, &[99, 99, 99].map(Some)),
            ]],
        )
        .unwrap();
        let table = DynScannable::new(env, table).unwrap();
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let _ = b.int(2).unwrap();
        let two = b.expr().unwrap();
        let (rel, lag2) = add_win(
            &mut b,
            rel,
            &[],
            &[(cols[0], Order::Ascending, Nulls::Last)],
            win(env, TestLag),
            [Some(cols[1]), Some(cols[2])],
            Some(two),
        );
        let out = named_out(&mut b, &[("lag2", lag2)]);
        let mut session = Session::new(env);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [Some(99), Some(99), Some(10)]);

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let _ = b.int(-1).unwrap();
        let neg = b.expr().unwrap();
        let (rel, lag_neg) = add_win(
            &mut b,
            rel,
            &[],
            &[(cols[0], Order::Ascending, Nulls::Last)],
            win(env, TestLag),
            [Some(cols[1]), None],
            Some(neg),
        );
        let out = named_out(&mut b, &[("lag_neg", lag_neg)]);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        assert_eq!(prepared.run(&mut session).unwrap().next().err(), Some(Error::NegativeLimit));
    }

    #[test]
    fn streams_multi_batch_and_empty_input() {
        let env = Env::current();
        let n = BATCH_ROWS_MAX + 100;
        let c1: Vec<Option<i64>> = (1..=BATCH_ROWS_MAX).map(|i| Some(i64::from(i))).collect();
        let c2: Vec<Option<i64>> = (BATCH_ROWS_MAX + 1..=n).map(|i| Some(i64::from(i))).collect();
        let table = Table::new(
            env,
            &[("v", DataType::Int64)],
            &[&[i64_col(env, &c1)], &[i64_col(env, &c2)]],
        )
        .unwrap();
        let table = DynScannable::new(env, table).unwrap();
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let val = cols.iter().next().unwrap();
        let order = [(val, Order::Ascending, Nulls::Last)];
        let (rel, rn) = add_win(&mut b, rel, &[], &order, win(env, TestRowNum), [None; 2], None);
        let out = named_out(&mut b, &[("rn", rn)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0].len(), n as usize);
        assert_eq!(res[0].last().copied(), Some(Some(i64::from(n))));

        let empty =
            DynScannable::new(env, Table::new(env, &[("v", DataType::Int64)], &[]).unwrap())
                .unwrap();
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&empty).unwrap();
        let val = cols.iter().next().unwrap();
        let (rel, rn) = add_win(
            &mut b,
            rel,
            &[],
            &[(val, Order::Ascending, Nulls::Last)],
            win(env, TestRowNum),
            [None; 2],
            None,
        );
        let out = named_out(&mut b, &[("rn", rn)]);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert!(res[0].is_empty());
    }

    #[test]
    fn window_with_dictionary_and_constant_passthrough_columns() {
        let env = Env::current();
        let mut ctx = EvalContext::new(env);
        let a_val = i64_col(env, &[Some(7)]);
        let a = ColumnView::constant(&mut ctx, &a_val, 4).unwrap();
        let entries =
            ColumnView::from_strings(&mut ctx, 2, |i| Some([b"x".as_slice(), b"y"][i])).unwrap();
        let mut idx_b = Buffer::allocate(env, 4 * 4).unwrap();
        idx_b.as_mut_slice::<u32>().copy_from_slice(&[0, 1, 0, 1]);
        let b_col = ColumnView::dictionary(&mut ctx, &entries, idx_b).unwrap();
        let mut idx_s = Buffer::allocate(env, 4 * 4).unwrap();
        idx_s.as_mut_slice::<u32>().copy_from_slice(&[1, 0, 1, 1]);
        let s_col = ColumnView::dictionary(&mut ctx, &entries, idx_s).unwrap();
        let table = Table::new(
            env,
            &[("a", DataType::Int64), ("b", DataType::String), ("s", DataType::String)],
            &[&[a, b_col, s_col]],
        )
        .unwrap();
        let table = DynScannable::new(env, table).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (a_id, b_id, s_id) = (cols[0], cols[1], cols[2]);
        let (rel, w) =
            add_win(&mut b, rel, &[s_id], &[], win_agg(env, TestCount(true)), [None; 2], None);
        let out = named_out(&mut b, &[("a", a_id), ("b", b_id), ("w", w)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut got = Vec::new();
        while let Some(batch) = rows.next().unwrap() {
            for i in 0..batch.selection().len() {
                let r = batch.selection().kept().row(i);
                let ca = batch.column(prepared.columns()[0].position).int64s()[r as usize];
                let cb =
                    batch.column(prepared.columns()[1].position).string_values().get(r as usize);
                let cw = batch.column(prepared.columns()[2].position).int64s()[r as usize];
                got.push((ca, cb.to_vec(), cw));
            }
        }
        // Sorted by s ("x" has 1 row with b="y"; "y" has 3 rows with b="x","x","y").
        assert_eq!(
            got,
            [
                (7, b"y".to_vec(), 1),
                (7, b"x".to_vec(), 3),
                (7, b"x".to_vec(), 3),
                (7, b"y".to_vec(), 3)
            ]
        );
    }

    struct LazyTable {
        cols: [(&'static str, &'static [i64]); 3],
    }

    impl crate::scannable::Scannable for LazyTable {
        type State<'s> = bool;
        type Loader<'s> = ();

        fn column_count(&self) -> u32 {
            3
        }

        fn column_name(&self, c: u32) -> &str {
            self.cols[c as usize].0
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn forms(&self, _: u32) -> crate::column::Forms {
            crate::column::Forms::FLAT | crate::column::Forms::LAZY
        }

        fn open(
            &self,
            _: &mut ScanContext,
            _: &[(u32, crate::column::Forms)],
        ) -> Result<bool, Error> {
            Ok(false)
        }

        fn next<'s>(
            &'s self,
            context: &mut ScanContext,
            columns: &[(u32, crate::column::Forms)],
            done: &mut bool,
            batch: &mut crate::row_batch::RowBatch<'s>,
        ) -> Result<bool, Error> {
            if core::mem::replace(done, true) {
                return Ok(false);
            }
            let n = self.cols[0].1.len();
            batch.reset(u32::try_from(n).unwrap());
            for &(c, forms) in columns {
                let view = if forms.contains(crate::column::Forms::LAZY) {
                    ColumnView::lazy(
                        context.eval(),
                        DataType::Int64,
                        &[u8::try_from(c).unwrap()],
                        u32::try_from(n).unwrap(),
                    )?
                } else {
                    let vals: Vec<_> = self.cols[c as usize].1.iter().copied().map(Some).collect();
                    i64_col(context.env(), &vals)
                };
                batch.push_column(context.env(), view)?;
            }
            Ok(true)
        }

        fn new_loader(&self, _: &mut ScanContext) -> Result<(), Error> {
            Ok(())
        }

        fn load(
            &self,
            context: &mut ScanContext,
            (): &mut (),
            lazy: &ColumnView,
            _: &crate::selection::Selection,
            _: crate::column::Forms,
        ) -> Result<ColumnView, Error> {
            let c = usize::from(lazy.handle().0[0]);
            let vals: Vec<_> = self.cols[c].1.iter().copied().map(Some).collect();
            Ok(i64_col(context.env(), &vals))
        }
    }

    #[test]
    fn window_materializes_lazy_passthrough_columns() {
        let env = Env::current();
        let table = DynScannable::new(
            env,
            LazyTable {
                cols: [("person", &[1, 2, 1, 3]), ("v", &[10, 20, 30, 40]), ("b", &[4, 2, 3, 1])],
            },
        )
        .unwrap();

        // Case 1: COUNT(*) OVER () with a filter above Window on a lazy passthrough column.
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let person = cols[0];
        let (rel, n) =
            add_win(&mut b, rel, &[], &[], win_agg(env, TestCount(true)), [None; 2], None);
        let p_ref = b.column_value(person).unwrap();
        let one = b.int(1).unwrap();
        let eq_p = b.binary(Binary::Equal, p_ref, one).unwrap();
        let n_ref = b.column_value(n).unwrap();
        let four = b.int(4).unwrap();
        let eq_n = b.binary(Binary::Equal, n_ref, four).unwrap();
        let _ = b.binary(Binary::And, eq_p, eq_n).unwrap();
        let pred = b.expr().unwrap();
        let rel = b.filter(rel, pred).unwrap();
        let out = named_out(&mut b, &[("person", person), ("n", n)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [Some(1), Some(1)]);
        assert_eq!(res[1], [Some(4), Some(4)]);

        // Case 2: Partitioned window (inserting Sort) with a lazy passthrough column ordered above.
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (person, v, ord_b) = (cols[0], cols[1], cols[2]);
        let (rel, sum_v) =
            add_win(&mut b, rel, &[person], &[], win_agg(env, TestSum), [Some(v), None], None);
        let mut sort = b.sort(1).unwrap();
        sort.by(ord_b, Order::Ascending).unwrap();
        let rel = b.sorted(rel, sort).unwrap();
        let out = named_out(&mut b, &[("sum_v", sum_v), ("b", ord_b)]);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [Some(40), Some(20), Some(40), Some(40)]);
        assert_eq!(res[1], [Some(1), Some(2), Some(3), Some(4)]);
    }
}
