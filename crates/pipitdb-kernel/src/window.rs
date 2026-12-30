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
use crate::selection::{Kept, Selection};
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
    /// Per-partition state, created via `open` and reset for each partition.
    type State;

    /// Facts about the function that don't depend on the data.
    fn info(&self) -> WindowInfo;

    /// Allocates initial state for one partition from `env`.
    fn open(&self, env: &Env) -> Result<Self::State, AllocError>;

    /// Ingests one batch slice of the current partition.
    fn update(
        &self,
        _context: &mut EvalContext,
        _state: &mut Self::State,
        _selection: &Selection,
        _arguments: &[&ColumnView],
        _ties: &[u32],
    ) -> Result<(), Error> {
        Ok(())
    }

    /// Emits this function's output column for the current batch of `partition`.
    fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut Self::State,
        partition: &mut WindowPartition<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error>;
}

/// View of the buffered partition and current output batch slice.
pub struct WindowPartition<'a> {
    rows: &'a mut RowStore,
    ties: &'a [u32],
    first: u32,
    count: u32,
    total: u32,
}

impl<'a> WindowPartition<'a> {
    #[must_use]
    pub fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub fn first(&self) -> u32 {
        self.first
    }

    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }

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
        self.rows.gather_column(context, column, fallback, self.count, pick)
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

    pub(crate) fn update(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        selection: &Selection,
        arguments: &[&ColumnView],
        ties: &[u32],
    ) -> Result<(), Error> {
        self.0.update(context, state, selection, arguments, ties)
    }

    pub(crate) fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        partition: &mut WindowPartition<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error> {
        self.0.emit(context, state, partition, args)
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
    rows: RowStore,
    part: RowBatch<'static>,
    ties: SmallVec<u32>,
    fn_state: Option<ErasedBox>,
    emitting: bool,
    resume: u32,
    emitted: u32,
    tie_count: u32,
}

impl WindowState {
    fn clear_partition(&mut self) {
        self.rows.clear();
        self.ties.truncate(0);
        self.fn_state = None;
        self.emitting = false;
        self.emitted = 0;
        self.tie_count = 0;
    }

    fn append_slice(
        &mut self,
        context: &mut Context,
        input: &RowBatch,
        from: u32,
        count: u32,
    ) -> Result<(), Error> {
        let env = context.env();
        self.part.copy_from(env, input)?;
        self.part.selection_mut().keep_range(from, count);
        self.rows.append(context.eval(), &self.part)
    }
}

impl Operator for Window {
    const NAME: &'static str = "Window";

    type State = WindowState;

    fn new_state(&self, context: &mut Context) -> Result<WindowState, Error> {
        let env = context.env();
        Ok(WindowState {
            rows: RowStore::new(env)?,
            part: RowBatch::new(),
            ties: SmallVec::new(env, SMALL_VEC_MAX)?,
            fn_state: None,
            emitting: false,
            resume: 0,
            emitted: 0,
            tie_count: 0,
        })
    }

    fn execute(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if state.emitting {
            self.emit(context, state, output)?;
            return Ok(Progress::MoreOutput);
        }
        let n = input.selection().len();
        if n == 0 {
            return Ok(Progress::NeedInput);
        }
        let from = state.resume;
        let to = self.partition_end(context, state, input, from, n)?;
        if to > from {
            self.ingest_slice(context, state, input, from, to)?;
        }
        if to == n {
            state.resume = 0;
            return Ok(Progress::NeedInput);
        }
        state.resume = to;
        state.emitting = true;
        self.emit(context, state, output)?;
        Ok(Progress::MoreOutput)
    }

    fn finish(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if state.rows.len() == 0 {
            return Ok(Progress::Done);
        }
        state.emitting = true;
        if self.emit(context, state, output)? {
            Ok(Progress::MoreOutput)
        } else {
            Ok(Progress::Done)
        }
    }
}

/// Physical row index of the `i`-th selected row in `selection`.
fn selected_row(selection: &Selection, i: u32) -> u32 {
    match selection.kept() {
        Kept::Prefix => i,
        Kept::Select(kept) => u32::from(*at!(kept, i as usize)),
        Kept::None => failed!(),
    }
}

impl Window {
    fn partition_end(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        input: &RowBatch,
        from: u32,
        n: u32,
    ) -> Result<u32, Error> {
        let pcols = self.partition_by();
        if pcols.is_empty() {
            return Ok(n);
        }
        let first_row = selected_row(input.selection(), from);
        if state.rows.len() > 0 {
            state.rows.flush(context.eval())?;
            let last = state.rows.len() - 1;
            if pcols
                .iter()
                .any(|&c| state.rows.cell(c, last) != CellValue::from_batch(input, c, first_row))
            {
                return Ok(from);
            }
        }
        let mut to = from + 1;
        while to < n {
            let row = selected_row(input.selection(), to);
            if pcols.iter().any(|&c| {
                CellValue::from_batch(input, c, first_row) != CellValue::from_batch(input, c, row)
            }) {
                break;
            }
            to += 1;
        }
        Ok(to)
    }

    fn number_ties(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        prev_len: u32,
        count: u32,
    ) -> Result<(), Error> {
        let ocols = self.order_by();
        if ocols.is_empty() {
            state.ties.extend_zeroed(count as usize)?;
            state.tie_count = 1;
            return Ok(());
        }
        state.rows.flush(context.eval())?;
        for row in prev_len..prev_len + count {
            if row == 0
                || ocols.iter().any(|&c| state.rows.cell(c, row - 1) != state.rows.cell(c, row))
            {
                state.tie_count += 1;
            }
            state.ties.push(state.tie_count - 1)?;
        }
        Ok(())
    }

    fn ingest_slice(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        input: &RowBatch,
        from: u32,
        to: u32,
    ) -> Result<(), Error> {
        let count = to - from;
        let prev_len = state.rows.len();
        state.append_slice(context, input, from, count)?;
        let func = context.window(self.function);
        let info = func.info();
        if info.needs_ties {
            self.number_ties(context, state, prev_len, count)?;
        }
        let fn_state = match &mut state.fn_state {
            Some(s) => s,
            None => state.fn_state.insert(func.open(context.env())?),
        };
        let ties = if info.needs_ties {
            at!(state.ties, prev_len as usize..(prev_len + count) as usize)
        } else {
            &[]
        };
        let input0 = (*at!(self.inputs, 0)).map(|pos| state.part.column(pos));
        let args: &[&ColumnView] = match &input0 {
            Some(col) => core::slice::from_ref(col),
            None => &[],
        };
        func.update(context.eval(), fn_state, state.part.selection(), args, ties)
    }

    #[inline(never)]
    fn emit(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let env = context.env();
        let total = state.rows.len();
        let first = state.emitted;
        let count = (total - first).min(BATCH_ROWS_MAX);
        state.rows.gather_range(context, output, first, count)?;
        let offset = match self.scalar {
            Some(bound) => Some(bound.read(context, u64::MAX)?),
            None => None,
        };
        let func = context.window(self.function);
        let fn_state = match &mut state.fn_state {
            Some(s) => s,
            None => state.fn_state.insert(func.open(env)?),
        };
        let mut partition =
            WindowPartition { rows: &mut state.rows, ties: &state.ties, first, count, total };
        let args = WindowArgs { inputs: self.inputs, offset };
        let column = func.emit(context.eval(), fn_state, &mut partition, args)?;
        output.push_column(env, column)?;
        state.emitted += count;
        if state.emitted < total {
            return Ok(true);
        }
        state.clear_partition();
        Ok(false)
    }
}

/// Lifts any [`DynAggregate`] into a [`WindowFunction`].
struct WindowAggregate {
    function: DynAggregate,
}

struct WindowAggregateState {
    agg: ErasedBox,
    last_tie: Option<u32>,
    flushed_tie: Option<u32>,
    snapshots: RowStore,
}

impl WindowAggregate {
    fn snapshot(
        &self,
        context: &mut EvalContext,
        state: &mut WindowAggregateState,
    ) -> Result<(), Error> {
        let col = self.function.finalize(context, &mut state.agg, &[0])?;
        let mut batch = RowBatch::new();
        batch.reset(1);
        batch.push_column(context.env(), col)?;
        state.snapshots.append(context, &batch)?;
        state.flushed_tie = state.last_tie;
        Ok(())
    }
}

impl WindowFunction for WindowAggregate {
    type State = WindowAggregateState;

    fn info(&self) -> WindowInfo {
        let info = self.function.info();
        WindowInfo { output: info.output, nullable: info.nullable, needs_ties: true }
    }

    fn open(&self, env: &Env) -> Result<WindowAggregateState, AllocError> {
        Ok(WindowAggregateState {
            agg: self.function.open(env)?,
            last_tie: None,
            flushed_tie: None,
            snapshots: RowStore::new(env)?,
        })
    }

    fn update(
        &self,
        context: &mut EvalContext,
        state: &mut WindowAggregateState,
        selection: &Selection,
        arguments: &[&ColumnView],
        ties: &[u32],
    ) -> Result<(), Error> {
        let mut run_sel = Selection::all(0);
        let mut run_start = 0usize;
        while run_start < ties.len() {
            let t = *at!(ties, run_start);
            let mut run_end = run_start + 1;
            while run_end < ties.len() && *at!(ties, run_end) == t {
                run_end += 1;
            }
            if state.last_tie.is_some_and(|prev| prev != t) {
                self.snapshot(context, state)?;
            }
            state.last_tie = Some(t);
            run_sel.clone_from(selection);
            #[expect(clippy::cast_possible_truncation, reason = "within batch")]
            run_sel.keep_range(run_start as u32, (run_end - run_start) as u32);
            self.function.update(context, &mut state.agg, 1, None, &run_sel, arguments)?;
            run_start = run_end;
        }
        Ok(())
    }

    fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut WindowAggregateState,
        partition: &mut WindowPartition<'_>,
        _: WindowArgs,
    ) -> Result<ColumnView, Error> {
        if state.last_tie != state.flushed_tie {
            self.snapshot(context, state)?;
        }
        state.snapshots.flush(context)?;
        let first = partition.first() as usize;
        let count = partition.count();
        let ties = at!(partition.ties(), first..first + count as usize);
        state.snapshots.gather_column(context, 0, None, count, &|i| {
            GatheredRow::Primary(*at!(ties, i as usize))
        })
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
        DynWindowFunction, GatheredRow, WindowArgs, WindowFunction, WindowInfo, WindowPartition,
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
            part: &mut WindowPartition<'_>,
            _: WindowArgs,
        ) -> Result<ColumnView, Error> {
            let mut out = ctx.values::<i64>(part.count() as usize)?;
            for i in 0..part.count() {
                out.push(i64::from(part.first() + i) + 1);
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
            part: &mut WindowPartition<'_>,
            args: WindowArgs,
        ) -> Result<ColumnView, Error> {
            let step = args.offset().unwrap_or(1);
            let first = part.first();
            let fallback = (step != u64::MAX).then_some(args.input(1)).flatten();
            part.gather_column(ctx, args.input(0).unwrap(), fallback, &|i| {
                let row = first + i;
                if let Some(t) = u64::from(row).checked_sub(step) {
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
