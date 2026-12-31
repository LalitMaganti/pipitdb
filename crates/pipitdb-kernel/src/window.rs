//! Window functions: `WindowFunction`, `DynWindowFunction`, `WindowOp`, and
//! the partition-streaming `Window` operator.

use core::marker::PhantomData;

use crate::aggregate::Accumulators;
use crate::column::{ColumnView, DataType};
use crate::containers::{Blocks, SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::erase::{Copied, Opaque, WindowTable};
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
    /// How many accumulator words per peer group the function needs (0 if none).
    pub accumulator_words: usize,
}

/// A window function evaluated over partitioned, optionally ordered rows.
pub(crate) trait WindowFunction {
    /// Facts about the function that don't depend on the data.
    fn info(&self) -> WindowInfo;

    /// Ingests one batch slice of the current partition.
    fn update(
        &self,
        _context: &mut Context,
        _batch: &mut RowBatch,
        _inputs: &[u32],
        _ties: &[u32],
        _prev_ties: u32,
        _accumulators: Accumulators,
    ) -> Result<(), Error> {
        Ok(())
    }

    /// Emits this function's output column for the current batch of `partition`.
    fn emit(
        &self,
        context: &mut Context,
        partition: &mut WindowPartition<'_>,
        args: WindowArgs<'_>,
    ) -> Result<ColumnView, Error>;
}

/// View of the buffered partition and current output batch slice.
pub(crate) struct WindowPartition<'a> {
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
        context: &mut Context,
        column: u32,
        fallback: Option<u32>,
        pick: &dyn Fn(u32) -> GatheredRow,
    ) -> Result<ColumnView, Error> {
        self.rows.gather_column(context, column, fallback, self.count, pick)
    }
}

/// Per-call arguments passed to [`WindowFunction::emit`].
pub(crate) struct WindowArgs<'a> {
    inputs: [Option<u32>; 2],
    scalar: Option<BoundCount>,
    accumulators: Option<Accumulators<'a>>,
}

impl WindowArgs<'_> {
    #[must_use]
    pub fn input(&self, index: usize) -> Option<u32> {
        *at!(self.inputs, index)
    }

    pub fn offset(
        &self,
        context: &Context,
        missing_default: u64,
        null_default: u64,
    ) -> Result<u64, Error> {
        match self.scalar {
            Some(bound) => bound.read(context, null_default),
            None => Ok(missing_default),
        }
    }

    pub fn accumulators(&mut self) -> Option<Accumulators<'_>> {
        self.accumulators
            .as_mut()
            .map(|acc| Accumulators { words: acc.words.reborrow(), tracking: acc.tracking })
    }
}

/// Any [`WindowFunction`], held by value, with a table of its functions.
pub type DynWindowFunction = Copied<'static, WindowTable<Opaque>, 3>;

struct Windows<T>(PhantomData<T>);

impl<T: WindowFunction> Windows<T> {
    const TABLE: WindowTable<T> = WindowTable {
        info: |function| function.info(),
        update: |function, context, batch, inputs, ties, prev_ties, accumulators| {
            function.update(context, batch, inputs, ties, prev_ties, accumulators)
        },
        emit: |function, context, partition, args| function.emit(context, partition, args),
    };
}

impl<T: WindowFunction + Copy + 'static> From<T> for DynWindowFunction {
    fn from(function: T) -> DynWindowFunction {
        Copied::with_table(function, &Windows::<T>::TABLE)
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
    pub(crate) function: DynWindowFunction,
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
    function: DynWindowFunction,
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
    states: Blocks<i64>,
    emitting: bool,
    resume: u32,
    emitted: u32,
    tie_count: u32,
}

impl WindowState {
    fn clear_partition(&mut self) {
        self.rows.clear();
        self.ties.truncate(0);
        self.states.clear();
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
        self.rows.append(context, &self.part)
    }
}

impl Operator for Window {
    const NAME: &'static str = "Window";

    type State = WindowState;

    fn new_state(&self, context: &mut Context) -> Result<WindowState, Error> {
        let env = context.env();
        let words = self.function.info().accumulator_words.max(1);
        Ok(WindowState {
            rows: RowStore::new(env)?,
            part: RowBatch::new(),
            ties: SmallVec::new(env, SMALL_VEC_MAX)?,
            states: Blocks::new(env, words)?,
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
            state.rows.flush(context)?;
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
        state.rows.flush(context)?;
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
        let prev_ties = state.tie_count;
        state.append_slice(context, input, from, count)?;
        let info = self.function.info();
        if info.needs_ties {
            self.number_ties(context, state, prev_len, count)?;
        }
        if info.accumulator_words == 0 {
            return Ok(());
        }
        state.states.extend_zeroed(context.env(), state.tie_count as usize)?;
        let ties = at!(state.ties, prev_len as usize..(prev_len + count) as usize);
        let accumulators = Accumulators { words: state.states.records(), tracking: true };
        self.function.update(
            context,
            &mut state.part,
            (*at!(self.inputs, 0)).as_slice(),
            ties,
            prev_ties,
            accumulators,
        )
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
        let mut partition =
            WindowPartition { rows: &mut state.rows, ties: &state.ties, first, count, total };
        let accumulators = (self.function.info().accumulator_words > 0)
            .then(|| Accumulators { words: state.states.records(), tracking: true });
        let args = WindowArgs { inputs: self.inputs, scalar: self.scalar, accumulators };
        let column = self.function.emit(context, &mut partition, args)?;
        output.push_column(env, column)?;
        state.emitted += count;
        if state.emitted < total {
            return Ok(true);
        }
        state.clear_partition();
        Ok(false)
    }
}
#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec::Vec;

    use crate::buffer::Buffer;
    use crate::column::{ColumnView, DataType};
    use crate::containers::{BitSlice, SmallVec};
    use crate::context::{Context, EvalContext, ScanContext};
    use crate::env::Env;
    use crate::error::Error;
    use crate::ops::aggregates::{Avg, Count, Max, Min, Sum};
    use crate::ops::windows::{DenseRank, Lag, Lead, Rank, RowNumber, WindowAggregate};
    use crate::ops::{DynWindowFunction, Nulls, Order};
    use crate::query::{Binary, Builder, Column, Expr, Named, Relation};
    use crate::row_batch::BATCH_ROWS_MAX;
    use crate::scannable::DynScannable;
    use crate::session::{Prepared, Session};
    use crate::table::Table;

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
        func: impl Into<DynWindowFunction>,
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

    #[test]
    fn ranks_and_aggregates_over_partitions_with_ties() {
        let env = Env::current();
        let cols_in = [
            i64_col(env, &[2, 1, 1, 1, 2, 1, 2].map(Some)),
            i64_col(env, &[20, 10, 20, 10, 10, 30, 10].map(Some)),
            i64_col(env, &[Some(100), Some(5), Some(10), Some(7), None, Some(3), Some(50)]),
        ];
        let schema = [("p", DataType::Int64), ("o", DataType::Int64), ("v", DataType::Int64)];
        let table = DynScannable::new(env, Table::new(env, &schema, &[&cols_in]).unwrap()).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (mut rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (part, ord, val) = (cols[0], cols[1], cols[2]);
        let order = [(ord, Order::Ascending, Nulls::Last)];
        let sum_agg = Sum::new(DataType::Int64).unwrap();
        let fns: [(DynWindowFunction, [Option<Column>; 2]); 7] = [
            (RowNumber::new().into(), [None; 2]),
            (Rank::new().into(), [None; 2]),
            (DenseRank::new().into(), [None; 2]),
            (WindowAggregate::new(sum_agg).into(), [Some(val), None]),
            (WindowAggregate::new(Count::new(Some(DataType::Int64))).into(), [Some(val), None]),
            (WindowAggregate::new(Min::new(DataType::Int64)).into(), [Some(val), None]),
            (WindowAggregate::new(Max::new(DataType::Int64)).into(), [Some(val), None]),
        ];
        let mut wc = [val; 7];
        for (dst, (f, inp)) in wc.iter_mut().zip(fns) {
            (rel, *dst) = add_win(&mut b, rel, &[part], &order, f, inp, None);
        }
        let (rel, part_sum) = add_win(
            &mut b,
            rel,
            &[part],
            &[],
            WindowAggregate::new(sum_agg),
            [Some(val), None],
            None,
        );

        let mut sorting = b.sort(3).unwrap();
        for c in [part, ord, wc[0]] {
            sorting.by_nulls(c, Order::Ascending, Nulls::First).unwrap();
        }
        let rel = b.sorted(rel, sorting).unwrap();
        let out = named_out(
            &mut b,
            &[
                ("p", part),
                ("o", ord),
                ("rn", wc[0]),
                ("rk", wc[1]),
                ("drk", wc[2]),
                ("sum", wc[3]),
                ("cnt", wc[4]),
                ("min", wc[5]),
                ("max", wc[6]),
                ("psum", part_sum),
            ],
        );
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [1, 1, 1, 1, 2, 2, 2].map(Some));
        assert_eq!(res[1], [10, 10, 20, 30, 10, 10, 20].map(Some));
        assert_eq!(res[2], [1, 2, 3, 4, 1, 2, 3].map(Some));
        assert_eq!(res[3], [1, 1, 3, 4, 1, 1, 3].map(Some));
        assert_eq!(res[4], [1, 1, 2, 3, 1, 1, 2].map(Some));
        assert_eq!(res[5], [12, 12, 22, 25, 50, 50, 150].map(Some));
        assert_eq!(res[6], [2, 2, 3, 4, 1, 1, 2].map(Some));
        assert_eq!(res[7], [5, 5, 5, 3, 50, 50, 50].map(Some));
        assert_eq!(res[8], [7, 7, 10, 10, 50, 50, 100].map(Some));
        assert_eq!(res[9], [25, 25, 25, 25, 150, 150, 150].map(Some));
    }

    #[test]
    fn lag_and_lead_with_offsets_defaults_and_nulls() {
        let env = Env::current();
        let cols_in = [
            i64_col(env, &[Some(1), Some(1), Some(1), None, None]),
            i64_col(env, &[1, 2, 3, 1, 2].map(Some)),
            i64_col(env, &[Some(10), None, Some(30), Some(100), Some(200)]),
            i64_col(env, &[-1, -2, -3, -4, -5].map(Some)),
        ];
        let schema = [
            ("p", DataType::Int64),
            ("o", DataType::Int64),
            ("v", DataType::Int64),
            ("d", DataType::Int64),
        ];
        let table = DynScannable::new(env, Table::new(env, &schema, &[&cols_in]).unwrap()).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (part, ord, val, def) = (cols[0], cols[1], cols[2], cols[3]);
        let _ = b.int(2).unwrap();
        let two = b.expr().unwrap();
        let order = [(ord, Order::Ascending, Nulls::Last)];
        let (rel, lag1) = add_win(
            &mut b,
            rel,
            &[part],
            &order,
            Lag::new(DataType::Int64),
            [Some(val), None],
            None,
        );
        let (rel, lag2) = add_win(
            &mut b,
            rel,
            &[part],
            &order,
            Lag::new(DataType::Int64),
            [Some(val), Some(def)],
            Some(two),
        );
        let (rel, lead1) = add_win(
            &mut b,
            rel,
            &[part],
            &order,
            Lead::new(DataType::Int64),
            [Some(val), Some(def)],
            None,
        );
        let out =
            named_out(&mut b, &[("p", part), ("lag1", lag1), ("lag2", lag2), ("lead1", lead1)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [None, None, Some(1), Some(1), Some(1)]);
        assert_eq!(res[1], [None, Some(100), None, Some(10), None]);
        assert_eq!(res[2], [Some(-4), Some(-5), Some(-1), Some(-2), Some(10)]);
        assert_eq!(res[3], [Some(200), Some(-5), None, Some(30), Some(-3)]);
    }

    #[test]
    fn streams_multi_batch_partition_and_avg() {
        let env = Env::current();
        let n = BATCH_ROWS_MAX + 100;
        let c1: Vec<Option<i64>> = (1..=BATCH_ROWS_MAX).map(|i| Some(i64::from(i))).collect();
        let c2: Vec<Option<i64>> = (BATCH_ROWS_MAX + 1..=n).map(|i| Some(i64::from(i))).collect();
        let (first_chunk, second_chunk) = (i64_col(env, &c1), i64_col(env, &c2));
        let table =
            Table::new(env, &[("v", DataType::Int64)], &[&[first_chunk], &[second_chunk]]).unwrap();
        let table = DynScannable::new(env, table).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let val = cols.iter().next().unwrap();
        let order = [(val, Order::Ascending, Nulls::Last)];
        let (rel, rn) = add_win(&mut b, rel, &[], &order, RowNumber::new(), [None; 2], None);
        let (rel, run_avg) = add_win(
            &mut b,
            rel,
            &[],
            &order,
            WindowAggregate::new(Avg::new(DataType::Int64).unwrap()),
            [Some(val), None],
            None,
        );
        let out = named_out(&mut b, &[("rn", rn), ("avg", run_avg)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut count = 0u32;
        let mut last_avg = 0.0;
        while let Some(batch) = rows.next().unwrap() {
            for i in 0..batch.selection().len() {
                let r = batch.selection().kept().row(i);
                let got_rn = batch.column(prepared.columns()[0].position).int64s()[r as usize];
                assert_eq!(got_rn, i64::from(count) + 1);
                last_avg = batch.column(prepared.columns()[1].position).float64s()[r as usize];
                count += 1;
            }
        }
        assert_eq!(count, n);
        assert!((last_avg - f64::midpoint(f64::from(n), 1.0)).abs() < 1e-9);
    }

    #[test]
    fn strings_min_max_and_shift_with_defaults() {
        let env = Env::current();
        let mut ctx = Context::new(env, None);
        let vals: [Option<&[u8]>; 3] = [Some(b"pear"), None, Some(b"apple")];
        let s_col = ColumnView::from_strings(ctx.eval(), 3, |i| vals[i]).unwrap();
        let d_col = ColumnView::from_strings(ctx.eval(), 3, |_| Some(b"none".as_slice())).unwrap();
        let o_col = i64_col(env, &[1, 2, 3].map(Some));
        let table = Table::new(
            env,
            &[("o", DataType::Int64), ("s", DataType::String), ("d", DataType::String)],
            &[&[o_col, s_col, d_col]],
        )
        .unwrap();
        let table = DynScannable::new(env, table).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (ord, s_in, d_in) = (cols[0], cols[1], cols[2]);
        let order = [(ord, Order::Ascending, Nulls::Last)];
        let fns: [(DynWindowFunction, [Option<Column>; 2]); 4] = [
            (WindowAggregate::new(Min::new(DataType::String)).into(), [Some(s_in), None]),
            (WindowAggregate::new(Max::new(DataType::String)).into(), [Some(s_in), None]),
            (Lag::new(DataType::String).into(), [Some(s_in), Some(d_in)]),
            (Lead::new(DataType::String).into(), [Some(s_in), Some(d_in)]),
        ];
        let (mut rel, mut out_cols) = (rel, [s_in; 4]);
        for (dst, (f, inp)) in out_cols.iter_mut().zip(fns) {
            (rel, *dst) = add_win(&mut b, rel, &[], &order, f, inp, None);
        }
        let out = named_out(
            &mut b,
            &[
                ("min", out_cols[0]),
                ("max", out_cols[1]),
                ("lag", out_cols[2]),
                ("lead", out_cols[3]),
            ],
        );
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut got: Vec<Vec<Option<String>>> = (0..4).map(|_| Vec::new()).collect();
        while let Some(batch) = rows.next().unwrap() {
            for i in 0..batch.selection().len() {
                let r = batch.selection().kept().row(i);
                for (c, dst) in got.iter_mut().enumerate() {
                    let col = batch.column(prepared.columns()[c].position);
                    let v = (!col.is_null(r)).then(|| {
                        String::from_utf8(col.string_values().get(r as usize).to_vec()).unwrap()
                    });
                    dst.push(v);
                }
            }
        }
        let s = |v: &str| Some(String::from(v));
        assert_eq!(got[0], [s("pear"), s("pear"), s("apple")]);
        assert_eq!(got[1], [s("pear"), s("pear"), s("pear")]);
        assert_eq!(got[2], [s("none"), s("pear"), None]);
        assert_eq!(got[3], [None, s("apple"), s("none")]);
    }

    #[test]
    fn shift_expression_null_zero_and_negative_offsets() {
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
        let (mut rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let (ord, val, def) = (cols[0], cols[1], cols[2]);
        let one = b.int(1).unwrap();
        let _ = b.binary(Binary::Add, one, one).unwrap();
        let two = b.expr().unwrap();
        let _ = b.int(0).unwrap();
        let zero = b.expr().unwrap();
        let one = b.int(1).unwrap();
        let null_val = b.null().unwrap();
        let _ = b.binary(Binary::Add, one, null_val).unwrap();
        let null_off = b.expr().unwrap();
        let order = [(ord, Order::Ascending, Nulls::Last)];
        let mut out_cols = [val; 3];
        for (dst, off) in out_cols.iter_mut().zip([two, zero, null_off]) {
            (rel, *dst) = add_win(
                &mut b,
                rel,
                &[],
                &order,
                Lag::new(DataType::Int64),
                [Some(val), Some(def)],
                Some(off),
            );
        }
        let out = named_out(
            &mut b,
            &[("lag2", out_cols[0]), ("lag0", out_cols[1]), ("lag_null", out_cols[2])],
        );
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [Some(99), Some(99), Some(10)]);
        assert_eq!(res[1], [Some(10), Some(20), Some(30)]);
        assert_eq!(res[2], [None, None, None]);

        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&table).unwrap();
        let cols: Vec<_> = cols.iter().collect();
        let _ = b.int(-1).unwrap();
        let neg: Expr = b.expr().unwrap();
        let (rel, lag_neg) = add_win(
            &mut b,
            rel,
            &[],
            &[(cols[0], Order::Ascending, Nulls::Last)],
            Lag::new(DataType::Int64),
            [Some(cols[1]), None],
            Some(neg),
        );
        let out = named_out(&mut b, &[("lag_neg", lag_neg)]);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        assert_eq!(prepared.run(&mut session).unwrap().next().err(), Some(Error::NegativeLimit));
    }

    #[test]
    fn empty_input_produces_zero_rows() {
        let env = Env::current();
        let empty = Table::new(env, &[("v", DataType::Int64)], &[]).unwrap();
        let empty = DynScannable::new(env, empty).unwrap();
        let mut b = Builder::new(env).unwrap();
        let (rel, cols) = b.scan(&empty).unwrap();
        let val = cols.iter().next().unwrap();
        let order = [(val, Order::Ascending, Nulls::Last)];
        let (rel, rn) = add_win(&mut b, rel, &[], &order, RowNumber::new(), [None; 2], None);
        let (rel, sum) = add_win(
            &mut b,
            rel,
            &[],
            &order,
            WindowAggregate::new(Sum::new(DataType::Int64).unwrap()),
            [Some(val), None],
            None,
        );
        let out = named_out(&mut b, &[("rn", rn), ("s", sum)]);
        let (mut session, plan) = (Session::new(env), b.finish(rel, out).unwrap());
        let prepared = session.prepare(plan).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert!(res[0].is_empty() && res[1].is_empty());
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
        let (rel, w) = add_win(
            &mut b,
            rel,
            &[s_id],
            &[],
            WindowAggregate::new(Count::new(None)),
            [None; 2],
            None,
        );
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
            add_win(&mut b, rel, &[], &[], WindowAggregate::new(Count::new(None)), [None; 2], None);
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
        let (rel, max_v) = add_win(
            &mut b,
            rel,
            &[person],
            &[],
            WindowAggregate::new(Max::new(DataType::Int64)),
            [Some(v), None],
            None,
        );
        let mut sort = b.sort(1).unwrap();
        sort.by(ord_b, Order::Ascending).unwrap();
        let rel = b.sorted(rel, sort).unwrap();
        let out = named_out(&mut b, &[("max_v", max_v), ("b", ord_b)]);
        let prepared = session.prepare(b.finish(rel, out).unwrap()).unwrap();
        let res = run_i64s(&mut session, &prepared);
        assert_eq!(res[0], [Some(40), Some(20), Some(30), Some(30)]);
        assert_eq!(res[1], [Some(1), Some(2), Some(3), Some(4)]);
    }
}
