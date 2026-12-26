//! Window functions: `WindowFunction`, `DynWindowFunction`, `WindowOp`, and
//! the partition-streaming `Window` operator.

use core::marker::PhantomData;

use crate::aggregate::Accumulators;
use crate::column::{ColumnView, DataType, Forms};
use crate::containers::{Blocks, SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::erase::{Copied, Opaque, WindowTable};
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::group_table::{GroupTable, KEYS_MAX};
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Arranged, DeriveContext, InputNeeds, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope, SortKey};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
pub use crate::row_store::GatheredRow;
use crate::row_store::RowStore;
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
    /// How many accumulator words per peer group the function needs (0 if none).
    pub accumulator_words: usize,
}

/// A window function evaluated over partitioned, optionally ordered rows.
pub trait WindowFunction {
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
        context: &mut Context,
        column: u32,
        fallback: Option<u32>,
        pick: &dyn Fn(u32) -> GatheredRow,
    ) -> Result<ColumnView, Error> {
        self.rows.gather_column(context, column, fallback, self.count, pick)
    }
}

/// Per-call arguments passed to [`WindowFunction::emit`].
pub struct WindowArgs<'a> {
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
        self.reads(needed);
        Pruned::Keep
    }

    fn reads(&self, reads: &mut Needed) {
        for key in self.keys.iter() {
            reads.need(key.column);
        }
        for col in self.inputs.into_iter().flatten() {
            reads.need(col);
        }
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
        InputNeeds { arranged, ..InputNeeds::NONE }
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
        let pcount = self.partition_count as usize;
        check!(pcount <= KEYS_MAX && self.keys.len() - pcount <= KEYS_MAX);
        let (mut part_strings, mut order_strings) = (0u64, 0u64);
        for (i, k) in self.keys.iter().enumerate() {
            if lowering.query_rows().type_of(k.column) == DataType::String {
                if i < pcount {
                    part_strings |= 1 << i;
                } else {
                    order_strings |= 1 << (i - pcount);
                }
            }
        }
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
            part_strings,
            order_strings,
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
    part_strings: u64,
    order_strings: u64,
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
    part_table: GroupTable,
    part_ids: SmallVec<u32>,
    ties_table: GroupTable,
    ties: SmallVec<u32>,
    states: Blocks<i64>,
    group: u32,
    emitting: bool,
    resume: u32,
    emitted: u32,
    tie_count: u32,
}

impl WindowState {
    fn clear_partition(&mut self) {
        self.rows.clear();
        self.ties_table.clear();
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
        self.part.reset(input.row_count());
        for c in 0..input.column_count() {
            let flat = input.column(c).in_forms(context, Forms::FLAT)?.into_owned();
            self.part.push_column(env, flat)?;
        }
        self.part.selection_mut().clone_from(input.selection());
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
        let pcols = self.partition_by().len().max(1);
        let ocols = self.order_by().len().max(1);
        Ok(WindowState {
            rows: RowStore::new(env)?,
            part: RowBatch::new(),
            part_table: GroupTable::new(env, pcols, self.part_strings, u64::MAX, 0)?,
            part_ids: SmallVec::new(env, SMALL_VEC_MAX)?,
            ties_table: GroupTable::new(env, ocols, self.order_strings, u64::MAX, 0)?,
            ties: SmallVec::new(env, SMALL_VEC_MAX)?,
            states: Blocks::new(env, words)?,
            group: 0,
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
        if from == 0 {
            if state.rows.len() == 0 {
                state.part_table.clear();
            }
            state.part_ids.truncate(0);
            state.part_ids.extend_zeroed(n as usize)?;
            state.part_table.find_or_create_batch(context, input, pcols, &mut state.part_ids)?;
        }
        if state.rows.len() == 0 {
            state.group = *at!(state.part_ids, from as usize);
        }
        let tail = at!(state.part_ids, from as usize..n as usize);
        let len = tail.iter().take_while(|&&g| g == state.group).count();
        #[expect(clippy::cast_possible_truncation, reason = "within batch")]
        Ok(from + len as u32)
    }
    fn number_ties(
        &self,
        context: &mut Context,
        state: &mut WindowState,
        prev_len: u32,
        count: u32,
    ) -> Result<(), Error> {
        state.ties.extend_zeroed(count as usize)?;
        let ocols = self.order_by();
        if ocols.is_empty() {
            state.tie_count = 1;
            return Ok(());
        }
        let range = prev_len as usize..(prev_len + count) as usize;
        state.ties_table.find_or_create_batch(
            context,
            &state.part,
            ocols,
            at_mut!(state.ties, range),
        )?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `total: u32`")]
        {
            state.tie_count = state.ties_table.len() as u32;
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
        let mut row_nums = context.indices::<u32>(count as usize)?;
        for i in 0..count {
            row_nums.push(first + i);
        }
        let all = Selection::all(count);
        state.rows.gather(
            context,
            output,
            (row_nums.written(), &all),
            first,
            &mut |_, _| failed!(),
        )?;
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
