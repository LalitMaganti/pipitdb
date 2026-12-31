//! Inline `VALUES` source: emits `row_count` rows of column-free expressions
//! in batches, handling both `SELECT` without `FROM` (1 row, 0 columns) and
//! multi-row `VALUES (...)` clauses with O(1) plan depth.

use crate::column::{ColumnView, DataType, Forms, StringsBuilder};
use crate::containers::{BitSlice, SmallVec};
use crate::context::Context;
use crate::error::Error;
use crate::estimate::{Estimate, RowEstimate};
use crate::expression::{Compute, ComputeState, Expr as PlanExpr, Exprs, lower_error, type_expr};
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::selection::Selection;
use crate::step::{DynSource, Source, Transform};

/// One output column of a [`ValuesOp`]: its binding, unified type, and one
/// expression per row.
pub(crate) struct ValuesColumn {
    pub(crate) binding: ColumnId,
    pub(crate) data_type: DataType,
    pub(crate) exprs: SmallVec<PlanExpr>,
}

/// Logical operator for an inline `VALUES` table (or a 1-row, 0-column source
/// for `SELECT` without `FROM`).
pub(crate) struct ValuesOp {
    pub(crate) row_count: usize,
    pub(crate) columns: SmallVec<ValuesColumn>,
}

impl<'c> Op<'c> for ValuesOp {
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for column in self.columns.iter() {
            for &expr in column.exprs.iter() {
                scope.read_expr(expr)?;
            }
            scope.make(column.binding);
        }
        Ok(())
    }

    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.columns.retain(|column| needed.is_needed(column.binding));
        Pruned::Keep
    }

    fn reads(&self, _: &mut Needed) {}

    fn estimate(&self, _: &Exprs, _: &[Estimate]) -> Option<Estimate> {
        Some(Estimate::of(RowEstimate::exactly(self.row_count as u64)))
    }

    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = OutputProperties::none(c.scoped())?;
        for column in self.columns.iter() {
            out.push_column(c.column_of(column.binding))?;
        }
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.is_empty());
        let env = lowering.env();
        let empty = OutputProperties::none(lowering.scoped())?;
        let col_count = self.columns.len();
        let mut col_types = SmallVec::fixed(env, col_count)?;
        let mut programs = SmallVec::fixed(env, col_count * self.row_count)?;
        for column in self.columns.iter() {
            col_types.push(column.data_type)?;
            for &expr in column.exprs.iter() {
                let (nodes, values) = (lowering.exprs().nodes(expr), lowering.expr_values());
                let program = type_expr(env, &empty, nodes, values.cloned(), false)
                    .map_err(|error| lower_error(error, column.binding))?;
                lowering.depends_on_expr(&program.steps, false)?;
                programs.push(program)?;
            }
        }
        let compute = Compute::from_programs(programs);
        let offsets = compute.program_offsets(env)?;
        let source = ValuesSource { row_count: self.row_count, col_types, compute, offsets };
        lowering.set_source(DynSource::new(env, source)?);
        Ok(())
    }
}

/// Physical source that emits `row_count` rows of `col_types` in batches of at
/// most `BATCH_ROWS_MAX`.
struct ValuesSource {
    row_count: usize,
    col_types: SmallVec<DataType>,
    compute: Compute,
    offsets: SmallVec<usize>,
}

/// Per-execution state for [`ValuesSource`].
struct ValuesState {
    next_row: usize,
    compute: ComputeState,
}

impl Source for ValuesSource {
    const NAME: &'static str = "Values";
    type State = ValuesState;

    fn new_state(&self, context: &mut Context) -> Result<ValuesState, Error> {
        Ok(ValuesState { next_row: 0, compute: self.compute.new_state(context)? })
    }

    fn next(
        &self,
        context: &mut Context,
        state: &mut ValuesState,
        batch: &mut RowBatch,
    ) -> Result<bool, Error> {
        if state.next_row >= self.row_count {
            return Ok(false);
        }
        let count = (self.row_count - state.next_row).min(BATCH_ROWS_MAX as usize);
        #[expect(clippy::cast_possible_truncation, reason = "at most `BATCH_ROWS_MAX`")]
        batch.reset(count as u32);
        for (c, &data_type) in self.col_types.iter().enumerate() {
            let base = c * self.row_count + state.next_row;
            let column = match data_type {
                DataType::Int64 | DataType::Float64 => {
                    self.eval_numeric(context, state, data_type, base, count)?
                }
                DataType::String => self.eval_strings(context, state, base, count)?,
            };
            batch.push_column(context.env(), column)?;
        }
        state.next_row += count;
        Ok(true)
    }
}

impl ValuesSource {
    /// Evaluates one cell program at `index` into a flat 1-row `ColumnView`.
    fn eval_cell(
        &self,
        context: &mut Context,
        state: &mut ValuesState,
        index: usize,
    ) -> Result<ColumnView, Error> {
        let one = Selection::all(1);
        let start = *at!(self.offsets, index);
        let mut cell = self.compute.eval_at(context, &mut state.compute, index, start, &one)?;
        cell.make_in(context.eval(), Forms::FLAT)?;
        Ok(cell)
    }

    /// Evaluates `count` numeric cells starting at `base`, widening `Int64`
    /// cells when `data_type` is `Float64`.
    fn eval_numeric(
        &self,
        context: &mut Context,
        state: &mut ValuesState,
        data_type: DataType,
        base: usize,
        count: usize,
    ) -> Result<ColumnView, Error> {
        let mut values = context.eval().values::<i64>(count)?;
        let mut valid = context.eval().small::<u8>(BitSlice::<u8>::words_for(count))?;
        valid.fill(0);
        let mut has_null = false;
        for i in 0..count {
            let cell = self.eval_cell(context, state, base + i)?;
            if cell.is_null(0) {
                values.push(0);
                has_null = true;
            } else {
                let raw = *at!(cell.values().words(), 0);
                let word = if data_type == DataType::Float64 && cell.data_type() == DataType::Int64
                {
                    #[expect(clippy::cast_precision_loss, reason = "SQL INT64 to FLOAT64 widening")]
                    (raw as f64).to_bits().cast_signed()
                } else {
                    raw
                };
                values.push(word);
                BitSlice::of_mut(valid.written_mut()).set(i);
            }
        }
        let validity = has_null.then(|| valid.finish());
        Ok(ColumnView::new(context.eval(), data_type, values.finish(), validity)?)
    }

    /// Evaluates `count` string cells starting at `base`, staging bytes in a
    /// single buffer so only one cell `ColumnView` is live at a time.
    fn eval_strings(
        &self,
        context: &mut Context,
        state: &mut ValuesState,
        base: usize,
        count: usize,
    ) -> Result<ColumnView, Error> {
        let mut bytes = SmallVec::<u8>::new(context.env(), usize::MAX)?;
        let mut ends = SmallVec::<usize>::fixed(context.env(), count)?;
        let mut valid = context.eval().small::<u8>(BitSlice::<u8>::words_for(count))?;
        valid.fill(0);
        let mut has_null = false;
        let mut packed_bytes = 4_usize;
        for i in 0..count {
            let cell = self.eval_cell(context, state, base + i)?;
            if cell.is_null(0) {
                has_null = true;
            } else {
                let s = cell.string_values().get(0);
                if !s.is_empty() {
                    bytes.extend_from_slice(s)?;
                    packed_bytes += 4 + s.len();
                }
                BitSlice::of_mut(valid.written_mut()).set(i);
            }
            ends.push(bytes.len())?;
        }
        let mut builder = StringsBuilder::new(context.eval(), count, packed_bytes)?;
        let mut start = 0;
        for (i, &end) in ends.iter().enumerate() {
            if BitSlice::of(valid.written()).get(i) {
                builder.push(at!(bytes, start..end));
            } else {
                builder.push_empty();
            }
            start = end;
        }
        let validity = has_null.then(|| valid.finish());
        Ok(builder.finish(context.eval(), validity)?)
    }
}
