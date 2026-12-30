//! Computed scalars: `BindScalarOp` runs an uncorrelated 1-column subquery as
//! a side pipeline (`ScalarSink`) before the outer pipeline's source runs,
//! writing its single value (or `NULL` if empty) into a `Context` scalar slot
//! read by `ExprOp::Bound`.

use crate::column::{DataType, Forms};
use crate::context::{BoundSlot, Context};
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope};
use crate::row_batch::RowBatch;
use crate::step::Sink;

/// A non-negative integer count or offset in the logical plan (such as a
/// `LIMIT`, `OFFSET`, or `LAG`/`LEAD` offset): a literal, a bound parameter
/// slot, or a computed scalar index.
#[derive(Clone, Copy)]
pub(crate) enum CountSpec {
    Literal(u64),
    Param(u32),
    Scalar(u32),
}

/// A lowered [`CountSpec`]: either a literal or a `Context` parameter/scalar
/// slot read at execution time.
#[derive(Clone, Copy)]
pub(crate) enum BoundCount {
    Literal(u64),
    Slot(u32),
}

impl BoundCount {
    /// Lowers `spec`, recording a pipeline dependency if it reads a computed
    /// scalar.
    pub(crate) fn lower(
        lowering: &mut Lowering<'_, '_, '_>,
        spec: CountSpec,
    ) -> Result<BoundCount, LowerError> {
        Ok(match spec {
            CountSpec::Literal(n) => BoundCount::Literal(n),
            CountSpec::Param(slot) => BoundCount::Slot(slot),
            CountSpec::Scalar(index) => {
                let slot = lowering.declared_params() + index;
                lowering.depends_on_slot(slot, true)?;
                BoundCount::Slot(slot)
            }
        })
    }

    /// Reads the count, returning `null_default` when the slot is `NULL` or
    /// [`Error::NegativeLimit`] if it is negative.
    pub(crate) fn read(self, context: &Context, null_default: u64) -> Result<u64, Error> {
        match self {
            BoundCount::Literal(n) => Ok(n),
            BoundCount::Slot(slot) => {
                let value = context.param(slot);
                if value.valid {
                    u64::try_from(value.word).map_err(|_| Error::NegativeLimit)
                } else {
                    Ok(null_default)
                }
            }
        }
    }
}

/// Runs child 1 (a 1-column subquery) into `ScalarSink` to populate computed
/// scalar slot `scalar`, while passing child 0's rows through unchanged.
pub(crate) struct BindScalarOp {
    /// The one column child 1 outputs.
    pub(crate) column: ColumnId,
    /// The column's type.
    pub(crate) data_type: DataType,
    /// Computed scalar index (`0..scalars`), mapped to `Context` slot
    /// `declared_params + scalar` during lowering.
    pub(crate) scalar: u32,
}

impl<'c> Op<'c> for BindScalarOp {
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.reads(needed);
        Pruned::Keep
    }

    fn reads(&self, reads: &mut Needed) {
        reads.need(self.column);
    }

    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        scope.pass(0);
        scope.read(1, self.column)?;
        Ok(())
    }

    fn moves_condition(&self, _: ColumnId) -> Option<u32> {
        Some(0)
    }

    fn estimate(&self, _: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        inputs.first().copied()
    }

    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        Ok(c.input(0).try_clone(c.scoped())?)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 2);
        let (side, side_rows) = lowering.lower_side(node, 1)?;
        let Some(column) = side_rows.position_of(self.column) else { failed!() };
        let slot = lowering.declared_params() + self.scalar;
        let sink = ScalarSink { column, data_type: self.data_type, slot };
        let sink_id = lowering.add_sink(side, sink)?;
        lowering.publishes(slot, sink_id)?;
        lowering.lower_input(node, 0)?;
        Ok(())
    }
}

/// Consumes at most one row of one column and publishes its value into
/// `Context` scalar `slot` on finalize.
struct ScalarSink {
    column: u32,
    data_type: DataType,
    slot: u32,
}

#[derive(Default)]
struct ScalarState {
    rows: u32,
    value: BoundSlot,
}

impl Sink for ScalarSink {
    const NAME: &'static str = "Scalar";
    type State = ScalarState;
    type Local = ScalarState;

    fn new_state(&self, _: &mut Context) -> Result<ScalarState, Error> {
        Ok(ScalarState::default())
    }

    fn new_local(&self, _: &mut Context) -> Result<ScalarState, Error> {
        Ok(ScalarState::default())
    }

    fn consume(
        &self,
        context: &mut Context,
        local: &mut ScalarState,
        input: &RowBatch,
    ) -> Result<(), Error> {
        let len = input.selection().len();
        if len == 0 {
            return Ok(());
        }
        if local.rows + len > 1 {
            return Err(Error::TooManyRows);
        }
        let col = input.column(self.column).in_forms(context.eval(), Forms::FLAT)?;
        let row = input.selection().kept().row(0);
        if !col.is_null(row) {
            let word = match self.data_type {
                DataType::Int64 | DataType::Float64 => *at!(col.values().words(), row as usize),
                DataType::String => {
                    let env = context.env();
                    let bytes = col.string_values().get(row as usize);
                    let id = context.string_pool()?.intern_string(env, Some(bytes))?;
                    i64::from(id.raw_id())
                }
            };
            local.value = BoundSlot { valid: true, word };
        }
        local.rows += len;
        Ok(())
    }

    fn combine(
        &self,
        _: &mut Context,
        state: &mut ScalarState,
        local: &mut ScalarState,
    ) -> Result<(), Error> {
        if state.rows + local.rows > 1 {
            return Err(Error::TooManyRows);
        }
        if local.rows == 1 {
            *state = ScalarState { rows: 1, value: local.value };
        }
        Ok(())
    }

    fn finalize(&self, context: &mut Context, state: &mut ScalarState) -> Result<(), Error> {
        context.set_param(self.slot, state.value);
        Ok(())
    }
}
