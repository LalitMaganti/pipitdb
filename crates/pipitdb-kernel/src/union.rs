//! `UnionOp`: appends the rows of its two children (`UNION ALL`), projecting
//! paired columns by position into new output columns without materializing
//! either side.

use crate::column::DataType;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::erase::{BreakerId, poll_stream};
use crate::error::Error;
use crate::expression::widen_int64;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Column, DeriveContext, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope};
use crate::row_batch::RowBatch;
use crate::step::{DynOperator, Operator, Progress, Step};

/// Bit set on a position entry in `Union::cols` when an `Int64` input column
/// must be widened to `Float64`.
const PROMOTE: u32 = 1 << 31;

/// Appends child 1's rows after child 0's rows. `columns` stores flat triples
/// `[left, right, output, ...]` to reuse `SmallVec<u32>`.
pub(crate) struct UnionOp {
    pub(crate) columns: SmallVec<ColumnId>,
}

/// Streams child 0's rows through `execute`, then streams child 1's side
/// pipeline through `finish`. `cols` holds left positions in `..n` and right
/// positions in `n..` (`n = cols.len() / 2`), with `PROMOTE` set on `Int64`
/// entries widened to `Float64`.
struct Union {
    right: BreakerId,
    cols: SmallVec<u32>,
}

/// Keeps only the columns listed in `entries` (widening `PROMOTE`d `Int64`
/// columns to `Float64`).
#[inline(never)]
fn project_union(
    context: &mut Context,
    batch: &mut RowBatch,
    entries: &[u32],
) -> Result<(), Error> {
    let mut cols = SmallVec::new(context.env(), SMALL_VEC_MAX)?;
    for &entry in entries {
        let col = batch.column(entry & !PROMOTE);
        let view =
            if entry & PROMOTE != 0 { widen_int64(context, col, false)? } else { col.clone() };
        cols.push(view)?;
    }
    batch.replace_columns(cols);
    Ok(())
}

impl Operator for Union {
    const NAME: &'static str = "Union";
    type State = ();

    fn new_state(&self, _: &mut Context) -> Result<(), Error> {
        Ok(())
    }

    fn execute(
        &self,
        context: &mut Context,
        (): &mut (),
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        output.copy_from(context.env(), input)?;
        project_union(context, output, at!(self.cols, ..self.cols.len() / 2))?;
        Ok(Progress::NeedInput)
    }

    fn finish(
        &self,
        context: &mut Context,
        (): &mut (),
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if poll_stream(context, self.right, output)? {
            project_union(context, output, at!(self.cols, self.cols.len() / 2..))?;
            Ok(Progress::MoreOutput)
        } else {
            Ok(Progress::Done)
        }
    }
}

impl<'c> Op<'c> for UnionOp {
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        let chunks = self.columns.as_chunks_mut::<3>().0;
        let mut kept = 0;
        for i in 0..chunks.len() {
            let triple = *at!(chunks, i);
            if needed.is_needed(triple[2]) {
                *at_mut!(chunks, kept) = triple;
                kept += 1;
            }
        }
        self.columns.truncate(kept * 3);
        self.reads(needed);
        Pruned::Keep
    }

    fn reads(&self, reads: &mut Needed) {
        for &[l, r, _] in self.columns.as_chunks::<3>().0 {
            reads.need(l);
            reads.need(r);
        }
    }

    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for &[l, r, o] in self.columns.as_chunks::<3>().0 {
            scope.read(0, l)?;
            scope.read(1, r)?;
            scope.make(o);
        }
        Ok(())
    }

    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let (left, right) = (c.input(0), c.input(1));
        let mut out = OutputProperties::none(c.scoped())?;
        for &[l, r, o] in self.columns.as_chunks::<3>().0 {
            let (lt, rt) = (left.type_of(l), right.type_of(r));
            let data_type = if lt == rt { lt } else { DataType::Float64 };
            let nullable = left.nullable_of(l) || right.nullable_of(r);
            out.push_column(Column { id: o, data_type, nullable })?;
        }
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 2);
        lowering.lower_input(node, 0)?;
        let (right, right_rows) = lowering.lower_stream(node, 1)?;
        let left_rows = lowering.query_rows();
        let env = lowering.env();
        let mut cols = SmallVec::new(env, SMALL_VEC_MAX)?;
        push_positions(&mut cols, left_rows, right_rows, &self.columns, 0)?;
        push_positions(&mut cols, right_rows, left_rows, &self.columns, 1)?;
        lowering.add_operator(Step::Operator(DynOperator::new(env, Union { right, cols })?))
    }
}

#[inline(never)]
fn push_positions(
    out: &mut SmallVec<u32>,
    rows: &OutputProperties<'_>,
    other: &OutputProperties<'_>,
    triples: &[ColumnId],
    side: usize,
) -> Result<(), LowerError> {
    for triple in triples.as_chunks::<3>().0 {
        let col = *at!(triple, side);
        let peer = *at!(triple, 1 - side);
        let Some(mut pos) = rows.position_of(col) else { failed!() };
        if rows.type_of(col) == DataType::Int64 && other.type_of(peer) == DataType::Float64 {
            pos |= PROMOTE;
        }
        out.push(pos)?;
    }
    Ok(())
}
