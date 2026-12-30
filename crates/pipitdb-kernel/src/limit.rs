//! `LimitOp`: the first `count` rows of its child after skipping `offset`,
//! as `LIMIT count OFFSET offset` does; and `Limit`, the operator that runs
//! it, which stops its pipeline once it has them.

use crate::context::Context;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::plan::{Op, PlanNode};
use crate::row_batch::RowBatch;
use crate::scalar::{BoundCount, CountSpec};
use crate::selection::Kept;
use crate::step::{DynOperator, Operator, Progress, Step};

pub struct LimitOp {
    pub(crate) count: CountSpec,
    pub(crate) offset: CountSpec,
}

#[cfg(test)]
impl LimitOp {
    pub(crate) fn literal(count: u64, offset: u64) -> LimitOp {
        LimitOp { count: CountSpec::Literal(count), offset: CountSpec::Literal(offset) }
    }
}

impl<'c> Op<'c> for LimitOp {
    /// Makes no columns and reads none.
    fn prune(&mut self, _: &mut Needed) -> Pruned {
        Pruned::Keep
    }

    fn reads(&self, _: &mut Needed) {}

    /// At most `count` rows, after skipping `offset`, when both are literals.
    fn estimate(&self, _: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        let mut out = inputs.first()?.after_filters();
        out.demote_ids();
        if let (CountSpec::Literal(count), CountSpec::Literal(offset)) = (self.count, self.offset) {
            out.keep_at_most(offset, count);
        }
        Some(out)
    }

    /// Its input's, less some rows. The sort just before, if any, only needs
    /// to output the rows read here, if a `TopK` can count them.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = c.input(0).try_clone(c.scoped())?;
        if let (CountSpec::Literal(count), CountSpec::Literal(offset)) = (self.count, self.offset) {
            let read = count.checked_add(offset).and_then(|read| u32::try_from(read).ok());
            if let (Some(sort), Some(read)) = (out.open_sort, read) {
                c.limit_sort(sort, read);
            }
        }
        out.drop_rows();
        out.scan = None;
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)?;
        // A sort which outputs only the rows read here leaves nothing to drop.
        if let (CountSpec::Literal(count), CountSpec::Literal(0)) = (self.count, self.offset)
            && lowering.query_sort_keep().map(u64::from) == Some(count)
        {
            return Ok(());
        }
        let count = BoundCount::lower(lowering, self.count)?;
        let offset = BoundCount::lower(lowering, self.offset)?;
        let limit = Limit { count, offset };
        lowering.add_operator(Step::Operator(DynOperator::new(lowering.env(), limit)?))
    }
}

/// Drops the first `offset` rows, then keeps up to `count` rows, in order, by
/// narrowing each batch's selection: nothing is copied, and no values read.
struct Limit {
    count: BoundCount,
    offset: BoundCount,
}

/// Resolved count/offset, how many rows of the offset are dropped, and how
/// many are kept.
#[derive(Default)]
struct Counted {
    count: u64,
    offset: u64,
    skipped: u64,
    kept: u64,
}

impl Operator for Limit {
    const NAME: &'static str = "Limit";
    type State = Counted;

    fn new_state(&self, _: &mut Context) -> Result<Counted, Error> {
        Ok(Counted::default())
    }

    fn start(&self, context: &mut Context, counted: &mut Counted) -> Result<Progress, Error> {
        counted.count = self.count.read(context, u64::MAX)?;
        counted.offset = self.offset.read(context, 0)?;
        Ok(if counted.count == 0 { Progress::Done } else { Progress::NeedInput })
    }

    #[expect(clippy::cast_possible_truncation, reason = "at most a batch's rows")]
    fn execute(
        &self,
        context: &mut Context,
        counted: &mut Counted,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        let size = u64::from(input.selection().len());
        let skip = (counted.offset - counted.skipped).min(size);
        counted.skipped += skip;
        let keep = (size - skip).min(counted.count - counted.kept);
        counted.kept += keep;
        if keep != size && matches!(input.selection().kept(), Kept::Prefix) {
            // The rows kept are a run of the batch's, so its columns are cut
            // to them: a lazy one then loads only those.
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
            let (skip, keep) = (skip as u32, keep as u32);
            output.reset(keep);
            for c in 0..input.column_count() {
                output.push_column(context.env(), input.column(c).slice(skip, keep))?;
            }
        } else {
            output.copy_from(context.env(), input)?;
            if keep != size {
                output.selection_mut().keep_range(skip as u32, keep as u32);
            }
        }
        Ok(if counted.kept == counted.count { Progress::Done } else { Progress::NeedInput })
    }

    fn finish(
        &self,
        _: &mut Context,
        _: &mut Counted,
        _: &mut RowBatch,
    ) -> Result<Progress, Error> {
        Ok(Progress::Done)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::cell::Cell;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::{ColumnView, DataType};
    use crate::containers::SmallVec;
    use crate::env::Env;
    use crate::pipeline::Pipeline;
    use crate::selection::Kept;
    use crate::step::{DynSource, Source};

    /// `batches` batches of two rows, counting up from 0, counting in
    /// `pulled` how many were asked for.
    struct Counting<'a> {
        batches: i64,
        pulled: &'a Cell<i64>,
    }

    impl Source for Counting<'_> {
        const NAME: &'static str = "Counting";
        type State = i64;

        fn new_state(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn next(&self, _: &mut Context, i: &mut i64, batch: &mut RowBatch) -> Result<bool, Error> {
            let env = Env::current();
            if *i == self.batches {
                return Ok(false);
            }
            self.pulled.set(self.pulled.get() + 1);
            batch.reset(2);
            let mut values = Buffer::allocate(env, 16).unwrap();
            values.as_mut_slice::<i64>().copy_from_slice(&[2 * *i, 2 * *i + 1]);
            let column = ColumnView::new(
                &mut crate::context::EvalContext::new(env),
                DataType::Int64,
                values,
                None,
            )
            .unwrap();
            assert!(batch.push_column(env, column).is_ok());
            *i += 1;
            Ok(true)
        }
    }

    /// The rows kept, and how many batches the source made, of 5.
    fn limited(count: u64, offset: u64) -> (Vec<i64>, i64) {
        let env = Env::current();
        let pulled = Cell::new(0);
        let source = DynSource::new(env, Counting { batches: 5, pulled: &pulled }).unwrap();
        let mut steps = SmallVec::new(env, 1).unwrap();
        let limit = DynOperator::new(
            env,
            Limit { count: BoundCount::Literal(count), offset: BoundCount::Literal(offset) },
        )
        .unwrap();
        assert!(steps.push(Step::Operator(limit)).is_ok());
        let pipeline = Pipeline::with_dependencies(source, steps, SmallVec::fixed(env, 0).unwrap());
        let query = Env::current();
        let mut execution = pipeline.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        let mut rows = Vec::new();
        while execution.next(&mut batch).unwrap() {
            let values = batch.column(0).int64s();
            match batch.selection().kept() {
                Kept::Prefix => rows.extend_from_slice(&values[..batch.selection().len() as usize]),
                Kept::Select(kept) => rows.extend(kept.iter().map(|&row| values[usize::from(row)])),
                Kept::None => {}
            }
        }
        drop(execution);
        (rows, pulled.get())
    }

    #[test]
    fn keeps_rows_after_an_offset_and_stops_reading() {
        // Rows 1 to 3 are in the first two batches, so no more are read.
        assert_eq!(limited(3, 1), ([1, 2, 3].to_vec(), 2));
        assert_eq!(limited(100, 8), ([8, 9].to_vec(), 5));
        assert_eq!(limited(0, 0), (Vec::new(), 0));
        // Kept rows are a prefix of the batch, or a range after an offset.
        assert_eq!(limited(1, 0), ([0].to_vec(), 1));
        assert_eq!(limited(3, 3), ([3, 4, 5].to_vec(), 3));
    }
}
