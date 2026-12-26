//! `OrderByOp`: its child's rows sorted by keys, as `ORDER BY` does.

use crate::containers::SmallVec;
use crate::error::Error;
use crate::expression::Exprs;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Arranged, DeriveContext, InputNeeds, OutputProperties};
use crate::plan::{Bounded, ColumnId, Op, PlanNode, Scope, SortKey};

/// Outputs its child's rows, with the same columns, sorted stably by `keys`,
/// the first first. It needs its input sorted, which planning does only if
/// it isn't known to be, and only for as many rows as a LIMIT just above
/// reads. It reads every column, so each is made flat before it's held.
pub struct OrderByOp {
    pub keys: SmallVec<SortKey>,
    /// The slot a `TopK` it becomes publishes a `Bound` on its first key in,
    /// if planning gave it one.
    pub publish: Option<u32>,
}

impl<'c> Op<'c> for OrderByOp {
    /// A condition can be applied before the sort: sorting doesn't change
    /// which rows pass.
    fn moves_condition(&self, _: ColumnId) -> Option<u32> {
        Some(0)
    }

    /// Its first key, which a `TopK` it becomes publishes a bound on once
    /// it holds enough rows.
    fn give_bound(
        &mut self,
        _: &Exprs,
        slot: u32,
        bounded: Bounded<'_>,
    ) -> Option<(u32, ColumnId)> {
        let first = self.keys.first()?.column;
        bounded(first).then(|| {
            self.publish = Some(slot);
            (0, first)
        })
    }

    /// Its input's columns.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for key in self.keys.iter() {
            scope.read(0, key.column)?;
        }
        scope.pass(0);
        Ok(())
    }

    /// Makes no columns, and needs its keys.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        for key in self.keys.iter() {
            needed.need(key.column);
        }
        Pruned::Keep
    }

    fn needs(&self, _: u32) -> InputNeeds<'_> {
        let arranged =
            Some(Arranged { grouped_by: &[], sorted_by: &self.keys, publish: self.publish });
        InputNeeds { arranged, ..InputNeeds::NONE }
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
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)
    }
}
