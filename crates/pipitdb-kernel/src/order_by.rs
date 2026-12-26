//! `OrderByOp`: its child's rows sorted by keys, as `ORDER BY` does.

use crate::containers::SmallVec;
use crate::erase::{OpHooks, ValueRef};
use crate::error::Error;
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

impl OrderByOp {
    fn give_bound_impl(&mut self, slot: u32, bounded: Bounded<'_>) -> Option<(u32, ColumnId)> {
        let first = self.keys.first()?.column;
        bounded(first).then(|| {
            self.publish = Some(slot);
            (0, first)
        })
    }

    fn needs_impl(&self) -> InputNeeds<'_> {
        let arranged =
            Some(Arranged { grouped_by: &[], sorted_by: &self.keys, publish: self.publish });
        InputNeeds { arranged, ..InputNeeds::NONE }
    }
}

impl<'c> Op<'c> for OrderByOp {
    /// A condition can be applied before the sort: sorting doesn't change
    /// which rows pass.
    const MOVES_CONDITION: Option<for<'v> fn(ValueRef<'v, Self>, ColumnId) -> Option<u32>> =
        Some(|_, _| Some(0));

    const HOOKS: Option<&'c OpHooks<'c, Self>> = Some(&OpHooks {
        give_bound: Some(|mut op, _, slot, bounded| op.give_bound_impl(slot, bounded)),
        needs: Some(|op, _| ValueRef::get(op).needs_impl()),
        ..OpHooks::EMPTY
    });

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
