//! A plan's ops' table: what the planner and lowering call each op through.

use super::{Erased, Opaque, TableOf, ValueMut, ValueRef};
use crate::allocator::AllocError;
use crate::column::{DataType, Forms};
use crate::containers::SmallVec;
use crate::env::Env;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::join::JoinOp;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, InputNeeds, OutputProperties};
use crate::plan::{Bounded, ColumnId, Conjuncts, DynOp, FilterOp, Given, Moved, PlanNode, Scope};
use crate::scannable::Summary;

/// An `Op` type's table, for ops that live for `'c`.
#[repr(C)]
pub struct OpTable<'c, V> {
    pub prune: for<'v> fn(ValueMut<'v, V>, &mut Needed) -> Pruned,
    pub reads: for<'v> fn(ValueRef<'v, V>, &mut Needed),
    pub scope: for<'v> fn(ValueRef<'v, V>, &mut Scope<'_>) -> Result<(), Error>,
    pub accepts: for<'v> fn(ValueRef<'v, V>, &Exprs, ColumnId, DataType) -> Forms,
    pub passes_through: for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool,
    pub allow: for<'v> fn(ValueMut<'v, V>, ColumnId, Forms) -> Forms,
    pub give_condition: GiveCondition<V>,
    pub takes_condition: for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool,
    pub take_condition: TakeCondition<V>,
    pub materialize: Materialize<'c, V>,
    pub summary: for<'v> fn(ValueRef<'v, V>, Option<ColumnId>) -> Option<Summary>,
    pub use_summary: for<'v> fn(ValueMut<'v, V>, &Env, &DynOp<'c>) -> Result<bool, AllocError>,
    pub moves_condition: for<'v> fn(ValueRef<'v, V>, ColumnId) -> Option<u32>,
    pub split_below: SplitBelow<'c, V>,
    pub estimate: for<'v> fn(ValueRef<'v, V>, &Exprs, &[Estimate]) -> Option<Estimate>,
    pub choose: for<'v> fn(ValueMut<'v, V>, &Exprs, &[Estimate]),
    pub as_join: for<'v> fn(ValueRef<'v, V>) -> Option<&'v JoinOp>,
    pub as_read_cte: for<'v> fn(ValueRef<'v, V>) -> Option<&'v crate::ops::ReadCteOp>,
    pub defers: for<'v> fn(ValueRef<'v, V>) -> bool,
    pub as_filter: for<'v> fn(ValueRef<'v, V>) -> Option<&'v FilterOp>,
    pub give_bound: GiveBound<V>,
    pub needs: for<'v> fn(ValueRef<'v, V>, u32) -> InputNeeds<'v>,
    pub derive: Derive<'c, V>,
    pub lower: Lower<'c, V>,
}

/// As `Op::give_condition`.
pub type GiveCondition<V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, ColumnId) -> Result<Given, AllocError>;

/// As `Op::give_bound`.
pub type GiveBound<V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, u32, Bounded<'_>) -> Option<(u32, ColumnId)>;

/// As `Op::take_condition`.
pub type TakeCondition<V> = for<'v> fn(
    ValueMut<'v, V>,
    &Exprs,
    Option<&crate::string_pool::StringPool>,
    &Env,
    ColumnId,
    Conjuncts,
) -> Result<(), AllocError>;

/// As `Op::materialize`.
pub type Materialize<'c, V> =
    for<'v> fn(ValueRef<'v, V>, &Env, SmallVec<(ColumnId, Forms)>) -> Result<DynOp<'c>, AllocError>;

/// As `Op::split_below`.
pub type SplitBelow<'c, V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, &DynOp<'c>) -> Result<Moved<'c>, AllocError>;

/// As `Op::derive`.
pub type Derive<'c, V> = for<'v, 'p, 'a> fn(
    ValueRef<'v, V>,
    &mut DeriveContext<'p, 'a, 'c>,
) -> Result<OutputProperties<'p>, LowerError>;

/// As `Op::lower`.
pub type Lower<'c, V> = for<'v, 'a, 'p> fn(
    ValueRef<'v, V>,
    &PlanNode<'c>,
    &mut Lowering<'a, 'p, 'c>,
) -> Result<(), LowerError>;

// SAFETY: the same struct, for `Opaque`.
unsafe impl<'c, V> TableOf<V> for OpTable<'c, V> {
    type Raw = OpTable<'c, Opaque>;
}

impl<'c> Erased<'c, OpTable<'c, Opaque>> {
    #[inline]
    pub(crate) fn prune(&mut self, needed: &mut Needed) -> Pruned {
        (self.table.prune)(self.value_mut(), needed)
    }

    #[inline]
    pub(crate) fn reads(&self, reads: &mut Needed) {
        (self.table.reads)(self.value(), reads);
    }

    #[inline]
    pub(crate) fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        (self.table.scope)(self.value(), scope)
    }

    #[inline]
    pub(crate) fn accepts(&self, exprs: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        (self.table.accepts)(self.value(), exprs, column, data_type)
    }

    #[inline]
    pub(crate) fn passes_through(&self, column: ColumnId) -> bool {
        (self.table.passes_through)(self.value(), column)
    }

    #[inline]
    pub(crate) fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
        (self.table.allow)(self.value_mut(), column, allowed)
    }

    #[inline]
    pub(crate) fn give_condition(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        column: ColumnId,
    ) -> Result<Given, AllocError> {
        (self.table.give_condition)(self.value_mut(), exprs, env, column)
    }

    #[inline]
    pub(crate) fn takes_condition(&self, column: ColumnId) -> bool {
        (self.table.takes_condition)(self.value(), column)
    }

    #[inline]
    pub(crate) fn take_condition(
        &mut self,
        exprs: &Exprs,
        literals: Option<&crate::string_pool::StringPool>,
        env: &Env,
        column: ColumnId,
        condition: Conjuncts,
    ) -> Result<(), AllocError> {
        (self.table.take_condition)(self.value_mut(), exprs, literals, env, column, condition)
    }

    #[inline]
    pub(crate) fn materialize(
        &self,
        env: &Env,
        columns: SmallVec<(ColumnId, Forms)>,
    ) -> Result<DynOp<'c>, AllocError> {
        (self.table.materialize)(self.value(), env, columns)
    }

    #[inline]
    pub fn summary(&self, column: Option<ColumnId>) -> Option<Summary> {
        (self.table.summary)(self.value(), column)
    }

    #[inline]
    pub(crate) fn use_summary(&mut self, env: &Env, child: &DynOp<'c>) -> Result<bool, AllocError> {
        (self.table.use_summary)(self.value_mut(), env, child)
    }

    #[inline]
    pub(crate) fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        (self.table.moves_condition)(self.value(), column)
    }

    #[inline]
    pub(crate) fn split_below(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        below: &DynOp<'c>,
    ) -> Result<Moved<'c>, AllocError> {
        (self.table.split_below)(self.value_mut(), exprs, env, below)
    }

    #[inline]
    /// The op's own estimate, if it gives one.
    pub(crate) fn op_estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        (self.table.estimate)(self.value(), exprs, inputs)
    }

    #[inline]
    pub(crate) fn choose(&mut self, exprs: &Exprs, inputs: &[Estimate]) {
        (self.table.choose)(self.value_mut(), exprs, inputs);
    }

    #[inline]
    pub(crate) fn as_join(&self) -> Option<&JoinOp> {
        (self.table.as_join)(self.value())
    }

    #[inline]
    pub(crate) fn as_read_cte(&self) -> Option<&crate::ops::ReadCteOp> {
        (self.table.as_read_cte)(self.value())
    }

    #[inline]
    pub(crate) fn defers(&self) -> bool {
        (self.table.defers)(self.value())
    }

    #[inline]
    pub(crate) fn as_filter(&self) -> Option<&FilterOp> {
        (self.table.as_filter)(self.value())
    }

    #[inline]
    pub(crate) fn give_bound(
        &mut self,
        exprs: &Exprs,
        slot: u32,
        bounded: Bounded<'_>,
    ) -> Option<(u32, ColumnId)> {
        (self.table.give_bound)(self.value_mut(), exprs, slot, bounded)
    }

    #[inline]
    pub(crate) fn needs(&self, input: u32) -> InputNeeds<'_> {
        (self.table.needs)(self.value(), input)
    }

    #[inline]
    pub(crate) fn derive<'p>(
        &self,
        derive: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        (self.table.derive)(self.value(), derive)
    }

    #[inline]
    pub(crate) fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        (self.table.lower)(self.value(), node, lowering)
    }
}
