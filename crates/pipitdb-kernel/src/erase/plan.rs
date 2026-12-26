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

/// As `OpHooks::accepts`.
pub type Accepts<V> = for<'v> fn(ValueRef<'v, V>, &Exprs, ColumnId, DataType) -> Forms;
/// As `OpHooks::allow`.
pub type Allow<V> = for<'v> fn(ValueMut<'v, V>, ColumnId, Forms) -> Forms;
/// As `OpHooks::summary`.
pub type OpSummary<V> = for<'v> fn(ValueRef<'v, V>, Option<ColumnId>) -> Option<Summary>;
/// As `OpHooks::use_summary`.
pub type UseSummary<'c, V> =
    for<'v> fn(ValueMut<'v, V>, &Env, &DynOp<'c>) -> Result<bool, AllocError>;
/// As `OpHooks::choose`.
pub type Choose<V> = for<'v> fn(ValueMut<'v, V>, &Exprs, &[Estimate]);
/// As `OpHooks::as_join`.
pub type AsJoin<V> = for<'v> fn(ValueRef<'v, V>) -> Option<&'v JoinOp>;
/// As `OpHooks::as_filter`.
pub type AsFilter<V> = for<'v> fn(ValueRef<'v, V>) -> Option<&'v FilterOp>;
/// As `OpTable::moves_condition`.
pub type MovesCondition<V> = for<'v> fn(ValueRef<'v, V>, ColumnId) -> Option<u32>;

/// Optional optimizer and planning hooks for an `Op` type.
#[repr(C)]
pub struct OpHooks<'c, V> {
    pub accepts: Option<Accepts<V>>,
    pub passes_through: Option<for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool>,
    pub allow: Option<Allow<V>>,
    pub give_condition: Option<GiveCondition<V>>,
    pub takes_condition: Option<for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool>,
    pub take_condition: Option<TakeCondition<V>>,
    pub materialize: Option<Materialize<'c, V>>,
    pub summary: Option<OpSummary<V>>,
    pub use_summary: Option<UseSummary<'c, V>>,
    pub split_below: Option<SplitBelow<'c, V>>,
    pub choose: Option<Choose<V>>,
    pub as_join: Option<AsJoin<V>>,
    pub defers: Option<for<'v> fn(ValueRef<'v, V>) -> bool>,
    pub as_filter: Option<AsFilter<V>>,
    pub give_bound: Option<GiveBound<V>>,
    pub needs: Option<for<'v> fn(ValueRef<'v, V>, u32) -> InputNeeds<'v>>,
}

impl<V> OpHooks<'_, V> {
    /// No optional hooks: every hook uses its default behavior.
    pub const EMPTY: Self = OpHooks {
        accepts: None,
        passes_through: None,
        allow: None,
        give_condition: None,
        takes_condition: None,
        take_condition: None,
        materialize: None,
        summary: None,
        use_summary: None,
        split_below: None,
        choose: None,
        as_join: None,
        defers: None,
        as_filter: None,
        give_bound: None,
        needs: None,
    };
}

/// An `Op` type's table, for ops that live for `'c`.
#[repr(C)]
pub struct OpTable<'c, V> {
    pub prune: for<'v> fn(ValueMut<'v, V>, &mut Needed) -> Pruned,
    pub reads: for<'v> fn(ValueRef<'v, V>, &mut Needed),
    pub scope: for<'v> fn(ValueRef<'v, V>, &mut Scope<'_>) -> Result<(), Error>,
    pub moves_condition: Option<MovesCondition<V>>,
    pub estimate: for<'v> fn(ValueRef<'v, V>, &Exprs, &[Estimate]) -> Option<Estimate>,
    pub derive: Derive<'c, V>,
    pub lower: Lower<'c, V>,
    pub hooks: Option<&'c OpHooks<'c, V>>,
}

/// As `Op::give_condition`.
pub type GiveCondition<V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, ColumnId) -> Result<Given, AllocError>;

/// As `Op::give_bound`.
pub type GiveBound<V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, u32, Bounded<'_>) -> Option<(u32, ColumnId)>;

/// As `Op::take_condition`.
pub type TakeCondition<V> =
    for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, ColumnId, Conjuncts) -> Result<(), AllocError>;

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

    #[inline(never)]
    pub(crate) fn accepts(&self, exprs: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        match self.table.hooks.and_then(|h| h.accepts) {
            Some(f) => f(self.value(), exprs, column, data_type),
            None => Forms::FLAT,
        }
    }

    #[inline(never)]
    pub(crate) fn passes_through(&self, column: ColumnId) -> bool {
        match self.table.hooks.and_then(|h| h.passes_through) {
            Some(f) => f(self.value(), column),
            None => true,
        }
    }

    pub(crate) fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
        match self.table.hooks.and_then(|h| h.allow) {
            Some(f) => f(self.value_mut(), column, allowed),
            None => Forms::FLAT,
        }
    }

    pub(crate) fn give_condition(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        column: ColumnId,
    ) -> Result<Given, AllocError> {
        match self.table.hooks.and_then(|h| h.give_condition) {
            Some(f) => f(self.value_mut(), exprs, env, column),
            None => Ok(Given::Stop),
        }
    }

    #[inline(never)]
    pub(crate) fn takes_condition(&self, column: ColumnId) -> bool {
        match self.table.hooks.and_then(|h| h.takes_condition) {
            Some(f) => f(self.value(), column),
            None => false,
        }
    }

    pub(crate) fn take_condition(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        column: ColumnId,
        condition: Conjuncts,
    ) -> Result<(), AllocError> {
        match self.table.hooks.and_then(|h| h.take_condition) {
            Some(f) => f(self.value_mut(), exprs, env, column, condition),
            None => failed!(),
        }
    }

    pub(crate) fn materialize(
        &self,
        env: &Env,
        columns: SmallVec<(ColumnId, Forms)>,
    ) -> Result<DynOp<'c>, AllocError> {
        match self.table.hooks.and_then(|h| h.materialize) {
            Some(f) => f(self.value(), env, columns),
            None => failed!(),
        }
    }

    pub fn summary(&self, column: Option<ColumnId>) -> Option<Summary> {
        self.table.hooks?.summary?(self.value(), column)
    }

    pub(crate) fn use_summary(&mut self, env: &Env, child: &DynOp<'c>) -> Result<bool, AllocError> {
        match self.table.hooks.and_then(|h| h.use_summary) {
            Some(f) => f(self.value_mut(), env, child),
            None => Ok(false),
        }
    }

    #[inline(never)]
    pub(crate) fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        self.table.moves_condition?(self.value(), column)
    }

    pub(crate) fn split_below(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        below: &DynOp<'c>,
    ) -> Result<Moved<'c>, AllocError> {
        match self.table.hooks.and_then(|h| h.split_below) {
            Some(f) => f(self.value_mut(), exprs, env, below),
            None => Ok(Moved::none()),
        }
    }

    /// The op's own estimate, if it gives one.
    pub(crate) fn op_estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        (self.table.estimate)(self.value(), exprs, inputs)
    }

    pub(crate) fn choose(&mut self, exprs: &Exprs, inputs: &[Estimate]) {
        if let Some(f) = self.table.hooks.and_then(|h| h.choose) {
            f(self.value_mut(), exprs, inputs);
        }
    }

    #[inline(never)]
    pub(crate) fn as_join(&self) -> Option<&JoinOp> {
        self.table.hooks?.as_join?(self.value())
    }

    pub(crate) fn defers(&self) -> bool {
        match self.table.hooks.and_then(|h| h.defers) {
            Some(f) => f(self.value()),
            None => false,
        }
    }

    #[inline(never)]
    pub(crate) fn as_filter(&self) -> Option<&FilterOp> {
        self.table.hooks?.as_filter?(self.value())
    }

    pub(crate) fn give_bound(
        &mut self,
        exprs: &Exprs,
        slot: u32,
        bounded: Bounded<'_>,
    ) -> Option<(u32, ColumnId)> {
        self.table.hooks?.give_bound?(self.value_mut(), exprs, slot, bounded)
    }

    pub(crate) fn needs(&self, input: u32) -> InputNeeds<'_> {
        match self.table.hooks.and_then(|h| h.needs) {
            Some(f) => f(self.value(), input),
            None => InputNeeds::NONE,
        }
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
