//! `optimize`: passes that make a `LogicalPlan` cheaper to run without
//! changing its rows. Each op takes part through `Op`, so an extension's ops
//! are optimized too.

use crate::allocator::AllocError;
use crate::column::DataType;
use crate::column::Forms;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::expression::{Expr, ExprOp, ExprStep};
use crate::join_planner::plan_regions;
use crate::plan::{Children, ColumnId, Given, LogicalPlan, PLAN_NODES_MAX, PlanNode, PlanNodeId};
use crate::plan::{DynOp, FilterOp};
use crate::scoped_allocator::ScopedAllocator;
use crate::statement::PARAMS_MAX;

/// Runs every pass over `plan`, with scratch memory from `scoped`.
pub fn optimize(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    prune_columns(scoped, plan)?;
    answer_from_summaries(scoped, env, plan)?;
    crate::constraints::simplify_filters(env, plan)?;
    place_filters(scoped, env, plan)?;
    push_down_conditions(scoped, env, plan)?;
    // Runs after pushdown, which can make scans skip rows, and before
    // forms, which depend on what is chosen here. Joins planned in a new
    // order choose again, and keep only the columns needed.
    let estimates = choose_by_estimates(scoped, plan)?;
    if plan_regions(scoped, env, plan, estimates)? {
        remove_unreachable_nodes(scoped, plan)?;
        place_filters(scoped, env, plan)?;
        prune_columns(scoped, plan)?;
        choose_by_estimates(scoped, plan)?;
    }
    // After joins choose their build sides, which publish their bounds.
    give_bounds(env, plan)?;
    choose_forms(scoped, env, plan)
}

/// The columns something later in a plan uses, by id.
pub struct Needed<'e> {
    /// Whether each column, by id, is used.
    columns: &'e mut [bool],
    /// The plan's expressions, which ops' columns are read in.
    exprs: &'e Exprs,
}

impl<'e> Needed<'e> {
    /// None of `count` columns, of a plan whose expressions are `exprs`.
    pub(crate) fn none(
        scoped: &'e ScopedAllocator<'_>,
        count: usize,
        exprs: &'e Exprs,
    ) -> Result<Needed<'e>, AllocError> {
        let columns = scoped.slice_fill(count, false)?;
        Ok(Needed { columns, exprs })
    }

    /// The plan's expressions.
    pub fn exprs(&self) -> &'e Exprs {
        self.exprs
    }

    pub fn is_needed(&self, column: ColumnId) -> bool {
        *at!(self.columns, column as usize)
    }

    /// Marks `column` as used, such as by an op that reads it.
    pub fn need(&mut self, column: ColumnId) {
        *at_mut!(self.columns, column as usize) = true;
    }

    /// Marks every column as used, for an op that can't say what it reads.
    pub fn need_all(&mut self) {
        self.columns.fill(true);
    }
}

/// What a node becomes once pruned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pruned {
    /// It stays.
    Keep,
    /// Its work isn't needed: its `n`th child takes its place.
    Child(u32),
}

/// Drops columns that nothing in the plan uses, so sources read less and ops
/// skip work nobody reads, as Perfetto's `PruneColumns`. From the output down,
/// each op drops what it makes that isn't needed, and marks what it reads.
#[inline(never)]
pub fn prune_columns(
    scoped: &ScopedAllocator<'_>,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    let mut needed = Needed::none(scoped, plan.columns.len(), &plan.exprs)?;
    for column in plan.output.iter() {
        needed.need(column.column.0);
    }
    // Nodes left to prune, and where each is referred to from: its parent's
    // children, or the root if `None`.
    let pending = SmallVec::new_in(scoped, PLAN_NODES_MAX)?;
    pending.push((plan.root, None::<(PlanNodeId, usize)>))?;
    while let Some((mut id, from)) = pending.pop() {
        loop {
            let node = at_mut!(plan.nodes, id as usize);
            match node.op.prune(&mut needed) {
                Pruned::Keep => break,
                Pruned::Child(child) => id = *at!(node.children, child as usize),
            }
        }
        match from {
            None => plan.root = id,
            Some((parent, slot)) => {
                *at_mut!(at_mut!(plan.nodes, parent as usize).children, slot) = id;
            }
        }
        // Last first, so children are pruned first to last, as Perfetto does.
        for (slot, &child) in at!(plan.nodes, id as usize).children.iter().enumerate().rev() {
            pending.push((child, Some((id, slot))))?;
        }
    }
    remove_unreachable_nodes(scoped, plan)?;
    Ok(())
}

/// Removes the nodes pruning or answering left unread, so nothing after it
/// can reach them, and orders the rest so inputs come before what reads
/// them: a pass may rebuild part of a plan in another order.
fn remove_unreachable_nodes(
    scoped: &ScopedAllocator<'_>,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    // Each node's new id: the order a walk from the root finishes them, then
    // the unreachable ones'.
    let count = plan.nodes.len();
    let new_ids = scoped.slice_fill(count, PlanNodeId::MAX)?;
    // Nodes to visit, and, with `DONE`, to number once their children are.
    let pending = SmallVec::new_in(scoped, 2 * PLAN_NODES_MAX)?;
    pending.push(plan.root)?;
    let mut kept = 0;
    while let Some(next) = pending.pop() {
        let id = next & !DONE;
        let new_id = at_mut!(new_ids, id as usize);
        if *new_id != PlanNodeId::MAX {
            continue;
        }
        if next & DONE != 0 {
            *new_id = kept;
            kept += 1;
            continue;
        }
        pending.push(id | DONE)?;
        for &child in at!(plan.nodes, id as usize).children.iter() {
            pending.push(child)?;
        }
    }
    let unreachable = new_ids.iter_mut();
    for (id, next) in unreachable.filter(|id| **id == PlanNodeId::MAX).zip(kept..) {
        *id = next;
    }
    for node in plan.nodes.iter_mut() {
        for child in node.children.iter_mut() {
            *child = *at!(new_ids, *child as usize);
        }
    }
    plan.root = *at!(new_ids, plan.root as usize);
    // Moves each node to its new id along the cycles of the order.
    for i in 0..plan.nodes.len() {
        while *at!(new_ids, i) as usize != i {
            let to = *at!(new_ids, i) as usize;
            plan.nodes.swap(i, to);
            new_ids.swap(i, to);
        }
    }
    while plan.nodes.len() > kept as usize {
        plan.nodes.pop();
    }
    Ok(())
}

/// Marks a node to visit as having its children visited.
const DONE: PlanNodeId = 1 << 31;

const _: () = assert!(PLAN_NODES_MAX < DONE as usize);

/// Has each op that can make its rows from what its one child knows of its
/// own without reading them, such as an aggregate from a file's statistics,
/// do so. The child is then left unread, and removed.
pub fn answer_from_summaries(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    for id in 0..plan.nodes.len() {
        // Children are added before their parents.
        let Some((below, rest)) = plan.nodes.split_at_mut_checked(id) else { failed!() };
        let node = at_mut!(rest, 0);
        let &[child] = &node.children[..] else { continue };
        if node.op.use_summary(env, &at!(below, child as usize).op)? {
            node.children = Children::new();
        }
    }
    remove_unreachable_nodes(scoped, plan)?;
    Ok(())
}

/// Moves each filter's conditions as far down the plan as possible, so rows
/// are dropped before work is done on them. For each condition, the op below
/// the filter says which of its inputs, if any, it can go to
/// (`Op::moves_condition`), and the condition becomes a filter on that input.
/// This repeats until nothing moves. A filter left with no conditions is
/// removed.
#[inline(never)]
pub fn place_filters(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    // Filters only move down, so this ends.
    while move_one_filter(env, plan)? {}
    remove_unreachable_nodes(scoped, plan)?;
    Ok(())
}

/// Asks each op whether it publishes a `Bound`, as it runs, on a column of
/// an input, giving each that does a slot of its own, and gives the scan
/// that makes the column, if a condition on it reaches one, a `Bounded`
/// conjunct on it: the scan skips row groups by it, and a filter above the
/// filters on the scan drops rows by it once it's published.
fn give_bounds(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
    let (mut slot, mut id) = (plan.param_slots() as u32, 0);
    while id < plan.nodes.len() && (slot as usize) + 2 <= PARAMS_MAX {
        // A bound is of numbers, or doubles' keys, stored in two scalar slots.
        let (columns, exprs) = (&plan.columns, &plan.exprs);
        let bounded =
            |column: ColumnId| at!(columns, column as usize).data_type != DataType::String;
        let given = at_mut!(plan.nodes, id).op.give_bound(exprs, slot, &bounded);
        if let Some((input, column)) = given {
            let data_type = at!(plan.columns, column as usize).data_type;
            let mut read = ExprStep::new(ExprOp::Column, column, 0, 0);
            read.data_type = data_type;
            let bound = plan.exprs.add(&[read, ExprStep::new(ExprOp::Bounded, 0, slot, 0)])?;
            #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
            let node = id as PlanNodeId;
            // A filter added below moves this node up one.
            id += usize::from(give_to_scan(env, plan, (node, input), column, bound)?);
            slot += 2;
        }
        id += 1;
    }
    plan.set_param_slots(slot);
    Ok(())
}

/// Gives `condition`, a conjunct on `column`, to the scan below input `input`
/// of node `above` that makes the column, if it reaches one: past each op a
/// condition on it moves below, and filters. If the scan can leave columns
/// unread, a filter of it is added above the filters on the scan, so rows
/// they drop aren't tested, and those it drops aren't read. Returns whether
/// one is.
fn give_to_scan(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    (mut above, mut input): (PlanNodeId, u32),
    column: ColumnId,
    condition: Expr,
) -> Result<bool, AllocError> {
    let mut id = *at!(at!(plan.nodes, above as usize).children, input as usize);
    loop {
        let node = at_mut!(plan.nodes, id as usize);
        if node.op.takes_condition(column) {
            let mut conjuncts = SmallVec::fixed(env, 1)?;
            conjuncts.push(condition)?;
            node.op.take_condition(&plan.exprs, env, column, conjuncts)?;
            if !node.op.defers() {
                return Ok(false);
            }
            let top = *at!(at!(plan.nodes, above as usize).children, input as usize);
            // Bounds on one scan share one filter, so its rows are loaded once.
            let shared = at!(plan.nodes, top as usize).op.as_filter();
            if let Some(filter) = shared.filter(|filter| filter.only_bounds(&plan.exprs)) {
                let mut conjuncts = SmallVec::fixed(env, filter.conjuncts.len() + 1)?;
                conjuncts.extend_from_slice(&filter.conjuncts)?;
                conjuncts.push(condition)?;
                at_mut!(plan.nodes, top as usize).op = DynOp::new(env, FilterOp { conjuncts })?;
                return Ok(false);
            }
            let mut conjuncts = SmallVec::fixed(env, 1)?;
            conjuncts.push(condition)?;
            let filter = DynOp::new(env, FilterOp { conjuncts })?;
            let children = Children::from_slice(&[top])?;
            insert_node(plan, above, PlanNode { op: filter, children })?;
            *at_mut!(at_mut!(plan.nodes, above as usize + 1).children, input as usize) = above;
            return Ok(true);
        }
        let below = if node.op.as_filter().is_some() {
            Some(0)
        } else {
            (above, input) = (id, 0);
            node.op.moves_condition(column)
        };
        let Some(next) = below else { return Ok(false) };
        if node.op.as_filter().is_none() {
            input = next;
        }
        id = *at!(node.children, next as usize);
    }
}

/// Moves the conditions of the first filter that can move any. Returns
/// whether one did.
fn move_one_filter(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<bool, AllocError> {
    for id in 0..plan.nodes.len() {
        let &[child] = &at!(plan.nodes, id).children[..] else { continue };
        // Children are added before their parents.
        let Some((below, rest)) = plan.nodes.split_at_mut_checked(id) else { failed!() };
        let below = &at!(below, child as usize).op;
        let moved = at_mut!(rest, 0).op.split_below(&plan.exprs, env, below)?;
        if moved.filters.iter().all(Option::is_none) {
            continue;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let mut filter = id as PlanNodeId;
        let mut under = child;
        for (input, op) in moved.filters.into_iter().enumerate() {
            let Some(op) = op else { continue };
            let grandchild = *at!(at!(plan.nodes, under as usize).children, input);
            let children = Children::from_slice(&[grandchild])?;
            // Inserted just before the op it goes under, so every node still
            // comes after its inputs.
            insert_node(plan, under, PlanNode { op, children })?;
            *at_mut!(at_mut!(plan.nodes, under as usize + 1).children, input) = under;
            (under, filter) = (under + 1, filter + 1);
        }
        if moved.emptied {
            bypass(plan, filter, under);
            // Detached, so nothing reaches it and it isn't moved again.
            at_mut!(plan.nodes, filter as usize).children = Children::new();
        }
        return Ok(true);
    }
    Ok(false)
}

/// Makes every node that reads node `id` read `child` instead, leaving `id`
/// unreachable.
fn bypass(plan: &mut LogicalPlan<'_>, id: PlanNodeId, child: PlanNodeId) {
    for node in plan.nodes.iter_mut() {
        for c in node.children.iter_mut() {
            if *c == id {
                *c = child;
            }
        }
    }
    if plan.root == id {
        plan.root = child;
    }
}

/// Works out each node's estimate from its children's, from the scans up,
/// and lets each op make the choices that depend on them, such as which
/// side of a join to build. Returns the estimates.
pub fn choose_by_estimates<'p>(
    scoped: &'p ScopedAllocator<'_>,
    plan: &mut LogicalPlan<'_>,
) -> Result<&'p [Estimate], AllocError> {
    let estimates = SmallVec::fixed_in(scoped, plan.nodes.len())?;
    let inputs = SmallVec::new_in(scoped, PLAN_NODES_MAX)?;
    let exprs = &plan.exprs;
    for node in plan.nodes.iter_mut() {
        inputs.retain(|_| false);
        for &child in node.children.iter() {
            // Children are added before their parents.
            inputs.push(*at!(estimates, child as usize))?;
        }
        node.op.choose(exprs, inputs);
        estimates.push(node.op.estimate(exprs, inputs))?;
    }
    Ok(estimates)
}

/// Each node's parent, and which of its children it is; `None` for the
/// root.
#[inline(never)]
fn parents<'p>(
    scoped: &'p ScopedAllocator<'_>,
    plan: &LogicalPlan<'_>,
) -> Result<&'p [Option<(PlanNodeId, usize)>], AllocError> {
    let parents = scoped.slice_fill(plan.nodes.len(), None)?;
    for (id, node) in (0..).zip(plan.nodes.iter()) {
        for (slot, &child) in node.children.iter().enumerate() {
            *at_mut!(parents, child as usize) = Some((id, slot));
        }
    }
    Ok(parents)
}

/// Pushes conditions down: for each column a node makes and takes
/// conditions on, copies of the parts of filters' predicates above it that
/// read only that column, up to the first op that passes on other rows, so
/// it can skip rows failing them. The filters still test every row.
pub fn push_down_conditions(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    let parents = parents(scoped, plan)?;
    for maker in 0..plan.nodes.len() {
        for column in (0..).take(plan.columns.len()) {
            if !at!(plan.nodes, maker).op.takes_condition(column) {
                continue;
            }
            let mut at = *at!(parents, maker);
            while let Some((parent, _)) = at {
                let parent_op = &mut at_mut!(plan.nodes, parent as usize).op;
                let given = parent_op.give_condition(&plan.exprs, env, column)?;
                let Given::Passed(condition) = given else { break };
                if let Some(condition) = condition {
                    let maker = &mut at_mut!(plan.nodes, maker).op;
                    maker.take_condition(&plan.exprs, env, column, condition)?;
                }
                at = *at!(parents, parent as usize);
            }
        }
    }
    Ok(())
}

/// Where a lazy column is loaded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Load {
    /// Just below the node with this id, from its child in this slot.
    Below(PlanNodeId, usize),
    /// Above the root, for the plan's output.
    AtRoot,
    /// Nowhere: nothing reads it.
    Never,
}

/// Walks up from `maker`, the node with that id, until an op doesn't pass
/// `column` through. Returns where `column` is first read: below a node,
/// above the root, or nowhere; whether that's higher than `maker`'s parent;
/// and the forms accepted by every op on the way that reads it.
fn first_read(
    plan: &LogicalPlan<'_>,
    parents: &[Option<(PlanNodeId, usize)>],
    reads: &[Needed<'_>],
    output: &Needed<'_>,
    maker: usize,
    column: ColumnId,
) -> (Load, bool, Forms) {
    let (exprs, nodes) = (&plan.exprs, &plan.nodes);
    let data_type = at!(plan.columns, column as usize).data_type;
    let (mut at, mut above_parent) = (*at!(parents, maker), false);
    let (mut first, mut accepted) = (None, ANY_FORM);
    while let Some((parent, slot)) = at {
        let op = &at!(nodes, parent as usize).op;
        if at!(reads, parent as usize).is_needed(column) {
            accepted = accepted & op.accepts(exprs, column, data_type);
            first.get_or_insert((Load::Below(parent, slot), above_parent));
        }
        if !op.passes_through(column) {
            return match first {
                Some((load, above_parent)) => (load, above_parent, accepted),
                None => (Load::Never, above_parent, Forms::FLAT),
            };
        }
        (at, above_parent) = (*at!(parents, parent as usize), true);
    }
    if output.is_needed(column) {
        accepted = accepted & OUTPUT_FORMS;
        first.get_or_insert((Load::AtRoot, above_parent));
    }
    match first {
        Some((load, above_parent)) => (load, above_parent, accepted),
        None => (Load::Never, above_parent, Forms::FLAT),
    }
}

/// The forms the plan's output columns may come in: whoever takes the
/// output can make them flat.
const OUTPUT_FORMS: Forms = Forms::FLAT.union(Forms::CONSTANT).union(Forms::DICTIONARY);

/// Every form, which what reads a column narrows.
const ANY_FORM: Forms = OUTPUT_FORMS.union(Forms::LAZY).union(Forms::SEQUENCE);

/// Chooses the forms each column is made in: any form every op that reads it
/// accepts. A column read later than it's made may be lazy, loaded just below
/// the first op that reads it unless that op accepts it lazy, so its values
/// are read only for the rows left then. Each op takes part through `Op`.
pub fn choose_forms(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    let (nodes, columns) = (plan.nodes.len(), plan.columns.len());
    let parents = parents(scoped, plan)?;
    let reads = SmallVec::fixed_in(scoped, nodes)?;
    for node in plan.nodes.iter() {
        let mut read = Needed::none(scoped, columns, &plan.exprs)?;
        node.op.reads(&mut read);
        reads.push(read)?;
    }
    let mut output = Needed::none(scoped, columns, &plan.exprs)?;
    for column in plan.output.iter() {
        output.need(column.column.0);
    }
    // Each column made lazy: what made it, and where it's loaded.
    let lazy = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
    for maker in 0..nodes {
        for column in (0..).take(columns) {
            let (load, above_parent, accepted) =
                first_read(plan, parents, reads, &output, maker, column);
            // A column nothing reads may be lazy too, and isn't loaded.
            let worth = above_parent || load == Load::Never;
            let allowed = if worth { accepted | Forms::LAZY } else { accepted };
            let made = at_mut!(plan.nodes, maker).op.allow(column, allowed);
            if made.contains(Forms::LAZY) && !accepted.contains(Forms::LAZY) && load != Load::Never
            {
                lazy.push((maker, load, column, accepted))?;
            }
        }
    }
    // One op loads the columns one node made lazy that are loaded at one
    // place. Consumed entries are marked `Load::Never`, which never appears
    // in `lazy`.
    for i in 0..lazy.len() {
        let (maker, load, ..) = *at!(lazy, i);
        if load == Load::Never {
            continue;
        }
        let mut loaded = SmallVec::new(env, SMALL_VEC_MAX)?;
        for entry in at_mut!(lazy, i..) {
            if (entry.0, entry.1) == (maker, load) {
                entry.1 = Load::Never;
                loaded.push((entry.2, entry.3))?;
            }
        }
        let op = at!(plan.nodes, maker).op.materialize(env, loaded)?;
        let below = match load {
            Load::Below(parent, slot) => *at!(at!(plan.nodes, parent as usize).children, slot),
            Load::AtRoot | Load::Never => plan.root,
        };
        let children = Children::from_slice(&[below])?;
        // Just before what reads it, so inputs still come before their readers.
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = match load {
            Load::Below(parent, _) => parent,
            Load::AtRoot | Load::Never => plan.nodes.len() as PlanNodeId,
        };
        insert_node(plan, id, PlanNode { op, children })?;
        for (maker, load, ..) in lazy.iter_mut() {
            *maker += usize::from(*maker >= id as usize);
            if let Load::Below(parent, _) = load {
                *parent += PlanNodeId::from(*parent >= id);
            }
        }
        match load {
            Load::Below(parent, slot) => {
                *at_mut!(at_mut!(plan.nodes, parent as usize + 1).children, slot) = id;
            }
            Load::AtRoot | Load::Never => plan.root = id,
        }
    }
    Ok(())
}

/// Adds `node` to `plan` as node `id`, moving the nodes from `id` on up one.
#[inline(never)]
fn insert_node<'c>(
    plan: &mut LogicalPlan<'c>,
    id: PlanNodeId,
    node: PlanNode<'c>,
) -> Result<(), AllocError> {
    plan.nodes.push(node)?;
    at_mut!(plan.nodes, id as usize..).rotate_right(1);
    let moved = |node: PlanNodeId| if node >= id { node + 1 } else { node };
    for (at, node) in plan.nodes.iter_mut().enumerate() {
        if at != id as usize {
            for child in node.children.iter_mut() {
                *child = moved(*child);
            }
        }
    }
    plan.root = moved(plan.root);
    Ok(())
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    use crate::column::DataType;
    use crate::expression::{Expr, ExprOp, ExprStep};
    use crate::lower::{LowerError, Lowering};
    use crate::output_properties::{DeriveContext, OutputProperties};
    use crate::plan::{DynOp, Given, LogicalPlan, Op, PlanNode};

    /// Makes column 0, and records the forms it's allowed in.
    struct Maker<'a>(&'a Cell<Forms>);

    /// Reads column 0 in the forms `accepts`, and passes it through if
    /// `passes_through`.
    struct Reader {
        accepts: Forms,
        passes_through: bool,
    }

    impl<'c> Op<'c> for Maker<'c> {
        const HOOKS: Option<&'c crate::erase::OpHooks<'c, Self>> = Some(&crate::erase::OpHooks {
            allow: Some(|op, column, allowed| {
                if column == 0 {
                    op.0.set(allowed);
                }
                Forms::FLAT
            }),
            ..crate::erase::OpHooks::EMPTY
        });

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Reader {
        const HOOKS: Option<&'c crate::erase::OpHooks<'c, Self>> = Some(&crate::erase::OpHooks {
            accepts: Some(|op, _, _, _| op.accepts),
            passes_through: Some(|op, _| op.passes_through),
            ..crate::erase::OpHooks::EMPTY
        });

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    /// Plans a maker, then a reader that takes `accepts`, then one that
    /// only takes flat columns, and returns the forms the maker is allowed.
    fn allowed(accepts: Forms, passes_through: bool) -> Forms {
        let env = Env::current();
        let allowed = Cell::new(Forms::FLAT);
        let mut plan = LogicalPlan::new(env).unwrap();
        let column = plan.add_column("a", DataType::String, true).unwrap();
        let mut node = plan.add_node(DynOp::new(env, Maker(&allowed)).unwrap(), &[]).unwrap();
        let readers = [
            Reader { accepts, passes_through },
            Reader { accepts: Forms::FLAT, passes_through: true },
        ];
        for reader in readers {
            let children = [node];
            node = plan.add_node(DynOp::new(env, reader).unwrap(), &children).unwrap();
        }
        assert!(plan.output.push(column).is_ok());
        let scoped = ScopedAllocator::new(env);
        choose_forms(&scoped, env, &mut plan).unwrap();
        allowed.get()
    }

    #[test]
    fn forms_ignore_readers_above_an_op_that_does_not_pass_the_column_through() {
        let dictionaries = Forms::FLAT | Forms::DICTIONARY;
        assert!(allowed(dictionaries, false).contains(Forms::DICTIONARY));
        assert!(!allowed(dictionaries, true).contains(Forms::DICTIONARY));
    }

    #[test]
    fn forms_are_any_their_readers_take() {
        let sequences = Forms::FLAT | Forms::SEQUENCE;
        assert!(allowed(sequences, false).contains(Forms::SEQUENCE));
        // The output is never a sequence.
        assert!(!allowed(sequences, true).contains(Forms::SEQUENCE));
    }

    /// Takes conditions on column 0, and records that it took one.
    struct Taker<'a>(&'a Cell<bool>);

    /// Gives the ops below it its condition, `IS NULL` on column 0.
    struct Giver(Expr);

    /// Records, when it chooses, whether `taken` was set by then.
    struct Chooser<'a> {
        taken: &'a Cell<bool>,
        seen: &'a Cell<Option<bool>>,
    }

    impl<'c> Op<'c> for Taker<'c> {
        const HOOKS: Option<&'c crate::erase::OpHooks<'c, Self>> = Some(&crate::erase::OpHooks {
            takes_condition: Some(|_, column| column == 0),
            take_condition: Some(|op, _, _, _, _| {
                op.0.set(true);
                Ok(())
            }),
            ..crate::erase::OpHooks::EMPTY
        });

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Giver {
        const HOOKS: Option<&'c crate::erase::OpHooks<'c, Self>> = Some(&crate::erase::OpHooks {
            give_condition: Some(|op, _, env, _| {
                Ok(Given::Passed(Some(SmallVec::fixed_from(env, [op.0].into_iter())?)))
            }),
            ..crate::erase::OpHooks::EMPTY
        });

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Chooser<'c> {
        const HOOKS: Option<&'c crate::erase::OpHooks<'c, Self>> = Some(&crate::erase::OpHooks {
            choose: Some(|op, _, _| op.seen.set(Some(op.taken.get()))),
            ..crate::erase::OpHooks::EMPTY
        });

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    #[test]
    fn orders_reachable_nodes_inputs_first() {
        // Node 1 reads node 3, after it, and nothing reads nodes 0 and 2.
        let mut plan = LogicalPlan::new(Env::current()).unwrap();
        let reader = || {
            DynOp::new(Env::current(), Reader { accepts: Forms::FLAT, passes_through: true })
                .unwrap()
        };
        for children in [&[][..], &[0], &[], &[]] {
            plan.add_node(reader(), children).unwrap();
        }
        at_mut!(plan.nodes, 1).children = Children::from_slice(&[3]).unwrap();
        plan.root = 1;
        let scoped = ScopedAllocator::new(Env::current());
        remove_unreachable_nodes(&scoped, &mut plan).unwrap();
        assert_eq!(plan.nodes.len(), 2);
        assert_eq!((plan.root, &at!(plan.nodes, 1).children[..]), (1, &[0][..]));
    }

    #[test]
    fn chooses_once_conditions_are_pushed_down() {
        let (taken, seen) = (Cell::new(false), Cell::new(None));
        let mut plan = LogicalPlan::new(Env::current()).unwrap();
        let column = plan.add_column("a", DataType::Int64, true).unwrap();
        let read = ExprStep::new(ExprOp::Column, 0, 0, 0);
        let null = plan.exprs.add(&[read, ExprStep::new(ExprOp::IsNull, 0, 0, 0)]).unwrap();
        let mut node =
            plan.add_node(DynOp::new(Env::current(), Taker(&taken)).unwrap(), &[]).unwrap();
        for op in [
            DynOp::new(Env::current(), Giver(null)).unwrap(),
            DynOp::new(Env::current(), Chooser { taken: &taken, seen: &seen }).unwrap(),
        ] {
            node = plan.add_node(op, &[node]).unwrap();
        }
        assert!(plan.output.push(column).is_ok());
        let scoped = ScopedAllocator::new(Env::current());
        optimize(&scoped, Env::current(), &mut plan).unwrap();
        assert_eq!(seen.get(), Some(true));
    }
}
