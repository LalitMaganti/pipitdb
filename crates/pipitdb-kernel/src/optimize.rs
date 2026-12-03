//! `optimize`: passes that make a `LogicalPlan` cheaper to run without
//! changing its rows. Each op takes part through `Op`, so an extension's ops
//! are optimized too.

use crate::allocator::AllocError;
use crate::column::DataType;
use crate::column::Forms;
use crate::containers::{Bitmap, SMALL_VEC_MAX, SmallVec, SpillVec};
use crate::context::BOUNDS_MAX;
use crate::env::Env;
use crate::estimate::{Estimate, RowEstimate};
use crate::expression::Exprs;
use crate::expression::{Expr, ExprOp, ExprStep, columns_of};
use crate::join::JoinOp;
use crate::join_planner::plan_regions;
use crate::plan::{Children, ColumnId, Given, LogicalPlan, PLAN_NODES_MAX, PlanNode, PlanNodeId};
use crate::plan::{DynOp, FilterOp};

/// Runs every pass over `plan`, with scratch memory from `env`.
pub fn optimize(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    prune_columns(env, plan)?;
    answer_from_summaries(env, plan)?;
    place_filters(env, plan)?;
    push_down_conditions(env, plan)?;
    // Runs after pushdown, which can make scans skip rows, and before
    // forms, which depend on what is chosen here. Regions planned anew
    // place their filters again, and keep only the columns needed.
    let estimates = choose_by_estimates(env, plan)?;
    if plan_regions(env, plan, &estimates)? {
        prune_columns(env, plan)?;
        place_filters(env, plan)?;
        prune_columns(env, plan)?;
        choose_by_estimates(env, plan)?;
    }
    // After joins choose their build sides, which publish their bounds.
    give_bounds(env, plan)?;
    choose_forms(env, plan)
}

/// The columns something later in a plan uses, by id.
pub struct Needed<'e> {
    /// Whether each column, by id, is used.
    columns: SmallVec<bool>,
    /// The plan's expressions, which ops' columns are read in.
    exprs: &'e Exprs,
}

impl<'e> Needed<'e> {
    /// None of `count` columns, of a plan whose expressions are `exprs`.
    pub(crate) fn none(
        env: &Env,
        count: usize,
        exprs: &'e Exprs,
    ) -> Result<Needed<'e>, AllocError> {
        let columns = SmallVec::fixed_from(env, core::iter::repeat_n(false, count))?;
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
pub fn prune_columns(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    let mut needed = Needed::none(env, plan.columns.len(), &plan.exprs)?;
    for column in plan.output.iter() {
        needed.need(column.column.0);
    }
    // Nodes left to prune, and where each is referred to from: its parent's
    // children, or the root if `None`.
    let mut pending = SmallVec::new(env, PLAN_NODES_MAX)?;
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
    remove_unreachable_nodes(env, plan)?;
    Ok(())
}

/// Removes the nodes pruning or answering left unread, so nothing after it
/// can reach them, and orders the rest so inputs come before what reads
/// them: a pass may rebuild part of a plan in another order.
fn remove_unreachable_nodes(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    // Each node's new id: the order a walk from the root finishes them, then
    // the unreachable ones'.
    let count = plan.nodes.len();
    let mut new_ids =
        SpillVec::<PlanNodeId, NODES_INLINE>::filled(env, PLAN_NODES_MAX, count, PlanNodeId::MAX)?;
    // Nodes to visit, and, with `DONE`, to number once their children are.
    let mut pending = SpillVec::<PlanNodeId, NODES_INLINE>::new(env, 2 * PLAN_NODES_MAX);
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
        let children = at!(plan.nodes, id as usize).children.iter().copied();
        for next in core::iter::once(id | DONE).chain(children) {
            pending.push(next)?;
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

/// How many nodes' ids and pending visits walking a plan holds in place, as
/// most plans have no more.
const NODES_INLINE: usize = 64;

/// Marks a node to visit as having its children visited.
const DONE: PlanNodeId = 1 << 31;

const _: () = assert!(PLAN_NODES_MAX < DONE as usize);

/// Has each op that can make its rows from what its one child knows of its
/// own without reading them, such as an aggregate from a file's statistics,
/// do so. The child is then left unread, and removed.
pub fn answer_from_summaries(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    for id in 0..plan.nodes.len() {
        // Children are added before their parents.
        let (below, rest) = plan.nodes.split_at_mut(id);
        let node = at_mut!(rest, 0);
        let &[child] = &node.children[..] else { continue };
        if node.op.answer(env, &at!(below, child as usize).op)? {
            node.children = Children::new();
        }
    }
    remove_unreachable_nodes(env, plan)?;
    Ok(())
}

/// Moves each filter's conditions as far down the plan as possible, so rows
/// are dropped before work is done on them. Each condition sinks past every
/// op that says which of its inputs it can go to (`Op::moves_condition`),
/// into a filter there. A filter left with no conditions is removed.
pub fn place_filters(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    // Filters only move down, so this ends.
    while move_one_filter(env, plan)? {}
    remove_unreachable_nodes(env, plan)?;
    Ok(())
}

/// Asks each op whether it publishes a `Bound`, as it runs, on a column of
/// an input, giving each that does a slot of its own, and gives the scan
/// that makes the column, if a condition on it reaches one, a `Bounded`
/// conjunct on it: the scan skips row groups by it, and a filter above the
/// filters on the scan drops rows by it once it's published.
fn give_bounds(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    let (mut slot, mut id) = (0, 0);
    while id < plan.nodes.len() && slot < BOUNDS_MAX {
        // A bound is of numbers, or doubles' keys.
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
            slot += 1;
        }
        id += 1;
    }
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
            let conjuncts = SmallVec::fixed_from(env, core::iter::once(condition))?;
            node.op.take_condition(&plan.exprs, env, column, conjuncts)?;
            if !node.op.defers() {
                return Ok(false);
            }
            let top = *at!(at!(plan.nodes, above as usize).children, input as usize);
            // Bounds on one scan share one filter, so its rows are loaded once.
            let shared = at!(plan.nodes, top as usize).op.as_filter();
            if let Some(filter) = shared.filter(|filter| filter.only_bounds(&plan.exprs)) {
                let mut conjuncts = SmallVec::fixed(env, filter.conjuncts.len() + 1)?;
                conjuncts.extend_within(filter.conjuncts.iter().copied().chain([condition]));
                at_mut!(plan.nodes, top as usize).op = DynOp::new(env, FilterOp { conjuncts })?;
                return Ok(false);
            }
            let filter = DynOp::new(env, FilterOp::new(env, &plan.exprs, condition)?)?;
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

/// Sinks each conjunct of the first filter that can move. Returns whether any did.
fn move_one_filter(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<bool, AllocError> {
    for id in 0..plan.nodes.len() {
        let node = at!(plan.nodes, id);
        // Emptied filters are detached.
        let (Some(filter), false) = (node.op.as_filter(), node.children.is_empty()) else {
            continue;
        };
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let mut id = id as PlanNodeId;
        let all = SmallVec::fixed_from(env, filter.conjuncts.iter().copied())?;
        let count = all.len();
        let mut kept = SmallVec::fixed(env, count)?;
        for &conjunct in all.iter() {
            match sink(env, plan, id, conjunct)? {
                None => kept.push(conjunct)?,
                Some(inserted) => id += PlanNodeId::from(inserted),
            }
        }
        if kept.len() == count {
            continue;
        }
        let child = *at!(at!(plan.nodes, id as usize).children, 0);
        if kept.is_empty() {
            bypass(plan, id, child);
            at_mut!(plan.nodes, id as usize).children = Children::new();
        } else {
            at_mut!(plan.nodes, id as usize).op = DynOp::new(env, FilterOp { conjuncts: kept })?;
        }
        return Ok(true);
    }
    Ok(false)
}

/// Moves `conjunct`, of filter `id`, as deep as it can go. Returns whether it
/// moved, and whether into a new filter, which moves later nodes up one.
fn sink(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    id: PlanNodeId,
    conjunct: Expr,
) -> Result<Option<bool>, AllocError> {
    let (mut above, mut input) = (id, 0);
    let mut node = *at!(at!(plan.nodes, id as usize).children, 0);
    loop {
        let op = &at!(plan.nodes, node as usize).op;
        // The input all its columns move to, if one.
        let mut to = None;
        columns_of(plan.exprs.nodes(conjunct), conjunct.root, &mut |column| {
            let moved = op.moves_condition(column);
            to = Some(to.map_or(moved, |to| if to == moved { to } else { None }));
        });
        let children = &at!(plan.nodes, node as usize).children;
        let Some(&child) = to.flatten().and_then(|next| children.get(next as usize)) else {
            break;
        };
        (above, input, node) = (node, to.flatten().unwrap_or(0), child);
    }
    if above == id {
        return Ok(None);
    }
    let top = *at!(at!(plan.nodes, above as usize).children, input as usize);
    if let Some(filter) = at!(plan.nodes, top as usize).op.as_filter() {
        let mut conjuncts = SmallVec::fixed(env, filter.conjuncts.len() + 1)?;
        conjuncts.extend_within(filter.conjuncts.iter().copied().chain([conjunct]));
        at_mut!(plan.nodes, top as usize).op = DynOp::new(env, FilterOp { conjuncts })?;
        return Ok(Some(false));
    }
    let filter = DynOp::new(env, FilterOp::new(env, &plan.exprs, conjunct)?)?;
    insert_node(plan, above, PlanNode { op: filter, children: Children::from_slice(&[top])? })?;
    *at_mut!(at_mut!(plan.nodes, above as usize + 1).children, input as usize) = above;
    Ok(Some(true))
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
pub fn choose_by_estimates(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<SmallVec<Estimate>, AllocError> {
    let mut estimates = SmallVec::fixed(env, plan.nodes.len())?;
    let mut inputs = SmallVec::new(env, PLAN_NODES_MAX)?;
    // Whether each node is a filter a conjunct of which is true of no row.
    let never = plan.nodes.iter().map(|node| {
        let filter = node.op.as_filter().map_or(&[][..], |filter| &filter.conjuncts[..]);
        filter.iter().any(|&conjunct| never(plan, conjunct))
    });
    let never = SmallVec::fixed_from(env, never)?;
    let exprs = &plan.exprs;
    let wanted = wanted_distinct(env, plan.columns.len(), exprs, &plan.nodes)?;
    for (node, &never) in plan.nodes.iter_mut().zip(never.iter()) {
        node.op.want_distinct(&wanted);
        inputs.retain(|_| false);
        for &child in node.children.iter() {
            // Children are added before their parents.
            inputs.push(*at!(estimates, child as usize))?;
        }
        node.op.choose(exprs, &inputs);
        let mut estimate = node.op.estimate(exprs, &inputs);
        if never {
            estimate.rows = RowEstimate::exactly(0);
        }
        estimates.push(estimate)?;
    }
    Ok(estimates)
}

/// Whether `conjunct` is true of no row, as `x = 'a'` or `x IN ('a', 'b')`
/// is if the scan of string column `x` can't hold those values.
fn never(plan: &LogicalPlan<'_>, conjunct: Expr) -> bool {
    let nodes = plan.exprs.nodes(conjunct);
    let step = at!(nodes, conjunct.root as usize);
    let step_of = |i: u32, op| nodes.get(i as usize).filter(|n| n.op == op);
    let string =
        |c: &u32| plan.columns.get(*c as usize).map(|c| c.data_type) == Some(DataType::String);
    let column = |i: u32| step_of(i, ExprOp::Column).map(|n| n.a).filter(string);
    let constant =
        |i: u32| step_of(i, ExprOp::Constant).filter(|n| n.data_type == DataType::String);
    let constant = |i: u32| constant(i).map(|n| n.a);
    // Whether string column `c` can't hold the literal whose raw id is `raw`.
    let absent = |c: ColumnId, raw: i64| {
        let value = u32::try_from(raw).ok().and_then(|raw| plan.literal(raw));
        value.is_some_and(|value| plan.nodes.iter().any(|node| !node.op.may_hold(c, value)))
    };
    match step.op {
        ExprOp::Eq => match (column(step.a), constant(step.b), column(step.b), constant(step.a)) {
            (Some(c), Some(v), ..) | (.., Some(c), Some(v)) => absent(c, i64::from(v)),
            _ => false,
        },
        ExprOp::In => column(step.a).is_some_and(|c| {
            let values = at!(plan.exprs.values(), step.b as usize..(step.b + step.c) as usize);
            values.iter().all(|&v| absent(c, v))
        }),
        _ => false,
    }
}

/// The columns that filters' and joins' equalities and `IN` lists test,
/// whose distinct values their estimates divide by.
fn wanted_distinct(
    env: &Env,
    columns: usize,
    exprs: &Exprs,
    nodes: &[PlanNode<'_>],
) -> Result<Bitmap, AllocError> {
    let mut wanted = Bitmap::new(env, columns)?;
    for node in nodes {
        let filter = node.op.as_filter().map(|filter| &filter.conjuncts[..]);
        let join = node.op.as_join().map(JoinOp::conjuncts);
        for &conjunct in filter.or(join).unwrap_or_default() {
            let nodes = exprs.nodes(conjunct);
            let Some(root) = nodes.last() else { continue };
            let operands = match root.op {
                ExprOp::Eq => [root.a, root.b],
                ExprOp::In => [root.a, root.a],
                _ => continue,
            };
            for operand in operands {
                let Some(step) = nodes.get(operand as usize) else { continue };
                if step.op == ExprOp::Column && (step.a as usize) < columns {
                    wanted.set(step.a as usize);
                }
            }
        }
    }
    Ok(wanted)
}

/// Each node's parent, and which of its children it is; `None` for the
/// root.
fn parents(
    env: &Env,
    plan: &LogicalPlan<'_>,
) -> Result<SmallVec<Option<(PlanNodeId, usize)>>, AllocError> {
    let orphans = core::iter::repeat_n(None, plan.nodes.len());
    let mut parents = SmallVec::fixed_from(env, orphans)?;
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
pub fn push_down_conditions(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    let parents = parents(env, plan)?;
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
    exprs: &Exprs,
    nodes: &[PlanNode<'_>],
    parents: &[Option<(PlanNodeId, usize)>],
    reads: &[Needed<'_>],
    output: &Needed<'_>,
    maker: usize,
    column: ColumnId,
) -> (Load, bool, Forms) {
    let (mut at, mut above_parent) = (*at!(parents, maker), false);
    let (mut first, mut accepted) = (None, ANY_FORM);
    while let Some((parent, slot)) = at {
        let op = &at!(nodes, parent as usize).op;
        if at!(reads, parent as usize).is_needed(column) {
            accepted = accepted & op.accepts(exprs, column);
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

/// Chooses the forms each column is made in. A column may be made in any
/// form every op that reads it accepts, as each passes it on as it is; its
/// maker is told which, and says which it
/// will make. Lazy is allowed too where a column is read later than it's
/// made, so its values are read only for the rows left then, or never read:
/// a lazy column is loaded just below the op that first reads it, unless
/// that op accepts it lazy, or above the root for the plan's output. A
/// column read by the op just above its maker isn't made lazy, as nothing
/// between could drop rows, and one nothing reads is never loaded. Each op
/// takes part through `Op`: what it reads and accepts, what it will make,
/// and what loads it.
pub fn choose_forms(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    let (nodes, columns) = (plan.nodes.len(), plan.columns.len());
    let parents = parents(env, plan)?;
    let mut reads = SmallVec::fixed(env, nodes)?;
    for node in plan.nodes.iter() {
        let mut read = Needed::none(env, columns, &plan.exprs)?;
        node.op.reads(&mut read);
        reads.push(read)?;
    }
    let mut output = Needed::none(env, columns, &plan.exprs)?;
    for column in plan.output.iter() {
        output.need(column.column.0);
    }
    // Each column made lazy: what made it, and where it's loaded.
    let mut lazy = SmallVec::new(env, SMALL_VEC_MAX)?;
    for maker in 0..nodes {
        for column in (0..).take(columns) {
            let (load, above_parent, accepted) =
                first_read(&plan.exprs, &plan.nodes, &parents, &reads, &output, maker, column);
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
    // They read the plan's expressions, which go on, but not the nodes,
    // which change.
    drop((reads, output));
    // One op loads the columns one node made lazy that are loaded at one
    // place. Each is marked once loaded, so there are as many passes as
    // places, not columns.
    let mut grouped = Bitmap::new(env, lazy.len())?;
    for i in 0..lazy.len() {
        if grouped.get(i) {
            continue;
        }
        let (maker, load, ..) = *at!(lazy, i);
        let same = |&&(m, l, ..): &&(usize, Load, ColumnId, Forms)| (m, l) == (maker, load);
        let mut loaded = SmallVec::fixed(env, at!(lazy, i..).iter().filter(same).count())?;
        for (j, entry) in (i..).zip(at!(lazy, i..)) {
            if same(&entry) {
                grouped.set(j);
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
    use crate::estimate::Estimate;
    use crate::expression::{Expr, ExprOp, ExprStep, Exprs};
    use crate::lower::{LowerError, Lowering};
    use crate::output_properties::{DeriveContext, OutputProperties};
    use crate::plan::{Conjuncts, DynOp, Given, LogicalPlan, Op, PlanNode};

    /// Makes column 0, and records the forms it's allowed in.
    struct Maker<'a>(&'a Cell<Forms>);

    /// Reads column 0 in the forms `accepts`, and passes it through if
    /// `passes_through`.
    struct Reader {
        accepts: Forms,
        passes_through: bool,
    }

    impl<'c> Op<'c> for Maker<'_> {
        fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
            if column == 0 {
                self.0.set(allowed);
            }
            Forms::FLAT
        }

        fn derive(&self, _: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Reader {
        fn accepts(&self, _: &Exprs, _: ColumnId) -> Forms {
            self.accepts
        }

        fn passes_through(&self, _: ColumnId) -> bool {
            self.passes_through
        }

        fn derive(&self, _: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, 'c>) -> Result<(), LowerError> {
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
        choose_forms(env, &mut plan).unwrap();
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

    impl<'c> Op<'c> for Taker<'_> {
        fn takes_condition(&self, column: ColumnId) -> bool {
            column == 0
        }

        fn take_condition(
            &mut self,
            _: &Exprs,
            _: &Env,
            _: ColumnId,
            _: Conjuncts,
        ) -> Result<(), AllocError> {
            self.0.set(true);
            Ok(())
        }

        fn derive(&self, _: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Giver {
        fn give_condition(
            &mut self,
            _: &Exprs,
            env: &Env,
            _: ColumnId,
        ) -> Result<Given, AllocError> {
            Ok(Given::Passed(Some(SmallVec::fixed_from(env, [self.0].into_iter())?)))
        }

        fn derive(&self, _: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    impl<'c> Op<'c> for Chooser<'_> {
        fn choose(&mut self, _: &Exprs, _: &[Estimate]) {
            self.seen.set(Some(self.taken.get()));
        }

        fn derive(&self, _: &mut DeriveContext<'_, 'c>) -> Result<OutputProperties, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, 'c>) -> Result<(), LowerError> {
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
        remove_unreachable_nodes(Env::current(), &mut plan).unwrap();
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
        optimize(Env::current(), &mut plan).unwrap();
        assert_eq!(seen.get(), Some(true));
    }
}
