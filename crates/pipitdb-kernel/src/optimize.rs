//! `optimize`: passes that make a `LogicalPlan` cheaper to run without
//! changing its rows. Each op takes part through `Op`, so an extension's ops
//! are optimized too.

use crate::allocator::AllocError;
use crate::allocator::ScopedAllocator;
use crate::column::DataType;
use crate::column::Forms;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::expression::{
    ComputeItem, ComputeOp, EXPR_NODES_MAX, Expr, ExprOp, ExprStep, check_expr_type, columns_of,
    expr_can_be_null,
};
use crate::join::{JoinKind, JoinOp};
use crate::join_planner::plan_regions;
use crate::plan::{Children, ColumnId, Given, LogicalPlan, PLAN_NODES_MAX, PlanNode, PlanNodeId};
use crate::plan::{ColumnSchema, DynOp, FilterOp};
use crate::statement::PARAMS_MAX;

/// Runs every pass over `plan`, with scratch memory from `scoped`.
pub fn optimize(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    prune_columns(scoped, env, plan)?;
    answer_from_summaries(scoped, env, plan)?;
    crate::constraints::simplify_filters(env, plan)?;
    place_filters(scoped, env, plan)?;
    // Filters on marks are right above their joins now.
    if plan.nodes.iter().any(|node| node.op.as_join().is_some_and(|join| join.mark().is_some())) {
        prune_columns(scoped, env, plan)?;
    }
    if sink_semi_joins(scoped, env, plan)? {
        prune_columns(scoped, env, plan)?;
    }
    if compute_join_keys(env, plan, true)? {
        prune_columns(scoped, env, plan)?;
    }
    push_down_conditions(scoped, env, plan)?;
    // Runs after pushdown, which can make scans skip rows, and before
    // forms, which depend on what is chosen here. Joins planned in a new
    // order choose again, and keep only the columns needed.
    let estimates = choose_by_estimates(scoped, plan)?;
    if plan_regions(scoped, env, plan, estimates)? {
        remove_unreachable_nodes(scoped, plan)?;
        place_filters(scoped, env, plan)?;
        prune_columns(scoped, env, plan)?;
        choose_by_estimates(scoped, plan)?;
    }
    // Ranges don't join relations, so a column computed for one before joins
    // are planned would only keep them from being reordered.
    let computed = compute_join_keys(env, plan, false)?;
    if join_on_ranges(env, plan)? || computed {
        remove_unreachable_nodes(scoped, plan)?;
        prune_columns(scoped, env, plan)?;
    }
    // After joins choose their build sides, which publish their bounds.
    give_bounds(env, plan)?;
    choose_forms(scoped, env, plan)
}

/// How each comparison holds with its sides swapped, or `None` for any other
/// op.
fn swapped(op: ExprOp) -> Option<ExprOp> {
    Some(match op {
        ExprOp::Eq => ExprOp::Eq,
        ExprOp::Lt => ExprOp::Gt,
        ExprOp::Le => ExprOp::Ge,
        ExprOp::Gt => ExprOp::Lt,
        ExprOp::Ge => ExprOp::Le,
        _ => return None,
    })
}

/// What `conjunct` compares, if it's a comparison of what only each child of
/// `join` makes: the op, then each side's root, the first child's first.
fn sides_of(exprs: &Exprs, join: &JoinOp, conjunct: Expr) -> Option<(ExprOp, [u32; 2])> {
    let nodes = exprs.nodes(conjunct);
    let root = at!(nodes, conjunct.root as usize);
    let swapped = swapped(root.op)?;
    // The children each side's columns are of, as bits.
    let children = |node| {
        let mut of = 0;
        columns_of(nodes, node, &mut |column| {
            of |= if join.all_columns(0).contains(&column) { 1 } else { 2 };
        });
        of
    };
    match (children(root.a), children(root.b)) {
        (1, 2) => Some((root.op, [root.a, root.b])),
        (2, 1) => Some((swapped, [root.b, root.a])),
        _ => None,
    }
}

/// Makes each comparison of an expression of one child of a join with one of
/// the other, or of an integer with a double, one of two columns of one type,
/// computed below the join: then it can hash by them, or order its rows by
/// them. It's the join's, or a filter's on an inner join. Only equalities if
/// `equal`, else only the others. Returns whether any was.
fn compute_join_keys(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    equal: bool,
) -> Result<bool, AllocError> {
    let mut changed = false;
    let mut id = 0;
    while id < plan.nodes.len() {
        let mut at = id;
        while at!(plan.nodes, at).op.as_filter().is_some() {
            at = *at!(at!(plan.nodes, at).children, 0) as usize;
        }
        let Some(join) = at!(plan.nodes, at).op.as_join() else {
            id += 1;
            continue;
        };
        let (kind, filters) = (join.kind(), at != id);
        if kind == JoinKind::Mark || filters && kind != JoinKind::Inner {
            id += 1;
            continue;
        }
        let of = |plan: &LogicalPlan<'_>, id: usize| {
            let op = &at!(plan.nodes, id).op;
            let conjuncts = match op.as_filter() {
                Some(filter) => &filter.conjuncts[..],
                None => op.as_join().map_or(&[][..], JoinOp::conjuncts),
            };
            SmallVec::from_slice(env, conjuncts)
        };
        let mut conjuncts = of(plan, id)?;
        let mut revised = false;
        for i in 0..conjuncts.len() {
            let conjunct = *at!(conjuncts, i);
            let Some(join) = at!(plan.nodes, at).op.as_join() else { failed!() };
            let Some((op, roots)) = sides_of(&plan.exprs, join, conjunct) else { continue };
            if (op == ExprOp::Eq) != equal {
                continue;
            }
            let Some((keys, items)) = keys_of(env, plan, kind, op, conjunct, roots)? else {
                continue;
            };
            for (slot, item) in items.into_iter().enumerate() {
                let Some(item) = item else { continue };
                let op = DynOp::new(
                    env,
                    ComputeOp { items: SmallVec::fixed_from(env, [item].into_iter())? },
                )?;
                #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
                insert_below(plan, at as PlanNodeId, slot, op)?;
                (at, id) = (at + 1, id + 1);
            }
            let [a, b] = keys.map(|key| ExprStep::new(ExprOp::Column, key, 0, 0));
            *at_mut!(conjuncts, i) = plan.exprs.add(&[a, b, ExprStep::new(op, 0, 1, 0)])?;
            let Some(join) = at!(plan.nodes, at).op.as_join() else { failed!() };
            let its = if filters { join.conjuncts() } else { &conjuncts[..] };
            let join = join.with_keys(env, its, &[keys], filters)?;
            at_mut!(plan.nodes, at).op = DynOp::new(env, join)?;
            revised = true;
        }
        changed |= revised;
        if filters && revised {
            at_mut!(plan.nodes, id).op = DynOp::new(env, FilterOp { conjuncts })?;
        }
        id += 1;
    }
    Ok(changed)
}

/// A column of each child of a join, and what computes each, if anything.
type ComputedKeys = ([ColumnId; 2], [Option<ComputeItem>; 2]);

/// A column for each side of a comparison of `roots`, and what computes each
/// that isn't a column already, unless neither needs to be.
fn keys_of(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    kind: JoinKind,
    op: ExprOp,
    conjunct: Expr,
    roots: [u32; 2],
) -> Result<Option<ComputedKeys>, AllocError> {
    let nodes = plan.exprs.nodes(conjunct);
    let type_of = |column: ColumnId| at!(plan.columns, column as usize).data_type;
    let mut types = [DataType::Int64; 2];
    for (data_type, root) in types.iter_mut().zip(roots) {
        match check_expr_type(env, at!(nodes, ..=root as usize), &type_of) {
            Ok(of) => *data_type = of,
            Err(crate::error::Error::OutOfMemory) => return Err(AllocError),
            // Lowering reports it.
            Err(_) => return Ok(None),
        }
    }
    let strings = types.map(|data_type| data_type == DataType::String);
    let columns = roots.map(|root| at!(nodes, root as usize).op == ExprOp::Column);
    let same = types[0] == types[1];
    if strings[0] != strings[1] || columns == [true; 2] && same || strings[0] && op != ExprOp::Eq {
        return Ok(None);
    }
    let (mut keys, mut items) = ([0; 2], [None, None]);
    for side in 0..2 {
        let (root, data_type) = (*at!(roots, side), *at!(types, side));
        let nodes = plan.exprs.nodes(Expr { root, ..conjunct });
        // Compared with a double, an integer is one.
        let widened = !same && data_type == DataType::Int64;
        if *at!(columns, side) && !widened {
            *at_mut!(keys, side) = at!(nodes, root as usize).a;
            continue;
        }
        let outer = kind == JoinKind::Full || kind == JoinKind::Left && side == 1;
        let nullable =
            outer || expr_can_be_null(nodes, &|column| at!(plan.columns, column as usize).nullable);
        let mut expr = Expr { root, ..conjunct };
        if widened {
            if nodes.len() + 2 > EXPR_NODES_MAX {
                return Ok(None);
            }
            let mut wide = SmallVec::new(env, SMALL_VEC_MAX)?;
            wide.extend_from_slice(nodes)?;
            let mut one = ExprStep::new(ExprOp::Constant, 0, 0, 0);
            (one.data_type, one.double_value) = (DataType::Float64, 1.0);
            wide.push(one)?;
            wide.push(ExprStep::new(ExprOp::Mul, root, root + 1, 0))?;
            expr = plan.exprs.add(&wide)?;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let output = plan.columns.len() as ColumnId;
        let data_type = if same { data_type } else { DataType::Float64 };
        plan.columns.push(ColumnSchema { data_type, nullable })?;
        *at_mut!(keys, side) = output;
        *at_mut!(items, side) = Some(ComputeItem { output, expr });
    }
    Ok(Some((keys, items)))
}

/// Gives each inner join the comparisons of its two children's numbers that
/// the filter on it has, so it only pairs rows within them. Returns whether
/// any was.
fn join_on_ranges(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<bool, AllocError> {
    let mut changed = false;
    for id in 0..plan.nodes.len() {
        let node = at!(plan.nodes, id);
        let Some(filter) = node.op.as_filter() else { continue };
        let child = *at!(node.children, 0) as usize;
        let Some(join) = at!(plan.nodes, child).op.as_join() else { continue };
        if join.kind() != JoinKind::Inner {
            continue;
        }
        let ranges = |conjunct: Expr| {
            let Some((op, roots)) = sides_of(&plan.exprs, join, conjunct) else { return false };
            let nodes = plan.exprs.nodes(conjunct);
            op != ExprOp::Eq
                && roots.iter().all(|&root| {
                    let step = at!(nodes, root as usize);
                    step.op == ExprOp::Column
                        && at!(plan.columns, step.a as usize).data_type != DataType::String
                })
        };
        let mut conjuncts = SmallVec::new(env, SMALL_VEC_MAX)?;
        conjuncts.extend_from_slice(join.conjuncts())?;
        let mut rest = SmallVec::new(env, SMALL_VEC_MAX)?;
        for &conjunct in filter.conjuncts.iter() {
            if ranges(conjunct) { &mut conjuncts } else { &mut rest }.push(conjunct)?;
        }
        if rest.len() == filter.conjuncts.len() {
            continue;
        }
        let join = join.with_keys(env, &conjuncts, &[], false)?;
        at_mut!(plan.nodes, child).op = DynOp::new(env, join)?;
        if rest.is_empty() {
            #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
            bypass(plan, id as PlanNodeId, child as PlanNodeId);
        } else {
            at_mut!(plan.nodes, id).op = DynOp::new(env, FilterOp { conjuncts: rest })?;
        }
        changed = true;
    }
    Ok(changed)
}

/// Moves each semi join as far below other joins and filters as a filter on
/// its keys would go, as it's a filter too. Returns whether any moved.
fn sink_semi_joins(
    scoped: &ScopedAllocator<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<bool, AllocError> {
    let mut sunk = false;
    for id in 0..plan.nodes.len() {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let semi = id as PlanNodeId;
        // Each step moves it down one, so this ends.
        loop {
            let (nodes, exprs) = (&plan.nodes, &plan.exprs);
            let Some(join) = at!(nodes, id).op.as_join() else { break };
            if join.kind() != JoinKind::Semi || join.conjuncts().is_empty() {
                break;
            }
            let child = *at!(at!(nodes, id).children, 0);
            let below = at!(nodes, child as usize);
            let (mut side, mut stays) = (None, false);
            for &conjunct in join.conjuncts() {
                columns_of(exprs.nodes(conjunct), conjunct.root, &mut |column| {
                    if join.child_of(column) == 0 {
                        let filters = below.op.as_filter().is_some();
                        let to = if filters { Some(0) } else { below.op.moves_condition(column) };
                        stays |= to.is_none() || *side.get_or_insert(to) != to;
                    }
                });
            }
            let Some(Some(side)) = side.filter(|_| !stays) else { break };
            let moved = match below.op.as_join() {
                Some(under) => Some(join.semi(env, under.all_columns(side as usize))?),
                None if below.op.as_filter().is_some() => None,
                None => break,
            };
            bypass(plan, semi, child);
            let input = at_mut!(at_mut!(plan.nodes, child as usize).children, side as usize);
            let under = core::mem::replace(input, semi);
            let node = at_mut!(plan.nodes, id);
            *at_mut!(node.children, 0) = under;
            if let Some(moved) = moved {
                node.op = DynOp::new(env, moved)?;
            }
            sunk = true;
        }
    }
    if sunk {
        remove_unreachable_nodes(scoped, plan)?;
    }
    Ok(sunk)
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
    env: &Env,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    let mut needed = Needed::none(scoped, plan.columns.len(), &plan.exprs)?;
    for column in plan.output.iter() {
        needed.need(column.column.0);
    }
    let cte_count = plan.ctes.len();
    let cte_used = scoped.slice_fill(cte_count, false)?;
    let cte_offsets = scoped.slice_fill(cte_count, 0_usize)?;
    let mut total_cte_cols = 0_usize;
    for (i, cte) in plan.ctes.iter().enumerate() {
        *at_mut!(cte_offsets, i) = total_cte_cols;
        total_cte_cols += cte.columns.len();
    }
    let col_used = scoped.slice_fill(total_cte_cols, false)?;
    let pending = SmallVec::new_in(scoped, PLAN_NODES_MAX)?;
    let mut ctes = CteReads { offsets: cte_offsets, used: cte_used, columns: col_used };

    plan.root = prune_tree(env, &mut plan.nodes, &mut needed, pending, &mut ctes, plan.root)?;
    // Prune CTEs in reverse definition order so CTE j marks CTE i < j as used.
    for i in (0..cte_count).rev() {
        let used = *at!(ctes.used, i);
        at_mut!(plan.ctes, i).used = used;
        if !used {
            continue;
        }
        let offset = *at!(ctes.offsets, i);
        let cte_root = at!(plan.ctes, i).root;
        for (j, slot) in at_mut!(plan.ctes, i).columns.iter_mut().enumerate() {
            if *at!(ctes.columns, offset + j) {
                if let Some(col) = *slot {
                    needed.need(col);
                }
            } else {
                *slot = None;
            }
        }
        at_mut!(plan.ctes, i).root =
            prune_tree(env, &mut plan.nodes, &mut needed, pending, &mut ctes, cte_root)?;
    }
    remove_unreachable_nodes(scoped, plan)?;
    Ok(())
}

/// Makes the mark join below filter `id`, if it is one, a semi join if its
/// mark is only for the filter, to keep the rows it's true for, as
/// `x IN (SELECT ...)` in a `WHERE` is. A semi join makes no column, and can
/// bound the scan it filters. `needed` has what is above the filter.
fn filter_by_mark(
    env: &Env,
    nodes: &mut SmallVec<PlanNode<'_>>,
    needed: &Needed<'_>,
    id: PlanNodeId,
) -> Result<(), AllocError> {
    let node = at!(nodes, id as usize);
    let Some(filter) = node.op.as_filter() else { return Ok(()) };
    let child = *at!(node.children, 0) as usize;
    let Some(join) = at!(nodes, child).op.as_join() else { return Ok(()) };
    let Some(mark) = join.mark().filter(|&mark| !needed.is_needed(mark)) else { return Ok(()) };
    let exprs = needed.exprs();
    let (mut rest, mut others) = (SmallVec::new(env, SMALL_VEC_MAX)?, false);
    for &conjunct in filter.conjuncts.iter() {
        let nodes = exprs.nodes(conjunct);
        let root = at!(nodes, conjunct.root as usize);
        if root.op != ExprOp::Column || root.a != mark {
            columns_of(nodes, conjunct.root, &mut |column| others |= column == mark);
            rest.push(conjunct)?;
        }
    }
    if others || rest.len() == filter.conjuncts.len() || join.conjuncts().is_empty() {
        return Ok(());
    }
    let semi = DynOp::new(env, join.semi(env, join.all_columns(0))?)?;
    at_mut!(nodes, child).op = semi;
    at_mut!(nodes, id as usize).op = DynOp::new(env, FilterOp { conjuncts: rest })?;
    Ok(())
}

/// What of each CTE the nodes pruned so far read.
struct CteReads<'a> {
    /// Where each CTE's columns start in `columns`.
    offsets: &'a [usize],
    /// Whether each CTE is read.
    used: &'a mut [bool],
    /// Whether each column of each CTE is.
    columns: &'a mut [bool],
}

#[inline(never)]
fn prune_tree(
    env: &Env,
    nodes: &mut SmallVec<PlanNode<'_>>,
    needed: &mut Needed<'_>,
    pending: &mut SmallVec<(PlanNodeId, Option<(PlanNodeId, usize)>)>,
    ctes: &mut CteReads<'_>,
    root: PlanNodeId,
) -> Result<PlanNodeId, AllocError> {
    let mut new_root = root;
    pending.push((root, None))?;
    while let Some((mut id, from)) = pending.pop() {
        loop {
            filter_by_mark(env, nodes, needed, id)?;
            let node = at_mut!(nodes, id as usize);
            match node.op.prune(needed) {
                Pruned::Keep => break,
                Pruned::Child(child) => id = *at!(node.children, child as usize),
            }
        }
        if let Some(read) = at!(nodes, id as usize).op.as_read_cte() {
            read.mark_used(ctes.used, ctes.columns, *at!(ctes.offsets, read.cte as usize));
        }
        match from {
            None => new_root = id,
            Some((parent, slot)) => {
                *at_mut!(at_mut!(nodes, parent as usize).children, slot) = id;
            }
        }
        for (slot, &child) in at!(nodes, id as usize).children.iter().enumerate().rev() {
            pending.push((child, Some((id, slot))))?;
        }
    }
    Ok(new_root)
}

/// Removes the nodes pruning or answering left unread, so nothing after it
/// can reach them, and orders the rest so inputs come before what reads
/// them: a pass may rebuild part of a plan in another order.
fn remove_unreachable_nodes(
    scoped: &ScopedAllocator<'_>,
    plan: &mut LogicalPlan<'_>,
) -> Result<(), AllocError> {
    // Each node's new id: the order a walk from each used CTE then the root
    // finishes them, then the unreachable ones'.
    let count = plan.nodes.len();
    let new_ids = scoped.slice_fill(count, PlanNodeId::MAX)?;
    let pending = SmallVec::new_in(scoped, 2 * PLAN_NODES_MAX)?;
    // Push root first so used CTEs (pushed in reverse after) are numbered first.
    pending.push(plan.root)?;
    for cte in plan.ctes.iter().rev() {
        if cte.used {
            pending.push(cte.root)?;
        }
    }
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
    for cte in plan.ctes.iter_mut() {
        if cte.used {
            cte.root = *at!(new_ids, cte.root as usize);
        }
    }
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
            let literals = plan.statement.literals();
            let node = at_mut!(plan.nodes, id as usize);
            node.op.take_condition(&plan.exprs, literals, env, column, conjuncts)?;
            if !node.op.defers() {
                return Ok(false);
            }
            let top = *at!(at!(plan.nodes, above as usize).children, input as usize);
            // Bounds on one scan share one filter, so its rows are loaded once.
            let shared = at!(plan.nodes, top as usize).op.as_filter();
            let existing = shared
                .filter(|filter| filter.only_bounds(&plan.exprs))
                .map(|filter| &filter.conjuncts[..]);
            let mut conjuncts = SmallVec::fixed(env, existing.map_or(0, <[Expr]>::len) + 1)?;
            if let Some(prev) = existing {
                conjuncts.extend_from_slice(prev)?;
            }
            conjuncts.push(condition)?;
            let filter = DynOp::new(env, FilterOp { conjuncts })?;
            if existing.is_some() {
                at_mut!(plan.nodes, top as usize).op = filter;
                return Ok(false);
            }
            insert_below(plan, above, input as usize, filter)?;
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
        let mut moved = at_mut!(rest, 0).op.split_below(&plan.exprs, env, below)?;
        if moved.filters.iter().all(Option::is_none) {
            continue;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let mut filter = id as PlanNodeId;
        let mut under = child;
        for input in 0..moved.filters.len() {
            let Some(op) = at_mut!(moved.filters, input).take() else { continue };
            insert_below(plan, under, input, op)?;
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
    plan.replace_root(id, child);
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
    let ctes = &plan.ctes;
    for node in plan.nodes.iter_mut() {
        inputs.retain(|_| false);
        for &child in node.children.iter() {
            // Children are added before their parents.
            inputs.push(*at!(estimates, child as usize))?;
        }
        node.op.choose(exprs, inputs);
        let estimate = if let Some(read) = node.op.as_read_cte() {
            Estimate::of(at!(estimates, at!(ctes, read.cte as usize).root as usize).rows)
        } else {
            node.op.estimate(exprs, inputs)
        };
        estimates.push(estimate)?;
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
                    let literals = plan.statement.literals();
                    let maker = &mut at_mut!(plan.nodes, maker).op;
                    maker.take_condition(&plan.exprs, literals, env, column, condition)?;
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
    /// Above the root (plan root or CTE root) with this id.
    AtRoot(PlanNodeId),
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
    reads: &[bool],
    columns: usize,
    maker: usize,
    column: ColumnId,
) -> (Load, bool, Forms) {
    let (exprs, nodes) = (&plan.exprs, &plan.nodes);
    let data_type = at!(plan.columns, column as usize).data_type;
    let (mut at, mut above_parent) = (*at!(parents, maker), false);
    #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
    let mut top = maker as PlanNodeId;
    let (mut first, mut unloaded, mut accepted) = (None, None, ANY_FORM);
    let mut passed_all = true;
    while let Some((parent, slot)) = at {
        top = parent;
        let op = &at!(nodes, parent as usize).op;
        if *at!(reads, parent as usize * columns + column as usize) {
            let forms = op.accepts(exprs, column, data_type);
            accepted = accepted & forms;
            if forms.contains(Forms::LAZY) {
                unloaded.get_or_insert((Load::Below(parent, slot), above_parent));
            } else {
                first.get_or_insert((Load::Below(parent, slot), above_parent));
            }
        }
        if !op.passes_through(column) {
            passed_all = false;
            break;
        }
        (at, above_parent) = (*at!(parents, parent as usize), true);
    }
    if passed_all && *at!(reads, nodes.len() * columns + column as usize) {
        accepted = accepted & OUTPUT_FORMS;
        first.get_or_insert((Load::AtRoot(top), above_parent));
    }
    match first.or(unloaded) {
        Some((load, above_parent)) => (load, above_parent, accepted),
        None => (Load::Never, above_parent, Forms::FLAT),
    }
}

/// The forms the plan's output columns may come in: whoever takes the
/// output can make them flat.
const OUTPUT_FORMS: Forms = Forms::FLAT.union(Forms::CONSTANT).union(Forms::DICTIONARY);

/// Every form, which what reads a column narrows.
const ANY_FORM: Forms = Forms::ANY;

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
    // One flat table: rows `0..nodes` for each node's reads, row `nodes` for the output.
    let reads = scoped.slice_fill((nodes + 1) * columns, false)?;
    for (id, node) in plan.nodes.iter().enumerate() {
        let mut read = Needed {
            columns: at_mut!(reads, id * columns..(id + 1) * columns),
            exprs: &plan.exprs,
        };
        node.op.reads(&mut read);
    }
    for column in plan.output.iter() {
        *at_mut!(reads, nodes * columns + column.column.0 as usize) = true;
    }
    for cte in plan.ctes.iter().filter(|c| c.used) {
        for &col in cte.columns.iter().flatten() {
            *at_mut!(reads, nodes * columns + col as usize) = true;
        }
    }
    // Each column made lazy: what made it, and where it's loaded.
    let lazy = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
    for maker in 0..nodes {
        for column in (0..).take(columns) {
            let (load, above_parent, accepted) =
                first_read(plan, parents, reads, columns, maker, column);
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
        // Just before what reads it, so inputs still come before their readers.
        let id = match load {
            Load::Below(parent, slot) => {
                insert_below(plan, parent, slot, op)?;
                parent
            }
            Load::AtRoot(root) => {
                let id = root + 1;
                let children = Children::from_slice(&[root])?;
                insert_node(plan, id, PlanNode { op, children })?;
                plan.replace_root(root, id);
                id
            }
            Load::Never => failed!(),
        };
        for (maker, load, ..) in lazy.iter_mut() {
            *maker += usize::from(*maker >= id as usize);
            match load {
                Load::Below(parent, _) => *parent += PlanNodeId::from(*parent >= id),
                Load::AtRoot(root) => *root += PlanNodeId::from(*root >= id),
                Load::Never => {}
            }
        }
    }
    Ok(())
}

/// Inserts `op` just before `parent`, wired between `parent`'s `slot` child
/// and `parent` itself.
#[inline(never)]
fn insert_below<'c>(
    plan: &mut LogicalPlan<'c>,
    parent: PlanNodeId,
    slot: usize,
    op: DynOp<'c>,
) -> Result<(), AllocError> {
    let child = *at!(at!(plan.nodes, parent as usize).children, slot);
    let children = Children::from_slice(&[child])?;
    insert_node(plan, parent, PlanNode { op, children })?;
    *at_mut!(at_mut!(plan.nodes, parent as usize + 1).children, slot) = parent;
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
    for cte in plan.ctes.iter_mut() {
        if cte.used {
            cte.root = moved(cte.root);
        }
    }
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
        fn accepts(&self, _: &Exprs, _: ColumnId, _: DataType) -> Forms {
            self.accepts
        }

        fn passes_through(&self, _: ColumnId) -> bool {
            self.passes_through
        }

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

    impl<'c> Op<'c> for Taker<'_> {
        fn takes_condition(&self, column: ColumnId) -> bool {
            column == 0
        }

        fn take_condition(
            &mut self,
            _: &Exprs,
            _: Option<&crate::string_pool::StringPool>,
            _: &Env,
            _: ColumnId,
            _: Conjuncts,
        ) -> Result<(), AllocError> {
            self.0.set(true);
            Ok(())
        }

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
        fn give_condition(
            &mut self,
            _: &Exprs,
            env: &Env,
            _: ColumnId,
        ) -> Result<Given, AllocError> {
            Ok(Given::Passed(Some(SmallVec::fixed_from(env, [self.0].into_iter())?)))
        }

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

    impl<'c> Op<'c> for Chooser<'_> {
        fn choose(&mut self, _: &Exprs, _: &[Estimate]) {
            self.seen.set(Some(self.taken.get()));
        }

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
