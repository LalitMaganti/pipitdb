//! The planner's first and last stages: finding each region of joins in a
//! plan, and rebuilding it in the order planned.

use crate::allocator::AllocError;
use crate::containers::SmallVec;
use crate::env::Env;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::{Expr, Exprs};
use crate::join::{JoinKind as Kind, JoinOp, equality};
use crate::plan::{ColumnId, DynOp, FilterOp, LogicalPlan, PlanNodeId};
use crate::plan_env::QueryPlanEnv;
use crate::scannable::Key;

use super::{EquivalenceSet, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation, RelationSet};

/// No relation, or no node.
const NONE: u32 = u32::MAX;

/// The most relations a region the planner reorders has, a bit each of a
/// word. A bigger one keeps the order it's written in.
const RELATIONS_MAX: usize = 64;

/// The most nodes a region's join tree has: a leaf for each relation, and a
/// join for each but one.
const TREE_MAX: usize = 2 * RELATIONS_MAX;

/// An equality between two columns, of different relations, that a join in
/// a region requires: the `conjunct` that requires it, and the relation each
/// of `columns` is of.
#[derive(Clone, Copy)]
struct Equality {
    conjunct: Expr,
    columns: [ColumnId; 2],
    relations: [u32; 2],
}

/// Plans each region of joins in `plan`, given each node's estimate, and
/// rebuilds those it finds a plan for in their new order. Returns whether
/// any changed, which leaves the plan to prune again.
pub(crate) fn plan_regions(
    plan_env: &QueryPlanEnv<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: &[Estimate],
) -> Result<bool, AllocError> {
    let count = plan.nodes.len();
    // Each node's parent, `NONE` for the root. Every node is reachable, as
    // the passes before remove those that aren't.
    let parents = plan_env.slice_fill(count, NONE)?;
    for (id, node) in (0..).zip(plan.nodes.iter()) {
        for &child in node.children.iter() {
            *at_mut!(parents, child as usize) = id;
        }
    }
    let mut changed = false;
    for id in 0..count {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = id as PlanNodeId;
        let parent = *at!(parents, id as usize);
        let is_plannable = |id| plannable(&plan.exprs, &at!(plan.nodes, id as usize).op);
        // A region is planned from its root, which no plannable join reads
        // (even through intervening filters).
        let ancestor = above_filters(plan, parents, parent);
        if is_plannable(id) && (ancestor == NONE || !is_plannable(ancestor)) {
            changed |= plan_region(plan_env, env, plan, estimates, parents, id, parent)?;
        }
    }
    // Pruning next orders the nodes again, inputs first.
    Ok(changed)
}

/// Walks up through any `FilterOp` chain to the first non-filter ancestor.
fn above_filters(plan: &LogicalPlan<'_>, parents: &[u32], mut id: PlanNodeId) -> PlanNodeId {
    while id != NONE && at!(plan.nodes, id as usize).op.as_filter().is_some() {
        id = *at!(parents, id as usize);
    }
    id
}

/// Whether `op` is a join the planner can reorder: an inner join on
/// equalities between columns, or on none, a cross join.
fn plannable(exprs: &Exprs, op: &DynOp<'_>) -> bool {
    let Some(join) = op.as_join() else { return false };
    join.kind() == Kind::Inner
        && join.conjuncts().iter().all(|&conjunct| equality(exprs.nodes(conjunct)).is_some())
}

/// Plans the region whose root is join `root`, absorbing equalities from
/// filters directly above it or between its inner joins, and rebuilds it if
/// planning finds a plan. Returns whether it did.
#[expect(clippy::too_many_lines, reason = "gathers region, filter equalities, plans, and rewires")]
fn plan_region(
    plan_env: &QueryPlanEnv<'_>,
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: &[Estimate],
    parents: &[u32],
    root: PlanNodeId,
    parent: PlanNodeId,
) -> Result<bool, AllocError> {
    // Its joins, leaves, and filters (above `root` or between its joins).
    let joins = SmallVec::new_in(plan_env, crate::plan::PLAN_NODES_MAX)?;
    let leaves = SmallVec::new_in(plan_env, crate::plan::PLAN_NODES_MAX)?;
    let mut filters = [NONE; 16];
    let mut filter_count = 0usize;
    let mut top_filter = NONE;
    let mut above = parent;
    while above != NONE
        && filter_count < filters.len()
        && at!(plan.nodes, above as usize).op.as_filter().is_some()
    {
        top_filter = above;
        *at_mut!(filters, filter_count) = above;
        filter_count += 1;
        above = *at!(parents, above as usize);
    }
    let pending = SmallVec::new_in(plan_env, crate::plan::PLAN_NODES_MAX)?;
    pending.push(root)?;
    while let Some(id) = pending.pop() {
        joins.push(id)?;
        for &child in at!(plan.nodes, id as usize).children.iter() {
            let start = filter_count;
            let mut cur = child;
            while filter_count < filters.len()
                && at!(plan.nodes, cur as usize).op.as_filter().is_some()
            {
                *at_mut!(filters, filter_count) = cur;
                filter_count += 1;
                cur = *at!(at!(plan.nodes, cur as usize).children, 0);
            }
            if plannable(&plan.exprs, &at!(plan.nodes, cur as usize).op) {
                pending.push(cur)?;
            } else {
                filter_count = start;
                leaves.push(child)?;
            }
        }
    }
    if leaves.len() < 2 || leaves.len() > RELATIONS_MAX {
        return Ok(false);
    }
    // Each column's relation, by the joins' lists of each child's columns.
    let relation_of = plan_env.slice_fill(plan.columns.len(), NONE)?;
    for &id in joins.iter() {
        let node = at!(plan.nodes, id as usize);
        let Some(join) = node.op.as_join() else { failed!() };
        for (side, &child) in node.children.iter().enumerate() {
            let Some(relation) = leaves.iter().position(|&leaf| leaf == child) else { continue };
            for &column in join.all_columns(side) {
                #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
                let relation = relation as u32;
                *at_mut!(relation_of, column as usize) = relation;
            }
        }
    }
    // The equalities the region's joins require, plus equalities absorbed from
    // filters above `root` or between its joins.
    let equalities = SmallVec::<Equality>::new_in(plan_env, crate::expression::EXPR_NODES_MAX)?;
    for &id in joins.iter() {
        let Some(join) = at!(plan.nodes, id as usize).op.as_join() else { failed!() };
        for &conjunct in join.conjuncts() {
            if !add_equality(&plan.exprs, relation_of, equalities, conjunct)? {
                return Ok(false);
            }
        }
    }
    let filters = at!(filters, ..filter_count);
    let (from_filter, remaining) = if filters.is_empty() {
        (false, None)
    } else {
        gather_filter_equalities(env, plan, filters, relation_of, equalities)?
    };
    if leaves.len() == 2 && !from_filter {
        return Ok(false);
    }
    let graph = graph(plan_env, plan.columns.len(), estimates, leaves, equalities)?;
    let tree = match super::plan(plan_env, &graph) {
        Ok(Some(tree)) => tree,
        Ok(None) | Err(Error::Unsupported) => return Ok(false),
        Err(_) => return Err(AllocError),
    };
    let new_root = rebuild(env, plan, joins, leaves, equalities, relation_of, &tree)?;
    let top = match remaining {
        None => new_root,
        Some(op) => {
            let filter_slot = *at!(filters, 0);
            let node = at_mut!(plan.nodes, filter_slot as usize);
            node.op = op;
            *at_mut!(node.children, 0) = new_root;
            filter_slot
        }
    };
    let replaced = if top_filter == NONE { root } else { top_filter };
    match above {
        NONE => plan.root = top,
        parent => {
            let children = &mut at_mut!(plan.nodes, parent as usize).children;
            for child in children.iter_mut().filter(|child| **child == replaced) {
                *child = top;
            }
        }
    }
    Ok(true)
}

/// Adds `conjunct` to `equalities` if it is a cross-relation column equality
/// within the region. Returns whether it was a cross-relation equality.
#[inline(never)]
fn add_equality(
    exprs: &Exprs,
    relation_of: &[u32],
    equalities: &mut SmallVec<Equality>,
    conjunct: Expr,
) -> Result<bool, AllocError> {
    let Some(cols) = equality(exprs.nodes(conjunct)) else { return Ok(false) };
    let columns = [cols[0].min(cols[1]), cols[0].max(cols[1])];
    let relations = columns.map(|c| *at!(relation_of, c as usize));
    if relations[0] == NONE || relations[1] == NONE || relations[0] == relations[1] {
        return Ok(false);
    }
    if !equalities.iter().any(|e| e.columns == columns) {
        equalities.push(Equality { conjunct, columns, relations })?;
    }
    Ok(true)
}

/// Gathers cross-relation equalities from `filters`, returning whether any
/// equality was absorbed along with a `FilterOp` for any remaining conjuncts.
fn gather_filter_equalities<'c>(
    env: &Env,
    plan: &LogicalPlan<'_>,
    filters: &[PlanNodeId],
    relation_of: &[u32],
    equalities: &mut SmallVec<Equality>,
) -> Result<(bool, Option<DynOp<'c>>), AllocError> {
    let mut from_filter = false;
    let mut remaining = SmallVec::new(env, crate::expression::EXPR_NODES_MAX)?;
    for &filter_id in filters {
        let Some(filter) = at!(plan.nodes, filter_id as usize).op.as_filter() else { failed!() };
        for &conjunct in filter.conjuncts.iter() {
            if add_equality(&plan.exprs, relation_of, equalities, conjunct)? {
                from_filter = true;
            } else {
                remaining.push(conjunct)?;
            }
        }
    }
    let op = if remaining.is_empty() {
        None
    } else {
        Some(DynOp::new(env, FilterOp { conjuncts: remaining })?)
    };
    Ok((from_filter, op))
}

/// The query graph of a region's relations, whose estimates are those of
/// `leaves`, joined by `equalities`.
fn graph<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    columns: usize,
    estimates: &[Estimate],
    leaves: &[PlanNodeId],
    equalities: &[Equality],
) -> Result<QueryGraph<'p>, AllocError> {
    let graph = QueryGraph::new(plan_env)?;
    for &leaf in leaves {
        let estimate = at!(estimates, leaf as usize);
        // A filter lowers a relation's estimate, but not the most it can
        // have: its rows before filters.
        let rows = estimate.rows;
        graph.relations.push(Relation { rows: rows.estimated, max_rows: rows.max })?;
    }
    // Each column's equivalence set: columns joined by equality, directly or
    // through others, hold the same values.
    let set_of = plan_env.slice_fill(columns, NONE)?;
    for equality in equalities {
        let [a, b] = equality.columns.map(|column| *at!(set_of, column as usize));
        let set = match (a, b) {
            (NONE, NONE) => {
                #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
                let set = graph.equivalences.len() as u32;
                graph.equivalences.push(EquivalenceSet { domain: u64::MAX })?;
                set
            }
            (NONE, set) | (set, NONE) => set,
            (a, b) => {
                // Merges `b` into `a`.
                for set in set_of.iter_mut().filter(|set| **set == b) {
                    *set = a;
                }
                a
            }
        };
        for &column in &equality.columns {
            *at_mut!(set_of, column as usize) = set;
        }
    }
    // A set's domain: the fewest values any of its columns can take. A
    // column of known bounds takes at most those within them, and at most
    // its relation's rows before filters, as DuckDB has it; a unique column
    // takes those rows; any other column is assumed to take as many values
    // as its relation has rows.
    for equality in equalities {
        for (&column, &relation) in equality.columns.iter().zip(&equality.relations) {
            let estimate = at!(estimates, *at!(leaves, relation as usize) as usize);
            let rows = estimate.rows;
            let span = estimate.span(column);
            let bound = match span {
                Some(span) => span.min(rows.max),
                None if estimate.key(column) >= Key::Unique => rows.max,
                None => rows.estimated,
            };
            let set = at_mut!(graph.equivalences, *at!(set_of, column as usize) as usize);
            set.domain = set.domain.min(bound.max(1));
        }
    }
    for equality in equalities {
        let (mut left, mut right) = (RelationSet::new(), RelationSet::new());
        let ([a, b], [column, _]) = (equality.relations, equality.columns);
        left.insert(plan_env, a)?;
        right.insert(plan_env, b)?;
        let equivalence = *at!(set_of, column as usize);
        graph.edges.push(JoinEdge { left, right, equivalence })?;
    }
    Ok(graph)
}

/// Rebuilds a region as the join tree `tree`, in the slots of its joins,
/// `joins`, and returns its root. Each join of the tree requires the
/// equalities its two sides bring together, and outputs all their
/// relations' columns, for pruning to trim.
fn rebuild(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    joins: &[PlanNodeId],
    leaves: &[PlanNodeId],
    equalities: &[Equality],
    relation_of: &[u32],
    tree: &JoinTree<'_>,
) -> Result<PlanNodeId, AllocError> {
    let nodes = &tree.nodes;
    check!(!nodes.is_empty() && nodes.len() < TREE_MAX);
    // Each tree node's plan node, and the relations under it, a bit each: a
    // region has at most `RELATIONS_MAX` relations.
    let mut built = [(NONE, 0_u64); TREE_MAX];
    let mut slots = joins.iter().copied();
    // The tree's nodes, each after its sides, from the root, which is last.
    let mut pending = [(0, false); 2 * TREE_MAX];
    #[expect(clippy::cast_possible_truncation, reason = "at most a tree's nodes")]
    let mut count = {
        *at_mut!(pending, 0) = (nodes.len() as u32 - 1, false);
        1
    };
    while count > 0 {
        count -= 1;
        let (i, sides_built) = *at!(pending, count);
        let node = at!(nodes, i as usize);
        let (left, right) = match node.kind {
            JoinNode::Relation(relation) => {
                *at_mut!(built, i as usize) = (*at!(leaves, relation as usize), 1 << relation);
                continue;
            }
            JoinNode::Join { left, right } => (left, right),
        };
        if !sides_built {
            for next in [(i, true), (left, false), (right, false)] {
                *at_mut!(pending, count) = next;
                count += 1;
            }
            continue;
        }
        let ((left, under_left), (right, under_right)) =
            (*at!(built, left as usize), *at!(built, right as usize));
        // The equalities whose relations it joins, one on each side: only
        // the lowest join that has both splits them so.
        let mut conjuncts = SmallVec::fixed(env, equalities.len())?;
        for equality in equalities {
            let [a, b] = equality.relations.map(|relation| 1_u64 << relation);
            if (a & under_left != 0 && b & under_right != 0)
                || (a & under_right != 0 && b & under_left != 0)
            {
                conjuncts.push(equality.conjunct)?;
            }
        }
        let columns =
            [columns_of(env, relation_of, under_left)?, columns_of(env, relation_of, under_right)?];
        let op = JoinOp::new(env, Kind::Inner, conjuncts, columns)?;
        let Some(slot) = slots.next() else { failed!() };
        let plan_node = at_mut!(plan.nodes, slot as usize);
        plan_node.op = DynOp::new(env, op)?;
        plan_node.children = crate::plan::Children::from_slice(&[left, right])?;
        *at_mut!(built, i as usize) = (slot, under_left | under_right);
    }
    Ok(at!(built, nodes.len() - 1).0)
}

/// The columns of the relations of `under`, a bit each.
fn columns_of(
    env: &Env,
    relation_of: &[u32],
    under: u64,
) -> Result<SmallVec<ColumnId>, AllocError> {
    let of = |&relation: &u32| relation != NONE && under >> relation & 1 != 0;
    let mut columns = SmallVec::fixed(env, relation_of.iter().filter(|r| of(r)).count())?;
    #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
    columns.extend_within(
        (0..relation_of.len()).filter(|&c| of(at!(relation_of, c))).map(|c| c as ColumnId),
    );
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::String;

    use super::*;
    use crate::column::{Bounds, DataType, Forms};
    use crate::context::Context;
    use crate::expression::{ExprOp, ExprStep};
    use crate::plan::{ScanColumn, ScanOp, conjuncts_of};
    use crate::row_batch::RowBatch;
    use crate::scannable::{DynScannable, Scannable, Summary};

    /// A table of `rows` rows and two columns, which it says only through
    /// `summary`: each column's values lie in its `bounds`, if known.
    struct Summarized {
        rows: i64,
        bounds: [Option<Bounds>; 2],
    }

    impl Scannable for Summarized {
        type State<'s>
            = ()
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            2
        }

        fn column_name(&self, _: u32) -> &'static str {
            "a"
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut Context, _: &[(u32, Forms)]) -> Result<(), Error> {
            Ok(())
        }

        fn next(
            &self,
            _: &mut Context,
            _: &[(u32, Forms)],
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<bool, Error> {
            Ok(false)
        }

        fn summary(&self, column: Option<u32>) -> Option<Summary> {
            let bounds = column.and_then(|column| *at!(self.bounds, column as usize));
            Some(Summary { rows: self.rows, bounds })
        }
    }

    /// The order the planner joins `tables` in, joined along a chain, each
    /// table's second column to the next's first, as nested tables by their
    /// rows.
    fn planned(tables: &[DynScannable<'_>]) -> String {
        let env = Env::current();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut root: Option<(PlanNodeId, SmallVec<ColumnId>)> = None;
        let mut previous = 0;
        for table in tables {
            let a = plan.add_column("a", DataType::Int64, false).unwrap();
            let b = plan.add_column("b", DataType::Int64, false).unwrap();
            let scanned = [a, b].into_iter().zip(0..2).map(|(binding, column)| ScanColumn {
                column,
                binding: binding.column.0,
                forms: Forms::FLAT,
            });
            let columns = SmallVec::fixed_from(env, scanned).unwrap();
            let scan = DynOp::new(env, ScanOp::new(table, columns)).unwrap();
            let scan = plan.add_node(scan, &[]).unwrap();
            plan.output.push(a).unwrap();
            let Some((left, left_columns)) = root.take() else {
                root = Some((
                    scan,
                    SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap(),
                ));
                previous = b.column.0;
                continue;
            };
            let column = |id| ExprStep::new(ExprOp::Column, id, 0, 0);
            let nodes = [column(previous), column(a.column.0), ExprStep::new(ExprOp::Eq, 0, 1, 0)];
            let condition = plan.exprs.add(&nodes).unwrap();
            let conjuncts = conjuncts_of(env, &plan.exprs, condition).unwrap();
            let mut all = SmallVec::new(env, crate::containers::SMALL_VEC_MAX).unwrap();
            for &column in left_columns.iter().chain(&[a.column.0, b.column.0]) {
                all.push(column).unwrap();
            }
            let right = SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap();
            let join = JoinOp::new(env, Kind::Inner, conjuncts, [left_columns, right]).unwrap();
            let join = plan.add_node(DynOp::new(env, join).unwrap(), &[left, scan]).unwrap();
            root = Some((join, all));
            previous = b.column.0;
        }
        let plan_env = QueryPlanEnv::new(env);
        crate::optimize::optimize(&plan_env, env, &mut plan).unwrap();
        shape(&plan, plan.root)
    }

    /// The joins under `node` as nested tables, each by its rows.
    fn shape(plan: &LogicalPlan<'_>, node: PlanNodeId) -> String {
        let node = at!(plan.nodes, node as usize);
        if node.children.is_empty() {
            return format!("{}", node.op.summary(None).unwrap().rows);
        }
        let mut sides = node.children.iter().map(|&child| shape(plan, child));
        let (Some(a), Some(b)) = (sides.next(), sides.next()) else { failed!() };
        // In either order: each join chooses its build side later.
        if a < b { format!("({a} {b})") } else { format!("({b} {a})") }
    }

    #[test]
    fn bounds_a_domain_by_the_values_its_columns_can_take() {
        // A chain 1000 - 500 - 2000: the first join's key has 5 values, so
        // joining the 1000 and the 500 first makes 100,000 rows.
        let table =
            |rows, bounds| DynScannable::new(Env::current(), Summarized { rows, bounds }).unwrap();
        let few = Some(Bounds { min: 1, max: 5 });
        let order = |known: bool| {
            let few = few.filter(|_| known);
            planned(&[table(1000, [None, few]), table(500, [few, None]), table(2000, [None, None])])
        };
        // Without bounds, a key is taken to have as many values as the
        // smaller side has rows.
        assert_eq!(order(false), "((1000 500) 2000)");
        assert_eq!(order(true), "((2000 500) 1000)");
    }

    #[test]
    fn plans_cross_joins_with_where_equalities_as_one_region() {
        let env = Env::current();
        let table =
            |rows| DynScannable::new(env, Summarized { rows, bounds: [None, None] }).unwrap();
        let tables = [table(10_000), table(100), table(50)];
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut root: Option<(PlanNodeId, SmallVec<ColumnId>)> = None;
        let mut cols = alloc::vec::Vec::new();
        for t in &tables {
            let a = plan.add_column("a", DataType::Int64, false).unwrap();
            let b = plan.add_column("b", DataType::Int64, false).unwrap();
            let scanned = [a, b].into_iter().zip(0..2).map(|(binding, column)| ScanColumn {
                column,
                binding: binding.column.0,
                forms: Forms::FLAT,
            });
            let scan = DynOp::new(env, ScanOp::new(t, SmallVec::fixed_from(env, scanned).unwrap()))
                .unwrap();
            let scan = plan.add_node(scan, &[]).unwrap();
            plan.output.push(a).unwrap();
            cols.push((a.column.0, b.column.0));
            let Some((left, left_columns)) = root.take() else {
                root = Some((
                    scan,
                    SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap(),
                ));
                continue;
            };
            let mut all = SmallVec::new(env, crate::containers::SMALL_VEC_MAX).unwrap();
            for &c in left_columns.iter().chain(&[a.column.0, b.column.0]) {
                all.push(c).unwrap();
            }
            let right = SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap();
            let empty = SmallVec::fixed(env, 0).unwrap();
            let join = JoinOp::new(env, Kind::Inner, empty, [left_columns, right]).unwrap();
            let join = plan.add_node(DynOp::new(env, join).unwrap(), &[left, scan]).unwrap();
            root = Some((join, all));
        }
        let (join_root, _) = root.unwrap();
        let col = |id| ExprStep::new(ExprOp::Column, id, 0, 0);
        // WHERE t0.b = t1.a AND t1.b = t2.a
        let steps = [
            col(cols[0].1),
            col(cols[1].0),
            ExprStep::new(ExprOp::Eq, 0, 1, 0),
            col(cols[1].1),
            col(cols[2].0),
            ExprStep::new(ExprOp::Eq, 3, 4, 0),
            ExprStep::new(ExprOp::And, 2, 5, 0),
        ];
        let cond = plan.exprs.add(&steps).unwrap();
        let filter = FilterOp::new(env, &plan.exprs, cond).unwrap();
        plan.root = plan.add_node(DynOp::new(env, filter).unwrap(), &[join_root]).unwrap();
        let plan_env = QueryPlanEnv::new(env);
        crate::optimize::optimize(&plan_env, env, &mut plan).unwrap();
        // Both equalities absorbed into joins (no FilterOp left) and reordered
        // to join the smaller tables (100, 50) before 10000.
        assert!(at!(plan.nodes, plan.root as usize).op.as_filter().is_none());
        assert_eq!(shape(&plan, plan.root), "((100 50) 10000)");
    }
}
