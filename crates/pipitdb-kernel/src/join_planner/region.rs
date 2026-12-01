//! The planner's first and last stages: gathering each region of inner
//! joins and filters in a plan into one soup of relations and conditions,
//! and rebuilding it in the order planned, each condition where it's
//! cheapest: as low as its relations allow.

use crate::allocator::AllocError;
use crate::containers::{Array, SmallVec};
use crate::env::Env;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::{EXPR_NODES_MAX, Expr, ExprOp, ExprStep, Exprs, columns_of};
use crate::join::{JoinKind as Kind, JoinOp, equality};
use crate::plan::{Children, ColumnId, Conjuncts, DynOp, FilterOp, LogicalPlan, Op};
use crate::plan::{PLAN_NODES_MAX, PlanNode, PlanNodeId};
use crate::scannable::Key;

use super::egraph::{EGraph, parts};
use super::{EquivalenceSet, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation, RelationSet};

/// No relation, or no node.
const NONE: u32 = u32::MAX;

/// The most relations a region the planner reorders has, a bit each of a
/// word. A bigger one keeps the order it's written in.
const RELATIONS_MAX: usize = 64;

/// The most nodes a region's join tree has: a leaf for each relation, and a
/// join for each but one.
const TREE_MAX: usize = 2 * RELATIONS_MAX;

/// The share of rows a condition between relations other than an equality
/// keeps, as a filter's `keep_some` has it.
const OTHER_DOMAIN: u64 = 2;

/// An equality between two columns, of different relations, that the
/// region requires, written or implied by others.
#[derive(Clone, Copy)]
struct Equality {
    /// The conjunct that requires it.
    conjunct: Expr,
    /// Its columns.
    columns: [ColumnId; 2],
    /// The relation each of `columns` is of.
    relations: [u32; 2],
    /// The equivalence set of its columns.
    set: u32,
}

/// Plans each region of `plan`, given each node's estimate, and rebuilds
/// it in the order planned. Returns whether any was, which leaves the plan
/// to order and prune again.
pub(crate) fn plan_regions(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: &[Estimate],
) -> Result<bool, AllocError> {
    let count = plan.nodes.len();
    let mut parents = Array::from_fn(env, count, |_| NONE)?;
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
        // A region is planned from its root, which nothing of it reads.
        if plannable(plan, id) && (parent == NONE || !plannable(plan, parent)) {
            changed |= plan_region(env, plan, estimates, id, parent)?;
        }
    }
    Ok(changed)
}

/// Whether node `id` is of a region: an inner join, or a filter of one.
fn plannable(plan: &LogicalPlan<'_>, mut id: PlanNodeId) -> bool {
    loop {
        let node = at!(plan.nodes, id as usize);
        if let Some(join) = node.op.as_join() {
            return join.kind() == Kind::Inner;
        }
        if node.op.as_filter().is_none() || node.children.len() != 1 {
            return false;
        }
        id = *at!(node.children, 0);
    }
}

/// Plans the region whose root is `root`, and rebuilds it. Returns whether
/// it did.
fn plan_region(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: &[Estimate],
    root: PlanNodeId,
    parent: PlanNodeId,
) -> Result<bool, AllocError> {
    // Its joins, its conditions, and its relations: the children of its
    // joins that aren't of it.
    let mut joins = SmallVec::new(env, PLAN_NODES_MAX)?;
    let mut leaves = SmallVec::new(env, PLAN_NODES_MAX)?;
    let mut conjuncts = SmallVec::new(env, EXPR_NODES_MAX)?;
    let mut pending = SmallVec::new(env, PLAN_NODES_MAX)?;
    pending.push(root)?;
    while let Some(id) = pending.pop() {
        let node = at!(plan.nodes, id as usize);
        let of_node = match (node.op.as_join(), node.op.as_filter()) {
            (Some(join), _) => {
                joins.push(id)?;
                join.conjuncts()
            }
            (None, Some(filter)) => &filter.conjuncts[..],
            (None, None) => failed!(),
        };
        conjuncts.extend_from_slice(of_node)?;
        for &child in node.children.iter() {
            if plannable(plan, child) { pending.push(child)? } else { leaves.push(child)? }
        }
    }
    if leaves.len() > RELATIONS_MAX {
        return Ok(false);
    }
    let relation_of = relations(env, plan, &joins, &leaves)?;
    let mut egraph = EGraph::new(env)?;
    if !saturate(env, &plan.exprs, &mut egraph, &mut conjuncts)? {
        return Ok(false);
    }
    let Some((mut equalities, others)) =
        classify(env, plan, &relation_of, &mut egraph, &conjuncts)?
    else {
        return Ok(false);
    };
    imply_equalities(env, plan, &relation_of, &mut equalities)?;
    // Each relation's rows, after the conditions on it alone.
    let mut filtered = SmallVec::fixed(env, leaves.len())?;
    for (relation, &leaf) in (0..).zip(leaves.iter()) {
        let estimate = *at!(estimates, leaf as usize);
        let filter = FilterOp { conjuncts: alone(env, &others, relation)? };
        let estimate = filter.estimate(&plan.exprs, &[estimate]).unwrap_or(estimate);
        filtered.extend_within(core::iter::once(estimate.rows.estimated));
    }
    let graph =
        graph(env, plan.columns.len(), estimates, &leaves, &filtered, &equalities, &others)?;
    let tree = match super::plan(env, &graph) {
        Ok(Some(tree)) => tree,
        Ok(None) | Err(Error::Unsupported) => written(env, leaves.len())?,
        Err(_) => return Err(AllocError),
    };
    let soup = Soup { joins: &joins, leaves: &leaves, relation_of: &relation_of };
    let new_root = rebuild(env, plan, &soup, &equalities, &others, &tree)?;
    // The new root takes the old one's place.
    match parent {
        NONE => plan.root = new_root,
        parent => {
            let children = &mut at_mut!(plan.nodes, parent as usize).children;
            for child in children.iter_mut().filter(|child| **child == root) {
                *child = new_root;
            }
        }
    }
    Ok(true)
}

/// Each column's relation, by the lists of each child's columns of the
/// region's `joins`, or `NONE`.
fn relations(
    env: &Env,
    plan: &LogicalPlan<'_>,
    joins: &[PlanNodeId],
    leaves: &[PlanNodeId],
) -> Result<Array<u32>, AllocError> {
    let mut relation_of = Array::from_fn(env, plan.columns.len(), |_| NONE)?;
    for &id in joins {
        let node = at!(plan.nodes, id as usize);
        let Some(join) = node.op.as_join() else { failed!() };
        for (side, &child) in node.children.iter().enumerate() {
            let Some(relation) = leaves.iter().position(|&leaf| leaf == child) else { continue };
            for &column in join.all_columns(side) {
                #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
                let relation = relation as u32;
                *at_mut!(relation_of, column as usize) = relation;
            }
        }
    }
    Ok(relation_of)
}

/// The equalities of `conjuncts` between relations, and the others, each
/// with the relations it reads, a bit each; `None` if one reads a column of
/// none.
#[expect(clippy::type_complexity, reason = "two lists")]
fn classify(
    env: &Env,
    plan: &LogicalPlan<'_>,
    relation_of: &[u32],
    egraph: &mut EGraph,
    conjuncts: &[Expr],
) -> Result<Option<(SmallVec<Equality>, SmallVec<(Expr, u64)>)>, AllocError> {
    let mut equalities = SmallVec::new(env, EXPR_NODES_MAX)?;
    let mut others = SmallVec::new(env, EXPR_NODES_MAX)?;
    for &conjunct in conjuncts {
        let nodes = plan.exprs.nodes(conjunct);
        let mut mask = Some(0_u64);
        columns_of(nodes, conjunct.root, &mut |column| {
            let relation = *at!(relation_of, column as usize);
            mask = mask.filter(|_| relation != NONE).map(|mask| mask | 1 << relation);
        });
        let Some(mask) = mask else { return Ok(None) };
        let relations = equality(nodes).map(|c| c.map(|c| *at!(relation_of, c as usize)));
        match (equality(nodes), relations) {
            (Some(columns), Some(relations)) if relations[0] != relations[1] => {
                let Some(set) = egraph.column(&plan.exprs, columns[0]) else { return Ok(None) };
                let set = egraph.find(set);
                equalities.push(Equality { conjunct, columns, relations, set })?;
            }
            _ => others.push((conjunct, mask))?,
        }
    }
    Ok(Some((equalities, others)))
}

/// Rewrites `conjuncts` in `egraph` to saturation: columns required equal
/// are merged, and a conjunct common to every branch of an `OR` becomes
/// one of its own, unless it's one already. Returns `false` if there
/// wasn't room.
fn saturate(
    env: &Env,
    exprs: &Exprs,
    egraph: &mut EGraph,
    conjuncts: &mut SmallVec<Expr>,
) -> Result<bool, AllocError> {
    for &conjunct in conjuncts.iter() {
        let Some([a, b]) = equality(exprs.nodes(conjunct)) else { continue };
        let (Some(a), Some(b)) = (egraph.column(exprs, a), egraph.column(exprs, b)) else {
            return Ok(false);
        };
        egraph.union(a, b);
    }
    // The class of each conjunct, and each `OR`'s nodes' classes.
    let mut tops = SmallVec::new(env, EXPR_NODES_MAX)?;
    let mut ors = SmallVec::new(env, EXPR_NODES_MAX)?;
    for &conjunct in conjuncts.iter() {
        let Some(classes) = egraph.classes(env, exprs, conjunct)? else { return Ok(false) };
        tops.push(egraph.find(*at!(classes, conjunct.root as usize)))?;
        if at!(exprs.nodes(conjunct), conjunct.root as usize).op == ExprOp::Or {
            ors.push((conjunct, classes))?;
        }
    }
    for (or, classes) in ors.iter() {
        let nodes = exprs.nodes(*or);
        let class = |node: u32| egraph.find(*at!(classes, node as usize));
        let mut first = None;
        parts(nodes, ExprOp::Or, or.root, &mut |node| _ = first.get_or_insert(node));
        let Some(first) = first else { failed!() };
        let mut common = SmallVec::new(env, EXPR_NODES_MAX)?;
        let mut failed = Ok(());
        parts(nodes, ExprOp::And, first, &mut |candidate| {
            let mut everywhere = true;
            parts(nodes, ExprOp::Or, or.root, &mut |disjunct| {
                let mut found = false;
                parts(nodes, ExprOp::And, disjunct, &mut |n| found |= class(n) == class(candidate));
                everywhere &= found;
            });
            if everywhere && !tops.contains(&class(candidate)) && failed.is_ok() {
                failed = common.push(candidate);
            }
        });
        failed?;
        for &node in common.iter() {
            tops.push(class(node))?;
            conjuncts.push(Expr { root: node, ..*or })?;
        }
    }
    Ok(true)
}

/// Adds to `equalities` those their sets imply between columns of other
/// relations, of one type, that none requires directly.
fn imply_equalities(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    relation_of: &[u32],
    equalities: &mut SmallVec<Equality>,
) -> Result<(), AllocError> {
    let mut members = SmallVec::new(env, EXPR_NODES_MAX)?;
    for equality in equalities.iter() {
        for column in equality.columns {
            if !members.contains(&(equality.set, column)) {
                members.push((equality.set, column))?;
            }
        }
    }
    for (i, &(set, a)) in members.iter().enumerate() {
        for &(other, b) in at!(members, i + 1..) {
            let relations = [a, b].map(|c| *at!(relation_of, c as usize));
            let data_type = at!(plan.columns, a as usize).data_type;
            let written = equalities.iter().any(|e| e.columns == [a, b] || e.columns == [b, a]);
            if other != set
                || relations[0] == relations[1]
                || data_type != at!(plan.columns, b as usize).data_type
                || written
            {
                continue;
            }
            let read =
                |column| ExprStep { data_type, ..ExprStep::new(ExprOp::Column, column, 0, 0) };
            let nodes = [read(a), read(b), ExprStep::new(ExprOp::Eq, 0, 1, 0)];
            let conjunct = plan.exprs.add(&nodes)?;
            equalities.push(Equality { conjunct, columns: [a, b], relations, set })?;
        }
    }
    Ok(())
}

/// The conditions of `others` on relation `relation` alone.
fn alone(env: &Env, others: &[(Expr, u64)], relation: u32) -> Result<Conjuncts, AllocError> {
    let on = |&&(_, mask): &&(Expr, u64)| mask == 1 << relation;
    let mut conjuncts = SmallVec::fixed(env, others.iter().filter(on).count())?;
    conjuncts.extend_within(others.iter().filter(on).map(|&(conjunct, _)| conjunct));
    Ok(conjuncts)
}

/// The tree that joins `relations` relations in the order they're found.
fn written(env: &Env, relations: usize) -> Result<JoinTree, AllocError> {
    let mut tree = JoinTree::new(env, relations)?;
    let mut left = tree.add(JoinNode::Relation(0), 0.0);
    #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
    for relation in 1..relations as u32 {
        let right = tree.add(JoinNode::Relation(relation), 0.0);
        left = tree.add(JoinNode::Join { left, right }, 0.0);
    }
    Ok(tree)
}

/// The query graph of a region's relations, whose estimates are those of
/// `leaves`, `filtered` to the rows its conditions on each alone keep,
/// joined by `equalities` and `others`.
fn graph(
    env: &Env,
    columns: usize,
    estimates: &[Estimate],
    leaves: &[PlanNodeId],
    filtered: &[u64],
    equalities: &[Equality],
    others: &[(Expr, u64)],
) -> Result<QueryGraph, AllocError> {
    let mut graph = QueryGraph::new(env)?;
    for (&leaf, &rows) in leaves.iter().zip(filtered) {
        // A filter lowers a relation's estimate, but not the most it can
        // have: its rows before filters.
        let max_rows = at!(estimates, leaf as usize).rows.max;
        graph.relations.push(Relation { rows, max_rows })?;
    }
    // Each set's equivalence, in the order first seen.
    let mut set_of = Array::from_fn(env, columns.max(1), |_| NONE)?;
    let mut sets = SmallVec::new(env, EXPR_NODES_MAX)?;
    for equality in equalities {
        if !sets.contains(&equality.set) {
            sets.push(equality.set)?;
            graph.equivalences.push(EquivalenceSet { domain: u64::MAX })?;
        }
    }
    // A set's domain: the fewest values any of its columns can take. A
    // column of known bounds takes at most those within them, and at most
    // its relation's rows before filters, as DuckDB has it; a unique column
    // takes those rows; any other column is assumed to take as many values
    // as its relation has rows.
    for equality in equalities {
        #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
        let set = sets.iter().position(|&set| set == equality.set).unwrap_or(0) as u32;
        for (&column, &relation) in equality.columns.iter().zip(&equality.relations) {
            *at_mut!(set_of, column as usize) = set;
            let estimate = at!(estimates, *at!(leaves, relation as usize) as usize);
            let rows = estimate.rows;
            let bound = match estimate.span(column) {
                Some(span) => span.min(rows.max),
                None if estimate.key(column) >= Key::Unique => rows.max,
                None => rows.estimated,
            };
            let set = at_mut!(graph.equivalences, set as usize);
            set.domain = set.domain.min(bound.max(1));
        }
    }
    for equality in equalities {
        let (mut left, mut right) = (RelationSet::new(env)?, RelationSet::new(env)?);
        let ([a, b], [column, _]) = (equality.relations, equality.columns);
        left.insert(a)?;
        right.insert(b)?;
        let equivalence = *at!(set_of, column as usize);
        graph.edges.push(JoinEdge { left, right, equivalence })?;
    }
    // Each other condition between two relations keeps a share of rows of
    // its own.
    for &(_, mask) in others.iter().filter(|(_, mask)| mask.count_ones() == 2) {
        let (mut left, mut right) = (RelationSet::new(env)?, RelationSet::new(env)?);
        left.insert(mask.trailing_zeros())?;
        right.insert(mask.ilog2())?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
        let equivalence = graph.equivalences.len() as u32;
        graph.equivalences.push(EquivalenceSet { domain: OTHER_DOMAIN })?;
        graph.edges.push(JoinEdge { left, right, equivalence })?;
    }
    Ok(graph)
}

/// What a region's rebuild takes the place of.
struct Soup<'s> {
    /// Its joins' nodes, whose slots the new joins take.
    joins: &'s [PlanNodeId],
    /// Its relations' nodes.
    leaves: &'s [PlanNodeId],
    /// Each column's relation, or `NONE`.
    relation_of: &'s [u32],
}

/// Rebuilds a region as the join tree `tree`, in the slots of its joins,
/// and returns its root. Each condition goes as low as its relations allow:
/// on one relation alone, to a filter above it; on more, to the lowest
/// join that brings them together, which takes one equality of each
/// equivalence set its sides share. Each join outputs all its relations'
/// columns, for pruning to trim.
fn rebuild(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    soup: &Soup<'_>,
    equalities: &[Equality],
    others: &[(Expr, u64)],
    tree: &JoinTree,
) -> Result<PlanNodeId, AllocError> {
    let nodes = &tree.nodes;
    check!(!nodes.is_empty() && nodes.len() < TREE_MAX);
    // Each tree node's plan node, and the relations under it, a bit each.
    let mut built = [(NONE, 0_u64); TREE_MAX];
    let mut slots = soup.joins.iter().copied();
    let mut placed = SmallVec::fixed_from(env, others.iter().map(|_| false))?;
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
        let (left, right) = match at!(nodes, i as usize).kind {
            JoinNode::Relation(relation) => {
                let leaf = filter_leaf(env, plan, soup, others, &mut placed, relation)?;
                *at_mut!(built, i as usize) = (leaf, 1 << relation);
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
        let under = under_left | under_right;
        let mut conjuncts = SmallVec::fixed(env, equalities.len() + others.len())?;
        let mut sets = SmallVec::fixed(env, equalities.len())?;
        for equality in equalities {
            let [a, b] = equality.relations.map(|relation| 1_u64 << relation);
            let spans = (a & under_left != 0 && b & under_right != 0)
                || (a & under_right != 0 && b & under_left != 0);
            if spans && !sets.contains(&equality.set) {
                sets.extend_within(core::iter::once(equality.set));
                conjuncts.extend_within(core::iter::once(equality.conjunct));
            }
        }
        for (placed, &(conjunct, mask)) in placed.iter_mut().zip(others) {
            if !*placed && mask & !under == 0 {
                *placed = true;
                conjuncts.extend_within(core::iter::once(conjunct));
            }
        }
        let columns = [
            columns_of_relations(env, soup.relation_of, under_left)?,
            columns_of_relations(env, soup.relation_of, under_right)?,
        ];
        let op = JoinOp::new(env, Kind::Inner, conjuncts, columns)?;
        let Some(slot) = slots.next() else { failed!() };
        let plan_node = at_mut!(plan.nodes, slot as usize);
        plan_node.op = DynOp::new(env, op)?;
        plan_node.children = Children::from_slice(&[left, right])?;
        *at_mut!(built, i as usize) = (slot, under);
    }
    Ok(at!(built, nodes.len() - 1).0)
}

/// Relation `relation`'s node, under a filter of the conditions of
/// `others` on it alone, if any, which are then `placed`.
fn filter_leaf(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    soup: &Soup<'_>,
    others: &[(Expr, u64)],
    placed: &mut [bool],
    relation: u32,
) -> Result<PlanNodeId, AllocError> {
    let leaf = *at!(soup.leaves, relation as usize);
    for (placed, _) in placed.iter_mut().zip(others).filter(|(_, o)| o.1 == 1 << relation) {
        *placed = true;
    }
    let conjuncts = alone(env, others, relation)?;
    if conjuncts.is_empty() {
        return Ok(leaf);
    }
    let op = DynOp::new(env, FilterOp { conjuncts })?;
    plan.nodes.push(PlanNode { op, children: Children::from_slice(&[leaf])? })?;
    #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
    Ok(plan.nodes.len() as PlanNodeId - 1)
}

/// The columns of the relations of `under`, a bit each.
fn columns_of_relations(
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
        crate::optimize::optimize(env, &mut plan).unwrap();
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
}
