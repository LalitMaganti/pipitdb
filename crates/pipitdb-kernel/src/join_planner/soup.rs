//! The soup: each block of inner joins, cross joins and filters is lifted
//! out of the plan as its relations and its conditions, then built again
//! from scratch: joined in the order planned, each condition at the lowest
//! point that has every relation it reads.

use crate::allocator::AllocError;
use crate::containers::{Array, SmallVec, SpillVec};
use crate::env::Env;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::{EXPR_NODES_MAX, Expr, ExprOp, ExprStep, columns_of, conjuncts};
use crate::join::{JoinKind as Kind, JoinOp, equality};
use crate::optimize::Needed;
use crate::plan::{ColumnId, Conjuncts, DynOp, FilterOp, LogicalPlan, PLAN_NODES_MAX, PlanNodeId};
use crate::scannable::Key;

use super::{EquivalenceSet, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation, RelationSet};

/// No relation, or no node.
const NONE: u32 = u32::MAX;

/// The most relations a block has, a bit each of a word. A bigger one is
/// left as written.
const RELATIONS_MAX: usize = 64;

/// How many nodes' parents finding blocks holds in place, as most plans
/// have no more.
const NODES_INLINE: usize = 64;

/// The most equalities found in common to an `OR`'s branches.
const COMMON_MAX: usize = 8;

/// A conjunct of a block's filters and joins.
#[derive(Clone, Copy)]
struct Condition {
    /// The conjunct.
    conjunct: Expr,
    /// The relations it reads, a bit each: all of them if it reads a column
    /// of none, or no column.
    reads: u64,
    /// For an equality of two relations' columns: its columns, and their
    /// relations.
    equality: Option<([ColumnId; 2], [u32; 2])>,
}

/// A block, lifted out of its plan.
struct Block {
    /// Its relations: the nodes below it that aren't of it.
    leaves: SmallVec<PlanNodeId>,
    /// The node each relation is read from as written, above its filters,
    /// whose estimate is the relation's.
    tops: SmallVec<PlanNodeId>,
    /// Every conjunct of its filters and joins.
    conditions: SmallVec<Condition>,
    /// Each column's relation, `NONE` for a column of none.
    relation_of: Array<u32>,
    /// Its joins, as written.
    written: JoinTree,
}

/// Builds each block of `plan` again. Without `estimates`, its joins keep
/// the order written; with them, they're joined in the order planned, and
/// blocks the planner has no plan for are left as they are. Returns whether
/// any changed, which leaves the plan to prune again.
pub(crate) fn plan_blocks(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: Option<&[Estimate]>,
) -> Result<bool, AllocError> {
    let count = plan.nodes.len();
    let mut parents = SpillVec::<u32, NODES_INLINE>::filled(env, PLAN_NODES_MAX, count, NONE)?;
    for (id, node) in (0..).zip(plan.nodes.iter()) {
        for &child in node.children.iter() {
            *at_mut!(parents, child as usize) = id;
        }
    }
    let mut marks = Array::from_fn(env, count, |_| NONE)?;
    if let Some(estimates) = estimates {
        for id in 0..count {
            *at_mut!(marks, id) = semi(env, plan, estimates, &parents, id)?;
        }
    }
    let mut changed = false;
    // New nodes are added past `count`, so the ids below it stay.
    for id in 0..count {
        let parent = *at!(parents, id);
        let of_block = |id: u32| {
            let op = &at!(plan.nodes, id as usize).op;
            let inner = op.as_join().is_some_and(|join| join.kind() == Kind::Inner);
            op.as_filter().is_some() || inner || at!(marks, id as usize) != &NONE
        };
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = id as PlanNodeId;
        if of_block(id) && (parent == NONE || !of_block(parent)) {
            changed |= plan_block(env, plan, estimates, &marks, id, parent)?;
        }
    }
    Ok(changed)
}

/// If node `id` is a mark join used only as a condition of the filter above
/// it, where null and false both drop a row, on an equality with a unique
/// column of its second child: its mark. It's then an inner join, as each
/// row pairs with one row at most. Else `NONE`.
fn semi(
    env: &Env,
    plan: &LogicalPlan<'_>,
    estimates: &[Estimate],
    parents: &[u32],
    id: usize,
) -> Result<u32, AllocError> {
    let node = at!(plan.nodes, id);
    let Some(join) = node.op.as_join().filter(|join| join.kind() == Kind::Mark) else {
        return Ok(NONE);
    };
    let (Some(mark), &[conjunct]) = (join.mark(), join.conjuncts()) else { return Ok(NONE) };
    let Some(columns) = equality(plan.exprs.nodes(conjunct)) else { return Ok(NONE) };
    let built = *at!(node.children, 1) as usize;
    let unique = columns.iter().any(|&column| {
        join.all_columns(1).contains(&column) && at!(estimates, built).key(column) >= Key::Unique
    });
    let parent = *at!(parents, id);
    let Some(filter) = plan.nodes.get(parent as usize).and_then(|node| node.op.as_filter()) else {
        return Ok(NONE);
    };
    if !unique || plan.output.iter().any(|named| named.column.0 == mark) {
        return Ok(NONE);
    }
    // Only bare in the filter, and read by nothing else.
    let (mut reads, mut bare) = (0, 0);
    for &conjunct in filter.conjuncts.iter() {
        columns_of(plan.exprs.nodes(conjunct), conjunct.root, &mut |c| {
            reads += u32::from(c == mark);
        });
        bare += u32::from(is_column(plan, conjunct, mark));
    }
    if bare == 0 || reads != bare {
        return Ok(NONE);
    }
    // Nor by any op above that sees it.
    let mut needed = Needed::none(env, plan.columns.len(), &plan.exprs)?;
    let mut above = *at!(parents, parent as usize);
    while above != NONE {
        let op = &at!(plan.nodes, above as usize).op;
        op.reads(&mut needed);
        let passes = match op.as_join() {
            Some(join) => (0..2).any(|side| join.all_columns(side).contains(&mark)),
            None => op.passes_through(mark),
        };
        if needed.is_needed(mark) {
            return Ok(NONE);
        }
        if !passes {
            return Ok(mark);
        }
        above = *at!(parents, above as usize);
    }
    Ok(mark)
}

/// Whether `conjunct` is only column `column`.
fn is_column(plan: &LogicalPlan<'_>, conjunct: Expr, column: ColumnId) -> bool {
    let step = at!(plan.exprs.nodes(conjunct), conjunct.root as usize);
    step.op == ExprOp::Column && step.a == column
}

/// Builds the block whose root is `root` again. Returns whether it did.
fn plan_block(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: Option<&[Estimate]>,
    marks: &[u32],
    root: PlanNodeId,
    parent: PlanNodeId,
) -> Result<bool, AllocError> {
    let Some(block) = lift(env, plan, marks, root)? else { return Ok(false) };
    let planned = match estimates {
        None => None,
        Some(estimates) => match super::plan(env, &graph(env, estimates, &block)?) {
            Ok(Some(tree)) => Some(tree),
            Ok(None) | Err(Error::Unsupported) => return Ok(false),
            Err(_) => return Err(AllocError),
        },
    };
    let plan_root = plan.root;
    let tree = planned.as_ref().unwrap_or(&block.written);
    #[expect(clippy::cast_possible_truncation, reason = "at most a tree's nodes")]
    let (new_root, _) = build(env, plan, &block, tree, tree.nodes.len() as u32 - 1)?;
    plan.root = plan_root;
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

/// The block whose root is `root`, if it joins 2 to `RELATIONS_MAX`
/// relations.
fn lift(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    marks: &[u32],
    root: PlanNodeId,
) -> Result<Option<Block>, AllocError> {
    let mut block = Block {
        leaves: SmallVec::new(env, RELATIONS_MAX)?,
        tops: SmallVec::new(env, RELATIONS_MAX)?,
        conditions: SmallVec::new(env, EXPR_NODES_MAX)?,
        relation_of: Array::from_fn(env, plan.columns.len(), |_| NONE)?,
        written: JoinTree::new(env, RELATIONS_MAX)?,
    };
    let mut found = SmallVec::new(env, EXPR_NODES_MAX)?;
    if walk(plan, marks, root, root, &mut block, &mut found)?.is_none() || block.leaves.len() < 2 {
        return Ok(None);
    }
    for &conjunct in found.iter() {
        add_condition(plan, &mut block, conjunct)?;
    }
    Ok(Some(block))
}

/// Adds node `id`, read from node `top`, to `block`, and its conjuncts to
/// `found`. Returns its node of the block's tree as written, or `None` if
/// the block has too many relations.
fn walk(
    plan: &LogicalPlan<'_>,
    marks: &[u32],
    id: PlanNodeId,
    top: PlanNodeId,
    block: &mut Block,
    found: &mut SmallVec<Expr>,
) -> Result<Option<u32>, AllocError> {
    let node = at!(plan.nodes, id as usize);
    if let Some(filter) = node.op.as_filter() {
        let &[child] = &node.children[..] else { failed!() };
        // A semi join's mark is true wherever its rows are kept.
        let mark = marks.get(child as usize).copied().unwrap_or(NONE);
        for &conjunct in filter.conjuncts.iter() {
            if !is_column(plan, conjunct, mark) {
                found.push(conjunct)?;
            }
        }
        return walk(plan, marks, child, top, block, found);
    }
    let semi = |id: PlanNodeId| marks.get(id as usize).is_some_and(|&mark| mark != NONE);
    if let Some(join) = node.op.as_join().filter(|join| join.kind() == Kind::Inner || semi(id)) {
        found.extend_from_slice(join.conjuncts())?;
        let mut sides = [0; 2];
        for (side, &child) in node.children.iter().enumerate() {
            // A semi join's subquery is one relation, filters and all.
            let at = if side == 1 && semi(id) {
                leaf(block, child, child)?
            } else {
                walk(plan, marks, child, child, block, found)?
            };
            let Some(at) = at else { return Ok(None) };
            if let JoinNode::Relation(relation) = at!(block.written.nodes, at as usize).kind {
                for &column in join.all_columns(side) {
                    *at_mut!(block.relation_of, column as usize) = relation;
                }
            }
            *at_mut!(sides, side) = at;
        }
        let [left, right] = sides;
        return Ok(Some(block.written.add(JoinNode::Join { left, right }, 0.0)));
    }
    leaf(block, id, top)
}

/// Adds node `id`, read from node `top`, to `block` as a relation. Returns
/// its node of the tree as written, or `None` if `block` is full.
fn leaf(block: &mut Block, id: PlanNodeId, top: PlanNodeId) -> Result<Option<u32>, AllocError> {
    if block.leaves.len() == RELATIONS_MAX {
        return Ok(None);
    }
    #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
    let relation = block.leaves.len() as u32;
    block.leaves.push(id)?;
    block.tops.push(top)?;
    Ok(Some(block.written.add(JoinNode::Relation(relation), 0.0)))
}

/// Adds `conjunct` to `block`'s conditions, and, if it's an `OR`, the
/// equalities of columns every branch requires, which can be join keys.
fn add_condition(
    plan: &mut LogicalPlan<'_>,
    block: &mut Block,
    conjunct: Expr,
) -> Result<(), AllocError> {
    let nodes = plan.exprs.nodes(conjunct);
    let (mut reads, mut unknown) = (0_u64, false);
    columns_of(
        nodes,
        conjunct.root,
        &mut |column| match *at!(block.relation_of, column as usize) {
            NONE => unknown = true,
            relation => reads |= 1 << relation,
        },
    );
    if unknown || reads == 0 {
        reads = u64::MAX >> (64 - block.leaves.len());
    }
    let equality = equality(nodes)
        .filter(|_| !unknown && reads.count_ones() == 2)
        .map(|columns| (columns, columns.map(|c| *at!(block.relation_of, c as usize))));
    block.conditions.push(Condition { conjunct, reads, equality })?;
    let (common, count) = common_equalities(nodes, conjunct.root);
    for &[a, b] in at!(common, ..count) {
        let column = |column: ColumnId| {
            let mut read = ExprStep::new(ExprOp::Column, column, 0, 0);
            read.data_type = at!(plan.columns, column as usize).data_type;
            read
        };
        let eq = ExprStep::new(ExprOp::Eq, 0, 1, 0);
        let conjunct = plan.exprs.add(&[column(a), column(b), eq])?;
        add_condition(plan, block, conjunct)?;
    }
    Ok(())
}

/// The equalities of two columns that every branch of node `node`, if it's
/// an `OR`, has as a conjunct, and how many.
fn common_equalities(nodes: &[ExprStep], node: u32) -> ([[ColumnId; 2]; COMMON_MAX], usize) {
    let (mut common, mut count, mut first) = ([[0; 2]; COMMON_MAX], 0, true);
    if at!(nodes, node as usize).op != ExprOp::Or {
        return (common, 0);
    }
    disjuncts(nodes, node, &mut |branch| {
        let (mut here, mut found) = ([[0; 2]; COMMON_MAX], 0);
        conjuncts(nodes, branch, &mut |part| {
            let step = at!(nodes, part as usize);
            let column = |i: u32| Some(at!(nodes, i as usize)).filter(|n| n.op == ExprOp::Column);
            if let (ExprOp::Eq, Some(a), Some(b)) = (step.op, column(step.a), column(step.b))
                && found < COMMON_MAX
            {
                *at_mut!(here, found) = [a.a.min(b.a), a.a.max(b.a)];
                found += 1;
            }
        });
        if first {
            (common, count, first) = (here, found, false);
            return;
        }
        let mut kept = 0;
        for i in 0..count {
            let pair = *at!(common, i);
            if at!(here, ..found).contains(&pair) {
                *at_mut!(common, kept) = pair;
                kept += 1;
            }
        }
        count = kept;
    });
    (common, count)
}

/// Node `node`'s top-level disjuncts, the parts of its `OR`s: each passed to
/// `each`.
fn disjuncts(nodes: &[ExprStep], node: u32, each: &mut dyn FnMut(u32)) {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::Or {
        disjuncts(nodes, step.a, each);
        disjuncts(nodes, step.b, each);
    } else {
        each(node);
    }
}

/// The query graph of `block`'s relations, joined by its equalities.
fn graph(env: &Env, estimates: &[Estimate], block: &Block) -> Result<QueryGraph, AllocError> {
    let mut graph = QueryGraph::new(env)?;
    for &top in block.tops.iter() {
        let rows = at!(estimates, top as usize).rows;
        // A filter lowers a relation's estimate, but not the most it can
        // have: its rows before filters.
        graph.relations.push(Relation { rows: rows.estimated, max_rows: rows.max })?;
    }
    let equalities = || block.conditions.iter().filter_map(|condition| condition.equality);
    // Each column's equivalence set: columns joined by equality, directly or
    // through others, hold the same values.
    let mut set_of = Array::from_fn(env, block.relation_of.len(), |_| NONE)?;
    for (columns, _) in equalities() {
        let [a, b] = columns.map(|column| *at!(set_of, column as usize));
        let set = match (a, b) {
            (NONE, NONE) => {
                #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
                let set = graph.equivalences.len() as u32;
                graph.equivalences.push(EquivalenceSet { domain: u64::MAX })?;
                set
            }
            (NONE, set) | (set, NONE) => set,
            (a, b) => {
                for set in set_of.iter_mut().filter(|set| **set == b) {
                    *set = a;
                }
                a
            }
        };
        for &column in &columns {
            *at_mut!(set_of, column as usize) = set;
        }
    }
    // A set's domain: the fewest values any of its columns can take. A
    // column of known bounds takes at most those within them, and at most
    // its relation's rows before filters, as DuckDB has it; a unique column
    // takes those rows; any other column is assumed to take as many values
    // as its relation has rows.
    for (columns, relations) in equalities() {
        for (&column, &relation) in columns.iter().zip(&relations) {
            let estimate = at!(estimates, *at!(block.tops, relation as usize) as usize);
            let rows = estimate.rows;
            let bound = match estimate.span(column) {
                Some(span) => span.min(rows.max),
                None if estimate.key(column) >= Key::Unique => rows.max,
                None => rows.estimated,
            };
            let set = at_mut!(graph.equivalences, *at!(set_of, column as usize) as usize);
            set.domain = set.domain.min(bound.max(1));
        }
    }
    for (columns, [a, b]) in equalities() {
        let (mut left, mut right) = (RelationSet::new(env)?, RelationSet::new(env)?);
        left.insert(a)?;
        right.insert(b)?;
        let equivalence = *at!(set_of, *at!(columns, 0) as usize);
        graph.edges.push(JoinEdge { left, right, equivalence })?;
    }
    Ok(graph)
}

/// Adds the plan nodes of node `i` of `tree`, a tree of `block`'s
/// relations, and returns the top one and the relations under it, a bit
/// each. Each condition goes to the lowest node that has all it reads: a
/// filter on a relation, or a join's condition.
fn build(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    block: &Block,
    tree: &JoinTree,
    i: u32,
) -> Result<(PlanNodeId, u64), AllocError> {
    let (left, right) = match at!(tree.nodes, i as usize).kind {
        JoinNode::Relation(relation) => {
            let (leaf, under) = (*at!(block.leaves, relation as usize), 1 << relation);
            let conjuncts = placed(env, block, under, [0, 0])?;
            if conjuncts.is_empty() {
                return Ok((leaf, under));
            }
            return Ok((plan.add_node(DynOp::new(env, FilterOp { conjuncts })?, &[leaf])?, under));
        }
        JoinNode::Join { left, right } => (left, right),
    };
    let (left, under_left) = build(env, plan, block, tree, left)?;
    let (right, under_right) = build(env, plan, block, tree, right)?;
    let under = under_left | under_right;
    let conjuncts = placed(env, block, under, [under_left, under_right])?;
    let columns = [
        columns_of_relations(env, block, under_left)?,
        columns_of_relations(env, block, under_right)?,
    ];
    let op = JoinOp::new(env, Kind::Inner, conjuncts, columns)?;
    Ok((plan.add_node(DynOp::new(env, op)?, &[left, right])?, under))
}

/// The conditions of `block` that read only relations of `under`, but not
/// only those of either of `sides`.
fn placed(env: &Env, block: &Block, under: u64, sides: [u64; 2]) -> Result<Conjuncts, AllocError> {
    let here = |condition: &&Condition| {
        let reads = condition.reads;
        reads & !under == 0 && sides.iter().all(|side| reads & !side != 0)
    };
    let mut conjuncts = SmallVec::fixed(env, block.conditions.iter().filter(here).count())?;
    conjuncts.extend_within(block.conditions.iter().filter(here).map(|c| c.conjunct));
    Ok(conjuncts)
}

/// The columns of `block`'s relations of `under`, a bit each.
fn columns_of_relations(
    env: &Env,
    block: &Block,
    under: u64,
) -> Result<SmallVec<ColumnId>, AllocError> {
    let relation_of = &block.relation_of;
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
