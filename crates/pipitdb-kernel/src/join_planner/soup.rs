//! The soup: each block of inner joins, cross joins and filters is lifted
//! out of the plan as its relations and its conditions, then built again
//! from scratch: joined in the order planned, each condition at the lowest
//! point that has every relation it reads.

use crate::allocator::AllocError;
use crate::containers::{Array, SmallVec, SpillVec};
use crate::env::Env;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::{EXPR_NODES_MAX, Expr, ExprOp, ExprStep, PRESENT, columns_of, conjuncts};
use crate::join::{JoinKind as Kind, JoinOp, equality};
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
    let mut changed = false;
    // New nodes are added past `count`, so the ids below it stay.
    for id in 0..count {
        let parent = *at!(parents, id);
        let of_block = |id: u32| {
            let op = &at!(plan.nodes, id as usize).op;
            op.as_filter().is_some() || op.as_join().is_some_and(|join| join.kind() == Kind::Inner)
        };
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = id as PlanNodeId;
        if of_block(id) && (parent == NONE || !of_block(parent)) {
            changed |= plan_block(env, plan, estimates, id, parent)?;
        }
    }
    Ok(changed)
}

/// Builds the block whose root is `root` again. Returns whether it did.
fn plan_block(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: Option<&[Estimate]>,
    root: PlanNodeId,
    parent: PlanNodeId,
) -> Result<bool, AllocError> {
    let Some(block) = lift(env, plan, root)? else { return Ok(false) };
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
    if walk(plan, root, root, &mut block, &mut found)?.is_none() || block.leaves.len() < 2 {
        return Ok(None);
    }
    for &conjunct in found.iter() {
        add_condition(env, plan, &mut block, conjunct)?;
    }
    Ok(Some(block))
}

/// Adds node `id`, read from node `top`, to `block`, and its conjuncts to
/// `found`. Returns its node of the block's tree as written, or `None` if
/// the block has too many relations.
fn walk(
    plan: &LogicalPlan<'_>,
    id: PlanNodeId,
    top: PlanNodeId,
    block: &mut Block,
    found: &mut SmallVec<Expr>,
) -> Result<Option<u32>, AllocError> {
    let node = at!(plan.nodes, id as usize);
    if let Some(filter) = node.op.as_filter() {
        found.extend_from_slice(&filter.conjuncts)?;
        let &[child] = &node.children[..] else { failed!() };
        return walk(plan, child, top, block, found);
    }
    if let Some(join) = node.op.as_join().filter(|join| join.kind() == Kind::Inner) {
        found.extend_from_slice(join.conjuncts())?;
        let mut sides = [0; 2];
        for (side, &child) in node.children.iter().enumerate() {
            let Some(at) = walk(plan, child, child, block, found)? else { return Ok(None) };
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
    if block.leaves.len() == RELATIONS_MAX {
        return Ok(None);
    }
    #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
    let relation = block.leaves.len() as u32;
    block.leaves.push(id)?;
    block.tops.push(top)?;
    Ok(Some(block.written.add(JoinNode::Relation(relation), 0.0)))
}

/// Adds `conjunct` to `block`'s conditions. If it's an `OR`, also adds what
/// it implies: each conjunct every branch has, and, for each relation it
/// reads, the `OR` of what each branch says of that relation alone.
fn add_condition(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    block: &mut Block,
    conjunct: Expr,
) -> Result<(), AllocError> {
    let nodes = plan.exprs.nodes(conjunct);
    let reads_of = |node: u32| {
        let (mut reads, mut unknown) = (0_u64, false);
        columns_of(nodes, node, &mut |column| match *at!(block.relation_of, column as usize) {
            NONE => unknown = true,
            relation => reads |= 1 << relation,
        });
        if unknown { None } else { Some(reads) }
    };
    let known = reads_of(conjunct.root).filter(|&reads| reads != 0);
    let reads = known.unwrap_or(u64::MAX >> (64 - block.leaves.len()));
    let equality = equality(nodes)
        .filter(|_| known.is_some() && reads.count_ones() == 2)
        .map(|columns| (columns, columns.map(|c| *at!(block.relation_of, c as usize))));
    block.conditions.push(Condition { conjunct, reads, equality })?;
    if at!(nodes, conjunct.root as usize).op != ExprOp::Or {
        return Ok(());
    }
    let values = plan.exprs.values();
    let in_every = |part: u32| {
        let mut every = true;
        disjuncts(nodes, conjunct.root, &mut |branch| {
            let mut has = false;
            conjuncts(nodes, branch, &mut |other| has |= same(nodes, values, part, other));
            every &= has;
        });
        every
    };
    let (mut common, mut first) = (SmallVec::<u32>::new(env, EXPR_NODES_MAX)?, None);
    disjuncts(nodes, conjunct.root, &mut |branch| _ = first.get_or_insert(branch));
    let mut result = Ok(());
    conjuncts(nodes, first.unwrap_or(conjunct.root), &mut |part| {
        if in_every(part) {
            result = common.push(part);
        }
    });
    result?;
    // Each relation's `OR`, after the nodes of `conjunct`: a branch's
    // conjuncts of the relation alone joined by `AND`s, the branches by `OR`s.
    let mut built = SmallVec::new(env, EXPR_NODES_MAX)?;
    built.extend_from_slice(nodes)?;
    let mut roots = SmallVec::<u32>::new(env, RELATIONS_MAX)?;
    // Each relation adds fewer nodes than `conjunct` has.
    let fits = |known: &u64| nodes.len() * (1 + known.count_ones() as usize) <= EXPR_NODES_MAX;
    let spread = known.filter(|known| known.count_ones() >= 2 && fits(known)).unwrap_or(0);
    for relation in (0..block.leaves.len()).filter(|&r| spread >> r & 1 != 0) {
        let (mut branches, mut every) = (NONE, true);
        disjuncts(nodes, conjunct.root, &mut |branch| {
            let mut parts = NONE;
            conjuncts(nodes, branch, &mut |part| {
                if reads_of(part) == Some(1 << relation) && !in_every(part) {
                    parts = join(&mut built, ExprOp::And, parts, part);
                }
            });
            every &= parts != NONE;
            if every {
                branches = join(&mut built, ExprOp::Or, branches, parts);
            }
        });
        if every && branches != NONE {
            roots.push(branches)?;
        }
    }
    let derived = plan.exprs.add(&built)?;
    for &part in common.iter() {
        add_condition(env, plan, block, Expr { root: part, ..conjunct })?;
    }
    for &root in roots.iter() {
        add_condition(env, plan, block, Expr { root, ..derived })?;
    }
    Ok(())
}

/// Adds to `built` a node of `op` reading `a` and `b`, and returns where it
/// is: `b` alone if `a` is `NONE`.
fn join(built: &mut SmallVec<ExprStep>, op: ExprOp, a: u32, b: u32) -> u32 {
    if a == NONE {
        return b;
    }
    check!(built.push(ExprStep::new(op, a, b, 0)).is_ok());
    #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
    let at = built.len() as u32 - 1;
    at
}

/// Whether nodes `a` and `b` of `nodes` compute the same, written alike,
/// with `In` lists of `values`.
fn same(nodes: &[ExprStep], values: &[i64], a: u32, b: u32) -> bool {
    let (x, y) = (at!(nodes, a as usize), at!(nodes, b as usize));
    let alike = x.op == y.op
        && x.data_type == y.data_type
        && x.int_value == y.int_value
        && x.double_value.to_bits() == y.double_value.to_bits();
    // The fields that aren't nodes: a column, a literal, a slot, a function.
    let data = match x.op {
        ExprOp::Column | ExprOp::Constant => x.a == y.a,
        ExprOp::Like | ExprOp::Bounded => x.b == y.b,
        ExprOp::Call => x.c == y.c,
        ExprOp::When => (x.a == PRESENT) == (y.a == PRESENT),
        _ => true,
    };
    match x.op {
        _ if !alike || !data => false,
        ExprOp::In => {
            let list = |s: &ExprStep| at!(values, s.b as usize..(s.b + s.c) as usize);
            same(nodes, values, x.a, y.a) && list(x) == list(y)
        }
        _ => {
            x.operands().iter().zip(y.operands()).all(|(&(p, n), (q, m))| {
                n == m && (0..n).all(|i| same(nodes, values, p + i, q + i))
            })
        }
    }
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
