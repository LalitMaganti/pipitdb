//! The join planner. Each block of inner joins, cross joins and filters is
//! lifted out of the plan as its relations and its conditions, then built
//! again from scratch: joined in the order a memo of its subsets finds
//! cheapest, each condition at the lowest point that has every relation it
//! reads. `docs/join-planner.md` describes it.

use crate::allocator::AllocError;
use crate::containers::{Array, SmallVec, SpillVec};
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::{EXPR_NODES_MAX, Expr, ExprOp, ExprStep, columns_of, conjuncts};
use crate::join::{JoinKind as Kind, JoinOp, equality};
use crate::plan::{ColumnId, Conjuncts, DynOp, FilterOp, LogicalPlan, PLAN_NODES_MAX, PlanNodeId};
use crate::scannable::Key;

/// No relation, or no node.
const NONE: u32 = u32::MAX;

/// The most relations a block has, a bit each of a word. A bigger one is
/// left as written.
const RELATIONS_MAX: usize = 64;

/// The most relations a block has for the memo to plan it: it holds a
/// group for each subset of them. A bigger one, or one of two relations,
/// keeps the order written.
const MEMO_MAX: usize = 14;

/// What a join's hash table costs for each row of its smaller side, where
/// each row the join makes costs 1. Building a row costs 8 to 15 times what
/// probing one does on x86-64 and Apple CPUs alike, as
/// `crates/pipitdb-bench/build_cost.py` measures.
const BUILD_COST: f64 = 10.0;

/// How many times its largest domain a composite key's cap can be: past it,
/// the join is taken to be between broad tables, not on a key.
const CAP_RATIO_MAX: f64 = 8.0;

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
    /// Its joins as written: each join's relations and its left side's.
    written: SmallVec<(u64, u64)>,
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
    let all = u64::MAX >> (64 - block.leaves.len());
    let best = match estimates {
        None => None,
        Some(_) if !(3..=MEMO_MAX).contains(&block.leaves.len()) => return Ok(false),
        Some(estimates) => Some(memo(env, estimates, &block)?),
    };
    let split = |group: u64| match &best {
        #[expect(clippy::cast_possible_truncation, reason = "at most `MEMO_MAX` bits")]
        Some(best) => u64::from(*at!(best, group as usize)),
        None => block.written.iter().find(|w| w.0 == group).map_or(0, |w| w.1),
    };
    let plan_root = plan.root;
    let (new_root, _) = build(env, plan, &block, &split, all)?;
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
        written: SmallVec::new(env, RELATIONS_MAX)?,
    };
    let mut found = SmallVec::new(env, EXPR_NODES_MAX)?;
    if walk(plan, root, root, &mut block, &mut found)?.is_none() || block.leaves.len() < 2 {
        return Ok(None);
    }
    for &conjunct in found.iter() {
        add_condition(plan, &mut block, conjunct)?;
    }
    Ok(Some(block))
}

/// Adds node `id`, read from node `top`, to `block`, and its conjuncts to
/// `found`. Returns its relations, a bit each, or `None` if the block has
/// too many.
fn walk(
    plan: &LogicalPlan<'_>,
    id: PlanNodeId,
    top: PlanNodeId,
    block: &mut Block,
    found: &mut SmallVec<Expr>,
) -> Result<Option<u64>, AllocError> {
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
            if at.is_power_of_two() {
                for &column in join.all_columns(side) {
                    *at_mut!(block.relation_of, column as usize) = at.trailing_zeros();
                }
            }
            *at_mut!(sides, side) = at;
        }
        let [left, right] = sides;
        block.written.push((left | right, left))?;
        return Ok(Some(left | right));
    }
    if block.leaves.len() == RELATIONS_MAX {
        return Ok(None);
    }
    #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
    let relation = block.leaves.len() as u32;
    block.leaves.push(id)?;
    block.tops.push(top)?;
    Ok(Some(1 << relation))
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

/// Each group's cheapest split, by a memo of every subset of `block`'s
/// relations, a bit each: the relations of its left side, 0 for one
/// relation. It tries every split, cross joins included.
fn memo(env: &Env, estimates: &[Estimate], block: &Block) -> Result<Array<u32>, AllocError> {
    let estimate = |relation: u32| at!(estimates, *at!(block.tops, relation as usize) as usize);
    let (set_of, domains) = equivalences(env, estimates, block)?;
    let equalities = || block.conditions.iter().filter_map(|condition| condition.equality);
    let groups = 1_usize << block.leaves.len();
    let mut rows = Array::from_fn(env, groups, |_| 0.0_f64)?;
    let mut stamps = Array::from_fn(env, domains.len(), |_| 0_u32)?;
    for group in 1..groups {
        #[expect(clippy::cast_possible_truncation, reason = "at most `MEMO_MAX` bits")]
        let group = group as u32;
        let one = group.trailing_zeros();
        let rest = group & (group - 1);
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let joined = if rest == 0 {
            estimate(one).rows.estimated.max(1) as f64
        } else {
            // The product of the domains, the largest, and how many, of the
            // sets joining `one` to each relation of `rest`.
            let mut pairs = [(1.0_f64, 0.0_f64, 0_u32); MEMO_MAX];
            let mut joined = at!(rows, 1 << one) * at!(rows, rest as usize);
            for (columns, pair) in equalities() {
                let other = match pair {
                    [a, b] if a == one => b,
                    [a, b] if b == one => a,
                    _ => continue,
                };
                let set = *at!(set_of, *at!(columns, 0) as usize) as usize;
                if rest >> other & 1 == 0
                    || core::mem::replace(at_mut!(stamps, set), group) == group
                {
                    continue;
                }
                let domain = *at!(domains, set) as f64;
                joined /= domain;
                let pair = at_mut!(pairs, other as usize);
                *pair = (pair.0 * domain, pair.1.max(domain), pair.2 + 1);
            }
            // Equalities between the same two relations are a composite key,
            // whose values aren't independent: they divide once, by the
            // smaller relation's rows, as DuckDB's `ApplyJoinPairCap` has it,
            // unless that's far more than any one of them could be.
            for (other, &(product, largest, count)) in (0..).zip(&pairs) {
                if count > 1 {
                    let cap = estimate(one).rows.max.min(estimate(other).rows.max).max(1) as f64;
                    if cap <= largest * CAP_RATIO_MAX {
                        joined = joined * product / cap;
                    }
                }
            }
            joined
        };
        *at_mut!(rows, group as usize) = joined;
    }
    let mut adjacent = [0_u32; MEMO_MAX];
    for condition in block.conditions.iter().filter(|c| c.reads.count_ones() > 1) {
        #[expect(clippy::cast_possible_truncation, reason = "at most `MEMO_MAX` bits")]
        let reads = condition.reads as u32;
        for relation in 0..block.leaves.len() {
            if reads >> relation & 1 != 0 {
                *at_mut!(adjacent, relation) |= reads;
            }
        }
    }
    explore(env, &rows, &adjacent)
}

/// Each column's equivalence set, and each set's domain.
fn equivalences(
    env: &Env,
    estimates: &[Estimate],
    block: &Block,
) -> Result<(Array<u32>, Array<u64>), AllocError> {
    let estimate = |relation: u32| at!(estimates, *at!(block.tops, relation as usize) as usize);
    // Each column's equivalence set: columns joined by equality, directly or
    // through others, hold the same values.
    let mut set_of = Array::from_fn(env, block.relation_of.len(), |_| NONE)?;
    let mut sets = 0;
    let equalities = || block.conditions.iter().filter_map(|condition| condition.equality);
    for (columns, _) in equalities() {
        let [a, b] = columns.map(|column| *at!(set_of, column as usize));
        let set = match (a, b) {
            (NONE, NONE) => {
                sets += 1;
                sets - 1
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
    let mut domains = Array::from_fn(env, sets as usize, |_| u64::MAX)?;
    for (columns, relations) in equalities() {
        for (&column, &relation) in columns.iter().zip(&relations) {
            let estimate = estimate(relation);
            let rows = estimate.rows;
            let bound = match estimate.span(column) {
                Some(span) => span.min(rows.max),
                None if estimate.key(column) >= Key::Unique => rows.max,
                None => rows.estimated,
            };
            let domain = at_mut!(domains, *at!(set_of, column as usize) as usize);
            *domain = (*domain).min(bound.max(1));
        }
    }
    Ok((set_of, domains))
}

/// Each group's cheapest split, given each group's `rows`. A split must be
/// joined by a condition, by its relations' `adjacent`, or have a side of
/// at most one row: a cross join only if the group has no other plan.
fn explore(env: &Env, rows: &[f64], adjacent: &[u32]) -> Result<Array<u32>, AllocError> {
    let groups = rows.len();
    let mut cost = Array::from_fn(env, groups, |_| 0.0_f64)?;
    let mut best = Array::from_fn(env, groups, |_| 0_u32)?;
    // Whether a group has a plan without cross joins.
    let mut connected =
        Array::from_fn(env, groups, |group: usize| u8::from(group.is_power_of_two()))?;
    for group in 1..groups {
        #[expect(clippy::cast_possible_truncation, reason = "at most `MEMO_MAX` bits")]
        let group = group as u32;
        let low = group.isolate_lowest_one();
        let mut cheapest = (f64::INFINITY, 0, false);
        // Each split once: its left side has the lowest relation.
        let mut left = (group - 1) & group;
        while left != 0 && group != low {
            if left & low != 0 {
                let right = group & !left;
                let [l, r] = [left, right].map(|side| *at!(rows, side as usize));
                let sides = at!(cost, left as usize) + at!(cost, right as usize);
                let total = sides + at!(rows, group as usize).max(1.0) + BUILD_COST * l.min(r);
                let mut near = 0;
                for relation in 0..adjacent.len() {
                    if left >> relation & 1 != 0 {
                        near |= *at!(adjacent, relation);
                    }
                }
                let joined = (near & right != 0 || l.min(r) <= 1.0)
                    && *at!(connected, left as usize) != 0
                    && *at!(connected, right as usize) != 0;
                if (joined, -total) > (cheapest.2, -cheapest.0) {
                    cheapest = (total, left, joined);
                }
            }
            left = (left - 1) & group;
        }
        if group != low {
            let (total, left, joined) = cheapest;
            *at_mut!(cost, group as usize) = total;
            *at_mut!(best, group as usize) = left;
            *at_mut!(connected, group as usize) = u8::from(joined);
        }
    }
    Ok(best)
}

/// Adds the plan nodes of `group`, a set of `block`'s relations, joined as
/// `split` gives each set's left side, and returns the top one and the
/// relations under it. Each condition goes to the lowest node that has all
/// it reads: a filter on a relation, or a join's condition.
fn build(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    block: &Block,
    split: &dyn Fn(u64) -> u64,
    group: u64,
) -> Result<(PlanNodeId, u64), AllocError> {
    let (left, right) = match split(group) {
        0 => {
            let (leaf, under) = (*at!(block.leaves, group.trailing_zeros() as usize), group);
            let conjuncts = placed(env, block, under, [0, 0])?;
            if conjuncts.is_empty() {
                return Ok((leaf, under));
            }
            return Ok((plan.add_node(DynOp::new(env, FilterOp { conjuncts })?, &[leaf])?, under));
        }
        left => (left, group & !left),
    };
    let (left, under_left) = build(env, plan, block, split, left)?;
    let (right, under_right) = build(env, plan, block, split, right)?;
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

    use crate::error::Error;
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
