//! The join planner: a memo of each region of inner joins and the filters
//! above them. `docs/join-planner.md` describes it.

use crate::allocator::AllocError;
use crate::containers::{Array, SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::{Expr, ExprOp, ExprStep, Exprs, columns_of, conjuncts};
use crate::join::{JoinKind, JoinOp, equality};
use crate::optimize::Needed;
use crate::plan::{Children, ColumnId, DynOp, FilterOp, LogicalPlan, PLAN_NODES_MAX};
use crate::plan::{PlanNode, PlanNodeId};
use crate::scannable::Key;

/// What a join's hash table costs for each row of its smaller side, where
/// each row the join makes costs 1. Building a row costs 8 to 15 times what
/// probing one does on x86-64 and Apple CPUs alike, as
/// `crates/pipitdb-bench/build_cost.py` measures.
const BUILD_COST: f64 = 10.0;

/// The most relations a region has for the memo to plan it: it holds a
/// group for each subset of them. A bigger one keeps the plan as written.
const RELATIONS_MAX: usize = 14;

/// The most splits of groups the memo costs: once spent, the region keeps
/// the plan as written.
const SPLITS_MAX: u64 = 1 << 23;

/// The share of rows a conjunct that isn't an equality of two relations'
/// columns keeps, as a filter's `keep_some` has it.
const KEPT: f64 = 0.5;

/// A group whose relations conjuncts join without a cross join.
const CONNECTED: u32 = 1 << 31;

/// No relation, equivalence set or node.
const NONE: u32 = u32::MAX;

/// A conjunct of a region's joins and filters.
#[derive(Clone, Copy)]
struct Conjunct {
    /// Its expression.
    expr: Expr,
    /// The relations it reads, a bit each.
    relations: u32,
    /// For an equality of two relations' columns, the set of columns it
    /// makes equal; else `NONE`.
    set: u32,
}

/// Plans each region of inner joins in `plan`, with the filters above them,
/// given each node's estimate. Returns whether any changed, which leaves the
/// plan to order, place filters in and prune again.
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
    let mut marks = Array::from_fn(env, count, |_| NONE)?;
    for id in 0..count {
        *at_mut!(marks, id) = semi(env, plan, estimates, &parents, id)?;
    }
    let mut changed = false;
    for id in 0..count {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = id as PlanNodeId;
        let parent = *at!(parents, id as usize);
        if in_region(plan, &marks, id) && (parent == NONE || !in_region(plan, &marks, parent)) {
            changed |= plan_region(env, plan, estimates, &marks, id, parent)?;
        }
    }
    Ok(changed)
}

/// If node `id` is a mark join whose mark only a filter right above it
/// reads, as a bare conjunct, on one equality with a unique column of its
/// second side: its mark, else `NONE`. Its rows are then those of an inner
/// join, as each pairs with one row at most.
fn semi(
    env: &Env,
    plan: &LogicalPlan<'_>,
    estimates: &[Estimate],
    parents: &[u32],
    id: usize,
) -> Result<u32, AllocError> {
    let node = at!(plan.nodes, id);
    let Some(join) = node.op.as_join().filter(|join| join.kind() == JoinKind::Mark) else {
        return Ok(NONE);
    };
    let (Some(mark), &[conjunct]) = (join.mark(), join.conjuncts()) else { return Ok(NONE) };
    let Some(columns) = equality(plan.exprs.nodes(conjunct)) else { return Ok(NONE) };
    let built = at!(estimates, *at!(node.children, 1) as usize);
    let unique =
        columns.iter().any(|&c| join.all_columns(1).contains(&c) && built.key(c) >= Key::Unique);
    let parent = *at!(parents, id);
    let Some(filter) = plan.nodes.get(parent as usize).and_then(|node| node.op.as_filter()) else {
        return Ok(NONE);
    };
    if !unique || plan.output.iter().any(|named| named.column.0 == mark) {
        return Ok(NONE);
    }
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
    // Nor read by any node above that sees it.
    let mut needed = Needed::none(env, plan.columns.len(), &plan.exprs)?;
    let mut above = *at!(parents, parent as usize);
    while above != NONE {
        let op = &at!(plan.nodes, above as usize).op;
        op.reads(&mut needed);
        if needed.is_needed(mark) {
            return Ok(NONE);
        }
        let passes = match op.as_join() {
            Some(join) => (0..2).any(|side| join.all_columns(side).contains(&mark)),
            None => op.passes_through(mark),
        };
        if !passes {
            break;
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

/// Whether side `side` of node `id` is of its region: not a semi join's
/// subquery, which is one relation.
fn inside(plan: &LogicalPlan<'_>, marks: &[u32], id: PlanNodeId, side: usize) -> bool {
    let child = *at!(at!(plan.nodes, id as usize).children, side);
    (side == 0 || mark_of(marks, id) == NONE) && in_region(plan, marks, child)
}

/// Node `id`'s mark if it's a semi join, else `NONE`, as nodes added
/// since `marks` was made are.
fn mark_of(marks: &[u32], id: PlanNodeId) -> u32 {
    marks.get(id as usize).copied().unwrap_or(NONE)
}

/// Whether node `id` is of a region: an inner or semi join, or a filter of
/// one.
fn in_region(plan: &LogicalPlan<'_>, marks: &[u32], mut id: PlanNodeId) -> bool {
    loop {
        let node = at!(plan.nodes, id as usize);
        if let Some(join) = node.op.as_join() {
            return join.kind() == JoinKind::Inner || mark_of(marks, id) != NONE;
        }
        if node.op.as_filter().is_none() {
            return false;
        }
        id = *at!(node.children, 0);
    }
}

/// Plans the region whose root is `root`, read by `parent`, and rebuilds it
/// as the cheapest plan its memo holds. Returns whether it did.
fn plan_region(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    estimates: &[Estimate],
    marks: &[u32],
    root: PlanNodeId,
    parent: PlanNodeId,
) -> Result<bool, AllocError> {
    let (mut joins, mut filters) = (SmallVec::new(env, PLAN_NODES_MAX)?, 0);
    let mut leaves = SmallVec::new(env, PLAN_NODES_MAX)?;
    let mut pending = SmallVec::new(env, PLAN_NODES_MAX)?;
    pending.push(root)?;
    while let Some(id) = pending.pop() {
        let node = at!(plan.nodes, id as usize);
        if node.op.as_join().is_some() {
            joins.push(id)?;
        } else {
            filters += 1;
        }
        for (side, &child) in node.children.iter().enumerate() {
            if inside(plan, marks, id, side) { pending.push(child)? } else { leaves.push(child)? }
        }
    }
    if leaves.len() < 2 || leaves.len() > RELATIONS_MAX {
        return Ok(false);
    }
    let mut relation_of = Array::from_fn(env, plan.columns.len(), |_| NONE)?;
    for &id in joins.iter() {
        let node = at!(plan.nodes, id as usize);
        let Some(join) = node.op.as_join() else { failed!() };
        for (side, &child) in node.children.iter().enumerate() {
            let Some(relation) = leaves.iter().position(|&leaf| leaf == child) else { continue };
            #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX`")]
            let relation = relation as u32;
            for &column in join.all_columns(side) {
                *at_mut!(relation_of, column as usize) = relation;
            }
        }
    }
    let mut soup = soup(env, plan, marks, root, joins.len() + filters)?;
    imply(env, plan, &relation_of, &mut soup)?;
    let Some(memo) = Memo::new(env, &plan.exprs, estimates, &leaves, &relation_of, &soup)? else {
        return Ok(false);
    };
    let Some(best) = memo.explore(env)? else { return Ok(false) };
    let mut slots = joins.iter().copied();
    let mut build = Build { plan, leaves: &leaves, relation_of: &relation_of, memo: &memo };
    let mut top = build.build(env, &best, &mut slots, (1 << leaves.len()) - 1)?;
    // Conjuncts of one relation, or none, go in a filter above, for placing
    // filters to move down.
    let rest = |c: &&Conjunct| c.relations.count_ones() <= 1;
    let left = memo.conjuncts.iter().filter(rest).count();
    if left > 0 {
        let mut conjuncts = SmallVec::fixed(env, left)?;
        conjuncts.extend_within(memo.conjuncts.iter().filter(rest).map(|c| c.expr));
        let op = DynOp::new(env, FilterOp { conjuncts })?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = plan.nodes.len() as PlanNodeId;
        plan.nodes.push(PlanNode { op, children: Children::from_slice(&[top])? })?;
        top = id;
    }
    match parent {
        NONE => plan.root = top,
        parent => {
            let children = &mut at_mut!(plan.nodes, parent as usize).children;
            for child in children.iter_mut().filter(|child| **child == root) {
                *child = top;
            }
        }
    }
    Ok(true)
}

/// The soup of the region at `root`, of `nodes` nodes: each conjunct of its
/// joins and filters, and each conjunct every branch of an `OR` requires,
/// taken out of the `OR`.
fn soup(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    marks: &[u32],
    root: PlanNodeId,
    nodes: usize,
) -> Result<SmallVec<Expr>, AllocError> {
    let mut soup = SmallVec::new(env, SMALL_VEC_MAX)?;
    let mut pending = SmallVec::new(env, PLAN_NODES_MAX)?;
    pending.push(root)?;
    for _ in 0..nodes {
        let Some(id) = pending.pop() else { failed!() };
        let node = at!(plan.nodes, id as usize);
        for (side, &child) in node.children.iter().enumerate() {
            if inside(plan, marks, id, side) {
                pending.push(child)?;
            }
        }
        // A semi join's mark is true wherever its rows are kept.
        let mark = node.children.first().map_or(NONE, |&c| mark_of(marks, c));
        let filter = node.op.as_filter().map(|filter| &filter.conjuncts[..]);
        let exprs = node.op.as_join().map(JoinOp::conjuncts).or(filter).unwrap_or(&[]);
        let mut kept = SmallVec::new(env, SMALL_VEC_MAX)?;
        for &expr in exprs.iter().filter(|&&expr| !is_column(plan, expr, mark)) {
            kept.push(expr)?;
        }
        for &expr in kept.iter() {
            let nodes = plan.exprs.nodes(expr);
            let mut first = expr.root;
            while at!(nodes, first as usize).op == ExprOp::Or {
                first = at!(nodes, first as usize).a;
            }
            let mut parts = SmallVec::new(env, SMALL_VEC_MAX)?;
            let mut full = false;
            let values = plan.exprs.values();
            conjuncts(nodes, first, &mut |part| {
                if first != expr.root && implied(values, nodes, expr.root, part) {
                    full |= parts.push(part).is_err();
                }
            });
            if full {
                return Err(AllocError);
            }
            if parts.is_empty() {
                soup.push(expr)?;
                continue;
            }
            let mut slim = SmallVec::fixed_from(env, nodes.iter().copied())?;
            if !strip_or(values, nodes, &mut slim, expr.root, &parts) {
                soup.push(plan.exprs.add(&slim)?)?;
            }
            for &part in parts.iter() {
                soup.push(Expr { root: part, ..expr })?;
            }
        }
    }
    Ok(soup)
}

/// Takes `parts` out of each branch of the `OR`s at `node` of `nodes`, in
/// `slim`, a copy. Returns whether a branch is left empty, so they're true.
fn strip_or(
    values: &[i64],
    nodes: &[ExprStep],
    slim: &mut [ExprStep],
    node: u32,
    parts: &[u32],
) -> bool {
    let step = at!(nodes, node as usize);
    if step.op != ExprOp::Or {
        return strip_and(values, nodes, slim, node, parts);
    }
    let a = strip_or(values, nodes, slim, step.a, parts);
    strip_or(values, nodes, slim, step.b, parts) || a
}

/// Takes `parts` out of the conjuncts at `node` of `nodes`, in `slim`, a
/// copy. Returns whether none is left.
fn strip_and(
    values: &[i64],
    nodes: &[ExprStep],
    slim: &mut [ExprStep],
    node: u32,
    parts: &[u32],
) -> bool {
    let step = *at!(nodes, node as usize);
    if step.op != ExprOp::And {
        return parts.iter().any(|&part| same(values, nodes, node, part));
    }
    let a = strip_and(values, nodes, slim, step.a, parts);
    let b = strip_and(values, nodes, slim, step.b, parts);
    if a != b {
        *at_mut!(slim, node as usize) = *at!(slim, if a { step.b } else { step.a } as usize);
    }
    a && b
}

/// Whether every branch of the `OR`s at `node` of `nodes` has a conjunct
/// the same as `part`.
fn implied(values: &[i64], nodes: &[ExprStep], node: u32, part: u32) -> bool {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::Or {
        return implied(values, nodes, step.a, part) && implied(values, nodes, step.b, part);
    }
    let mut found = false;
    conjuncts(nodes, node, &mut |other| found |= same(values, nodes, other, part));
    found
}

/// Whether nodes `x` and `y` of `nodes` compute the same, an equality's
/// sides either way round. `values` are the `IN` lists'.
fn same(values: &[i64], nodes: &[ExprStep], x: u32, y: u32) -> bool {
    let (s, t) = (at!(nodes, x as usize), at!(nodes, y as usize));
    let fields = |s: &ExprStep| (s.op, s.data_type, s.int_value, s.double_value.to_bits());
    if x == y {
        return true;
    }
    if fields(s) != fields(t) {
        return false;
    }
    let list = |s: &ExprStep| at!(values, s.b as usize..(s.b + s.c) as usize);
    match s.op {
        ExprOp::Column | ExprOp::Constant | ExprOp::Null => (s.a, s.b, s.c) == (t.a, t.b, t.c),
        ExprOp::In => list(s) == list(t) && same(values, nodes, s.a, t.a),
        ExprOp::Eq if same(values, nodes, s.a, t.b) && same(values, nodes, s.b, t.a) => true,
        _ => {
            let (ours, theirs) = (s.operands(), t.operands());
            let pairs = ours.iter().zip(theirs.iter());
            (s.op != ExprOp::Call || s.c == t.c)
                && pairs.into_iter().all(|(&(i, n), &(j, m))| {
                    n == m && (0..n).all(|k| same(values, nodes, i + k, j + k))
                })
        }
    }
}

/// Adds to `soup` the equality of each two columns of other relations,
/// alike in type, that its equalities imply but none states.
fn imply(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    relation_of: &[u32],
    soup: &mut SmallVec<Expr>,
) -> Result<(), AllocError> {
    let mut parent = Array::from_fn(env, relation_of.len(), |_| NONE)?;
    let find = |parent: &[u32], mut column: u32| {
        while *at!(parent, column as usize) != column {
            column = *at!(parent, column as usize);
        }
        column
    };
    let mut members = SmallVec::new(env, SMALL_VEC_MAX)?;
    let mut stated = SmallVec::new(env, SMALL_VEC_MAX)?;
    for &expr in soup.iter() {
        let Some([a, b]) = equality(plan.exprs.nodes(expr)) else { continue };
        let [x, y] = [a, b].map(|c| *at!(relation_of, c as usize));
        if x == NONE || y == NONE || x == y {
            continue;
        }
        for column in [a, b] {
            if *at!(parent, column as usize) == NONE {
                *at_mut!(parent, column as usize) = column;
                members.push(column)?;
            }
        }
        let (a_root, b_root) = (find(&parent, a), find(&parent, b));
        *at_mut!(parent, a_root as usize) = b_root;
        stated.push([a, b])?;
    }
    for (i, &a) in members.iter().enumerate() {
        for &b in at!(members, i + 1..) {
            let data_type = at!(plan.columns, a as usize).data_type;
            if find(&parent, a) != find(&parent, b)
                || at!(relation_of, a as usize) == at!(relation_of, b as usize)
                || data_type != at!(plan.columns, b as usize).data_type
                || stated.iter().any(|&pair| pair == [a, b] || pair == [b, a])
            {
                continue;
            }
            let read = |c| ExprStep { data_type, ..ExprStep::new(ExprOp::Column, c, 0, 0) };
            soup.push(plan.exprs.add(&[read(a), read(b), ExprStep::new(ExprOp::Eq, 0, 1, 0)])?)?;
        }
    }
    Ok(())
}

/// The groups of a region: one for each subset of its relations, a bit
/// each, standing for every way of joining them.
struct Memo {
    /// The region's conjuncts.
    conjuncts: SmallVec<Conjunct>,
    /// Each equivalence set's domain: the fewest values its columns take.
    domains: SmallVec<f64>,
    /// Each relation's most rows.
    max_rows: SmallVec<f64>,
    /// Each group's rows, counting every conjunct applied in it.
    rows: Array<f64>,
}

impl Memo {
    /// The memo of `leaves`, whose columns' relations are `relation_of`,
    /// and of conjuncts `soup`. `None` if a conjunct reads a column of no
    /// relation.
    fn new(
        env: &Env,
        exprs: &Exprs,
        estimates: &[Estimate],
        leaves: &[PlanNodeId],
        relation_of: &[u32],
        soup: &[Expr],
    ) -> Result<Option<Memo>, AllocError> {
        let mut set_of = Array::from_fn(env, relation_of.len(), |_| NONE)?;
        let mut conjuncts = SmallVec::fixed(env, soup.len())?;
        let mut domains = SmallVec::new(env, SMALL_VEC_MAX)?;
        for &expr in soup {
            let nodes = exprs.nodes(expr);
            let mut relations = 0_u32;
            columns_of(nodes, expr.root, &mut |column| {
                let relation = *at!(relation_of, column as usize);
                relations |= if relation == NONE { 1 << 31 } else { 1 << relation };
            });
            if relations >> 31 != 0 {
                return Ok(None);
            }
            let mut set = NONE;
            if let Some(columns) = equality(nodes).filter(|_| relations.count_ones() == 2) {
                set = merge(&mut set_of, &mut domains, columns)?;
                for column in columns {
                    let relation = *at!(relation_of, column as usize);
                    let estimate = at!(estimates, *at!(leaves, relation as usize) as usize);
                    let rows = estimate.rows;
                    // As many values as within its bounds, or its rows.
                    let bound = match estimate.span(column) {
                        Some(span) => span.min(rows.max),
                        None if estimate.key(column) >= Key::Unique => rows.max,
                        None => rows.estimated,
                    };
                    #[expect(clippy::cast_precision_loss, reason = "an estimate")]
                    let bound = bound.max(1) as f64;
                    let domain = at_mut!(domains, set as usize);
                    *domain = domain.min(bound);
                }
            }
            conjuncts.push(Conjunct { expr, relations, set })?;
        }
        // Merging may have moved a conjunct's columns to another set.
        for conjunct in conjuncts.iter_mut().filter(|c| c.set != NONE) {
            let Some([column, _]) = equality(exprs.nodes(conjunct.expr)) else { failed!() };
            conjunct.set = *at!(set_of, column as usize);
        }
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let max_rows = SmallVec::fixed_from(
            env,
            leaves.iter().map(|&leaf| at!(estimates, leaf as usize).rows.max.max(1) as f64),
        )?;
        let rows = Array::zeroed(env, 1 << leaves.len())?;
        let mut memo = Memo { conjuncts, domains, max_rows, rows };
        let mut stamps = Array::from_fn(env, memo.domains.len(), |_| 0_u32)?;
        for group in 1..memo.rows.len() {
            #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX` bits")]
            let group = group as u32;
            let leaf = *at!(leaves, group.trailing_zeros() as usize);
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let rows = match group & (group - 1) {
                0 => at!(estimates, leaf as usize).rows.estimated.max(1) as f64,
                rest => memo.joined(&mut stamps, group & !rest, rest),
            };
            *at_mut!(memo.rows, group as usize) = rows;
        }
        Ok(Some(memo))
    }

    /// The rows of group `one`, a single relation, joined to group `rest`,
    /// by the conjuncts that read both. Each equivalence set divides by its
    /// domain once. Sets joining `one` to one relation of `rest` divide by
    /// no more than the fewer rows of the two can have, as a composite key.
    fn joined(&self, stamps: &mut [u32], one: u32, rest: u32) -> f64 {
        let group = one | rest;
        let mut rows = at!(self.rows, one as usize) * at!(self.rows, rest as usize);
        let (mut product, mut largest, mut sets, mut other) = (1.0, 0.0_f64, 0, 0);
        for c in self.conjuncts.iter() {
            if c.relations & !group != 0 || c.relations & one == 0 || c.relations & rest == 0 {
                continue;
            }
            if c.set == NONE {
                rows *= KEPT;
                continue;
            }
            other |= c.relations & rest;
            if core::mem::replace(at_mut!(stamps, c.set as usize), group) != group {
                let domain = *at!(self.domains, c.set as usize);
                (product, largest, sets) = (product * domain, largest.max(domain), sets + 1);
            }
        }
        let mut cap = *at!(self.max_rows, one.trailing_zeros() as usize);
        if other.is_power_of_two() {
            cap = cap.min(*at!(self.max_rows, other.trailing_zeros() as usize));
        }
        if sets > 1 && cap <= largest * 8.0 {
            product = cap;
        }
        (rows / product).max(1.0)
    }

    /// Explores every way of joining each group, cross joins included, as
    /// commuting and associating joins reaches, and returns each group's
    /// cheapest split: the relations of its first side. `None` once the
    /// budget is spent.
    fn explore(&self, env: &Env) -> Result<Option<Array<u32>>, AllocError> {
        let groups = self.rows.len();
        let mut cost = Array::from_fn(env, groups, |_| 0.0_f64)?;
        let mut best = Array::from_fn(env, groups, |_| 0_u32)?;
        let rows = |group: u32| *at!(self.rows, group as usize);
        // The relations a conjunct joins to some relation of each group,
        // and `CONNECTED` if conjuncts join all of them without a cross join.
        let mut joined = Array::from_fn(env, groups, |_| 0_u32)?;
        for group in 1..groups {
            #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX` bits")]
            let group = group as u32;
            let low = group.isolate_lowest_one();
            let mut reach = *at!(joined, (group & !low) as usize);
            for c in self.conjuncts.iter().filter(|c| c.relations & low != 0) {
                reach |= c.relations & !low;
            }
            let single = if group == low { CONNECTED } else { 0 };
            *at_mut!(joined, group as usize) = reach & !CONNECTED | single;
        }
        let mut splits = 0;
        for group in 1..groups {
            #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX` bits")]
            let group = group as u32;
            let low = group.isolate_lowest_one();
            if group == low {
                continue;
            }
            // A cross join only where conjuncts can't join the group: its
            // cost leaves out what the scans below skip by a join's bound.
            let mut cheapest = [(f64::INFINITY, 0); 2];
            // Each split once: its first side has the lowest relation.
            let mut left = (group - 1) & group;
            while left != 0 {
                if left & low != 0 {
                    let right = group & !left;
                    let sides = at!(cost, left as usize) + at!(cost, right as usize);
                    let total = sides + rows(group) + BUILD_COST * rows(left).min(rows(right));
                    let [l, r] = [left, right].map(|side| *at!(joined, side as usize));
                    let joins = l & right != 0 && l & r & CONNECTED != 0;
                    let best = at_mut!(cheapest, usize::from(!joins));
                    if total < best.0 {
                        *best = (total, left);
                    }
                    splits += 1;
                }
                left = (left - 1) & group;
            }
            if splits > SPLITS_MAX {
                return Ok(None);
            }
            let [joins, cross] = cheapest;
            if joins.0.is_finite() {
                *at_mut!(joined, group as usize) |= CONNECTED;
            }
            let cheapest = if joins.0.is_finite() { joins } else { cross };
            (*at_mut!(cost, group as usize), *at_mut!(best, group as usize)) = cheapest;
        }
        Ok(Some(best))
    }
}

/// Merges the equivalence sets of `columns`, by `set_of`, adding one with
/// no domain yet if neither has one. Returns the set.
fn merge(
    set_of: &mut [u32],
    domains: &mut SmallVec<f64>,
    columns: [ColumnId; 2],
) -> Result<u32, AllocError> {
    let [a, b] = columns.map(|column| *at!(set_of, column as usize));
    let set = match (a, b) {
        (NONE, NONE) => {
            #[expect(clippy::cast_possible_truncation, reason = "at most a region's conjuncts")]
            let set = domains.len() as u32;
            domains.push(f64::INFINITY)?;
            set
        }
        (NONE, set) | (set, NONE) => set,
        (a, b) => {
            for set in set_of.iter_mut().filter(|set| **set == b) {
                *set = a;
            }
            let domain = *at!(domains, b as usize);
            let merged = at_mut!(domains, a as usize);
            *merged = merged.min(domain);
            a
        }
    };
    for column in columns {
        *at_mut!(set_of, column as usize) = set;
    }
    Ok(set)
}

/// Extracts a memo's cheapest plan into the nodes of its region's joins.
struct Build<'b, 'p, 'c> {
    plan: &'p mut LogicalPlan<'c>,
    leaves: &'b [PlanNodeId],
    relation_of: &'b [u32],
    memo: &'b Memo,
}

impl Build<'_, '_, '_> {
    /// Builds `group` split as `best` has it, in the next of `slots`, and
    /// returns its node. Each join takes the conjuncts that read both its
    /// sides and nothing else.
    fn build(
        &mut self,
        env: &Env,
        best: &[u32],
        slots: &mut dyn Iterator<Item = PlanNodeId>,
        group: u32,
    ) -> Result<PlanNodeId, AllocError> {
        if group.is_power_of_two() {
            return Ok(*at!(self.leaves, group.trailing_zeros() as usize));
        }
        let left = *at!(best, group as usize);
        let right = group & !left;
        let sides = [self.build(env, best, slots, left)?, self.build(env, best, slots, right)?];
        let applied = |c: &&Conjunct| {
            c.relations & !group == 0 && c.relations & left != 0 && c.relations & right != 0
        };
        // One equality of each set is enough: each side has the rest.
        let conjuncts = self.memo.conjuncts.iter().enumerate().filter(|(i, c)| {
            let earlier = at!(self.memo.conjuncts, ..*i).iter();
            applied(c) && (c.set == NONE || !earlier.filter(applied).any(|e| e.set == c.set))
        });
        let mut exprs = SmallVec::fixed(env, conjuncts.clone().count())?;
        exprs.extend_within(conjuncts.map(|(_, c)| c.expr));
        let columns = [self.columns(env, left)?, self.columns(env, right)?];
        let op = JoinOp::new(env, JoinKind::Inner, exprs, columns)?;
        let Some(slot) = slots.next() else { failed!() };
        let node = at_mut!(self.plan.nodes, slot as usize);
        node.op = DynOp::new(env, op)?;
        node.children = Children::from_slice(&sides)?;
        Ok(slot)
    }

    /// The columns of the relations of `group`.
    fn columns(&self, env: &Env, group: u32) -> Result<SmallVec<ColumnId>, AllocError> {
        let of = |&relation: &u32| relation != NONE && group >> relation & 1 != 0;
        let count = self.relation_of.iter().filter(|r| of(r)).count();
        let mut columns = SmallVec::fixed(env, count)?;
        let all = 0..self.relation_of.len();
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        columns.extend_within(all.filter(|&c| of(at!(self.relation_of, c))).map(|c| c as ColumnId));
        Ok(columns)
    }
}
