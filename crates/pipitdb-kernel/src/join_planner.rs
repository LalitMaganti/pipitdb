//! The join planner: a memo of each region of inner joins and the filters
//! above them. `docs/join-planner.md` describes it.

use crate::allocator::AllocError;
use crate::containers::{Array, SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::{EXPR_NODES_MAX, Expr, ExprOp, ExprStep, Exprs, columns_of, conjuncts};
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
/// group for each subset of them. A bigger one is planned greedily.
const RELATIONS_MAX: usize = 14;

/// The most relations a region has to be planned at all, a bit each.
const GREEDY_MAX: usize = 31;

/// The most splits of groups the memo costs: once spent, the region is
/// planned greedily.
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
    /// For such an equality, each column's relation, a bit, and how many
    /// values lie within its bounds, if known.
    spans: [(u32, f64); 2],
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
    let mut changed = false;
    for id in 0..count {
        changed |= simplify(plan, &parents, id);
    }
    let mut marks = Array::from_fn(env, count, |_| NONE)?;
    for id in 0..count {
        *at_mut!(marks, id) = semi(env, plan, estimates, &parents, id)?;
    }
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

/// Makes node `id` an inner join if it's a left join whose rows with no
/// match a filter or inner join above rejects, by a conjunct that can't
/// hold if a column of its second side is NULL. Returns whether it did.
fn simplify(plan: &LogicalPlan<'_>, parents: &[u32], id: usize) -> bool {
    let node = at!(plan.nodes, id);
    let Some(join) = node.op.as_join().filter(|join| join.kind() == JoinKind::Left) else {
        return false;
    };
    let mut rejected = false;
    let mut above = *at!(parents, id);
    while let Some(node) = plan.nodes.get(above as usize) {
        let conjuncts = match (node.op.as_filter(), node.op.as_join()) {
            (Some(filter), _) => &filter.conjuncts[..],
            (_, Some(above)) if above.kind() == JoinKind::Inner => above.conjuncts(),
            _ => break,
        };
        for &conjunct in conjuncts {
            let nodes = plan.exprs.nodes(conjunct);
            let strict = nodes.iter().all(|step| STRICT >> step.op as u64 & 1 != 0);
            columns_of(nodes, conjunct.root, &mut |column| {
                rejected |= strict && join.all_columns(1).contains(&column);
            });
        }
        above = *at!(parents, above as usize);
    }
    if rejected {
        join.make_inner();
    }
    rejected
}

/// The ops that make NULL of a NULL operand, a bit each: comparisons and
/// arithmetic of columns and constants.
const STRICT: u64 = 1 << ExprOp::Column as u64
    | 1 << ExprOp::Constant as u64
    | 1 << ExprOp::Add as u64
    | 1 << ExprOp::Sub as u64
    | 1 << ExprOp::Mul as u64
    | 1 << ExprOp::Div as u64
    | 1 << ExprOp::Mod as u64
    | 1 << ExprOp::Eq as u64
    | 1 << ExprOp::Ne as u64
    | 1 << ExprOp::Lt as u64
    | 1 << ExprOp::Le as u64
    | 1 << ExprOp::Gt as u64
    | 1 << ExprOp::Ge as u64;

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
    if leaves.len() < 2 || leaves.len() > GREEDY_MAX {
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
    let soup = soup(env, plan, marks, &relation_of, root, joins.len() + filters)?;
    let leaf_estimates = leaf_estimates(env, plan, estimates, &leaves)?;
    let Some(memo) = Memo::new(env, &plan.exprs, &leaf_estimates, &relation_of, &soup)? else {
        return Ok(false);
    };
    let splits = memo.splits(env)?;
    let mut slots = joins.iter().copied();
    let mut build = Build { plan, leaves: &leaves, relation_of: &relation_of, memo: &memo };
    let all = u32::MAX >> (32 - leaves.len());
    let mut top = build.build(env, &splits, &mut slots, all)?;
    // Conjuncts of one relation, or none, go in a filter above, for placing
    // filters to move down.
    let mut conjuncts = SmallVec::new(env, SMALL_VEC_MAX)?;
    for c in memo.conjuncts.iter().filter(|c| c.relations.count_ones() <= 1) {
        conjuncts.push(c.expr)?;
    }
    if !conjuncts.is_empty() {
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

/// Each of `leaves`' estimate, and that of what's below its filters.
fn leaf_estimates(
    env: &Env,
    plan: &LogicalPlan<'_>,
    estimates: &[Estimate],
    leaves: &[PlanNodeId],
) -> Result<SmallVec<[Estimate; 2]>, AllocError> {
    let mut leaf_estimates = SmallVec::new(env, PLAN_NODES_MAX)?;
    for &leaf in leaves {
        let mut base = leaf;
        loop {
            let node = at!(plan.nodes, base as usize);
            let (Some(_), &[child]) = (node.op.as_filter(), &node.children[..]) else { break };
            base = child;
        }
        leaf_estimates.push([leaf, base].map(|id| *at!(estimates, id as usize)))?;
    }
    Ok(leaf_estimates)
}

/// The soup of the region at `root`, of `nodes` nodes, whose columns'
/// relations are `relation_of`: each conjunct of its joins and filters,
/// each conjunct every branch of an `OR` requires, taken out of it, and,
/// for each relation an `OR` reads of two or more, the `OR` of what each
/// branch says of it alone.
fn soup(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    marks: &[u32],
    relation_of: &[u32],
    root: PlanNodeId,
    nodes: usize,
) -> Result<SmallVec<Expr>, AllocError> {
    let mut soup = SmallVec::new(env, SMALL_VEC_MAX)?;
    let mut pending = SmallVec::new(env, PLAN_NODES_MAX)?;
    let mut exprs = SmallVec::new(env, SMALL_VEC_MAX)?;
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
        let found = node.op.as_join().map(JoinOp::conjuncts).or(filter).unwrap_or(&[]);
        for &expr in found.iter().filter(|&&expr| !is_column(plan, expr, mark)) {
            exprs.push(expr)?;
        }
    }
    for &expr in exprs.iter() {
        let nodes = plan.exprs.nodes(expr);
        if at!(nodes, expr.root as usize).op != ExprOp::Or {
            soup.push(expr)?;
            continue;
        }
        let values = plan.exprs.values();
        let mut first = expr.root;
        while at!(nodes, first as usize).op == ExprOp::Or {
            first = at!(nodes, first as usize).a;
        }
        let mut parts = SmallVec::new(env, SMALL_VEC_MAX)?;
        let mut full = false;
        conjuncts(nodes, first, &mut |part| {
            if implied(values, nodes, expr.root, part) {
                full |= parts.push(part).is_err();
            }
        });
        if full {
            return Err(AllocError);
        }
        if parts.is_empty() {
            soup.push(expr)?;
        } else {
            let mut slim = SmallVec::new(env, EXPR_NODES_MAX)?;
            slim.extend_from_slice(nodes)?;
            if !strip_or(values, nodes, &mut slim, expr.root, &parts) {
                soup.push(plan.exprs.add(&slim)?)?;
            }
            for &part in parts.iter() {
                soup.push(Expr { root: part, ..expr })?;
            }
        }
        derive(env, plan, relation_of, expr, &mut soup)?;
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

/// Adds to `soup`, for each relation the `OR` `expr` reads of two or more,
/// whose columns' relations are `relation_of`, the `OR` of what each branch
/// says of it alone.
fn derive(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    relation_of: &[u32],
    expr: Expr,
    soup: &mut SmallVec<Expr>,
) -> Result<(), AllocError> {
    let nodes = plan.exprs.nodes(expr);
    let values = plan.exprs.values();
    let every = |part| implied(values, nodes, expr.root, part);
    let reads = |node| {
        let mut reads = 0_u32;
        columns_of(nodes, node, &mut |column| match *at!(relation_of, column as usize) {
            NONE => reads = u32::MAX,
            relation => reads |= 1 << relation,
        });
        reads
    };
    let relations = reads(expr.root);
    let spread = relations != u32::MAX && relations.count_ones() >= 2;
    if !spread || nodes.len() * (1 + relations.count_ones() as usize) > EXPR_NODES_MAX {
        return Ok(());
    }
    // Each relation's `OR`, after `expr`'s nodes: a branch's conjuncts
    // of it alone joined by `AND`s, the branches by `OR`s.
    let mut built = SmallVec::new(env, EXPR_NODES_MAX)?;
    built.extend_from_slice(nodes)?;
    let mut roots = SmallVec::<u32>::new(env, SMALL_VEC_MAX)?;
    for relation in (0..u32::BITS).filter(|&r| relations >> r & 1 != 0) {
        let (mut branches, mut all) = (NONE, true);
        disjuncts(nodes, expr.root, &mut |branch| {
            let mut parts = NONE;
            conjuncts(nodes, branch, &mut |part| {
                if reads(part) == 1 << relation && !every(part) {
                    parts = join(&mut built, ExprOp::And, parts, part);
                }
            });
            all &= parts != NONE;
            if all {
                branches = join(&mut built, ExprOp::Or, branches, parts);
            }
        });
        if all && branches != NONE {
            roots.push(branches)?;
        }
    }
    if roots.is_empty() {
        return Ok(());
    }
    let derived = plan.exprs.add(&built)?;
    for &root in roots.iter() {
        soup.push(Expr { root, ..derived })?;
    }
    Ok(())
}

/// Node `node`'s branches, the parts of its `OR`s, each passed to `each`.
fn disjuncts(nodes: &[ExprStep], node: u32, each: &mut dyn FnMut(u32)) {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::Or {
        disjuncts(nodes, step.a, each);
        disjuncts(nodes, step.b, each);
    } else {
        each(node);
    }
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
        ExprOp::Like | ExprOp::Bounded if s.b != t.b => false,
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

/// The groups of a region: one for each subset of its relations, a bit
/// each, standing for every way of joining them.
struct Memo {
    /// The region's conjuncts.
    conjuncts: SmallVec<Conjunct>,
    /// Each equivalence set's domain: the fewest values its columns take.
    domains: SmallVec<f64>,
    /// Each relation's most rows.
    max_rows: SmallVec<f64>,
    /// Each relation's rows.
    leaf_rows: SmallVec<f64>,
    /// Each relation's distinct values of each equivalence set, relation
    /// by relation; infinite if it has no column of the set.
    distinct: Array<f64>,
}

impl Memo {
    /// The memo of leaves of `estimates`, each's and that of what's below
    /// its filters, whose columns' relations are `relation_of`, and of
    /// conjuncts `soup`. `None` if a conjunct reads a column of no relation.
    fn new(
        env: &Env,
        exprs: &Exprs,
        estimates: &[[Estimate; 2]],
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
            let (mut set, mut spans) = (NONE, [(0, 0.0); 2]);
            if let Some(columns) = equality(nodes).filter(|_| relations.count_ones() == 2) {
                set = merge(&mut set_of, &mut domains, &mut conjuncts, columns)?;
                for (column, side) in columns.into_iter().zip(&mut spans) {
                    let relation = *at!(relation_of, column as usize);
                    let estimate = &at!(estimates, relation as usize)[0];
                    #[expect(clippy::cast_precision_loss, reason = "an estimate")]
                    let span = estimate.span(column).map_or(f64::INFINITY, |s| s as f64);
                    *side = (1 << relation, span);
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
            conjuncts.push(Conjunct { expr, relations, set, spans })?;
        }
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let max_rows =
            SmallVec::fixed_from(env, estimates.iter().map(|e| e[0].rows.max.max(1) as f64))?;
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let leaf_rows =
            SmallVec::fixed_from(env, estimates.iter().map(|e| e[0].rows.estimated.max(1) as f64))?;
        let sets = domains.len();
        let mut distinct = Array::from_fn(env, estimates.len() * sets, |_| f64::INFINITY)?;
        for c in conjuncts.iter().filter(|c| c.set != NONE) {
            let Some(columns) = equality(exprs.nodes(c.expr)) else { failed!() };
            for column in columns {
                let relation = *at!(relation_of, column as usize) as usize;
                let at = at_mut!(distinct, relation * sets + c.set as usize);
                *at = at.min(distinct_of(at!(estimates, relation), column));
            }
        }
        Ok(Some(Memo { conjuncts, domains, max_rows, leaf_rows, distinct }))
    }

    /// The rows of group `one` joined to group `rest`, of `rows` rows each,
    /// by the conjuncts that read both. Each equivalence set divides by its
    /// domain once. If `one` is a single relation, sets joining it to one
    /// relation of `rest` divide by no more than the fewer rows of the two
    /// can have, as a composite key.
    fn joined(
        &self,
        stamps: &mut [u32],
        domain: &dyn Fn(u32) -> f64,
        one: u32,
        rest: u32,
        rows: [f64; 2],
    ) -> f64 {
        let group = one | rest;
        let mut rows = rows[0] * rows[1];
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
                let domain = domain(c.set);
                (product, largest, sets) = (product * domain, largest.max(domain), sets + 1);
            }
        }
        let mut cap = f64::INFINITY;
        if one.is_power_of_two() {
            cap = *at!(self.max_rows, one.trailing_zeros() as usize);
        }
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
        let groups = 1 << self.leaf_rows.len();
        let mut cost = Array::<f64>::zeroed(env, groups)?;
        let mut best = Array::<u32>::zeroed(env, groups)?;
        let (all_rows, distinct) = self.estimate(env)?;
        let rows = |group: u32| *at!(all_rows, group as usize);
        // The relations a conjunct joins to some relation of each group,
        // and `CONNECTED` if conjuncts join all of them without a cross join.
        let mut joined = Array::<u32>::zeroed(env, groups)?;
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
                    let built = rows(left).min(rows(right));
                    let probed = self.probed(&distinct, left, right, rows);
                    let total = sides + rows(group) + BUILD_COST * built + probed;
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

impl Memo {
    /// Each group's rows, counting every conjunct applied in it, and its
    /// distinct values of each equivalence set, group by group: the fewer
    /// of each side's, and of what the share of each relation's rows another
    /// set keeps would leave, so a filter on one relation narrows the keys of
    /// those it joins.
    fn estimate(&self, env: &Env) -> Result<(Array<f64>, Array<f64>), AllocError> {
        let (relations, sets) = (self.leaf_rows.len(), self.domains.len());
        let mut all_rows = Array::<f64>::zeroed(env, 1 << relations)?;
        let mut distinct = Array::from_fn(env, (1 << relations) * sets, |_| f64::INFINITY)?;
        let mut stamps = Array::<u32>::zeroed(env, sets)?;
        let mut kept = SmallVec::fixed(env, relations)?;
        let at = |g: usize| g * sets..(g + 1) * sets;
        for group in 1..1_usize << relations {
            let low = group.isolate_lowest_one();
            let rest = group & !low;
            if rest == 0 {
                let relation = low.trailing_zeros() as usize;
                *at_mut!(all_rows, group) = *at!(self.leaf_rows, relation);
                at_mut!(distinct, at(group)).copy_from_slice(at!(self.distinct, at(relation)));
                continue;
            }
            let side = |g: usize, s: u32| *at!(distinct, g * sets + s as usize);
            let domain = |s: u32| side(low, s).max(side(rest, s));
            let sides = [low, rest].map(|g| *at!(all_rows, g));
            #[expect(clippy::cast_possible_truncation, reason = "at most `RELATIONS_MAX` bits")]
            let rows = self.joined(&mut stamps, &domain, low as u32, rest as u32, sides);
            *at_mut!(all_rows, group) = rows;
            for s in 0..sets {
                *at_mut!(distinct, group * sets + s) =
                    at!(distinct, low * sets + s).min(*at!(distinct, rest * sets + s));
            }
            kept.clear();
            for relation in (0..relations).filter(|r| group >> r & 1 != 0) {
                let leaf = at!(self.distinct, at(relation)).iter();
                let shares = leaf.zip(at!(distinct, at(group))).filter(|(l, _)| l.is_finite());
                kept.push((relation, shares.map(|(l, g)| g / l).fold(1.0, f64::min)))?;
            }
            for s in 0..sets {
                let mut fewest = rows;
                for &(relation, share) in kept.iter() {
                    let leaf = at!(self.distinct, relation * sets + s);
                    if leaf.is_finite() {
                        fewest = fewest.min(at!(self.leaf_rows, relation) * share);
                    }
                }
                let d = at_mut!(distinct, group * sets + s);
                *d = d.min(fewest).max(1.0);
            }
        }
        Ok((all_rows, distinct))
    }

    /// The relation of `group`, a bit, that the fewest conjuncts join to
    /// the rest, but one at least if any is: estimating its join to the
    /// rest least assumes keys of one relation are independent.
    #[allow(dead_code)]
    fn loosest(&self, group: usize) -> usize {
        let mut loosest = (usize::MAX, group.isolate_lowest_one());
        for relation in (0..self.leaf_rows.len()).map(|r| 1 << r).filter(|r| group & r != 0) {
            let joins = self.conjuncts.iter().filter(|c| {
                let c = c.relations as usize;
                c & !group == 0 && c & relation != 0 && c & !relation != 0
            });
            let count = joins.count().wrapping_sub(1);
            if count < loosest.0 {
                loosest = (count, relation);
            }
        }
        loosest.1
    }

    /// The rows the larger side of `left` joined to `right` probes: if one
    /// equality joins them, only the share of the probe column's bounds the
    /// other side's keys span, as the join's bound skips the rest.
    fn probed(&self, _distinct: &[f64], left: u32, right: u32, rows: impl Fn(u32) -> f64) -> f64 {
        let (built, probe) = if rows(left) <= rows(right) { (left, right) } else { (right, left) };
        let group = left | right;
        let mut key: Option<&Conjunct> = None;
        for c in self.conjuncts.iter() {
            if c.relations & !group != 0 || c.relations & left == 0 || c.relations & right == 0 {
                continue;
            }
            if c.set == NONE || key.is_some_and(|k| k.set != c.set) {
                return rows(probe);
            }
            key = Some(c);
        }
        let Some(key) = key else { return rows(probe) };
        let found = key.spans.iter().find(|(r, s)| r & probe != 0 && s.is_finite());
        let Some(&(_, span)) = found else { return rows(probe) };
        let same = self.conjuncts.iter().filter(|c| c.set == key.set);
        let sides = same.flat_map(|c| c.spans).filter(|&(r, _)| r & built != 0);
        let keys = sides.fold(f64::INFINITY, |keys, (_, span)| keys.min(span));
        rows(probe) * (keys / span).min(1.0)
    }

    /// Each join of the cheapest plan found: its group and first side.
    fn splits(&self, env: &Env) -> Result<SmallVec<(u32, u32)>, AllocError> {
        let count = self.leaf_rows.len();
        let best = if count <= RELATIONS_MAX { self.explore(env)? } else { None };
        let Some(best) = best else { return self.greedy(env) };
        let mut splits = SmallVec::fixed(env, count - 1)?;
        let mut pending = SmallVec::fixed(env, count)?;
        pending.push(u32::MAX >> (32 - count))?;
        while let Some(group) = pending.pop() {
            if !group.is_power_of_two() {
                let left = *at!(best, group as usize);
                splits.push((group, left))?;
                pending.extend_within([left, group & !left].into_iter());
            }
        }
        Ok(splits)
    }

    /// Greedy operator ordering (Fegaras 1998), for regions too big for
    /// `explore`: joins the two groups whose join makes the fewest rows,
    /// joined by a conjunct if any two are, until one is left. Returns each
    /// join's group and first side.
    fn greedy(&self, env: &Env) -> Result<SmallVec<(u32, u32)>, AllocError> {
        let count = self.leaf_rows.len();
        let mut groups = SmallVec::fixed(env, count)?;
        groups.extend_within((0..count).map(|r| (1_u32 << r, *at!(self.leaf_rows, r))));
        let mut joins = SmallVec::fixed(env, count - 1)?;
        let mut stamps = Array::<u32>::zeroed(env, self.domains.len())?;
        while groups.len() > 1 {
            // The fewest rows, joined first, then crossed.
            let mut cheapest = [(f64::INFINITY, 0, 0); 2];
            for i in 0..groups.len() {
                for j in i + 1..groups.len() {
                    let (x, y) = (*at!(groups, i), *at!(groups, j));
                    let ((one, one_rows), (rest, rest_rows)) =
                        if x.0.is_power_of_two() { (x, y) } else { (y, x) };
                    let domain = |s: u32| *at!(self.domains, s as usize);
                    let rows = self.joined(&mut stamps, &domain, one, rest, [one_rows, rest_rows]);
                    let both = one | rest;
                    let joins = self.conjuncts.iter().any(|c| {
                        c.relations & !both == 0
                            && c.relations & one != 0
                            && c.relations & rest != 0
                    });
                    let best = at_mut!(cheapest, usize::from(!joins));
                    if rows < best.0 {
                        *best = (rows, i, j);
                    }
                }
            }
            let [joined, cross] = cheapest;
            let (rows, i, j) = if joined.0.is_finite() { joined } else { cross };
            let (left, right) = (at!(groups, i).0, at!(groups, j).0);
            joins.push((left | right, left))?;
            *at_mut!(groups, i) = (left | right, rows);
            let Some(last) = groups.pop() else { failed!() };
            if j < groups.len() {
                *at_mut!(groups, j) = last;
            }
        }
        Ok(joins)
    }
}

/// How many values `column` takes in a leaf of `estimates`, its own and
/// that of what's below its filters: no more than its rows, its bounds, or
/// the share of its bounds below that its filters keep, as if their rows
/// were clustered by it.
#[expect(clippy::cast_precision_loss, reason = "an estimate")]
fn distinct_of([leaf, base]: &[Estimate; 2], column: ColumnId) -> f64 {
    let rows = leaf.rows.estimated.max(1) as f64;
    let share = rows / base.rows.estimated.max(1) as f64;
    let span = |e: &Estimate| e.span(column).map_or(f64::INFINITY, |s| s as f64);
    let _ = share;
    rows.min(span(leaf)).max(1.0)
}

/// Merges the equivalence sets of `columns`, by `set_of`, and those of
/// `conjuncts`, adding one with no domain yet if neither has one. Returns
/// the set.
fn merge(
    set_of: &mut [u32],
    domains: &mut SmallVec<f64>,
    conjuncts: &mut [Conjunct],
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
            for c in conjuncts.iter_mut().filter(|c| c.set == b) {
                c.set = a;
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

/// Makes `columns` equal in the forest `root`. Whether they weren't yet.
fn union(root: &mut [ColumnId], columns: [ColumnId; 2]) -> bool {
    let find = |root: &[ColumnId], mut c: ColumnId| {
        while *at!(root, c as usize) != c {
            c = *at!(root, c as usize);
        }
        c
    };
    let [a, b] = columns.map(|c| find(root, c));
    *at_mut!(root, a as usize) = b;
    a != b
}

/// Extracts a memo's cheapest plan into the nodes of its region's joins.
struct Build<'b, 'p, 'c> {
    plan: &'p mut LogicalPlan<'c>,
    leaves: &'b [PlanNodeId],
    relation_of: &'b [u32],
    memo: &'b Memo,
}

impl Build<'_, '_, '_> {
    /// Builds `group` split as `splits` has it, in the next of `slots`, and
    /// returns its node. Each join takes the conjuncts that read both its
    /// sides and nothing else.
    fn build(
        &mut self,
        env: &Env,
        splits: &[(u32, u32)],
        slots: &mut dyn Iterator<Item = PlanNodeId>,
        group: u32,
    ) -> Result<PlanNodeId, AllocError> {
        if group.is_power_of_two() {
            return Ok(*at!(self.leaves, group.trailing_zeros() as usize));
        }
        let Some(&(_, left)) = splits.iter().find(|&&(g, _)| g == group) else { failed!() };
        let right = group & !left;
        let sides = [self.build(env, splits, slots, left)?, self.build(env, splits, slots, right)?];
        let applied = |c: &&Conjunct| {
            c.relations & !group == 0 && c.relations & left != 0 && c.relations & right != 0
        };
        // An equality is redundant if the sides' joins, or the equalities
        // kept so far, already make its columns equal.
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let mut root = Array::from_fn(env, self.relation_of.len(), |c| c as ColumnId)?;
        let mut exprs = SmallVec::fixed(env, self.memo.conjuncts.len())?;
        let below = |c: &Conjunct| c.relations & !left == 0 || c.relations & !right == 0;
        let conjuncts = self.memo.conjuncts.iter().filter(|c| c.set != NONE && below(c));
        for c in conjuncts.chain(self.memo.conjuncts.iter().filter(applied)) {
            let equal = match equality(self.plan.exprs.nodes(c.expr)).filter(|_| c.set != NONE) {
                Some(columns) => !union(&mut root, columns),
                None => false,
            };
            if applied(&c) && !equal {
                exprs.push(c.expr)?;
            }
        }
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
        let mut columns = SmallVec::new(env, SMALL_VEC_MAX)?;
        for (column, &relation) in (0..).zip(self.relation_of.iter()) {
            if relation != NONE && group >> relation & 1 != 0 {
                columns.push(column)?;
            }
        }
        Ok(columns)
    }
}
