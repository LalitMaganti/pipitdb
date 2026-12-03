//! The join planner: a memo of each region of inner joins and the filters
//! above them. `docs/join-planner.md` describes it.

use crate::allocator::AllocError;
use crate::containers::{Array, SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
#[cfg(feature = "explain")]
use crate::estimate::Source;
use crate::estimate::{Estimate, KEPT};
use crate::expression::{
    EXPR_NODES_MAX, Expr, ExprOp, ExprStep, Exprs, columns_of, conjuncts, disjuncts,
};
use crate::join::{JoinKind, JoinOp, equality};
use crate::optimize::Needed;
use crate::plan::{
    Children, ColumnId, DynOp, EmptyOp, FilterOp, LogicalPlan, PLAN_NODES_MAX, keep,
};
use crate::plan::{PlanNode, PlanNodeId};
use crate::scannable::Key;

/// What building a hash table's byte costs, where probing a row costs 1:
/// `crates/pipitdb-bench/build_cost.py` measures 11.2 instructions to 18.6.
const BYTE_COST: f64 = 0.6;

/// What a joined row's copy of a build row's byte costs, in the same unit:
/// 2.1 instructions.
const COPY_COST: f64 = 0.11;

/// The bytes a string is guessed to hold past its view: Postgres's guess
/// for text of no declared length, in `get_typavgwidth`.
const STRING_BYTES: f64 = 32.0;

/// The most relations a region has to be planned at all, a bit each.
const GREEDY_MAX: usize = 31;

/// The most splits the memo costs; bigger regions are planned greedily. A
/// split costs about 10 ns, so this keeps planning a region under 50 ms.
const SPLITS_MAX: u64 = 5_000_000;

/// A group whose relations conjuncts join without a cross join: a free bit,
/// as a region has at most `GREEDY_MAX` relations.
const CONNECTED: u32 = 1 << GREEDY_MAX;

/// No relation, equivalence set or node.
const NONE: u32 = u32::MAX;

/// A conjunct of a region's joins and filters.
#[derive(Clone, Copy)]
struct Conjunct {
    /// Its expression.
    expr: Expr,
    /// The relations it reads, a bit each.
    relations: u32,
    /// For an equality of two relations' columns, its equivalence set; else `NONE`.
    set: u32,
    /// For an equality, the more distinct values of its two columns.
    distinct: f64,
    /// Whether it keeps every row in estimates: an `OR` whose derived
    /// filters are counted instead.
    free: bool,
    /// Where its share of the rows comes from.
    #[cfg(feature = "explain")]
    source: Source,
}

impl Conjunct {
    /// Whether it reads both groups `one` and `rest`, and nothing else.
    fn joins(&self, one: u32, rest: u32) -> bool {
        self.relations & !(one | rest) == 0
            && self.relations & one != 0
            && self.relations & rest != 0
    }
}

/// Plans each region of inner joins in `plan`. Returns whether any changed.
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
    let mut marks = Array::from_fn(env, count, |_| NONE)?;
    for id in 0..count {
        *at_mut!(marks, id) = inner(env, plan, estimates, &parents, id, &mut changed)?;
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

/// Plans join `id` as inner if the rows it adds, or marks, can't reach the
/// output. A left join becomes inner if a conjunct above can't hold when its
/// second side is NULL. A mark join's mark is returned, else `NONE`, if it
/// joins on a unique column and only bare conjuncts of the filter above read it.
fn inner(
    env: &Env,
    plan: &LogicalPlan<'_>,
    estimates: &[Estimate],
    parents: &[u32],
    id: usize,
    changed: &mut bool,
) -> Result<u32, AllocError> {
    let node = at!(plan.nodes, id);
    let Some(join) = node.op.as_join() else { return Ok(NONE) };
    let parent = *at!(parents, id);
    if join.kind() == JoinKind::Left {
        let (mut rejected, mut above) = (false, parent);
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
        *changed |= rejected;
        return Ok(NONE);
    }
    let Some(mark) = join.mark().filter(|_| join.kind() == JoinKind::Mark) else { return Ok(NONE) };
    let &[conjunct] = join.conjuncts() else { return Ok(NONE) };
    let Some(columns) = equality(plan.exprs.nodes(conjunct)) else { return Ok(NONE) };
    let built = at!(estimates, *at!(node.children, 1) as usize);
    let unique =
        columns.iter().any(|&c| join.all_columns(1).contains(&c) && built.key(c) >= Key::Unique);
    let Some(filter) = plan.nodes.get(parent as usize).and_then(|node| node.op.as_filter()) else {
        return Ok(NONE);
    };
    let (mut reads, mut bare) = (0, 0);
    for &conjunct in filter.conjuncts.iter() {
        columns_of(plan.exprs.nodes(conjunct), conjunct.root, &mut |c| {
            reads += u32::from(c == mark);
        });
        bare += u32::from(is_column(plan, conjunct, mark));
    }
    let mut needed = Needed::none(env, plan.columns.len(), &plan.exprs)?;
    plan.output.iter().for_each(|named| needed.need(named.column.0));
    let mut above = *at!(parents, parent as usize);
    // Up to the first node that doesn't pass it on.
    while let Some(node) = plan.nodes.get(above as usize) {
        node.op.reads(&mut needed);
        let passes = match node.op.as_join() {
            Some(join) => (0..2).any(|side| join.all_columns(side).contains(&mark)),
            None => node.op.passes_through(mark),
        };
        if !passes {
            break;
        }
        above = *at!(parents, above as usize);
    }
    let read = needed.is_needed(mark);
    Ok(if unique && bare != 0 && reads == bare && !read { mark } else { NONE })
}

/// The ops that make NULL of a NULL operand, a bit each.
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

/// Whether `conjunct` is only column `column`.
fn is_column(plan: &LogicalPlan<'_>, conjunct: Expr, column: ColumnId) -> bool {
    let step = at!(plan.exprs.nodes(conjunct), conjunct.root as usize);
    step.op == ExprOp::Column && step.a == column
}

/// Whether side `side` of node `id` is of its region, not a semi join's query.
fn inside(plan: &LogicalPlan<'_>, marks: &[u32], id: PlanNodeId, side: usize) -> bool {
    let child = *at!(at!(plan.nodes, id as usize).children, side);
    (side == 0 || mark_of(marks, id) == NONE) && in_region(plan, marks, child)
}

/// Node `id`'s mark if it's a semi join, else `NONE`.
fn mark_of(marks: &[u32], id: PlanNodeId) -> u32 {
    marks.get(id as usize).copied().unwrap_or(NONE)
}

/// Whether node `id` is an inner or semi join, or a filter of one.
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

/// Plans the region at `root`, read by `parent`, and rebuilds it. Returns
/// whether it did.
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
            #[expect(clippy::cast_possible_truncation, reason = "at most `GREEDY_MAX`")]
            let relation = relation as u32;
            for &column in join.all_columns(side) {
                *at_mut!(relation_of, column as usize) = relation;
            }
        }
    }
    let soup = soup(env, plan, marks, &relation_of, root, joins.len() + filters)?;
    let widths = widths(env, plan, &relation_of, &soup, *at!(joins, 0), leaves.len())?;
    let Some(memo) = Memo::new(env, &plan.exprs, estimates, &leaves, &relation_of, &soup, widths)?
    else {
        return Ok(false);
    };
    let top = if memo.empty {
        empty(env, plan, *at!(joins, 0))?
    } else {
        let splits = memo.splits(env)?;
        let mut slots = joins.iter().copied();
        let mut build = Build { plan, leaves: &leaves, relation_of: &relation_of, memo: &memo };
        let all = u32::MAX >> (32 - leaves.len());
        let mut top = build.build(env, &splits, &mut slots, all)?;
        // Conjuncts of one relation, or none, go in a filter above.
        let mut conjuncts = SmallVec::new(env, SMALL_VEC_MAX)?;
        for c in memo.conjuncts.iter().filter(|c| c.relations.count_ones() <= 1) {
            conjuncts.push(c.expr)?;
        }
        if !conjuncts.is_empty() {
            let op = DynOp::new(env, FilterOp { conjuncts })?;
            top = push(plan, op, &[top])?;
        }
        top
    };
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

/// Adds a node of `op` reading `children`, and returns its id.
fn push<'c>(
    plan: &mut LogicalPlan<'c>,
    op: DynOp<'c>,
    children: &[PlanNodeId],
) -> Result<PlanNodeId, AllocError> {
    #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
    let id = plan.nodes.len() as PlanNodeId;
    plan.nodes.push(PlanNode { op, children: Children::from_slice(children)? })?;
    Ok(id)
}

/// Adds a node of no rows of the columns join `top` outputs, and returns
/// its id: the region it tops has no rows if a relation, inner or semi
/// joined, has none.
fn empty(env: &Env, plan: &mut LogicalPlan<'_>, top: PlanNodeId) -> Result<PlanNodeId, AllocError> {
    let Some(join) = at!(plan.nodes, top as usize).op.as_join() else { failed!() };
    #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
    let outputs = (0..plan.columns.len() as ColumnId).filter(|&c| join.outputs(c));
    let mut columns = SmallVec::new(env, SMALL_VEC_MAX)?;
    for column in outputs {
        columns.push(column)?;
    }
    push(plan, DynOp::new(env, EmptyOp { columns })?, &[])
}

/// The bytes of a row of each of `count` relations that a hash table would
/// store: the columns the region's `top` join outputs or its joins read.
fn widths(
    env: &Env,
    plan: &LogicalPlan<'_>,
    relation_of: &[u32],
    soup: &[(Expr, bool)],
    top: PlanNodeId,
    count: usize,
) -> Result<SmallVec<f64>, AllocError> {
    let Some(join) = at!(plan.nodes, top as usize).op.as_join() else { failed!() };
    let mut needed = SmallVec::fixed_from(
        env,
        (0..relation_of.len()).map(|c| {
            #[expect(clippy::cast_possible_truncation, reason = "a column")]
            join.outputs(c as ColumnId)
        }),
    )?;
    for &(expr, _) in soup {
        let nodes = plan.exprs.nodes(expr);
        let mut relations = 0_u32;
        columns_of(nodes, expr.root, &mut |c| {
            relations |= 1_u32.wrapping_shl(*at!(relation_of, c as usize));
        });
        if !relations.is_power_of_two() {
            columns_of(nodes, expr.root, &mut |c| *at_mut!(needed, c as usize) = true);
        }
    }
    let mut widths = SmallVec::fixed_from(env, core::iter::repeat_n(0.0, count))?;
    for (c, &relation) in relation_of.iter().enumerate() {
        if relation != NONE && *at!(needed, c) {
            let data_type = at!(plan.columns, c).data_type;
            let bytes = if data_type.has_bytes() { STRING_BYTES } else { 0.0 };
            #[expect(clippy::cast_precision_loss, reason = "a few bytes")]
            let width = data_type.width_bytes() as f64 + bytes;
            *at_mut!(widths, relation as usize) += width;
        }
    }
    Ok(widths)
}

/// The conjuncts of the region at `root`, of `nodes` nodes, with `OR`s'
/// common conjuncts factored out and each relation's `OR`s derived, each
/// with whether it's free: an `OR` that derived any.
fn soup(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    marks: &[u32],
    relation_of: &[u32],
    root: PlanNodeId,
    nodes: usize,
) -> Result<SmallVec<(Expr, bool)>, AllocError> {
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
            soup.push((expr, false))?;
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
        let at = soup.len();
        if parts.is_empty() {
            soup.push((expr, false))?;
        } else {
            let mut slim = SmallVec::new(env, EXPR_NODES_MAX)?;
            slim.extend_from_slice(nodes)?;
            if !strip(values, nodes, &mut slim, expr.root, &parts, false) {
                soup.push((plan.exprs.add(&slim)?, false))?;
            }
            for &part in parts.iter() {
                soup.push((Expr { root: part, ..expr }, false))?;
            }
        }
        let source = soup.len() - parts.len() - 1;
        if derive(env, plan, relation_of, expr, &mut soup)? && source >= at {
            at_mut!(soup, source).1 = true;
        }
    }
    Ok(soup)
}

/// Takes `parts` out of the conjuncts at `node`, in `slim`, or, unless `and`,
/// out of each branch of its `OR`s. Returns whether one is left empty.
fn strip(
    values: &[i64],
    nodes: &[ExprStep],
    slim: &mut [ExprStep],
    node: u32,
    parts: &[u32],
    and: bool,
) -> bool {
    let step = *at!(nodes, node as usize);
    if !and && step.op == ExprOp::Or {
        let a = strip(values, nodes, slim, step.a, parts, false);
        return strip(values, nodes, slim, step.b, parts, false) || a;
    }
    if step.op != ExprOp::And {
        return parts.iter().any(|&part| same(values, nodes, node, part));
    }
    let a = strip(values, nodes, slim, step.a, parts, true);
    let b = strip(values, nodes, slim, step.b, parts, true);
    if a != b {
        *at_mut!(slim, node as usize) = *at!(slim, if a { step.b } else { step.a } as usize);
    }
    a && b
}

/// Adds to `soup`, for each relation the `OR` `expr` reads, the `OR` of what
/// each branch says of it alone. Returns whether it added any.
fn derive(
    env: &Env,
    plan: &mut LogicalPlan<'_>,
    relation_of: &[u32],
    expr: Expr,
    soup: &mut SmallVec<(Expr, bool)>,
) -> Result<bool, AllocError> {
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
        return Ok(false);
    }
    // Each relation's `OR`, after `expr`'s nodes.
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
        return Ok(false);
    }
    let derived = plan.exprs.add(&built)?;
    for &root in roots.iter() {
        soup.push((Expr { root, ..derived }, false))?;
    }
    Ok(true)
}

/// Adds a node of `op` reading `a` and `b` to `built`, or is `b` if `a` is `NONE`.
fn join(built: &mut SmallVec<ExprStep>, op: ExprOp, a: u32, b: u32) -> u32 {
    if a == NONE {
        return b;
    }
    check!(built.push(ExprStep::new(op, a, b, 0)).is_ok());
    u32::try_from(built.len() - 1).unwrap_or(NONE)
}

/// Whether every branch of the `OR`s at `node` has a conjunct like `part`.
fn implied(values: &[i64], nodes: &[ExprStep], node: u32, part: u32) -> bool {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::Or {
        return implied(values, nodes, step.a, part) && implied(values, nodes, step.b, part);
    }
    let mut found = false;
    conjuncts(nodes, node, &mut |other| found |= same(values, nodes, other, part));
    found
}

/// Whether nodes `x` and `y` compute the same, an equality either way round.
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

/// The groups of a region: one for each subset of its relations.
struct Memo {
    /// The region's conjuncts.
    conjuncts: SmallVec<Conjunct>,
    /// How many equivalence sets there are.
    sets: u32,
    /// Each relation's rows.
    leaf_rows: SmallVec<f64>,
    /// The bytes of each relation's row a hash table stores.
    widths: SmallVec<f64>,
    /// Where each relation's rows come from.
    #[cfg(feature = "explain")]
    leaf_sources: SmallVec<Source>,
    /// Whether a relation has no rows, so neither does the region.
    empty: bool,
}

impl Memo {
    /// The memo of `leaves` and conjuncts `soup`. `None` if a conjunct reads a
    /// column of no relation.
    fn new(
        env: &Env,
        exprs: &Exprs,
        estimates: &[Estimate],
        leaves: &[PlanNodeId],
        relation_of: &[u32],
        soup: &[(Expr, bool)],
        widths: SmallVec<f64>,
    ) -> Result<Option<Memo>, AllocError> {
        let mut set_of = Array::from_fn(env, relation_of.len(), |_| NONE)?;
        let mut conjuncts = SmallVec::fixed(env, soup.len())?;
        let mut sets = 0;
        let mut leaf =
            SmallVec::fixed_from(env, leaves.iter().map(|&l| *at!(estimates, l as usize)))?;
        for &(expr, free) in soup {
            let nodes = exprs.nodes(expr);
            let mut relations = 0_u32;
            columns_of(nodes, expr.root, &mut |column| {
                let relation = *at!(relation_of, column as usize);
                relations |= if relation == NONE { 1 << 31 } else { 1 << relation };
            });
            if relations >> 31 != 0 {
                return Ok(None);
            }
            if relations.is_power_of_two() {
                keep(at_mut!(leaf, relations.trailing_zeros() as usize), nodes, expr.root);
            }
            conjuncts.push(Conjunct {
                expr,
                relations,
                set: NONE,
                distinct: 1.0,
                free,
                #[cfg(feature = "explain")]
                source: if free { Source::Recorded } else { Source::Guess },
            })?;
        }
        for c in conjuncts.iter_mut() {
            let nodes = exprs.nodes(c.expr);
            let (mut set, mut distinct) = (NONE, 1);
            if let Some(columns) = equality(nodes).filter(|_| c.relations.count_ones() == 2) {
                set = merge(&mut set_of, &mut sets, columns);
                for column in columns {
                    let relation = *at!(relation_of, column as usize);
                    distinct = distinct.max(at!(leaf, relation as usize).distinct(column));
                }
                #[cfg(feature = "explain")]
                {
                    c.source = Source::Recorded;
                    for column in columns {
                        let leaf = at!(leaf, *at!(relation_of, column as usize) as usize);
                        c.source = c.source.max(leaf.distinct_source(column));
                    }
                }
            }
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let distinct = distinct as f64;
            (c.set, c.distinct) = (set, distinct);
        }
        // `merge` may have renamed a set after an equality took it.
        for c in conjuncts.iter_mut().filter(|c| c.set != NONE) {
            let [a, _] = equality(exprs.nodes(c.expr)).unwrap_or([0, 0]);
            c.set = *at!(set_of, a as usize);
        }
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let rows = leaf.iter().map(|estimate| estimate.rows.estimated.max(1) as f64);
        let leaf_rows = SmallVec::fixed_from(env, rows)?;
        let empty = leaf.iter().any(|estimate| estimate.rows.max == 0);
        #[cfg(feature = "explain")]
        let leaf_sources = SmallVec::fixed_from(env, leaf.iter().map(|estimate| estimate.source))?;
        Ok(Some(Memo {
            conjuncts,
            sets,
            leaf_rows,
            widths,
            #[cfg(feature = "explain")]
            leaf_sources,
            empty,
        }))
    }

    /// The rows of group `one`, of `rows`, joined to group `rest`: each
    /// equivalence set divides by its equality's distinct values once.
    fn joined(&self, stamps: &mut [u32], one: u32, rest: u32, rows: [f64; 2]) -> f64 {
        let group = one | rest;
        let mut rows = rows[0] * rows[1];
        let mut product = 1.0;
        for c in self.conjuncts.iter() {
            if !c.joins(one, rest) {
                continue;
            }
            if c.set == NONE {
                rows *= if c.free { 1.0 } else { KEPT };
                continue;
            }
            if core::mem::replace(at_mut!(stamps, c.set as usize), group) != group {
                product *= c.distinct;
            }
        }
        (rows / product).max(1.0)
    }

    /// The rows of `group` joined as `splits` split it, and where they come
    /// from. `stamps` must be fresh.
    #[cfg(feature = "explain")]
    fn planned(&self, splits: &[(u32, u32)], stamps: &mut [u32], group: u32) -> (f64, Source) {
        if group.is_power_of_two() {
            let relation = group.trailing_zeros() as usize;
            return (*at!(self.leaf_rows, relation), *at!(self.leaf_sources, relation));
        }
        let Some(&(_, left)) = splits.iter().find(|&&(g, _)| g == group) else { failed!() };
        let right = group & !left;
        let (left_rows, left_source) = self.planned(splits, stamps, left);
        let (right_rows, right_source) = self.planned(splits, stamps, right);
        let joined = self.conjuncts.iter().filter(|c| c.joins(left, right));
        let source = joined.fold(left_source.max(right_source), |s, c| s.max(c.source));
        (self.joined(stamps, left, right, [left_rows, right_rows]), source)
    }

    /// Returns each group's cheapest split: its first side's relations.
    fn explore(&self, env: &Env) -> Result<Array<u32>, AllocError> {
        let groups = 1_u32 << self.leaf_rows.len();
        let mut cost = Array::<f64>::zeroed(env, groups as usize)?;
        let mut best = Array::<u32>::zeroed(env, groups as usize)?;
        // Each group's rows, counting every conjunct applied in it.
        let mut all_rows = Array::<f64>::zeroed(env, groups as usize)?;
        // The bytes of each group's row a hash table stores.
        let mut widths = Array::<f64>::zeroed(env, groups as usize)?;
        let mut stamps = Array::<u32>::zeroed(env, self.sets as usize)?;
        for group in 1..groups {
            let low = group.isolate_lowest_one();
            let rows = match group & !low {
                0 => *at!(self.leaf_rows, low.trailing_zeros() as usize),
                rest => {
                    let sides = [low, rest].map(|side| *at!(all_rows, side as usize));
                    self.joined(&mut stamps, low, rest, sides)
                }
            };
            *at_mut!(all_rows, group as usize) = rows;
            let rest = *at!(widths, (group & !low) as usize);
            *at_mut!(widths, group as usize) =
                rest + at!(self.widths, low.trailing_zeros() as usize);
        }
        let rows = |group: u32| *at!(all_rows, group as usize);
        let width = |group: u32| *at!(widths, group as usize);
        let bytes = |group: u32| rows(group) * width(group);
        // The relations conjuncts join to each group's, and `CONNECTED`.
        let mut joined = Array::<u32>::zeroed(env, groups as usize)?;
        for group in 1..groups {
            let low = group.isolate_lowest_one();
            let mut reach = *at!(joined, (group & !low) as usize);
            for c in self.conjuncts.iter().filter(|c| c.relations & low != 0) {
                reach |= c.relations & !low;
            }
            let single = if group == low { CONNECTED } else { 0 };
            *at_mut!(joined, group as usize) = reach & !CONNECTED | single;
        }
        for group in 1..groups {
            let low = group.isolate_lowest_one();
            if group == low {
                continue;
            }
            // A cross join only where conjuncts can't join the group: see the docs.
            let mut cheapest = [(f64::INFINITY, 0); 2];
            // Each split once: its first side has the lowest relation.
            let mut left = (group - 1) & group;
            while left != 0 {
                if left & low != 0 {
                    let right = group & !left;
                    let sides = at!(cost, left as usize) + at!(cost, right as usize);
                    let (build, probe) =
                        if bytes(left) <= bytes(right) { (left, right) } else { (right, left) };
                    let copied = COPY_COST * rows(group) * width(build);
                    let total = sides + rows(probe) + BYTE_COST * bytes(build) + copied;
                    let [l, r] = [left, right].map(|side| *at!(joined, side as usize));
                    let joins = l & right != 0 && l & r & CONNECTED != 0;
                    let best = at_mut!(cheapest, usize::from(!joins));
                    if total < best.0 {
                        *best = (total, left);
                    }
                }
                left = (left - 1) & group;
            }
            let [joins, cross] = cheapest;
            if joins.0.is_finite() {
                *at_mut!(joined, group as usize) |= CONNECTED;
            }
            let cheapest = if joins.0.is_finite() { joins } else { cross };
            (*at_mut!(cost, group as usize), *at_mut!(best, group as usize)) = cheapest;
        }
        Ok(best)
    }

    /// Each join of the cheapest plan found: its group and first side.
    fn splits(&self, env: &Env) -> Result<SmallVec<(u32, u32)>, AllocError> {
        let count = self.leaf_rows.len();
        // Each group of k relations splits 2^(k-1) - 1 ways: (3^n + 1) / 2 - 2^n in all.
        if (0..count).fold(1_u64, |p, _| p * 3).div_ceil(2) - (1 << count) > SPLITS_MAX {
            return self.greedy(env);
        }
        let best = self.explore(env)?;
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

    /// Greedy operator ordering (Fegaras 1998) for regions too big to explore.
    /// Returns each join's group and first side.
    fn greedy(&self, env: &Env) -> Result<SmallVec<(u32, u32)>, AllocError> {
        let count = self.leaf_rows.len();
        let mut groups = SmallVec::fixed(env, count)?;
        groups.extend_within((0..count).map(|r| (1_u32 << r, *at!(self.leaf_rows, r))));
        let mut joins = SmallVec::fixed(env, count - 1)?;
        let mut stamps = Array::<u32>::zeroed(env, self.sets as usize)?;
        while groups.len() > 1 {
            // The fewest rows, joined first, then crossed.
            let mut cheapest = [(f64::INFINITY, 0, 0); 2];
            for i in 0..groups.len() {
                for j in i + 1..groups.len() {
                    let (x, y) = (*at!(groups, i), *at!(groups, j));
                    let ((one, one_rows), (rest, rest_rows)) =
                        if x.0.is_power_of_two() { (x, y) } else { (y, x) };
                    let rows = self.joined(&mut stamps, one, rest, [one_rows, rest_rows]);
                    let joins = self.conjuncts.iter().any(|c| c.joins(one, rest));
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

/// Merges the equivalence sets of `columns`. Returns the set.
fn merge(set_of: &mut [u32], sets: &mut u32, columns: [ColumnId; 2]) -> u32 {
    let [a, b] = columns.map(|column| *at!(set_of, column as usize));
    let set = match (a, b) {
        (NONE, NONE) => {
            *sets += 1;
            *sets - 1
        }
        (NONE, set) | (set, NONE) => set,
        (a, b) => {
            for set in set_of.iter_mut().filter(|set| **set == b) {
                *set = a;
            }
            a
        }
    };
    for column in columns {
        *at_mut!(set_of, column as usize) = set;
    }
    set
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
    /// Builds `group` as `splits` splits it, in the next of `slots`, and returns
    /// its node.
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
        let applied = |c: &&Conjunct| c.joins(left, right);
        // An equality is redundant if its columns are already equal.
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
        #[cfg_attr(not(feature = "explain"), expect(unused_mut, reason = "set when explained"))]
        let mut op = JoinOp::new(env, JoinKind::Inner, exprs, columns)?;
        #[cfg(feature = "explain")]
        {
            let mut stamps = Array::<u32>::zeroed(env, self.memo.sets as usize)?;
            let (rows, source) = self.memo.planned(splits, &mut stamps, group);
            #[expect(clippy::cast_possible_truncation, reason = "an estimate")]
            #[expect(clippy::cast_sign_loss, reason = "at least 1")]
            let rows = rows as u64;
            op.planned = Some((rows, source));
        }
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
