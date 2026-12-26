//! The reference the join planner is measured against: query graphs of many
//! shapes, the cost and validity of a join tree, the written order, and the
//! optimum by exhaustive search.

use std::collections::HashMap;
use std::fmt::Debug;
use std::string::String;
use std::vec::Vec;
use std::{format, vec};

use crate::allocator::AllocError;
use crate::env::Env;
use crate::error::Error;
use crate::join_planner::estimate::ROWS_MAX;
use crate::join_planner::{
    BUILD_COST, EquivalenceSet, Estimator, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation,
    RelationSet,
};
use crate::plan_env::QueryPlanEnv;

/// Picks a valid join tree for a graph, with memory from a `QueryPlanEnv`.
pub type Enumerator =
    for<'p> fn(&'p QueryPlanEnv<'_>, &QueryGraph<'_>) -> Result<JoinTree<'p>, Error>;

/// The most relations the exhaustive search takes, as its time is 3^n.
pub const EXHAUSTIVE_MAX: usize = 20;

/// The shape of a generated graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// Each relation joins the one before it.
    Chain,
    /// Each relation joins the first.
    Star,
    /// Dimensions join the first relation, and sub-dimensions join them.
    Snowflake,
    /// A chain whose last relation also joins the first.
    Cycle,
    /// Every relation joins every other.
    Clique,
    /// Each relation joins a random one before it, and half as many more
    /// joins are added at random.
    Random,
}

/// Every shape.
pub const SHAPES: [Shape; 6] =
    [Shape::Chain, Shape::Star, Shape::Snowflake, Shape::Cycle, Shape::Clique, Shape::Random];

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Chain => "chain",
            Shape::Star => "star",
            Shape::Snowflake => "snowflake",
            Shape::Cycle => "cycle",
            Shape::Clique => "clique",
            Shape::Random => "random",
        }
    }
}

/// `SplitMix64`: small, and the same everywhere, so graphs are too.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "53 bits")]
        let unit = (self.next() >> 11) as f64 / (1_u64 << 53) as f64;
        unit
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        #[expect(clippy::cast_possible_truncation, reason = "below `n`")]
        let below = (self.next() % n as u64) as usize;
        below
    }

    /// Log-uniform in `[low, high]`.
    fn log_uniform(&mut self, low: f64, high: f64) -> f64 {
        (low.ln() + self.unit() * (high.ln() - low.ln())).exp()
    }
}

/// What a relation is, which sets its size.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// 1e6 to 1e9 rows.
    Fact,
    /// 1e3 to 1e5 rows, or 1e2 to 1e5 outside a snowflake.
    Dimension,
    /// 1e2 to 1e4 rows.
    SubDimension,
}

fn fail(error: impl Debug) -> String {
    format!("{error:?}")
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "rounding estimates")]
fn round(rows: f64) -> u64 {
    rows.round().max(1.0) as u64
}

fn relation_set<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    relations: impl IntoIterator<Item = u32>,
) -> Result<RelationSet<'p>, String> {
    let mut set = RelationSet::new();
    for relation in relations {
        set.insert(plan_env, relation).map_err(fail)?;
    }
    Ok(set)
}

/// A graph's name, such as `star-10`.
pub fn name(shape: Shape, count: usize) -> String {
    format!("{}-{count}", shape.name())
}

/// A graph of `shape` with `count` relations, written left-deep in their
/// order: each relation after the first joins one before it, its parent, and
/// maybe more.
#[expect(clippy::too_many_lines, reason = "one generator for every shape")]
pub fn generate<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    shape: Shape,
    count: usize,
) -> Result<QueryGraph<'p>, String> {
    let seed = name(shape, count)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    let mut rng = Rng(seed);

    let dimensions = (count - 1).div_ceil(5) * 2;
    let roles: Vec<Role> = (0..count)
        .map(|i| match shape {
            Shape::Star | Shape::Snowflake if i == 0 => Role::Fact,
            Shape::Star => Role::Dimension,
            Shape::Snowflake if i <= dimensions => Role::Dimension,
            Shape::Snowflake => Role::SubDimension,
            _ if i == 0 || rng.chance(0.25) => Role::Fact,
            _ => Role::Dimension,
        })
        .collect();
    // Each relation's rows before its filters.
    let unfiltered: Vec<u64> = roles
        .iter()
        .map(|role| {
            round(match role {
                Role::Fact => rng.log_uniform(1e6, 1e9),
                Role::Dimension if shape == Shape::Snowflake => rng.log_uniform(1e3, 1e5),
                Role::Dimension => rng.log_uniform(1e2, 1e5),
                Role::SubDimension => rng.log_uniform(1e2, 1e4),
            })
        })
        .collect();
    let relations: Vec<Relation> = unfiltered
        .iter()
        .map(|&max_rows| {
            let selectivity = if rng.chance(0.4) { 1.0 } else { rng.log_uniform(1e-3, 1.0) };
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let rows = round(max_rows as f64 * selectivity);
            Relation { rows, max_rows }
        })
        .collect();

    // The pairs joined, earlier relation first, parents' joins first.
    let mut pairs: Vec<(usize, usize)> = (1..count)
        .map(|k| {
            let parent = match shape {
                Shape::Chain | Shape::Cycle | Shape::Clique => k - 1,
                Shape::Star => 0,
                Shape::Snowflake if k <= dimensions => 0,
                Shape::Snowflake => 1 + rng.below(k - 1),
                Shape::Random => rng.below(k),
            };
            (parent, k)
        })
        .collect();
    match shape {
        Shape::Cycle if count > 2 => pairs.push((0, count - 1)),
        Shape::Clique => {
            for j in 2..count {
                pairs.extend((0..j - 1).map(|i| (i, j)));
            }
        }
        Shape::Random => {
            for _ in 0..count / 2 {
                let (a, b) = (rng.below(count), rng.below(count));
                let pair = (a.min(b), a.max(b));
                if a != b && !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
        }
        _ => {}
    }

    // A clique's relations come in groups of 4 joined on one key, so on one
    // equivalence set, whose domain is its fewest rows.
    let group = |i: usize| (shape == Shape::Clique).then_some(i / 4);
    let mut domains = Vec::new();
    let mut groups: HashMap<usize, u32> = HashMap::new();
    let mut equivalences = Vec::with_capacity(pairs.len());
    for &(i, j) in &pairs {
        let (a, b) = (unfiltered[i], unfiltered[j]);
        if let (Some(g), true) = (group(i), group(i) == group(j)) {
            let id = *groups.entry(g).or_insert_with(|| {
                let fewest = (g * 4..(g * 4 + 4).min(count)).map(|r| unfiltered[r]).min();
                domains.push(fewest.unwrap_or(1));
                u32::try_from(domains.len() - 1).unwrap_or(u32::MAX)
            });
            equivalences.push(id);
            continue;
        }
        // N:1 on the smaller side's unique key, more often from a fact to
        // a dimension, else N:M on fewer distinct values.
        let fact_to_dimension = (roles[i] == Role::Fact) != (roles[j] == Role::Fact);
        let unique = if fact_to_dimension || shape == Shape::Snowflake { 0.95 } else { 0.85 };
        let domain = if rng.chance(unique) {
            a.min(b)
        } else {
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let fewer = a.min(b) as f64 * rng.log_uniform(0.1, 1.0);
            round(fewer)
        };
        domains.push(domain);
        equivalences.push(u32::try_from(domains.len() - 1).unwrap_or(u32::MAX));
    }

    let graph = QueryGraph::new(plan_env).map_err(fail)?;
    for relation in relations {
        graph.relations.push(relation).map_err(fail)?;
    }
    for domain in domains {
        graph.equivalences.push(EquivalenceSet { domain }).map_err(fail)?;
    }
    for (&(i, j), equivalence) in pairs.iter().zip(equivalences) {
        #[expect(clippy::cast_possible_truncation, reason = "at most 1000")]
        let (i, j) = (i as u32, j as u32);
        let (left, right) = (relation_set(plan_env, [i])?, relation_set(plan_env, [j])?);
        graph.edges.push(JoinEdge { left, right, equivalence }).map_err(fail)?;
    }
    Ok(graph)
}

/// Set operations the planner itself doesn't need, for checking its plans.
pub trait SetOps<'p> {
    fn contains(&self, relation: u32) -> bool;
    fn count(&self) -> u32;
    fn is_subset(&self, of: &RelationSet<'_>) -> bool;
    /// Whether every relation of `self` is in `a` or `b`.
    fn is_subset_of_union(&self, a: &RelationSet<'_>, b: &RelationSet<'_>) -> bool;
    fn overlaps(&self, other: &RelationSet<'_>) -> bool;
    /// Adds every relation of `other`.
    fn union_with(
        &mut self,
        plan_env: &'p QueryPlanEnv<'_>,
        other: &RelationSet<'_>,
    ) -> Result<(), AllocError>;
}

impl<'p> SetOps<'p> for RelationSet<'p> {
    fn contains(&self, relation: u32) -> bool {
        self.word(relation as usize / 64) & 1 << (relation % 64) != 0
    }

    fn count(&self) -> u32 {
        (0..self.words()).map(|i| self.word(i).count_ones()).sum()
    }

    fn is_subset(&self, of: &RelationSet<'_>) -> bool {
        (0..self.words()).all(|i| self.word(i) & !of.word(i) == 0)
    }

    fn is_subset_of_union(&self, a: &RelationSet<'_>, b: &RelationSet<'_>) -> bool {
        (0..self.words()).all(|i| self.word(i) & !(a.word(i) | b.word(i)) == 0)
    }

    fn overlaps(&self, other: &RelationSet<'_>) -> bool {
        (0..self.words()).any(|i| self.word(i) & other.word(i) != 0)
    }

    fn union_with(
        &mut self,
        plan_env: &'p QueryPlanEnv<'_>,
        other: &RelationSet<'_>,
    ) -> Result<(), AllocError> {
        for relation in (0..64 * other.words()).filter_map(|r| u32::try_from(r).ok()) {
            if other.contains(relation) {
                self.insert(plan_env, relation)?;
            }
        }
        Ok(())
    }
}

/// The rows joining `left`, of `left_rows` rows, to `right`, of
/// `right_rows`, makes by every edge between them, and whether any edge
/// joins them.
pub fn estimate(
    estimator: &mut Estimator,
    graph: &QueryGraph<'_>,
    [(left, left_rows), (right, right_rows)]: [(&RelationSet<'_>, f64); 2],
) -> (f64, bool) {
    estimator.start(left_rows, right_rows);
    let mut any = false;
    for edge in graph.edges.iter() {
        if edge.left.is_subset(left) && edge.right.is_subset(right)
            || edge.left.is_subset(right) && edge.right.is_subset(left)
        {
            any = true;
            estimator.apply(edge);
        }
    }
    (estimator.finish(), any)
}

/// Whether the edges join every relation to every other, possibly through
/// others. If not, a plan needs cross products.
pub fn is_connected(graph: &QueryGraph<'_>) -> Result<bool, String> {
    if graph.relations.len() < 2 {
        return Ok(true);
    }
    let plan_env = QueryPlanEnv::new(Env::current());
    let mut reached = relation_set(&plan_env, [0])?;
    let mut grew = true;
    while grew {
        grew = false;
        for edge in graph.edges.iter() {
            let touches = edge.left.overlaps(&reached) || edge.right.overlaps(&reached);
            if touches && !(edge.left.is_subset(&reached) && edge.right.is_subset(&reached)) {
                reached.union_with(&plan_env, &edge.left).map_err(fail)?;
                reached.union_with(&plan_env, &edge.right).map_err(fail)?;
                grew = true;
            }
        }
    }
    Ok(reached.count() as usize == graph.relations.len())
}

/// Whether `set` is one relation of at most one row, by its bound, which may
/// be cross-joined to anything.
fn one_row(graph: &QueryGraph<'_>, set: &RelationSet<'_>) -> bool {
    let relations = 0..u32::try_from(graph.relations.len()).unwrap_or(u32::MAX);
    set.count() == 1
        && relations.zip(graph.relations.iter()).any(|(i, r)| set.contains(i) && r.max_rows <= 1)
}

/// Why a tree isn't a valid plan for its graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Invalid {
    /// It has no nodes, a node refers to one that doesn't exist, or a node
    /// isn't reached from the root exactly once.
    Shape,
    /// A relation is missing, repeated, or not in the graph.
    Relations,
    /// This edge's relations first meet at a join that can't apply it,
    /// because the join's sides don't split the edge's sides.
    Edge(u32),
    /// A join has no edge, though the graph is connected, and neither side
    /// is one relation of at most one row.
    CrossProduct,
}

/// A tree's cost, and whether it's valid.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Costed {
    /// The rows of every join, each at least 1, and `BUILD_COST` for each
    /// row of every join's smaller side, added up, at most `ROWS_MAX`.
    pub cost: f64,
    /// Whether the tree is valid, or why not.
    pub valid: Result<(), Invalid>,
}

/// Whether joining `left` and `right` is valid: it applies every edge whose
/// relations it brings together, which needs one side of the edge in each,
/// and the operator can run it.
fn check_join(
    graph: &QueryGraph<'_>,
    left: &RelationSet<'_>,
    right: &RelationSet<'_>,
) -> Result<(), Invalid> {
    for (index, edge) in (0_u32..).zip(graph.edges.iter()) {
        let meets = edge.left.is_subset_of_union(left, right)
            && edge.right.is_subset_of_union(left, right)
            && !(edge.left.is_subset(left) && edge.right.is_subset(left))
            && !(edge.left.is_subset(right) && edge.right.is_subset(right));
        let applies = (edge.left.is_subset(left) && edge.right.is_subset(right))
            || (edge.left.is_subset(right) && edge.right.is_subset(left));
        if meets && !applies {
            return Err(Invalid::Edge(index));
        }
    }
    Ok(())
}

/// The nodes of `tree` in an order that puts each join after its children,
/// found by walking down from the root. `None` if a node is reached more than
/// once, or not at all, or a join refers to a node that doesn't exist.
fn post_order(tree: &JoinTree<'_>) -> Option<Vec<usize>> {
    let count = tree.nodes.len();
    let (mut order, mut reached) = (Vec::with_capacity(count), vec![false; count]);
    let mut stack = vec![(count.checked_sub(1)?, false)];
    while let Some((node, done)) = stack.pop() {
        if done {
            order.push(node);
            continue;
        }
        if std::mem::replace(reached.get_mut(node)?, true) {
            return None;
        }
        stack.push((node, true));
        if let JoinNode::Join { left, right } = tree.nodes.get(node)?.kind {
            stack.extend([(right as usize, false), (left as usize, false)]);
        }
    }
    (order.len() == count).then_some(order)
}

/// What a join of sides of `rows` that makes `joined` rows adds to a tree's
/// cost, as the planner counts it.
fn join_cost(rows: [f64; 2], joined: f64) -> f64 {
    joined.max(1.0) + BUILD_COST * rows[0].min(rows[1])
}

/// The cost of `tree` for `graph`, and whether it's valid. A valid tree has
/// every relation once, applies every edge where its relations meet, has no
/// cross product unless the graph isn't connected or a side is one relation
/// of at most one row, and has only joins the operator can run. A tree whose
/// shape isn't valid has no cost.
pub fn cost(graph: &QueryGraph<'_>, tree: &JoinTree<'_>) -> Result<Costed, String> {
    let invalid = |why| Ok(Costed { cost: ROWS_MAX, valid: Err(why) });
    let Some(order) = post_order(tree) else { return invalid(Invalid::Shape) };
    let connected = is_connected(graph)?;
    let plan_env = QueryPlanEnv::new(Env::current());
    let mut stamps = vec![0; Estimator::stamps(graph.equivalences.len())];
    let mut estimator = Estimator::new(graph, &mut stamps);
    // Each node's relations and rows.
    let mut sets: Vec<Option<RelationSet<'_>>> = (0..order.len()).map(|_| None).collect();
    let mut rows = vec![0.0; order.len()];
    let mut seen = RelationSet::new();
    let (mut total, mut valid) = (0.0_f64, Ok(()));
    for node in order {
        let (set, node_rows) = match tree.nodes.get(node).map(|node| node.kind) {
            Some(JoinNode::Relation(relation)) => {
                let Some(found) = graph.relations.get(relation as usize) else {
                    return invalid(Invalid::Relations);
                };
                if seen.contains(relation) {
                    return invalid(Invalid::Relations);
                }
                seen.insert(&plan_env, relation).map_err(fail)?;
                #[expect(clippy::cast_precision_loss, reason = "an estimate")]
                let found = found.rows as f64;
                (relation_set(&plan_env, [relation])?, found)
            }
            Some(JoinNode::Join { left, right }) => {
                let (left, right) = (left as usize, right as usize);
                let (Some(mut set), Some(other)) = (sets[left].take(), sets[right].take()) else {
                    return invalid(Invalid::Shape);
                };
                let sides = [(&set, rows[left]), (&other, rows[right])];
                let (joined, any) = estimate(&mut estimator, graph, sides);
                if valid.is_ok() {
                    valid = check_join(graph, &set, &other);
                    let one_row = one_row(graph, &set) || one_row(graph, &other);
                    if valid.is_ok() && !any && connected && !one_row {
                        valid = Err(Invalid::CrossProduct);
                    }
                }
                set.union_with(&plan_env, &other).map_err(fail)?;
                total = (total + join_cost([rows[left], rows[right]], joined)).min(ROWS_MAX);
                (set, joined)
            }
            None => return invalid(Invalid::Shape),
        };
        sets[node] = Some(set);
        rows[node] = node_rows;
    }
    if seen.count() as usize != graph.relations.len() {
        return invalid(Invalid::Relations);
    }
    Ok(Costed { cost: total, valid })
}

/// The relations joined left-deep in the order they're written: the
/// baseline plans are measured against.
pub fn as_written<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    graph: &QueryGraph<'_>,
) -> Result<JoinTree<'p>, Error> {
    let count = graph.relations.len();
    let mut stamps = vec![0; Estimator::stamps(graph.equivalences.len())];
    let mut estimator = Estimator::new(graph, &mut stamps);
    let mut tree = JoinTree::new(plan_env, count)?;
    let (mut joined, mut root, mut rows) = (RelationSet::new(), 0, 0.0);
    #[expect(clippy::cast_possible_truncation, reason = "at most `u32::MAX`")]
    for relation in 0..count as u32 {
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let leaf_rows = graph.relations.get(relation as usize).map_or(0.0, |r| r.rows as f64);
        let leaf = tree.add(JoinNode::Relation(relation), leaf_rows);
        let mut set = RelationSet::new();
        set.insert(plan_env, relation)?;
        (root, rows) = if relation == 0 {
            (leaf, leaf_rows)
        } else {
            let joined_rows =
                estimate(&mut estimator, graph, [(&joined, rows), (&set, leaf_rows)]).0;
            (tree.add(JoinNode::Join { left: root, right: leaf }, joined_rows), joined_rows)
        };
        joined.union_with(plan_env, &set)?;
    }
    Ok(tree)
}

/// The planner's tree for `graph`, or the written order where it keeps that.
pub fn plan<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    graph: &QueryGraph<'_>,
) -> Result<JoinTree<'p>, Error> {
    crate::join_planner::plan(plan_env, graph)?.map_or_else(|| as_written(plan_env, graph), Ok)
}

/// The cheapest valid tree of `graph`, of at most `EXHAUSTIVE_MAX`
/// relations, by dynamic programming over every subset of its relations,
/// and its cost. Each subset keeps the rows of its cheapest tree.
pub fn exhaustive<'p>(
    plan_env: &'p QueryPlanEnv<'_>,
    graph: &QueryGraph<'_>,
) -> Result<(JoinTree<'p>, f64), String> {
    let count = graph.relations.len();
    if count > EXHAUSTIVE_MAX {
        return Err(format!("{count} relations is too many to search"));
    }
    let connected = is_connected(graph)?;
    #[expect(clippy::cast_possible_truncation, reason = "at most `EXHAUSTIVE_MAX` relations")]
    let mask = |set: &RelationSet<'_>| set.word(0) as u32;
    let edges: Vec<(u32, u32, &JoinEdge<'_>)> =
        graph.edges.iter().map(|edge| (mask(&edge.left), mask(&edge.right), edge)).collect();
    let subsets = 1_usize << count;
    let (mut best, mut rows, mut split) =
        (vec![f64::INFINITY; subsets], vec![0.0_f64; subsets], vec![0_u32; subsets]);
    for (relation, found) in graph.relations.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let found = found.rows as f64;
        (best[1 << relation], rows[1 << relation]) = (0.0, found);
    }
    let mut stamps = vec![0; Estimator::stamps(graph.equivalences.len())];
    let mut estimator = Estimator::new(graph, &mut stamps);
    #[expect(clippy::cast_possible_truncation, reason = "at most 2^20 subsets")]
    for set in 1..subsets as u32 {
        let within: Vec<_> = edges.iter().filter(|edge| (edge.0 | edge.1) & !set == 0).collect();
        let low = set.isolate_lowest_one();
        let rest = set ^ low;
        let mut sub = rest;
        while sub != 0 {
            sub = (sub - 1) & rest;
            let (left, right) = (sub | low, rest ^ sub);
            let (l, r) = (left as usize, right as usize);
            if !(best[l] + best[r]).is_finite() {
                continue;
            }
            // Every edge between the sides must apply, and one must unless
            // the graph isn't connected.
            estimator.start(rows[l], rows[r]);
            let (mut any, mut valid) = (false, true);
            for &&(l_edge, r_edge, edge) in &within {
                if l_edge & !left | r_edge & !right == 0 || l_edge & !right | r_edge & !left == 0 {
                    any = true;
                    estimator.apply(edge);
                } else if (l_edge | r_edge) & !left != 0 && (l_edge | r_edge) & !right != 0 {
                    valid = false;
                }
            }
            let one_row = |set: u32| {
                let relation = graph.relations.get(set.trailing_zeros() as usize);
                set.is_power_of_two() && relation.is_some_and(|relation| relation.max_rows <= 1)
            };
            if !valid || !any && connected && !one_row(left) && !one_row(right) {
                continue;
            }
            let joined = estimator.finish();
            let total = (best[l] + best[r] + join_cost([rows[l], rows[r]], joined)).min(ROWS_MAX);
            if total < best[set as usize] {
                (best[set as usize], rows[set as usize], split[set as usize]) =
                    (total, joined, left);
            }
        }
    }
    let all = subsets - 1;
    if best[all].is_infinite() {
        return Err("no valid tree".into());
    }
    let mut tree = JoinTree::new(plan_env, count).map_err(fail)?;
    build(&mut tree, &split, &rows, all)?;
    Ok((tree, best[all]))
}

/// Adds the tree for `set` that `split` chose to `tree`, and returns its
/// node.
fn build(tree: &mut JoinTree<'_>, split: &[u32], rows: &[f64], set: usize) -> Result<u32, String> {
    if set.is_power_of_two() {
        return Ok(tree.add(JoinNode::Relation(set.trailing_zeros()), rows[set]));
    }
    let left = build(tree, split, rows, split[set] as usize)?;
    let right = build(tree, split, rows, set ^ split[set] as usize)?;
    Ok(tree.add(JoinNode::Join { left, right }, rows[set]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fact of 1000 rows, joined to a dimension of 10 on its key, and to
    /// another of 100 by a condition on both, which also joins the first
    /// dimension.
    fn star<'p>(plan_env: &'p QueryPlanEnv<'_>) -> QueryGraph<'p> {
        let graph = QueryGraph::new(plan_env).unwrap();
        for rows in [1000, 10, 100] {
            graph.relations.push(Relation { rows, max_rows: rows }).unwrap();
        }
        for domain in [10, 100] {
            graph.equivalences.push(EquivalenceSet { domain }).unwrap();
        }
        let edges = [(&[0][..], 1, 0), (&[0, 1], 2, 1), (&[1], 2, 1)];
        for (left, right, equivalence) in edges {
            let (left, right) = (
                relation_set(plan_env, left.iter().copied()).unwrap(),
                relation_set(plan_env, [right]).unwrap(),
            );
            graph.edges.push(JoinEdge { left, right, equivalence }).unwrap();
        }
        graph
    }

    /// A tree joining `first` and `second`, then that to `third`.
    fn left_deep<'p>(
        plan_env: &'p QueryPlanEnv<'_>,
        [first, second, third]: [u32; 3],
    ) -> JoinTree<'p> {
        let mut tree = JoinTree::new(plan_env, 3).unwrap();
        let (a, b) =
            (tree.add(JoinNode::Relation(first), 0.0), tree.add(JoinNode::Relation(second), 0.0));
        let joined = tree.add(JoinNode::Join { left: a, right: b }, 0.0);
        let c = tree.add(JoinNode::Relation(third), 0.0);
        tree.add(JoinNode::Join { left: joined, right: c }, 0.0);
        tree
    }

    #[test]
    fn costs_and_checks_trees() {
        let plan_env = QueryPlanEnv::new(Env::current());
        let graph = star(&plan_env);
        let written = as_written(&plan_env, &graph).unwrap();
        // 1000 * 10 / 10, then 1000 * 100 / 100, each building its smaller
        // side's 10, then 100, rows at `BUILD_COST` each.
        let cost_of = 2000.0 + BUILD_COST * 110.0;
        assert_eq!(cost(&graph, &written).unwrap(), Costed { cost: cost_of, valid: Ok(()) });
        // Joining 1 and 2 first leaves no join for the edge from 0 and 1.
        assert_eq!(
            cost(&graph, &left_deep(&plan_env, [1, 2, 0])).unwrap().valid,
            Err(Invalid::Edge(1))
        );
        assert_eq!(
            cost(&graph, &left_deep(&plan_env, [0, 2, 1])).unwrap().valid,
            Err(Invalid::CrossProduct)
        );
    }

    #[test]
    fn exhaustive_search_finds_valid_trees() {
        let plan_env = QueryPlanEnv::new(Env::current());
        let graph = star(&plan_env);
        let (tree, optimum) = exhaustive(&plan_env, &graph).unwrap();
        assert_eq!(cost(&graph, &tree).unwrap(), Costed { cost: optimum, valid: Ok(()) });
    }

    /// Each relation joined to all those before it by one condition on them
    /// all: a long graph with few connected sets, so it's planned exactly.
    fn hyperchain<'p>(plan_env: &'p QueryPlanEnv<'_>, count: u32) -> QueryGraph<'p> {
        let graph = QueryGraph::new(plan_env).unwrap();
        for relation in 0..count {
            let rows = 10 + u64::from(relation * 7919 % 1000);
            graph.relations.push(Relation { rows, max_rows: rows }).unwrap();
            graph.equivalences.push(EquivalenceSet { domain: rows }).unwrap();
            if relation > 0 {
                let (left, right) = (
                    relation_set(plan_env, 0..relation).unwrap(),
                    relation_set(plan_env, [relation]).unwrap(),
                );
                let edge = JoinEdge { left, right, equivalence: relation };
                graph.edges.push(edge).unwrap();
            }
        }
        graph
    }

    #[test]
    fn small_graphs_are_planned_optimally() {
        let plan_env = QueryPlanEnv::new(Env::current());
        for shape in SHAPES {
            for count in [2, 3, 7, 10] {
                let graph = generate(&plan_env, shape, count).unwrap();
                let planned = cost(&graph, &plan(&plan_env, &graph).unwrap()).unwrap();
                let (_, optimum) = exhaustive(&plan_env, &graph).unwrap();
                assert!(planned.valid.is_ok() && planned.cost <= optimum * (1.0 + 1e-9));
            }
        }
    }

    #[test]
    fn larger_graphs_get_valid_plans() {
        let plan_env = QueryPlanEnv::new(Env::current());
        for shape in SHAPES {
            for count in [20, 70] {
                let graph = generate(&plan_env, shape, count).unwrap();
                let planned = cost(&graph, &plan(&plan_env, &graph).unwrap()).unwrap();
                let written = cost(&graph, &as_written(&plan_env, &graph).unwrap()).unwrap();
                assert!(planned.valid.is_ok() && planned.cost <= written.cost);
            }
        }
    }

    #[test]
    fn disconnected_graphs_take_cross_products() {
        let plan_env = QueryPlanEnv::new(Env::current());
        for count in [5, 70] {
            let graph = generate(&plan_env, Shape::Chain, count).unwrap();
            graph.relations.push(Relation { rows: 3, max_rows: 3 }).unwrap();
            assert!(cost(&graph, &plan(&plan_env, &graph).unwrap()).unwrap().valid.is_ok());
        }
    }

    #[test]
    fn long_graphs_with_few_connected_sets_are_planned_exactly() {
        let plan_env = QueryPlanEnv::new(Env::current());
        let graph = hyperchain(&plan_env, 50);
        let planned = cost(&graph, &plan(&plan_env, &graph).unwrap()).unwrap();
        let written = cost(&graph, &as_written(&plan_env, &graph).unwrap()).unwrap();
        assert_eq!(planned, written);
    }

    /// A fact of 1000 rows with dimensions of 10 and 20 on its keys, and a
    /// relation of one row: joined to the fact if `connected`, or to nothing.
    fn one_row_star<'p>(plan_env: &'p QueryPlanEnv<'_>, connected: bool) -> QueryGraph<'p> {
        let graph = QueryGraph::new(plan_env).unwrap();
        for (rows, max_rows) in [(1000, 1000), (10, 10), (20, 20), (1, 1)] {
            graph.relations.push(Relation { rows, max_rows }).unwrap();
        }
        let joined: &[u32] = if connected { &[1, 2, 3] } else { &[1, 2] };
        for &dimension in joined {
            let domain = graph.relations.get(dimension as usize).unwrap().rows;
            graph.equivalences.push(EquivalenceSet { domain }).unwrap();
            let (left, right) = (
                relation_set(plan_env, [0]).unwrap(),
                relation_set(plan_env, [dimension]).unwrap(),
            );
            let edge = JoinEdge { left, right, equivalence: dimension - 1 };
            graph.edges.push(edge).unwrap();
        }
        graph
    }

    #[test]
    fn one_row_relations_cross_join_anywhere() {
        let plan_env = QueryPlanEnv::new(Env::current());
        for connected in [true, false] {
            let graph = one_row_star(&plan_env, connected);
            // The one-row relation joins a dimension, with no edge between.
            let mut tree = JoinTree::new(&plan_env, 4).unwrap();
            let (dimension, one) =
                (tree.add(JoinNode::Relation(1), 10.0), tree.add(JoinNode::Relation(3), 1.0));
            let crossed = tree.add(JoinNode::Join { left: dimension, right: one }, 10.0);
            let fact = tree.add(JoinNode::Relation(0), 1000.0);
            let joined = tree.add(JoinNode::Join { left: fact, right: crossed }, 0.0);
            let other = tree.add(JoinNode::Relation(2), 20.0);
            tree.add(JoinNode::Join { left: joined, right: other }, 0.0);
            assert!(cost(&graph, &tree).unwrap().valid.is_ok());
            let (tree, optimum) = exhaustive(&plan_env, &graph).unwrap();
            assert_eq!(cost(&graph, &tree).unwrap(), Costed { cost: optimum, valid: Ok(()) });
            // A disconnected graph may take any cross product, which exact
            // search doesn't try, so only its validity is checked.
            let planned = cost(&graph, &plan(&plan_env, &graph).unwrap()).unwrap();
            assert!(planned.valid.is_ok());
            assert!(!connected || planned.cost <= optimum * (1.0 + 1e-9));
        }
    }
}
