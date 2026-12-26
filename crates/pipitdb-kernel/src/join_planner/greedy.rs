//! Greedy operator ordering (Fegaras, "A New Heuristic for Optimizing Large
//! Queries", 1998): starting with one tree per relation, it joins the valid
//! pair of trees whose join makes the fewest rows, until one tree is left.

use super::estimate::Estimator;
use super::graph::QueryGraph;
use super::tree::{JoinNode, JoinTree};
use crate::containers::SmallVec;
use crate::error::Error;
use crate::plan_env::QueryPlanEnv;

/// No node or tree.
const NONE: u32 = u32::MAX;

/// How many pairs of trees each join prices by all the edges between them.
/// They are the pairs whose single edges make the fewest rows. A pair's rows
/// can be far fewer than any one of its edges says, so this has to be more
/// than a few.
const TOP: usize = 16;

/// A node of the forest. The graph's relations come first, then the joins.
#[derive(Clone, Copy)]
struct Node {
    /// The left child, or `NONE` for a relation.
    left: u32,
    /// The right child, or `NONE` for a relation.
    right: u32,
    /// The rows it makes.
    rows: f64,
    /// For a relation, the root of the tree it's in.
    place: u32,
}

/// The forest as it's joined, and what it reads of the graph.
struct Greedy<'p, 'g, 'q, 'e> {
    /// The graph being planned.
    graph: &'g QueryGraph<'q>,
    /// Estimates the rows of the joins it tries.
    estimator: &'e mut Estimator<'g>,
    /// The forest's nodes.
    nodes: &'p mut SmallVec<Node>,
    /// Each node's relations, as bits.
    sets: &'p mut [u64],
}

/// Plans `graph` greedily, drawing on `work`: once it's spent, the first
/// pair is joined.
pub(super) fn plan<'p, 'g>(
    plan_env: &'p QueryPlanEnv<'_>,
    graph: &'g QueryGraph<'_>,
    estimator: &mut Estimator<'g>,
    work: &mut usize,
) -> Result<JoinTree<'p>, Error> {
    let count = graph.relations.len();
    let mut greedy = Greedy {
        graph,
        estimator,
        nodes: SmallVec::fixed_in(plan_env, 2 * count - 1)?,
        sets: plan_env.slice_zeroed(2 * count - 1)?,
    };
    #[expect(clippy::cast_possible_truncation, reason = "at most `2 * RELATIONS_MAX`")]
    for node in 0..2 * count as u32 - 1 {
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        let rows = graph.relations.get(node as usize).map_or(0.0, |found| found.rows as f64);
        greedy.nodes.push(Node { left: NONE, right: NONE, rows, place: node })?;
    }
    for relation in 0..count {
        *at_mut!(greedy.sets, relation) = 1_u64 << relation;
    }
    greedy.join_all(work);
    let mut tree = JoinTree::new(plan_env, count)?;
    #[expect(clippy::cast_possible_truncation, reason = "at most `2 * RELATIONS_MAX`")]
    for (index, node) in (0..greedy.nodes.len() as u32).zip(greedy.nodes.iter()) {
        match node.right {
            NONE => tree.add(JoinNode::Relation(index), node.rows),
            right => tree.add(JoinNode::Join { left: node.left, right }, node.rows),
        };
    }
    Ok(tree)
}

impl Greedy<'_, '_, '_, '_> {
    /// Sets the place of each relation of node `node` to `value`.
    #[inline(never)]
    fn mark(&mut self, node: u32, value: u32) {
        let mut word = *at!(self.sets, node as usize);
        while word != 0 {
            at_mut!(self.nodes, word.trailing_zeros() as usize).place = value;
            word &= word - 1;
        }
    }

    /// The rows node `node` makes.
    fn rows(&self, node: u32) -> f64 {
        at!(self.nodes, node as usize).rows
    }

    /// Makes node `slot` a join of nodes `left` and `right`, which makes
    /// `rows` rows.
    #[inline(never)]
    fn join(&mut self, slot: u32, left: u32, right: u32, rows: f64) {
        *at_mut!(self.nodes, slot as usize) = Node { left, right, rows, place: NONE };
        *at_mut!(self.sets, slot as usize) =
            *at!(self.sets, left as usize) | *at!(self.sets, right as usize);
    }

    /// The trees that hold each side of edge `e`.
    fn trees(&self, e: usize) -> [u32; 2] {
        let edge = at!(self.graph.edges, e);
        [at!(self.nodes, edge.left as usize).place, at!(self.nodes, edge.right as usize).place]
    }

    /// Joins trees until one is left, drawing on `work`. Each join reads a
    /// window of the edges, starting where the last one stopped, and reads
    /// on if it finds no pair of trees in it. Of the pairs it finds, the
    /// `TOP` whose single edges make the fewest rows are priced by all their
    /// edges, and the cheapest is joined.
    #[inline(never)]
    fn join_all(&mut self, work: &mut usize) {
        let (graph, count) = (self.graph, self.graph.edges.len());
        let relations = graph.relations.len();
        // A quarter of the work, spread over the joins, for a read of each
        // edge in the window and the rows of the pairs found.
        let wide = (*work / (16 * relations)).clamp(1, count.max(1));
        let mut at = 0;
        #[expect(clippy::cast_possible_truncation, reason = "at most `2 * RELATIONS_MAX`")]
        for made in relations as u32..2 * relations as u32 - 1 {
            // Once the work is spent, the first pair is joined.
            let window = if *work == 0 { 1 } else { wide };
            let (mut best, mut a, mut b) = (f64::INFINITY, NONE, NONE);
            // The edges whose own rows are fewest, fewest first.
            let mut top = [(f64::INFINITY, 0); TOP];
            let mut read = 0;
            while read < count && (read < window || at!(top, 0).0 == f64::INFINITY) {
                let (e, edge) = (at, *at!(graph.edges, at));
                (at, read) = (if at + 1 == count { 0 } else { at + 1 }, read + 1);
                let [left, right] = self.trees(e);
                if left == right {
                    continue;
                }
                self.estimator.start(self.rows(left), self.rows(right));
                self.estimator.apply(edge);
                let (rows, mut i) = (self.estimator.finish(), TOP - 1);
                if rows < at!(top, i).0 {
                    *at_mut!(top, i) = (rows, e);
                }
                while i > 0 && at!(top, i).0 < at!(top, i - 1).0 {
                    top.swap(i, i - 1);
                    i -= 1;
                }
            }
            *work = work.saturating_sub(4 * read);
            // Of their pairs, the one whose edges together make the fewest rows.
            for &(rows, e) in &top {
                if rows == f64::INFINITY {
                    break;
                }
                let [left, right] = self.trees(e);
                let rows = self.rows_of(left, right, [e, window], work);
                if rows < best {
                    (best, a, b) = (rows, left, right);
                }
            }
            (best, a, b) = self.single((best, a, b), work);
            if a == NONE {
                // The graph isn't connected: join the two trees whose cross
                // product is smallest, those of fewest rows.
                a = self.smallest(NONE, work);
                b = self.smallest(a, work);
                best = self.rows_of(a, b, [0, 0], work);
            }
            self.join(made, a, b, best);
            self.mark(made, made);
        }
    }

    /// The cheaper of `best`, a join's rows and its trees, and the join of a
    /// lone relation of at most one row to the tree of fewest rows, whatever
    /// edges there are, drawing on `work`.
    #[inline(never)]
    fn single(&mut self, mut best: (f64, u32, u32), work: &mut usize) -> (f64, u32, u32) {
        for (single, relation) in (0..).zip(self.graph.relations.iter()) {
            if relation.max_rows > 1
                || *work == 0
                || at!(self.nodes, single as usize).place != single
            {
                continue;
            }
            let tree = self.smallest(single, work);
            self.estimator.start(self.rows(single), self.rows(tree));
            let rows = self.estimator.finish();
            if rows < best.0 {
                best = (rows, single, tree);
            }
        }
        best
    }

    /// The tree of fewest rows other than `except`, drawing on `work`.
    fn smallest(&self, except: u32, work: &mut usize) -> u32 {
        let relations = self.graph.relations.len();
        *work = work.saturating_sub(relations);
        let mut found = NONE;
        for relation in at!(self.nodes, ..relations) {
            let tree = relation.place;
            if tree != except && (found == NONE || self.rows(tree) < self.rows(found)) {
                found = tree;
            }
        }
        found
    }

    /// The rows that joining trees `a` and `b` makes, by the edges between
    /// them among the `count` edges from edge `start` on, drawing on `work`.
    #[inline(never)]
    fn rows_of(&mut self, a: u32, b: u32, [start, count]: [usize; 2], work: &mut usize) -> f64 {
        let graph = self.graph;
        *work = work.saturating_sub(count);
        self.estimator.start(self.rows(a), self.rows(b));
        let mut e = start;
        for _ in 0..count {
            let [left, right] = self.trees(e);
            if left == a && right == b || left == b && right == a {
                self.estimator.apply(*at!(graph.edges, e));
            }
            e = if e + 1 == graph.edges.len() { 0 } else { e + 1 };
        }
        self.estimator.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Env;
    use crate::join_planner::{EquivalenceSet, JoinEdge, JoinNode, Relation};

    /// A graph of relations of `rows`, each a pair of rows and the most rows,
    /// and inner joins between pairs of relations on domains of `edges`.
    fn graph<'p>(
        plan_env: &'p QueryPlanEnv<'_>,
        rows: &[(u64, u64)],
        edges: &[(u32, u32, u64)],
    ) -> QueryGraph<'p> {
        let graph = QueryGraph::new(plan_env).unwrap();
        for &(rows, max_rows) in rows {
            graph.relations.push(Relation { rows, max_rows }).unwrap();
        }
        for (equivalence, &(left, right, domain)) in (0..).zip(edges) {
            graph.equivalences.push(EquivalenceSet { domain }).unwrap();
            graph.edges.push(JoinEdge { left, right, equivalence }).unwrap();
        }
        graph
    }

    /// The first join greedy ordering makes in `graph`.
    fn first_join(plan_env: &QueryPlanEnv<'_>, graph: &QueryGraph<'_>) -> JoinNode {
        let mut estimator = Estimator::new(graph, &mut []);
        let mut work = 1 << 20;
        let tree = plan(plan_env, graph, &mut estimator, &mut work).unwrap();
        at!(tree.nodes, graph.relations.len()).kind
    }

    #[test]
    fn cross_products_join_the_smallest_trees() {
        let plan_env = QueryPlanEnv::new(Env::current());
        let graph = graph(&plan_env, &[(100, 100), (5, 5), (7, 7)], &[]);
        assert_eq!(first_join(&plan_env, &graph), JoinNode::Join { left: 1, right: 2 });
    }

    #[test]
    fn one_row_relations_join_the_smallest_tree() {
        let plan_env = QueryPlanEnv::new(Env::current());
        // The edge's join makes 1000 rows, and the one-row relation's 10.
        let graph = graph(&plan_env, &[(1000, 1000), (10, 10), (1, 1)], &[(0, 1, 10)]);
        assert_eq!(first_join(&plan_env, &graph), JoinNode::Join { left: 2, right: 1 });
    }
}
