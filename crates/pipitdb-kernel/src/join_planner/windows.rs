//! Windows: bottom up, the subtrees of a plan under each join, up to
//! `WINDOW` of them, are joined again in the cheapest valid way, which exact
//! search's solver finds.

use super::estimate::Estimator;
use super::exact::{self, Link};
use super::graph::{LIST_MAX, QueryGraph};
use super::tree::{JoinNode, JoinTree, Node};
use crate::containers::SmallVec;
use crate::error::Error;
use crate::scoped_allocator::ScopedAllocator;

/// How many subtrees a window joins.
const WINDOW: usize = 8;

/// The plan as it's improved, and what it reads of the graph.
struct Windows<'p, 'g, 'q, 'e, 't> {
    /// Where the windows' searches get their memory.
    scoped: &'p ScopedAllocator<'p>,
    /// The graph being planned.
    graph: &'g QueryGraph<'q>,
    /// Estimates the rows of the joins it tries.
    estimator: &'e mut Estimator<'g>,
    /// The plan.
    tree: &'t mut JoinTree<'p>,
    /// Each node's relations, as bits.
    sets: &'p mut [u64],
    /// For each relation of the window, the subtree it's in.
    label: &'p mut [u8],
    /// The edges between the window's subtrees.
    links: &'p mut SmallVec<Link>,
}

/// Improves `tree`, a plan of `graph` whose joins come after their
/// children, with windows, drawing on `work`. Once it's spent, windows stop.
pub(super) fn improve<'p, 'g>(
    scoped: &'p ScopedAllocator<'_>,
    graph: &'g QueryGraph<'_>,
    estimator: &mut Estimator<'g>,
    tree: &mut JoinTree<'p>,
    work: &mut usize,
) -> Result<(), Error> {
    let count = graph.relations.len();
    let sets = scoped.slice_zeroed(tree.nodes.len())?;
    for (node, found) in tree.nodes.iter().enumerate() {
        *at_mut!(sets, node) = match found.kind {
            JoinNode::Relation(relation) => 1_u64 << relation,
            JoinNode::Join { left, right } => {
                *at!(sets, left as usize) | *at!(sets, right as usize)
            }
        };
    }
    let mut windows = Windows {
        scoped,
        graph,
        estimator,
        tree,
        sets,
        label: scoped.slice_zeroed(count)?,
        links: SmallVec::new_in(scoped, LIST_MAX)?,
    };
    // Joins come after their children, so each window's subtrees have
    // already been improved.
    #[expect(clippy::cast_possible_truncation, reason = "at most `2 * RELATIONS_MAX`")]
    for root in count as u32..2 * count as u32 - 1 {
        if *work == 0 {
            break;
        }
        windows.refine(root, work)?;
    }
    Ok(())
}

impl Windows<'_, '_, '_, '_, '_> {
    /// The children of node `node`, if it's a join.
    fn children(&self, node: u32) -> Option<(u32, u32)> {
        match at!(self.tree.nodes, node as usize).kind {
            JoinNode::Join { left, right } => Some((left, right)),
            JoinNode::Relation(_) => None,
        }
    }

    /// Replaces the joins under `root` by the cheapest tree of up to
    /// `WINDOW` of its subtrees, its units, drawing on `work`. The units are
    /// `root`'s children at first. Then the unit that makes the most rows and
    /// is a join is replaced by its children, until there are `WINDOW`.
    #[inline(never)]
    fn refine(&mut self, root: u32, work: &mut usize) -> Result<(), Error> {
        let Some((left, right)) = self.children(root) else { return Ok(()) };
        // The joins the units are replaced from, which take the new joins.
        let (mut units, mut slots) = ([left; WINDOW], [root; WINDOW]);
        *at_mut!(units, 1) = right;
        let mut k = 2;
        while k < WINDOW {
            // The unit that makes the most rows and is a join, if any.
            let (mut found, mut rows) = (None, -1.0);
            for (i, &unit) in at!(units, ..k).iter().enumerate() {
                if let Some(children) = self.children(unit)
                    && at!(self.tree.nodes, unit as usize).rows > rows
                {
                    (found, rows) = (Some((i, children)), at!(self.tree.nodes, unit as usize).rows);
                }
            }
            let Some((i, (left, right))) = found else { break };
            *at_mut!(slots, k - 1) = *at!(units, i);
            (*at_mut!(units, i), *at_mut!(units, k)) = (left, right);
            k += 1;
        }
        if k < 3 {
            return Ok(());
        }
        let units = at!(units, ..k);
        self.links(root, units, work)?;
        // Every split of every set, about 3^k, each reading every link.
        let splits = (2..k).fold(9, |splits, _| splits * 3);
        *work = work.saturating_sub(splits * (self.links.len() + 1));
        let mut rows = [0.0; WINDOW];
        for (rows, &unit) in rows.iter_mut().zip(units) {
            *rows = at!(self.tree.nodes, unit as usize).rows;
        }
        let graph = self.graph;
        // The units that are one relation of at most one row.
        let single = (0..).zip(units).fold(0, |single, (i, &unit)| {
            match at!(self.tree.nodes, unit as usize).kind {
                JoinNode::Relation(relation)
                    if at!(graph.relations, relation as usize).max_rows <= 1 =>
                {
                    single | 1 << i
                }
                _ => single,
            }
        });
        let (rows, links) = (at!(rows, ..k), &self.links);
        let solved = exact::solve(self.scoped, graph, self.estimator, links, rows, single)?;
        let Some(solved) = solved else { return Ok(()) };
        // Its nodes come after their children and its root last, so the new
        // root goes in `root`, the first slot, which is taken last.
        let mut slots = at!(slots, ..k - 1).iter().rev();
        let mut nodes = [0; 2 * WINDOW];
        for (i, node) in solved.nodes.iter().enumerate() {
            *at_mut!(nodes, i) = match node.kind {
                JoinNode::Relation(unit) => *at!(units, unit as usize),
                JoinNode::Join { left, right } => {
                    let Some(&slot) = slots.next() else { failed!() };
                    let children = [left, right].map(|child| *at!(nodes, child as usize));
                    self.join(slot, children, node.rows);
                    slot
                }
            };
        }
        Ok(())
    }

    /// Labels the relations of `units` and finds the edges between them, of
    /// the edges whose relations are all under `root`, drawing on `work`.
    #[inline(never)]
    fn links(&mut self, root: u32, units: &[u32], work: &mut usize) -> Result<(), Error> {
        #[expect(clippy::cast_possible_truncation, reason = "at most `WINDOW`")]
        for (i, &unit) in units.iter().enumerate() {
            let mut bits = *at!(self.sets, unit as usize);
            while bits != 0 {
                *at_mut!(self.label, bits.trailing_zeros() as usize) = i as u8;
                bits &= bits - 1;
            }
        }
        *work = work.saturating_sub(5 * self.graph.edges.len());
        self.links.clear();
        let root_set = *at!(self.sets, root as usize);
        #[expect(clippy::cast_possible_truncation, reason = "at most `LIST_MAX`")]
        for (edge, found) in (0..self.graph.edges.len() as u32).zip(self.graph.edges.iter()) {
            if ((1_u64 << found.left) | (1_u64 << found.right)) & !root_set != 0 {
                continue;
            }
            let left = *at!(self.label, found.left as usize);
            let right = *at!(self.label, found.right as usize);
            if left != right {
                self.links.push(Link { left, right, edge })?;
            }
        }
        Ok(())
    }

    /// Makes node `slot` a join of nodes `left` and `right`, of `rows` rows.
    fn join(&mut self, slot: u32, [left, right]: [u32; 2], rows: f64) {
        let kind = JoinNode::Join { left, right };
        *at_mut!(self.tree.nodes, slot as usize) = Node { kind, rows };
        *at_mut!(self.sets, slot as usize) =
            *at!(self.sets, left as usize) | *at!(self.sets, right as usize);
    }
}

#[cfg(test)]
mod tests {
    use crate::env::Env;
    use crate::join_planner::{EquivalenceSet, JoinEdge, JoinNode, QueryGraph, Relation, plan};

    /// A graph of relations of `rows`, each a pair of rows and the most rows,
    /// and inner joins between pairs of relations on domains of `edges`.
    fn graph<'p>(
        scoped: &'p crate::scoped_allocator::ScopedAllocator<'_>,
        rows: &[(u64, u64)],
        edges: &[(u32, u32, u64)],
    ) -> QueryGraph<'p> {
        let graph = QueryGraph::new(scoped).unwrap();
        for &(rows, max_rows) in rows {
            graph.relations.push(Relation { rows, max_rows }).unwrap();
        }
        for (equivalence, &(left, right, domain)) in (0..).zip(edges) {
            graph.equivalences.push(EquivalenceSet { domain }).unwrap();
            graph.edges.push(JoinEdge { left, right, equivalence }).unwrap();
        }
        graph
    }

    #[test]
    fn windows_keep_one_row_relations() {
        // A clique too big for exact search, and a relation of a row with no
        // edge to it.
        let mut rows: alloc::vec::Vec<(u64, u64)> =
            (0..15).map(|i| (10 + i * 7 % 100, 10 + i * 7 % 100)).collect();
        rows.push((1, 1));
        let mut edges = alloc::vec::Vec::new();
        for i in 0..15_u32 {
            for j in i + 1..15 {
                edges.push((i, j, 10));
            }
        }
        let scoped = crate::scoped_allocator::ScopedAllocator::new(Env::current());
        let graph = graph(&scoped, &rows, &edges);
        let tree = plan(&scoped, &graph).unwrap().unwrap();
        let mut seen = [false; 16];
        for node in tree.nodes.iter() {
            if let JoinNode::Relation(relation) = node.kind {
                assert!(!core::mem::replace(at_mut!(seen, relation as usize), true));
            }
        }
        assert!(seen.iter().all(|&seen| seen));
    }
}
