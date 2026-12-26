//! The join planner: it chooses the order a join region's relations are
//! joined in. `docs/join-planner.md` describes its stages.

pub use estimate::Estimator;
pub use graph::{EquivalenceSet, JoinEdge, QueryGraph, Relation};
pub(crate) use region::plan_regions;
pub use tree::{JoinNode, JoinTree};

use crate::allocator::ScopedAllocator;
use crate::error::Error;

/// The most work greedy ordering and windows do, in edges read. The slowest
/// plan, of 64 relations, finishes in milliseconds; a soft target.
const WORK_MAX: usize = 1 << 27;

/// What a join's hash table costs for each row of its smaller side, where
/// each row the join makes costs 1. Building a row costs 8 to 15 times what
/// probing one does on x86-64 and Apple CPUs alike, as
/// `crates/pipitdb-bench/build_cost.py` measures; plans of TPC-H and TPC-DS
/// are the same for any value from 1 to 64.
pub const BUILD_COST: f64 = 10.0;

/// Plans the joins of `graph`: exactly if exact search can afford it, or
/// else greedily, improved by windows. `None` keeps the plan as written: for
/// fewer than two or more than 64 relations.
pub fn plan<'p>(
    scoped: &'p ScopedAllocator<'_>,
    graph: &QueryGraph<'_>,
) -> Result<Option<JoinTree<'p>>, Error> {
    if graph.relations.len() < 2 || graph.relations.len() > graph::RELATIONS_MAX {
        return Ok(None);
    }
    let stamps = scoped.slice_zeroed(Estimator::stamps(graph.equivalences.len()))?;
    let mut estimator = Estimator::new(graph, stamps);
    if let Some(tree) = exact::plan(scoped, graph, &mut estimator)? {
        return Ok(Some(tree));
    }
    let mut work = WORK_MAX;
    let mut tree = greedy::plan(scoped, graph, &mut estimator, &mut work)?;
    windows::improve(scoped, graph, &mut estimator, &mut tree, &mut work)?;
    Ok(Some(tree))
}

/// Estimates a join's rows from its inputs' rows and the domains of the
/// equivalence sets it joins on. `docs/join-planner.md` gives each rule's
/// source.
mod estimate {
    use super::graph::{EquivalenceSet, JoinEdge, QueryGraph, Relation};

    /// The most rows an estimate reaches.
    #[expect(clippy::cast_precision_loss, reason = "a limit, not a count")]
    pub const ROWS_MAX: f64 = u64::MAX as f64;

    /// The most pairs of relations a join's estimate tracks for composite keys.
    const PAIRS_MAX: usize = 8;

    /// How many times its largest domain a composite key's cap can be: past it,
    /// the join is taken to be between broad tables, not on a key.
    const CAP_RATIO_MAX: f64 = 8.0;

    /// The domains a join divided by, of edges between one pair of relations.
    #[derive(Clone, Copy)]
    struct Pair {
        /// The relations, the lesser first.
        relations: [u32; 2],
        /// The product of the domains.
        product: f64,
        /// The largest of them.
        largest: f64,
        /// How many there are.
        count: u32,
    }

    /// Estimates the rows of joins, with memory it's given and reuses from one
    /// join to the next. A join is estimated by `start`, then `apply` for each
    /// edge it applies, then `finish`.
    pub struct Estimator<'a> {
        /// The equivalence sets of the graph whose joins it estimates.
        equivalences: &'a [EquivalenceSet],
        /// The graph's relations.
        relations: &'a [Relation],
        /// The first `pairs_len` are the pairs of relations the join's edges
        /// joined, by the domains each divided by.
        pairs: [Pair; PAIRS_MAX],
        /// How many pairs there are.
        pairs_len: usize,
        /// The first 64 equivalence sets the join has divided by, as bits, so
        /// that it divides by each once.
        divided: u64,
        /// For each later equivalence set, the last join (`stamp`) that divided
        /// by it.
        stamps: &'a mut [u64],
        /// The join being estimated, numbered from 1.
        stamp: u64,
        /// The join's rows by the edges applied so far.
        rows: f64,
    }

    impl<'a> Estimator<'a> {
        /// How many stamps an estimator of joins on `equivalences` equivalence
        /// sets needs.
        pub fn stamps(equivalences: usize) -> usize {
            equivalences.saturating_sub(64)
        }

        /// Estimates joins of `graph`, with `stamps`, as many as
        /// `Estimator::stamps` says.
        pub fn new(graph: &'a QueryGraph<'_>, stamps: &'a mut [u64]) -> Estimator<'a> {
            stamps.fill(0);
            let (divided, stamp, rows) = (0, 0, 0.0);
            let (equivalences, relations) = (&*graph.equivalences, &*graph.relations);
            let pair = Pair { relations: [0; 2], product: 1.0, largest: 0.0, count: 0 };
            let (pairs, pairs_len) = ([pair; PAIRS_MAX], 0);
            Estimator { equivalences, relations, pairs, pairs_len, divided, stamps, stamp, rows }
        }

        /// Starts estimating a join of sides of `left_rows` and `right_rows`.
        /// Until an edge applies, it's a cross product: left × right.
        #[inline(never)]
        pub fn start(&mut self, left_rows: f64, right_rows: f64) {
            (self.divided, self.stamp, self.pairs_len) = (0, self.stamp + 1, 0);
            self.rows = left_rows * right_rows;
        }

        /// Applies `edge` to the join.
        pub fn apply(&mut self, edge: JoinEdge) {
            let domain = at!(self.equivalences, edge.equivalence as usize).domain;
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let domain = domain.max(1) as f64;
            let set = edge.equivalence as usize;
            let fresh = if let Some(at) = set.checked_sub(64) {
                let stamp = at_mut!(self.stamps, at);
                core::mem::replace(stamp, self.stamp) != self.stamp
            } else {
                let fresh = self.divided & 1 << set == 0;
                self.divided |= 1 << set;
                fresh
            };
            if fresh {
                self.rows /= domain;
                self.add_to_pair(edge, domain);
            }
        }

        /// Records that the join divided by `domain` for `edge`.
        fn add_to_pair(&mut self, edge: JoinEdge, domain: f64) {
            let (a, b) = (edge.left, edge.right);
            let relations = [a.min(b), a.max(b)];
            let pairs = at_mut!(self.pairs, ..self.pairs_len);
            if let Some(pair) = pairs.iter_mut().find(|pair| pair.relations == relations) {
                (pair.product, pair.largest) = (pair.product * domain, pair.largest.max(domain));
                pair.count += 1;
            } else if self.pairs_len < PAIRS_MAX {
                *at_mut!(self.pairs, self.pairs_len) =
                    Pair { relations, product: domain, largest: domain, count: 1 };
                self.pairs_len += 1;
            }
        }

        /// The join's rows by the edges applied, at most `ROWS_MAX`.
        pub fn finish(&self) -> f64 {
            // Equalities between the same two relations are a composite key,
            // whose values aren't independent: they divide once, by the smaller
            // relation's rows, as DuckDB's `ApplyJoinPairCap` has it, unless that's
            // far more than any one of them could be.
            let mut rows = self.rows;
            for pair in at!(self.pairs, ..self.pairs_len).iter().filter(|pair| pair.count > 1) {
                let [a, b] = pair.relations.map(|r| at!(self.relations, r as usize).max_rows);
                #[expect(clippy::cast_precision_loss, reason = "an estimate")]
                let cap = a.min(b).max(1) as f64;
                if cap <= pair.largest * CAP_RATIO_MAX {
                    rows = rows * pair.product / cap;
                }
            }
            rows.min(ROWS_MAX)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::allocator::ScopedAllocator;
        use crate::env::Env;
        use crate::join_planner::QueryGraph;

        /// A graph with equivalence sets of domains 10 and 100, and an edge on
        /// each.
        fn graph<'p>(scoped: &'p ScopedAllocator<'_>) -> QueryGraph<'p> {
            let graph = QueryGraph::new(scoped).unwrap();
            for domain in [10, 100] {
                graph.equivalences.push(EquivalenceSet { domain }).unwrap();
            }
            for (equivalence, (left, right)) in [(0, 1), (1, 2)].into_iter().enumerate() {
                #[expect(clippy::cast_possible_truncation, reason = "two edges")]
                let equivalence = equivalence as u32;
                graph.edges.push(JoinEdge { left, right, equivalence }).unwrap();
            }
            graph
        }

        /// The rows of joining 1000 rows to 4, by edges `edges` of `graph()`.
        fn rows(edges: &[usize]) -> f64 {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = graph(&scoped);
            let mut estimator = Estimator::new(&graph, &mut []);
            estimator.start(1000.0, 4.0);
            for &edge in edges {
                estimator.apply(*at!(graph.edges, edge));
            }
            estimator.finish()
        }

        #[test]
        fn inner_joins_divide_by_each_domain_once() {
            assert!((rows(&[]) - 4000.0).abs() < 1e-9);
            assert!((rows(&[0, 0]) - 400.0).abs() < 1e-9);
            assert!((rows(&[0, 1]) - 4.0).abs() < 1e-9);
        }

        /// The rows of joining relations of 6000 and 800 rows on two keys, of
        /// domains `domains`.
        fn composite(domains: [u64; 2]) -> f64 {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = QueryGraph::new(&scoped).unwrap();
            for rows in [6000, 800] {
                let relation = Relation { rows, max_rows: rows };
                graph.relations.push(relation).unwrap();
            }
            for (equivalence, domain) in (0..).zip(domains) {
                graph.equivalences.push(EquivalenceSet { domain }).unwrap();
                graph.edges.push(JoinEdge { left: 0, right: 1, equivalence }).unwrap();
            }
            let mut estimator = Estimator::new(&graph, &mut []);
            estimator.start(6000.0, 800.0);
            for &edge in graph.edges.iter() {
                estimator.apply(edge);
            }
            estimator.finish()
        }

        #[test]
        fn composite_keys_divide_by_the_smaller_relation() {
            // As a key, the 800 rows' pairs of values: each of the 6000 matches
            // one, not one in 200 × 10 = 2000 of them.
            assert!((composite([200, 10]) - 6000.0).abs() < 1e-9);
            // Past 8 times the larger domain, the keys are taken as independent.
            assert!((composite([50, 2]) - 6000.0 * 800.0 / 100.0).abs() < 1e-9);
        }

        #[test]
        fn estimates_saturate() {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = graph(&scoped);
            let mut estimator = Estimator::new(&graph, &mut []);
            estimator.start(ROWS_MAX, ROWS_MAX);
            assert!(estimator.finish() <= ROWS_MAX);
        }
    }
}

/// Exact search, by `DPhyp` (Moerkotte and Neumann, "Dynamic Programming
/// Strikes Back", 2008). It joins each connected set of relations to each
/// connected set beside it, smallest first, and keeps the cheapest valid
/// tree of each set, so the tree of all of them is the optimum. It first
/// counts what it would visit, and plans only if that fits `VISITS_MAX`.
mod exact {
    use super::BUILD_COST;
    use super::estimate::Estimator;
    use super::graph::{LIST_MAX, QueryGraph, RELATIONS_MAX};
    use super::tree::{JoinNode, JoinTree};
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;
    use crate::error::Error;

    /// The most units it plans: a set of them is the bits of a `u64`.
    const UNITS_MAX: usize = RELATIONS_MAX;

    /// The most connected sets of relations, and pairs of them, it visits.
    const VISITS_MAX: usize = 1 << 11;

    /// The most relations of a graph that it plans without counting, as even a
    /// clique's 2^n sets and 3^n / 2 pairs are few.
    const SMALL_MAX: usize = 10;

    /// An edge between two units: relations, or a window's subtrees.
    #[derive(Clone, Copy)]
    pub(super) struct Link {
        /// Its left unit, by index.
        pub(super) left: u8,
        /// Its right unit, by index.
        pub(super) right: u8,
        /// Its index in the graph.
        pub(super) edge: u32,
    }

    /// The cheapest tree found for the units `set`, 0 for an empty slot, in a
    /// hash table, with `split` the units on its left side.
    #[derive(Clone, Copy)]
    struct Plan {
        set: u64,
        cost: f64,
        rows: f64,
        split: u64,
    }

    /// An empty slot.
    const EMPTY: Plan = Plan { set: 0, cost: f64::INFINITY, rows: 0.0, split: 0 };

    /// The search's state.
    #[repr(C)]
    struct Exact<'p, 'g, 'q, 'e, 'l> {
        /// The graph being planned.
        graph: &'g QueryGraph<'q>,
        /// Estimates the rows of the joins it tries.
        estimator: &'e mut Estimator<'g>,
        /// The edges between the units.
        links: &'l [Link],
        /// The units that are one relation of at most one row, which may be
        /// joined to anything.
        single: u64,
        /// All the units.
        full: u64,
        /// While counting, how many more visits there may be.
        visits: usize,
        /// Whether `plans` has a slot for every set, at the set's own index.
        dense: bool,
        /// The cheapest tree of each connected set, by `find`.
        plans: &'p mut [Plan],
        /// For each unit, those an edge of one unit a side joins it to.
        adjacent: [u64; UNITS_MAX],
    }

    /// The optimum tree of `graph`, if it has at most `UNITS_MAX` relations
    /// and exact search would visit fewer than `VISITS_MAX` sets and pairs, and
    /// it has a valid tree.
    pub(super) fn plan<'p, 'g>(
        scoped: &'p ScopedAllocator<'_>,
        graph: &'g QueryGraph<'_>,
        estimator: &mut Estimator<'g>,
    ) -> Result<Option<JoinTree<'p>>, Error> {
        let count = graph.relations.len();
        if count > UNITS_MAX {
            return Ok(None);
        }
        // Every relation is below 64.
        let links = SmallVec::new_in(scoped, LIST_MAX)?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "at most `RELATIONS_MAX` and `LIST_MAX`"
        )]
        for (edge, found) in (0..graph.edges.len() as u32).zip(graph.edges.iter()) {
            links.push(Link { left: found.left as u8, right: found.right as u8, edge })?;
        }
        let mut rows = [0.0; UNITS_MAX];
        for (rows, relation) in rows.iter_mut().zip(graph.relations.iter()) {
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let estimate = relation.rows as f64;
            *rows = estimate;
        }
        let single = (0..)
            .zip(graph.relations.iter())
            .fold(0, |single, (i, relation)| single | u64::from(relation.max_rows <= 1) << i);
        let mut exact = Exact::new(graph, estimator, links, count, single);
        // A graph of n relations has fewer than 2^n connected sets. Each set
        // the search visits but the relations is made by a pair it counted.
        let small = (count <= SMALL_MAX).then(|| 1 << count);
        let Some(sets) = small.or_else(|| Some(exact.count(count)? + count)) else {
            return Ok(None);
        };
        exact.table(scoped, at!(rows, ..count), sets)?;
        // It visits no more than were counted, or than `SMALL_MAX` relations have.
        exact.enumerate(count, true);
        exact.tree(scoped, count)
    }

    /// The cheapest valid tree of a few units, of `rows` rows, joined by
    /// `links`, whose leaves are the units by index. It tries every split of
    /// every set: for a few units that's as cheap as `DPhyp`. Of trees of the
    /// same estimated cost, it keeps the split it tries first, whose left side
    /// is greatest as bits. The units in `single` are one relation of at most
    /// one row. `can_run` says which joins of units can run.
    pub(super) fn solve<'p, 'g>(
        scoped: &'p ScopedAllocator<'_>,
        graph: &'g QueryGraph<'_>,
        estimator: &mut Estimator<'g>,
        links: &[Link],
        rows: &[f64],
        single: u64,
    ) -> Result<Option<JoinTree<'p>>, Error> {
        let units = rows.len();
        let mut exact = Exact::new(graph, estimator, links, units, single);
        exact.dense = true;
        exact.table(scoped, rows, 1 << units)?;
        // Each split of a set is tried once: the left side holds its lowest
        // unit. Its sides' trees are done, as they're smaller sets.
        for set in 3..=exact.full {
            let low = set.isolate_lowest_one();
            let rest = set ^ low;
            let mut sub = rest;
            while sub != 0 {
                sub = (sub - 1) & rest;
                if let (Some(left), Some(right)) = (exact.get(sub | low), exact.get(rest ^ sub)) {
                    exact.pair(left, right);
                }
            }
        }
        exact.tree(scoped, units)
    }

    impl<'p, 'g, 'q, 'e, 'l> Exact<'p, 'g, 'q, 'e, 'l> {
        /// A search of `units` units, joined by `links`, of which those in
        /// `single` are one relation of at most one row.
        fn new(
            graph: &'g QueryGraph<'q>,
            estimator: &'e mut Estimator<'g>,
            links: &'l [Link],
            units: usize,
            single: u64,
        ) -> Exact<'p, 'g, 'q, 'e, 'l> {
            let mut adjacent = [0; UNITS_MAX];
            for link in links {
                let (left, right) = (link.left as usize, link.right as usize);
                *at_mut!(adjacent, left) |= 1 << right;
                *at_mut!(adjacent, right) |= 1 << left;
            }
            let full = u64::MAX >> (UNITS_MAX - units);
            let (visits, dense) = (0, false);
            Exact { graph, estimator, links, single, full, visits, dense, plans: &mut [], adjacent }
        }

        /// Makes room for `sets` sets, and a tree of each unit of `rows` rows.
        fn table(
            &mut self,
            scoped: &'p ScopedAllocator<'_>,
            rows: &[f64],
            sets: usize,
        ) -> Result<(), Error> {
            // Half full at most, so that a set is found in a few probes, or with
            // a slot for each set.
            let len = if self.dense { sets } else { (2 * sets).next_power_of_two() };
            self.plans = scoped.slice_fill(len, EMPTY)?;
            for (i, &rows) in rows.iter().enumerate() {
                let (set, slot) = (1 << i, self.slot(1 << i));
                *at_mut!(self.plans, slot) = Plan { set, cost: 0.0, rows, split: 0 };
            }
            Ok(())
        }

        /// The cheapest tree of all `units` units, if they have one.
        fn tree<'t>(
            &self,
            scoped: &'t ScopedAllocator<'_>,
            units: usize,
        ) -> Result<Option<JoinTree<'t>>, Error> {
            if self.get(self.full).is_none() {
                return Ok(None);
            }
            let mut tree = JoinTree::new(scoped, units)?;
            self.build(&mut tree, self.full);
            Ok(Some(tree))
        }

        /// How many connected sets of the first `relations` relations, and pairs
        /// of them, the search visits, if fewer than `VISITS_MAX`. With
        /// hyperedges, it counts some sets that aren't connected and pairs that
        /// can't be joined.
        #[inline(never)]
        fn count(&mut self, relations: usize) -> Option<usize> {
            self.visits = VISITS_MAX;
            self.enumerate(relations, false);
            (self.visits > 0).then(|| VISITS_MAX - self.visits)
        }

        /// Joins each pair of connected sets of the first `relations` relations
        /// if `solve`, or counts them.
        fn enumerate(&mut self, relations: usize, solve: bool) {
            for relation in (0..relations).rev() {
                let set = 1 << relation;
                let plan = if solve { self.get(set).unwrap_or(EMPTY) } else { EMPTY };
                self.complements(plan, set, solve);
                self.subgraphs(set, set | (set - 1), solve);
            }
        }

        /// The units an edge joins to `set`, outside `set` and `excluded`.
        #[inline(never)]
        fn neighbors(&self, set: u64, excluded: u64) -> u64 {
            let outside = self.full & !(set | excluded);
            // A unit of one row is beside every unit, and every unit beside it.
            let single = if set & self.single != 0 { outside } else { self.single };
            (self.adjacent(set) | single) & outside
        }

        /// The units an edge of one unit a side joins to some of `set`.
        fn adjacent(&self, set: u64) -> u64 {
            let (mut near, mut rest) = (0, set);
            while rest != 0 {
                near |= at!(self.adjacent, rest.trailing_zeros() as usize);
                rest &= rest - 1;
            }
            near
        }

        /// Joins each connected set that grows from `set` outside `excluded` to
        /// the sets beside it, or counts those sets and pairs.
        fn subgraphs(&mut self, set: u64, excluded: u64, solve: bool) {
            let near = self.neighbors(set, excluded);
            for grow in [false, true] {
                let mut more = 0_u64;
                loop {
                    more = more.wrapping_sub(near) & near;
                    if more == 0 || !solve && self.visits == 0 {
                        break;
                    }
                    if !solve && !grow {
                        self.visits -= 1;
                    }
                    if grow {
                        self.subgraphs(set | more, excluded | near, solve);
                    } else if !solve {
                        self.complements(EMPTY, set | more, false);
                    } else if let Some(plan) = self.get(set | more) {
                        self.complements(plan, set | more, true);
                    }
                }
            }
        }

        /// Joins the connected set `left`, of plan `plan`, to each connected set
        /// beside it above its lowest unit, so that each pair is joined once, or
        /// counts them.
        fn complements(&mut self, plan: Plan, left: u64, solve: bool) {
            let excluded = left | (left.isolate_lowest_one() - 1);
            let near = self.neighbors(left, excluded);
            let mut rest = near;
            while rest != 0 {
                let unit = 1 << rest.ilog2();
                rest ^= unit;
                self.grow(plan, unit, excluded | near & (unit | (unit - 1)), solve);
            }
        }

        /// Joins the set of plan `left` to `right` and to each connected set
        /// that grows from `right` outside `excluded`, or counts them.
        fn grow(&mut self, left: Plan, right: u64, excluded: u64, solve: bool) {
            if !solve {
                if self.visits == 0 {
                    return;
                }
                self.visits -= 1;
            } else if let Some(plan) = self.get(right) {
                self.pair(left, plan);
            }
            let near = self.neighbors(right, excluded);
            let mut more = 0_u64;
            loop {
                more = more.wrapping_sub(near) & near;
                if more == 0 {
                    break;
                }
                self.grow(left, right | more, excluded | near, solve);
            }
        }

        /// The slot of `set` in `plans`, or the empty slot it would take.
        fn find(&self, set: u64) -> usize {
            let mask = self.plans.len() - 1;
            let hash = (set.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
            let mut i = hash as usize & mask;
            for _ in 0..=mask {
                let found = at!(self.plans, i).set;
                if found == 0 || found == set {
                    return i;
                }
                i = (i + 1) & mask;
            }
            // The table has room for every set it's given.
            failed!()
        }

        /// The slot of `set` in `plans`: its own index in a dense table.
        #[inline(never)]
        fn slot(&self, set: u64) -> usize {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a dense table's sets are its indices"
            )]
            if self.dense { set as usize } else { self.find(set) }
        }

        /// Whether `set` is one unit of at most one row, which may be joined to
        /// anything.
        fn lone(&self, set: u64) -> bool {
            set.is_power_of_two() && set & self.single != 0
        }

        /// The cheapest tree of `set`, if it has one.
        fn get(&self, set: u64) -> Option<Plan> {
            Some(*at!(self.plans, self.slot(set))).filter(|plan| plan.set == set)
        }

        /// Makes the join of plans `l` and `r` the cheapest tree of both, if it
        /// can be joined and is cheaper.
        #[inline(never)]
        fn pair(&mut self, l: Plan, r: Plan) {
            let (left, right) = (l.set, r.set);
            let lone = self.lone(left) || self.lone(right);
            if self.adjacent(left) & right == 0 && !lone {
                return;
            }
            let set = left | right;
            let i = self.slot(set);
            let found = *at!(self.plans, i);
            // A set's rows are estimated from its first valid split.
            let fresh = found.set != set;
            let rows = if fresh {
                self.estimator.start(l.rows, r.rows);
                for link in self.links {
                    let (from, to) = (1_u64 << link.left, 1_u64 << link.right);
                    if from & left != 0 && to & right != 0 || from & right != 0 && to & left != 0 {
                        self.estimator.apply(*at!(self.graph.edges, link.edge as usize));
                    }
                }
                self.estimator.finish()
            } else {
                found.rows
            };
            let cost = l.cost + r.cost + rows.max(1.0) + BUILD_COST * l.rows.min(r.rows);
            if fresh || cost < found.cost {
                *at_mut!(self.plans, i) = Plan { set, cost, rows, split: left };
            }
        }

        /// Adds the cheapest tree of `set` to `tree`, and returns its root.
        #[inline(never)]
        fn build(&self, tree: &mut JoinTree, set: u64) -> u32 {
            let plan = *at!(self.plans, self.slot(set));
            if set.is_power_of_two() {
                return tree.add(JoinNode::Relation(set.trailing_zeros()), plan.rows);
            }
            let left = self.build(tree, plan.split);
            let right = self.build(tree, set ^ plan.split);
            tree.add(JoinNode::Join { left, right }, plan.rows)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::env::Env;
        use crate::join_planner::{EquivalenceSet, JoinEdge, Relation};

        /// A graph of relations of `rows`, each a pair of rows and the most rows,
        /// and inner joins between pairs of relations on domains of `edges`.
        fn graph<'p>(
            scoped: &'p ScopedAllocator<'_>,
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
        fn one_row_relations_join_anything() {
            // Two joined relations, and one of a row with no edge to them.
            let scoped = ScopedAllocator::new(Env::current());
            let graph = graph(&scoped, &[(100, 100), (10, 10), (1, 1)], &[(0, 1, 10)]);
            {
                let mut estimator = Estimator::new(&graph, &mut []);
                let tree = plan(&scoped, &graph, &mut estimator).unwrap();
                assert_eq!(tree.map(|tree| tree.nodes.len()), Some(5));
            }
            // Without its bound of a row, it needs a cross product.
            at_mut!(graph.relations, 2).max_rows = 2;
            let mut estimator = Estimator::new(&graph, &mut []);
            assert!(plan(&scoped, &graph, &mut estimator).unwrap().is_none());
        }
    }
}

/// The query graph: a join region's relations, and the joins between them as
/// edges.
mod graph {
    use crate::allocator::AllocError;
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;

    /// The most relations a query graph holds, a bit each of a `u64`.
    pub(super) const RELATIONS_MAX: usize = 64;

    /// The most edges or equivalence sets a graph holds.
    pub(super) const LIST_MAX: usize = 1 << 24;

    /// A relation to join: a table, or a subquery the join region can't look
    /// into.
    #[derive(Clone, Copy, Debug)]
    pub struct Relation {
        /// Its estimated rows after its filters.
        pub rows: u64,
        /// The most rows it can have, guaranteed, unlike `rows`. A relation of
        /// at most one row may be cross-joined to anything.
        pub max_rows: u64,
    }

    /// Columns that are joined by equality, so that they all hold the same
    /// values.
    #[derive(Clone, Copy, Debug)]
    pub struct EquivalenceSet {
        /// How many distinct values they can take. For a unique key, it's that
        /// relation's unfiltered rows. Without distinct counts, it's the fewest
        /// rows of their relations.
        pub domain: u64,
    }

    /// A join between two relations.
    #[derive(Clone, Copy, Debug)]
    pub struct JoinEdge {
        /// One relation its condition reads, by index.
        pub left: u32,
        /// The other relation its condition reads, by index.
        pub right: u32,
        /// The equivalence set it joins on, by index.
        pub equivalence: u32,
    }

    /// The relations of a join region and the joins between them.
    pub struct QueryGraph<'p> {
        /// The relations, by index.
        pub relations: &'p mut SmallVec<Relation>,
        /// The joins between them.
        pub edges: &'p mut SmallVec<JoinEdge>,
        /// The equivalence sets the joins join on, by index.
        pub equivalences: &'p mut SmallVec<EquivalenceSet>,
    }

    impl<'p> QueryGraph<'p> {
        /// An empty graph.
        pub fn new(scoped: &'p ScopedAllocator<'_>) -> Result<QueryGraph<'p>, AllocError> {
            Ok(QueryGraph {
                relations: SmallVec::new_in(scoped, RELATIONS_MAX)?,
                edges: SmallVec::new_in(scoped, LIST_MAX)?,
                equivalences: SmallVec::new_in(scoped, LIST_MAX)?,
            })
        }
    }
}

/// Greedy operator ordering (Fegaras, "A New Heuristic for Optimizing Large
/// Queries", 1998): starting with one tree per relation, it joins the valid
/// pair of trees whose join makes the fewest rows, until one tree is left.
mod greedy {
    use super::estimate::Estimator;
    use super::graph::QueryGraph;
    use super::tree::{JoinNode, JoinTree};
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;
    use crate::error::Error;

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
        scoped: &'p ScopedAllocator<'_>,
        graph: &'g QueryGraph<'_>,
        estimator: &mut Estimator<'g>,
        work: &mut usize,
    ) -> Result<JoinTree<'p>, Error> {
        let count = graph.relations.len();
        let mut greedy = Greedy {
            graph,
            estimator,
            nodes: SmallVec::fixed_in(scoped, 2 * count - 1)?,
            sets: scoped.slice_zeroed(2 * count - 1)?,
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
        let mut tree = JoinTree::new(scoped, count)?;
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
            scoped: &'p ScopedAllocator<'_>,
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

        /// The first join greedy ordering makes in `graph`.
        fn first_join(scoped: &ScopedAllocator<'_>, graph: &QueryGraph<'_>) -> JoinNode {
            let mut estimator = Estimator::new(graph, &mut []);
            let mut work = 1 << 20;
            let tree = plan(scoped, graph, &mut estimator, &mut work).unwrap();
            at!(tree.nodes, graph.relations.len()).kind
        }

        #[test]
        fn cross_products_join_the_smallest_trees() {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = graph(&scoped, &[(100, 100), (5, 5), (7, 7)], &[]);
            assert_eq!(first_join(&scoped, &graph), JoinNode::Join { left: 1, right: 2 });
        }

        #[test]
        fn one_row_relations_join_the_smallest_tree() {
            let scoped = ScopedAllocator::new(Env::current());
            // The edge's join makes 1000 rows, and the one-row relation's 10.
            let graph = graph(&scoped, &[(1000, 1000), (10, 10), (1, 1)], &[(0, 1, 10)]);
            assert_eq!(first_join(&scoped, &graph), JoinNode::Join { left: 2, right: 1 });
        }
    }
}

#[cfg(test)]
/// The reference the join planner is measured against: query graphs of many
/// shapes, the cost and validity of a join tree, the written order, and the
/// optimum by exhaustive search.
mod harness {
    use std::collections::HashMap;
    use std::fmt::Debug;
    use std::string::String;
    use std::vec::Vec;
    use std::{format, vec};

    use crate::allocator::ScopedAllocator;
    use crate::error::Error;
    use crate::join_planner::estimate::ROWS_MAX;
    use crate::join_planner::{
        BUILD_COST, EquivalenceSet, Estimator, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation,
    };

    /// Picks a valid join tree for a graph, with memory from a `ScopedAllocator`.
    pub type Enumerator =
        for<'p> fn(&'p ScopedAllocator<'_>, &QueryGraph<'_>) -> Result<JoinTree<'p>, Error>;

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

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounding estimates"
    )]
    fn round(rows: f64) -> u64 {
        rows.round().max(1.0) as u64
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
        scoped: &'p ScopedAllocator<'_>,
        shape: Shape,
        count: usize,
    ) -> Result<QueryGraph<'p>, String> {
        let seed = name(shape, count).bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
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

        let graph = QueryGraph::new(scoped).map_err(fail)?;
        for relation in relations {
            graph.relations.push(relation).map_err(fail)?;
        }
        for domain in domains {
            graph.equivalences.push(EquivalenceSet { domain }).map_err(fail)?;
        }
        for (&(i, j), equivalence) in pairs.iter().zip(equivalences) {
            #[expect(clippy::cast_possible_truncation, reason = "at most 64")]
            let (left, right) = (i as u32, j as u32);
            graph.edges.push(JoinEdge { left, right, equivalence }).map_err(fail)?;
        }
        Ok(graph)
    }

    /// The rows joining `left`, of `left_rows` rows, to `right`, of
    /// `right_rows`, makes by every edge between them, and whether any edge
    /// joins them.
    pub fn estimate(
        estimator: &mut Estimator,
        graph: &QueryGraph<'_>,
        [(left, left_rows), (right, right_rows)]: [(u64, f64); 2],
    ) -> (f64, bool) {
        estimator.start(left_rows, right_rows);
        let mut any = false;
        for &edge in graph.edges.iter() {
            let (a, b) = (1_u64 << edge.left, 1_u64 << edge.right);
            if a & left != 0 && b & right != 0 || a & right != 0 && b & left != 0 {
                any = true;
                estimator.apply(edge);
            }
        }
        (estimator.finish(), any)
    }

    /// Whether the edges join every relation to every other, possibly through
    /// others. If not, a plan needs cross products.
    pub fn is_connected(graph: &QueryGraph<'_>) -> bool {
        if graph.relations.len() < 2 {
            return true;
        }
        let mut reached = 1_u64;
        let mut grew = true;
        while grew {
            grew = false;
            for edge in graph.edges.iter() {
                let both = (1_u64 << edge.left) | (1_u64 << edge.right);
                if both & reached != 0 && both & !reached != 0 {
                    reached |= both;
                    grew = true;
                }
            }
        }
        reached.count_ones() as usize == graph.relations.len()
    }

    /// Whether `set` is one relation of at most one row, by its bound, which may
    /// be cross-joined to anything.
    fn one_row(graph: &QueryGraph<'_>, set: u64) -> bool {
        set.is_power_of_two()
            && graph.relations.get(set.trailing_zeros() as usize).is_some_and(|r| r.max_rows <= 1)
    }

    /// Why a tree isn't a valid plan for its graph.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Invalid {
        /// It has no nodes, a node refers to one that doesn't exist, or a node
        /// isn't reached from the root exactly once.
        Shape,
        /// A relation is missing, repeated, or not in the graph.
        Relations,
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
        let connected = is_connected(graph);
        let mut stamps = vec![0; Estimator::stamps(graph.equivalences.len())];
        let mut estimator = Estimator::new(graph, &mut stamps);
        // Each node's relations and rows.
        let mut sets = vec![0_u64; order.len()];
        let mut rows = vec![0.0; order.len()];
        let mut seen = 0_u64;
        let (mut total, mut valid) = (0.0_f64, Ok(()));
        for node in order {
            let (set, node_rows) = match tree.nodes.get(node).map(|node| node.kind) {
                Some(JoinNode::Relation(relation)) => {
                    let Some(found) = graph.relations.get(relation as usize) else {
                        return invalid(Invalid::Relations);
                    };
                    let bit = 1_u64 << relation;
                    if seen & bit != 0 {
                        return invalid(Invalid::Relations);
                    }
                    seen |= bit;
                    #[expect(clippy::cast_precision_loss, reason = "an estimate")]
                    let found = found.rows as f64;
                    (bit, found)
                }
                Some(JoinNode::Join { left, right }) => {
                    let (left, right) = (left as usize, right as usize);
                    let (set, other) = (sets[left], sets[right]);
                    if set == 0 || other == 0 {
                        return invalid(Invalid::Shape);
                    }
                    let sides = [(set, rows[left]), (other, rows[right])];
                    let (joined, any) = estimate(&mut estimator, graph, sides);
                    if valid.is_ok() {
                        let one_row = one_row(graph, set) || one_row(graph, other);
                        if !any && connected && !one_row {
                            valid = Err(Invalid::CrossProduct);
                        }
                    }
                    total = (total + join_cost([rows[left], rows[right]], joined)).min(ROWS_MAX);
                    (set | other, joined)
                }
                None => return invalid(Invalid::Shape),
            };
            sets[node] = set;
            rows[node] = node_rows;
        }
        if seen.count_ones() as usize != graph.relations.len() {
            return invalid(Invalid::Relations);
        }
        Ok(Costed { cost: total, valid })
    }

    /// The relations joined left-deep in the order they're written: the
    /// baseline plans are measured against.
    pub fn as_written<'p>(
        scoped: &'p ScopedAllocator<'_>,
        graph: &QueryGraph<'_>,
    ) -> Result<JoinTree<'p>, Error> {
        let count = graph.relations.len();
        let mut stamps = vec![0; Estimator::stamps(graph.equivalences.len())];
        let mut estimator = Estimator::new(graph, &mut stamps);
        let mut tree = JoinTree::new(scoped, count)?;
        let (mut joined, mut root, mut rows) = (0_u64, 0, 0.0);
        #[expect(clippy::cast_possible_truncation, reason = "at most `u32::MAX`")]
        for relation in 0..count as u32 {
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let leaf_rows = graph.relations.get(relation as usize).map_or(0.0, |r| r.rows as f64);
            let leaf = tree.add(JoinNode::Relation(relation), leaf_rows);
            let set = 1_u64 << relation;
            (root, rows) = if relation == 0 {
                (leaf, leaf_rows)
            } else {
                let joined_rows =
                    estimate(&mut estimator, graph, [(joined, rows), (set, leaf_rows)]).0;
                (tree.add(JoinNode::Join { left: root, right: leaf }, joined_rows), joined_rows)
            };
            joined |= set;
        }
        Ok(tree)
    }

    /// The planner's tree for `graph`, or the written order where it keeps that.
    pub fn plan<'p>(
        scoped: &'p ScopedAllocator<'_>,
        graph: &QueryGraph<'_>,
    ) -> Result<JoinTree<'p>, Error> {
        crate::join_planner::plan(scoped, graph)?.map_or_else(|| as_written(scoped, graph), Ok)
    }

    /// The cheapest valid tree of `graph`, of at most `EXHAUSTIVE_MAX`
    /// relations, by dynamic programming over every subset of its relations,
    /// and its cost. Each subset keeps the rows of its cheapest tree.
    pub fn exhaustive<'p>(
        scoped: &'p ScopedAllocator<'_>,
        graph: &QueryGraph<'_>,
    ) -> Result<(JoinTree<'p>, f64), String> {
        let count = graph.relations.len();
        if count > EXHAUSTIVE_MAX {
            return Err(format!("{count} relations is too many to search"));
        }
        let connected = is_connected(graph);
        let edges: Vec<(u32, u32, JoinEdge)> = graph
            .edges
            .iter()
            .map(|&edge| (1_u32 << edge.left, 1_u32 << edge.right, edge))
            .collect();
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
            let within: Vec<_> =
                edges.iter().filter(|edge| (edge.0 | edge.1) & !set == 0).collect();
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
                estimator.start(rows[l], rows[r]);
                let mut any = false;
                for &&(l_edge, r_edge, edge) in &within {
                    if l_edge & left != 0 && r_edge & right != 0
                        || l_edge & right != 0 && r_edge & left != 0
                    {
                        any = true;
                        estimator.apply(edge);
                    }
                }
                let one_row = |set: u32| {
                    let relation = graph.relations.get(set.trailing_zeros() as usize);
                    set.is_power_of_two() && relation.is_some_and(|relation| relation.max_rows <= 1)
                };
                if !any && connected && !one_row(left) && !one_row(right) {
                    continue;
                }
                let joined = estimator.finish();
                let total =
                    (best[l] + best[r] + join_cost([rows[l], rows[r]], joined)).min(ROWS_MAX);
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
        let mut tree = JoinTree::new(scoped, count).map_err(fail)?;
        build(&mut tree, &split, &rows, all)?;
        Ok((tree, best[all]))
    }

    /// Adds the tree for `set` that `split` chose to `tree`, and returns its
    /// node.
    fn build(
        tree: &mut JoinTree<'_>,
        split: &[u32],
        rows: &[f64],
        set: usize,
    ) -> Result<u32, String> {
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
        use crate::env::Env;

        /// A fact of 1000 rows, joined to a dimension of 10 on its key, which
        /// also joins another dimension of 100.
        fn star<'p>(scoped: &'p ScopedAllocator<'_>) -> QueryGraph<'p> {
            let graph = QueryGraph::new(scoped).unwrap();
            for rows in [1000, 10, 100] {
                graph.relations.push(Relation { rows, max_rows: rows }).unwrap();
            }
            for domain in [10, 100] {
                graph.equivalences.push(EquivalenceSet { domain }).unwrap();
            }
            for (left, right, equivalence) in [(0, 1, 0), (1, 2, 1)] {
                graph.edges.push(JoinEdge { left, right, equivalence }).unwrap();
            }
            graph
        }

        /// A tree joining `first` and `second`, then that to `third`.
        fn left_deep<'p>(
            scoped: &'p ScopedAllocator<'_>,
            [first, second, third]: [u32; 3],
        ) -> JoinTree<'p> {
            let mut tree = JoinTree::new(scoped, 3).unwrap();
            let (a, b) = (
                tree.add(JoinNode::Relation(first), 0.0),
                tree.add(JoinNode::Relation(second), 0.0),
            );
            let joined = tree.add(JoinNode::Join { left: a, right: b }, 0.0);
            let c = tree.add(JoinNode::Relation(third), 0.0);
            tree.add(JoinNode::Join { left: joined, right: c }, 0.0);
            tree
        }

        #[test]
        fn costs_and_checks_trees() {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = star(&scoped);
            let written = as_written(&scoped, &graph).unwrap();
            // 1000 * 10 / 10, then 1000 * 100 / 100, each building its smaller
            // side's 10, then 100, rows at `BUILD_COST` each.
            let cost_of = 2000.0 + BUILD_COST * 110.0;
            assert_eq!(cost(&graph, &written).unwrap(), Costed { cost: cost_of, valid: Ok(()) });
            assert_eq!(
                cost(&graph, &left_deep(&scoped, [0, 2, 1])).unwrap().valid,
                Err(Invalid::CrossProduct)
            );
        }

        #[test]
        fn exhaustive_search_finds_valid_trees() {
            let scoped = ScopedAllocator::new(Env::current());
            let graph = star(&scoped);
            let (tree, optimum) = exhaustive(&scoped, &graph).unwrap();
            assert_eq!(cost(&graph, &tree).unwrap(), Costed { cost: optimum, valid: Ok(()) });
        }

        #[test]
        fn small_graphs_are_planned_optimally() {
            let scoped = ScopedAllocator::new(Env::current());
            for shape in SHAPES {
                for count in [2, 3, 7, 10] {
                    let graph = generate(&scoped, shape, count).unwrap();
                    let planned = cost(&graph, &plan(&scoped, &graph).unwrap()).unwrap();
                    let (_, optimum) = exhaustive(&scoped, &graph).unwrap();
                    assert!(planned.valid.is_ok() && planned.cost <= optimum * (1.0 + 1e-9));
                }
            }
        }

        #[test]
        fn larger_graphs_get_valid_plans() {
            let scoped = ScopedAllocator::new(Env::current());
            for shape in SHAPES {
                for count in [20, 64] {
                    let graph = generate(&scoped, shape, count).unwrap();
                    let planned = cost(&graph, &plan(&scoped, &graph).unwrap()).unwrap();
                    let written = cost(&graph, &as_written(&scoped, &graph).unwrap()).unwrap();
                    assert!(planned.valid.is_ok() && planned.cost <= written.cost);
                }
            }
        }

        #[test]
        fn disconnected_graphs_take_cross_products() {
            let scoped = ScopedAllocator::new(Env::current());
            for count in [5, 63] {
                let graph = generate(&scoped, Shape::Chain, count).unwrap();
                graph.relations.push(Relation { rows: 3, max_rows: 3 }).unwrap();
                assert!(cost(&graph, &plan(&scoped, &graph).unwrap()).unwrap().valid.is_ok());
            }
        }

        /// A fact of 1000 rows with dimensions of 10 and 20 on its keys, and a
        /// relation of one row: joined to the fact if `connected`, or to nothing.
        fn one_row_star<'p>(scoped: &'p ScopedAllocator<'_>, connected: bool) -> QueryGraph<'p> {
            let graph = QueryGraph::new(scoped).unwrap();
            for (rows, max_rows) in [(1000, 1000), (10, 10), (20, 20), (1, 1)] {
                graph.relations.push(Relation { rows, max_rows }).unwrap();
            }
            let joined: &[u32] = if connected { &[1, 2, 3] } else { &[1, 2] };
            for &dimension in joined {
                let domain = graph.relations.get(dimension as usize).unwrap().rows;
                graph.equivalences.push(EquivalenceSet { domain }).unwrap();
                let edge = JoinEdge { left: 0, right: dimension, equivalence: dimension - 1 };
                graph.edges.push(edge).unwrap();
            }
            graph
        }

        #[test]
        fn one_row_relations_cross_join_anywhere() {
            let scoped = ScopedAllocator::new(Env::current());
            for connected in [true, false] {
                let graph = one_row_star(&scoped, connected);
                // The one-row relation joins a dimension, with no edge between.
                let mut tree = JoinTree::new(&scoped, 4).unwrap();
                let (dimension, one) =
                    (tree.add(JoinNode::Relation(1), 10.0), tree.add(JoinNode::Relation(3), 1.0));
                let crossed = tree.add(JoinNode::Join { left: dimension, right: one }, 10.0);
                let fact = tree.add(JoinNode::Relation(0), 1000.0);
                let joined = tree.add(JoinNode::Join { left: fact, right: crossed }, 0.0);
                let other = tree.add(JoinNode::Relation(2), 20.0);
                tree.add(JoinNode::Join { left: joined, right: other }, 0.0);
                assert!(cost(&graph, &tree).unwrap().valid.is_ok());
                let (tree, optimum) = exhaustive(&scoped, &graph).unwrap();
                assert_eq!(cost(&graph, &tree).unwrap(), Costed { cost: optimum, valid: Ok(()) });
                // A disconnected graph may take any cross product, which exact
                // search doesn't try, so only its validity is checked.
                let planned = cost(&graph, &plan(&scoped, &graph).unwrap()).unwrap();
                assert!(planned.valid.is_ok());
                assert!(!connected || planned.cost <= optimum * (1.0 + 1e-9));
            }
        }
    }
}

/// The planner's first and last stages: finding each region of joins in a
/// plan, and rebuilding it in the order planned.
mod region {
    use crate::allocator::AllocError;
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;
    use crate::env::Env;
    use crate::error::Error;
    use crate::estimate::Estimate;
    use crate::expression::{Expr, Exprs};
    use crate::join::{JoinKind as Kind, JoinOp, equality};
    use crate::plan::{ColumnId, DynOp, FilterOp, LogicalPlan, PlanNodeId};
    use crate::scannable::Key;

    use super::graph::RELATIONS_MAX;
    use super::{EquivalenceSet, JoinEdge, JoinNode, JoinTree, QueryGraph, Relation};

    /// No relation, or no node.
    const NONE: u32 = u32::MAX;

    /// The most nodes a region's join tree has: a leaf for each relation, and a
    /// join for each but one.
    const TREE_MAX: usize = 2 * RELATIONS_MAX;

    /// An equality between two columns, of different relations, that a join in
    /// a region requires: the `conjunct` that requires it, and the relation each
    /// of `columns` is of.
    #[derive(Clone, Copy)]
    struct Equality {
        conjunct: Expr,
        columns: [ColumnId; 2],
        relations: [u32; 2],
    }

    /// Plans each region of joins in `plan`, given each node's estimate, and
    /// rebuilds those it finds a plan for in their new order. Returns whether
    /// any changed, which leaves the plan to prune again.
    pub(crate) fn plan_regions(
        scoped: &ScopedAllocator<'_>,
        env: &Env,
        plan: &mut LogicalPlan<'_>,
        estimates: &[Estimate],
    ) -> Result<bool, AllocError> {
        let count = plan.nodes.len();
        // Each node's parent, `NONE` for the root. Every node is reachable, as
        // the passes before remove those that aren't.
        let parents = scoped.slice_fill(count, NONE)?;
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
            let is_plannable = |id| plannable(&plan.exprs, &at!(plan.nodes, id as usize).op);
            // A region is planned from its root, which no plannable join reads
            // (even through intervening filters).
            let ancestor = above_filters(plan, parents, parent);
            if is_plannable(id) && (ancestor == NONE || !is_plannable(ancestor)) {
                changed |= plan_region(scoped, env, plan, estimates, parents, id, parent)?;
            }
        }
        // Pruning next orders the nodes again, inputs first.
        Ok(changed)
    }

    /// Walks up through any `FilterOp` chain to the first non-filter ancestor.
    fn above_filters(plan: &LogicalPlan<'_>, parents: &[u32], mut id: PlanNodeId) -> PlanNodeId {
        while id != NONE && at!(plan.nodes, id as usize).op.as_filter().is_some() {
            id = *at!(parents, id as usize);
        }
        id
    }

    /// Whether `op` is a join the planner can reorder: an inner join on
    /// equalities between columns, or on none, a cross join.
    fn plannable(exprs: &Exprs, op: &DynOp<'_>) -> bool {
        let Some(join) = op.as_join() else { return false };
        join.kind() == Kind::Inner
            && join.conjuncts().iter().all(|&conjunct| equality(exprs.nodes(conjunct)).is_some())
    }

    /// Plans the region whose root is join `root`, absorbing equalities from
    /// filters directly above it or between its inner joins, and rebuilds it if
    /// planning finds a plan. Returns whether it did.
    #[expect(
        clippy::too_many_lines,
        reason = "gathers region, filter equalities, plans, and rewires"
    )]
    fn plan_region(
        scoped: &ScopedAllocator<'_>,
        env: &Env,
        plan: &mut LogicalPlan<'_>,
        estimates: &[Estimate],
        parents: &[u32],
        root: PlanNodeId,
        parent: PlanNodeId,
    ) -> Result<bool, AllocError> {
        // Its joins, leaves, and filters (above `root` or between its joins).
        let joins = SmallVec::new_in(scoped, crate::plan::PLAN_NODES_MAX)?;
        let leaves = SmallVec::new_in(scoped, crate::plan::PLAN_NODES_MAX)?;
        let mut filters = [NONE; 16];
        let mut filter_count = 0usize;
        let mut top_filter = NONE;
        let mut above = parent;
        while above != NONE
            && filter_count < filters.len()
            && at!(plan.nodes, above as usize).op.as_filter().is_some()
        {
            top_filter = above;
            *at_mut!(filters, filter_count) = above;
            filter_count += 1;
            above = *at!(parents, above as usize);
        }
        let pending = SmallVec::new_in(scoped, crate::plan::PLAN_NODES_MAX)?;
        pending.push(root)?;
        while let Some(id) = pending.pop() {
            joins.push(id)?;
            for &child in at!(plan.nodes, id as usize).children.iter() {
                let start = filter_count;
                let mut cur = child;
                while filter_count < filters.len()
                    && at!(plan.nodes, cur as usize).op.as_filter().is_some()
                {
                    *at_mut!(filters, filter_count) = cur;
                    filter_count += 1;
                    cur = *at!(at!(plan.nodes, cur as usize).children, 0);
                }
                if plannable(&plan.exprs, &at!(plan.nodes, cur as usize).op) {
                    pending.push(cur)?;
                } else {
                    filter_count = start;
                    leaves.push(child)?;
                }
            }
        }
        if leaves.len() < 2 || leaves.len() > RELATIONS_MAX {
            return Ok(false);
        }
        // Each column's relation, by the joins' lists of each child's columns.
        let relation_of = scoped.slice_fill(plan.columns.len(), NONE)?;
        for &id in joins.iter() {
            let node = at!(plan.nodes, id as usize);
            let Some(join) = node.op.as_join() else { failed!() };
            for (side, &child) in node.children.iter().enumerate() {
                let Some(relation) = leaves.iter().position(|&leaf| leaf == child) else {
                    continue;
                };
                for &column in join.all_columns(side) {
                    #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
                    let relation = relation as u32;
                    *at_mut!(relation_of, column as usize) = relation;
                }
            }
        }
        // The equalities the region's joins require, plus equalities absorbed from
        // filters above `root` or between its joins.
        let equalities = SmallVec::<Equality>::new_in(scoped, crate::expression::EXPR_NODES_MAX)?;
        for &id in joins.iter() {
            let Some(join) = at!(plan.nodes, id as usize).op.as_join() else { failed!() };
            for &conjunct in join.conjuncts() {
                if !add_equality(&plan.exprs, relation_of, equalities, conjunct)? {
                    return Ok(false);
                }
            }
        }
        let filters = at!(filters, ..filter_count);
        let (from_filter, remaining) = if filters.is_empty() {
            (false, None)
        } else {
            gather_filter_equalities(env, plan, filters, relation_of, equalities)?
        };
        if leaves.len() == 2 && !from_filter {
            return Ok(false);
        }
        let graph = graph(scoped, plan.columns.len(), estimates, leaves, equalities)?;
        let tree = match super::plan(scoped, &graph) {
            Ok(Some(tree)) => tree,
            Ok(None) | Err(Error::Unsupported) => return Ok(false),
            Err(_) => return Err(AllocError),
        };
        let new_root = rebuild(env, plan, joins, leaves, equalities, relation_of, &tree)?;
        let top = match remaining {
            None => new_root,
            Some(op) => {
                let filter_slot = *at!(filters, 0);
                let node = at_mut!(plan.nodes, filter_slot as usize);
                node.op = op;
                *at_mut!(node.children, 0) = new_root;
                filter_slot
            }
        };
        let replaced = if top_filter == NONE { root } else { top_filter };
        match above {
            NONE => plan.replace_root(replaced, top),
            parent => {
                let children = &mut at_mut!(plan.nodes, parent as usize).children;
                for child in children.iter_mut().filter(|child| **child == replaced) {
                    *child = top;
                }
            }
        }
        Ok(true)
    }

    /// Adds `conjunct` to `equalities` if it is a cross-relation column equality
    /// within the region. Returns whether it was a cross-relation equality.
    #[inline(never)]
    fn add_equality(
        exprs: &Exprs,
        relation_of: &[u32],
        equalities: &mut SmallVec<Equality>,
        conjunct: Expr,
    ) -> Result<bool, AllocError> {
        let Some(cols) = equality(exprs.nodes(conjunct)) else { return Ok(false) };
        let columns = [cols[0].min(cols[1]), cols[0].max(cols[1])];
        let relations = columns.map(|c| *at!(relation_of, c as usize));
        if relations[0] == NONE || relations[1] == NONE || relations[0] == relations[1] {
            return Ok(false);
        }
        if !equalities.iter().any(|e| e.columns == columns) {
            equalities.push(Equality { conjunct, columns, relations })?;
        }
        Ok(true)
    }

    /// Gathers cross-relation equalities from `filters`, returning whether any
    /// equality was absorbed along with a `FilterOp` for any remaining conjuncts.
    fn gather_filter_equalities<'c>(
        env: &Env,
        plan: &LogicalPlan<'_>,
        filters: &[PlanNodeId],
        relation_of: &[u32],
        equalities: &mut SmallVec<Equality>,
    ) -> Result<(bool, Option<DynOp<'c>>), AllocError> {
        let mut from_filter = false;
        let mut remaining = SmallVec::new(env, crate::expression::EXPR_NODES_MAX)?;
        for &filter_id in filters {
            let Some(filter) = at!(plan.nodes, filter_id as usize).op.as_filter() else {
                failed!()
            };
            for &conjunct in filter.conjuncts.iter() {
                if add_equality(&plan.exprs, relation_of, equalities, conjunct)? {
                    from_filter = true;
                } else {
                    remaining.push(conjunct)?;
                }
            }
        }
        let op = if remaining.is_empty() {
            None
        } else {
            Some(DynOp::new(env, FilterOp { conjuncts: remaining })?)
        };
        Ok((from_filter, op))
    }

    /// The query graph of a region's relations, whose estimates are those of
    /// `leaves`, joined by `equalities`.
    fn graph<'p>(
        scoped: &'p ScopedAllocator<'_>,
        columns: usize,
        estimates: &[Estimate],
        leaves: &[PlanNodeId],
        equalities: &[Equality],
    ) -> Result<QueryGraph<'p>, AllocError> {
        let graph = QueryGraph::new(scoped)?;
        for &leaf in leaves {
            let estimate = at!(estimates, leaf as usize);
            // A filter lowers a relation's estimate, but not the most it can
            // have: its rows before filters.
            let rows = estimate.rows;
            graph.relations.push(Relation { rows: rows.estimated, max_rows: rows.max })?;
        }
        // Each column's equivalence set: columns joined by equality, directly or
        // through others, hold the same values.
        let set_of = scoped.slice_fill(columns, NONE)?;
        for equality in equalities {
            let [a, b] = equality.columns.map(|column| *at!(set_of, column as usize));
            let set = match (a, b) {
                (NONE, NONE) => {
                    #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
                    let set = graph.equivalences.len() as u32;
                    graph.equivalences.push(EquivalenceSet { domain: u64::MAX })?;
                    set
                }
                (NONE, set) | (set, NONE) => set,
                (a, b) => {
                    // Merges `b` into `a`.
                    for set in set_of.iter_mut().filter(|set| **set == b) {
                        *set = a;
                    }
                    a
                }
            };
            for &column in &equality.columns {
                *at_mut!(set_of, column as usize) = set;
            }
        }
        // A set's domain: the fewest values any of its columns can take. A
        // column of known bounds takes at most those within them, and at most
        // its relation's rows before filters, as DuckDB has it; a unique column
        // takes those rows; any other column is assumed to take as many values
        // as its relation has rows.
        for equality in equalities {
            for (&column, &relation) in equality.columns.iter().zip(&equality.relations) {
                let estimate = at!(estimates, *at!(leaves, relation as usize) as usize);
                let rows = estimate.rows;
                let span = estimate.span(column);
                let bound = match span {
                    Some(span) => span.min(rows.max),
                    None if estimate.key(column) >= Key::Unique => rows.max,
                    None => rows.estimated,
                };
                let set = at_mut!(graph.equivalences, *at!(set_of, column as usize) as usize);
                set.domain = set.domain.min(bound.max(1));
            }
        }
        for equality in equalities {
            let ([left, right], [column, _]) = (equality.relations, equality.columns);
            let equivalence = *at!(set_of, column as usize);
            graph.edges.push(JoinEdge { left, right, equivalence })?;
        }
        Ok(graph)
    }

    /// Rebuilds a region as the join tree `tree`, in the slots of its joins,
    /// `joins`, and returns its root. Each join of the tree requires the
    /// equalities its two sides bring together, and outputs all their
    /// relations' columns, for pruning to trim.
    fn rebuild(
        env: &Env,
        plan: &mut LogicalPlan<'_>,
        joins: &[PlanNodeId],
        leaves: &[PlanNodeId],
        equalities: &[Equality],
        relation_of: &[u32],
        tree: &JoinTree<'_>,
    ) -> Result<PlanNodeId, AllocError> {
        let nodes = &tree.nodes;
        check!(!nodes.is_empty() && nodes.len() < TREE_MAX);
        // Each tree node's plan node, and the relations under it, a bit each: a
        // region has at most `RELATIONS_MAX` relations.
        let mut built = [(NONE, 0_u64); TREE_MAX];
        let mut slots = joins.iter().copied();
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
            let node = at!(nodes, i as usize);
            let (left, right) = match node.kind {
                JoinNode::Relation(relation) => {
                    *at_mut!(built, i as usize) = (*at!(leaves, relation as usize), 1 << relation);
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
            // The equalities whose relations it joins, one on each side: only
            // the lowest join that has both splits them so.
            let mut conjuncts = SmallVec::fixed(env, equalities.len())?;
            for equality in equalities {
                let [a, b] = equality.relations.map(|relation| 1_u64 << relation);
                if (a & under_left != 0 && b & under_right != 0)
                    || (a & under_right != 0 && b & under_left != 0)
                {
                    conjuncts.push(equality.conjunct)?;
                }
            }
            let columns = [
                columns_of(env, relation_of, under_left)?,
                columns_of(env, relation_of, under_right)?,
            ];
            let op = JoinOp::new(env, Kind::Inner, conjuncts, columns)?;
            let Some(slot) = slots.next() else { failed!() };
            let plan_node = at_mut!(plan.nodes, slot as usize);
            plan_node.op = DynOp::new(env, op)?;
            plan_node.children = crate::plan::Children::from_slice(&[left, right])?;
            *at_mut!(built, i as usize) = (slot, under_left | under_right);
        }
        Ok(at!(built, nodes.len() - 1).0)
    }

    /// The columns of the relations of `under`, a bit each.
    fn columns_of(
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
                let nodes =
                    [column(previous), column(a.column.0), ExprStep::new(ExprOp::Eq, 0, 1, 0)];
                let condition = plan.exprs.add(&nodes).unwrap();
                let conjuncts = conjuncts_of(env, &plan.exprs, condition).unwrap();
                let mut all = SmallVec::new(env, crate::containers::SMALL_VEC_MAX).unwrap();
                for &column in left_columns.iter().chain(&[a.column.0, b.column.0]) {
                    all.push(column).unwrap();
                }
                let right =
                    SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap();
                let join = JoinOp::new(env, Kind::Inner, conjuncts, [left_columns, right]).unwrap();
                let join = plan.add_node(DynOp::new(env, join).unwrap(), &[left, scan]).unwrap();
                root = Some((join, all));
                previous = b.column.0;
            }
            let scoped = ScopedAllocator::new(env);
            crate::optimize::optimize(&scoped, env, &mut plan).unwrap();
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
            let table = |rows, bounds| {
                DynScannable::new(Env::current(), Summarized { rows, bounds }).unwrap()
            };
            let few = Some(Bounds { min: 1, max: 5 });
            let order = |known: bool| {
                let few = few.filter(|_| known);
                planned(&[
                    table(1000, [None, few]),
                    table(500, [few, None]),
                    table(2000, [None, None]),
                ])
            };
            // Without bounds, a key is taken to have as many values as the
            // smaller side has rows.
            assert_eq!(order(false), "((1000 500) 2000)");
            assert_eq!(order(true), "((2000 500) 1000)");
        }

        #[test]
        fn plans_cross_joins_with_where_equalities_as_one_region() {
            let env = Env::current();
            let table =
                |rows| DynScannable::new(env, Summarized { rows, bounds: [None, None] }).unwrap();
            let tables = [table(10_000), table(100), table(50)];
            let mut plan = LogicalPlan::new(env).unwrap();
            let mut root: Option<(PlanNodeId, SmallVec<ColumnId>)> = None;
            let mut cols = alloc::vec::Vec::new();
            for t in &tables {
                let a = plan.add_column("a", DataType::Int64, false).unwrap();
                let b = plan.add_column("b", DataType::Int64, false).unwrap();
                let scanned = [a, b].into_iter().zip(0..2).map(|(binding, column)| ScanColumn {
                    column,
                    binding: binding.column.0,
                    forms: Forms::FLAT,
                });
                let scan =
                    DynOp::new(env, ScanOp::new(t, SmallVec::fixed_from(env, scanned).unwrap()))
                        .unwrap();
                let scan = plan.add_node(scan, &[]).unwrap();
                plan.output.push(a).unwrap();
                cols.push((a.column.0, b.column.0));
                let Some((left, left_columns)) = root.take() else {
                    root = Some((
                        scan,
                        SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap(),
                    ));
                    continue;
                };
                let mut all = SmallVec::new(env, crate::containers::SMALL_VEC_MAX).unwrap();
                for &c in left_columns.iter().chain(&[a.column.0, b.column.0]) {
                    all.push(c).unwrap();
                }
                let right =
                    SmallVec::fixed_from(env, [a.column.0, b.column.0].into_iter()).unwrap();
                let empty = SmallVec::fixed(env, 0).unwrap();
                let join = JoinOp::new(env, Kind::Inner, empty, [left_columns, right]).unwrap();
                let join = plan.add_node(DynOp::new(env, join).unwrap(), &[left, scan]).unwrap();
                root = Some((join, all));
            }
            let (join_root, _) = root.unwrap();
            let col = |id| ExprStep::new(ExprOp::Column, id, 0, 0);
            // WHERE t0.b = t1.a AND t1.b = t2.a
            let steps = [
                col(cols[0].1),
                col(cols[1].0),
                ExprStep::new(ExprOp::Eq, 0, 1, 0),
                col(cols[1].1),
                col(cols[2].0),
                ExprStep::new(ExprOp::Eq, 3, 4, 0),
                ExprStep::new(ExprOp::And, 2, 5, 0),
            ];
            let cond = plan.exprs.add(&steps).unwrap();
            let filter = FilterOp::new(env, &plan.exprs, cond).unwrap();
            plan.root = plan.add_node(DynOp::new(env, filter).unwrap(), &[join_root]).unwrap();
            let scoped = ScopedAllocator::new(env);
            crate::optimize::optimize(&scoped, env, &mut plan).unwrap();
            // Both equalities absorbed into joins (no FilterOp left) and reordered
            // to join the smaller tables (100, 50) before 10000.
            assert!(at!(plan.nodes, plan.root as usize).op.as_filter().is_none());
            assert_eq!(shape(&plan, plan.root), "((100 50) 10000)");
        }
    }
}

#[cfg(test)]
/// Compares join planners. It generates query graphs of many shapes and
/// sizes, runs each planner on them, and reports the cost of its plans
/// against the optimum, or for graphs too big to search, against the best
/// plan any run has found.
///
/// Usage: `cargo test --release -p pipitdb-kernel join_planner::report -- --ignored --nocapture`,
/// with options in the environment:
///
/// - `PIPIT_PLANNERS=plan,...`: runs these; all by default.
/// - `PIPIT_SHAPES=chain,star,...`: of chain, star, snowflake, cycle, clique,
///   random.
/// - `PIPIT_SIZES=5,10,...`: relations per graph; 5, 10, 15, 20, 50, 100, 500
///   by default.
/// - `PIPIT_EXHAUSTIVE=N`: finds the optimum of graphs of up to N relations, 15
///   by default.
/// - `PIPIT_BEST=FILE`: the best known costs, read and updated.
/// - `PIPIT_GRAPH=NAME`: prints a graph, such as `star-10`, and runs nothing.
mod report {
    use std::collections::HashMap;
    use std::fmt::Debug;
    use std::string::{String, ToString};
    use std::time::{Duration, Instant};
    use std::vec::Vec;
    use std::{format, println};

    use super::harness::{
        EXHAUSTIVE_MAX, Enumerator, SHAPES, Shape, as_written, cost, exhaustive, generate, name,
        plan,
    };
    use crate::allocator::Heap;
    use crate::env::{Env, Memory};
    use crate::join_planner::QueryGraph;

    /// The planners competing, by name. Add one here.
    const PLANNERS: &[(&str, Enumerator)] = &[("as_written", as_written), ("plan", plan)];

    const SIZES: [usize; 5] = [5, 10, 15, 20, 50];

    /// How long to spend timing one planner on one graph.
    const TIMING: Duration = Duration::from_millis(200);

    fn fail(error: impl Debug) -> String {
        format!("{error:?}")
    }

    /// What a planner did with one graph.
    struct Outcome {
        cost: f64,
        valid: Result<(), String>,
        /// The median of repeated runs.
        time: Duration,
        /// The most bytes it held at once.
        peak: usize,
    }

    fn run(planner: Enumerator, graph: &QueryGraph<'_>) -> Result<Outcome, String> {
        let env = Env::new(Memory::new(Heap, usize::MAX)).map_err(fail)?;
        let costed = {
            let scoped = crate::allocator::ScopedAllocator::new(&env);
            let tree = planner(&scoped, graph).map_err(fail)?;
            cost(graph, &tree)?
        };
        let peak = env.peak();

        let mut times = Vec::new();
        let started = Instant::now();
        while times.len() < 3 || (started.elapsed() < TIMING && times.len() < 101) {
            let start = Instant::now();
            let scoped = crate::allocator::ScopedAllocator::new(Env::current());
            let _tree = planner(&scoped, graph).map_err(fail)?;
            times.push(start.elapsed());
            drop(scoped);
            if times.len() == 1 && started.elapsed() > TIMING * 5 {
                break;
            }
        }
        times.sort_unstable();
        let time = times[times.len() / 2];
        Ok(Outcome { cost: costed.cost, valid: costed.valid.map_err(fail), time, peak })
    }

    fn format_time(time: Duration) -> String {
        let nanos = time.as_nanos();
        match nanos {
            0..1_000 => format!("{nanos}ns"),
            1_000..1_000_000 => format!("{:.1}us", time.as_secs_f64() * 1e6),
            1_000_000..1_000_000_000 => format!("{:.1}ms", time.as_secs_f64() * 1e3),
            _ => format!("{:.2}s", time.as_secs_f64()),
        }
    }

    fn format_rows(rows: f64) -> String {
        if rows < 100_000.0 { format!("{rows:.0}") } else { format!("{rows:.3e}") }
    }

    fn format_ratio(ratio: f64) -> String {
        if ratio < 1000.0 { format!("{ratio:.3}") } else { format!("{ratio:.2e}") }
    }

    fn print_graph(name: &str, graph: &QueryGraph<'_>) {
        println!("{name}: {} relations", graph.relations.len());
        for (i, relation) in graph.relations.iter().enumerate() {
            println!("  r{i}: {} of at most {} rows", relation.rows, relation.max_rows);
        }
        for edge in graph.edges.iter() {
            let domain = graph.equivalences.get(edge.equivalence as usize).map_or(0, |e| e.domain);
            println!("  r{} r{} on e{} (domain {domain})", edge.left, edge.right, edge.equivalence);
        }
    }

    /// Options from the command line.
    struct Options {
        planners: Vec<(&'static str, Enumerator)>,
        shapes: Vec<Shape>,
        sizes: Vec<usize>,
        exhaustive: usize,
        best: Option<String>,
        graph: Option<String>,
    }

    fn options() -> Result<Options, String> {
        let mut options = Options {
            planners: Vec::new(),
            shapes: SHAPES.to_vec(),
            sizes: SIZES.to_vec(),
            exhaustive: 15,
            best: None,
            graph: None,
        };
        let var = |name: &str| std::env::var(name).ok();
        if let Some(names) = var("PIPIT_PLANNERS") {
            for name in names.split(',') {
                let found = PLANNERS.iter().find(|(n, _)| *n == name);
                options.planners.push(*found.ok_or(format!("no planner {name}"))?);
            }
        }
        if let Some(names) = var("PIPIT_SHAPES") {
            options.shapes = names
                .split(',')
                .map(|name| {
                    SHAPES.into_iter().find(|s| s.name() == name).ok_or(format!("no {name}"))
                })
                .collect::<Result<_, _>>()?;
        }
        if let Some(sizes) = var("PIPIT_SIZES") {
            options.sizes =
                sizes.split(',').map(str::parse).collect::<Result<_, _>>().map_err(fail)?;
        }
        if let Some(exhaustive) = var("PIPIT_EXHAUSTIVE") {
            options.exhaustive = exhaustive.parse::<usize>().map_err(fail)?.min(EXHAUSTIVE_MAX);
        }
        options.best = var("PIPIT_BEST");
        options.graph = var("PIPIT_GRAPH");
        if options.planners.is_empty() {
            options.planners = PLANNERS.to_vec();
        }
        if options.sizes.iter().any(|&size| size < 2) {
            return Err("graphs need 2 relations or more".into());
        }
        Ok(options)
    }

    /// Each planner's ratios to the optimum and to the best known, invalid
    /// plans, failures and slowest time.
    #[derive(Default)]
    struct Summary {
        log_optimum: f64,
        optimum: u32,
        log_best: f64,
        best: u32,
        worst: f64,
        invalid: u32,
        failed: u32,
        slowest: Duration,
    }

    #[test]
    #[ignore = "a report, run on demand"]
    #[expect(clippy::too_many_lines, reason = "the report, in one place")]
    fn report() -> Result<(), String> {
        let options = options()?;
        if let Some(graph) = &options.graph {
            let parts: Vec<&str> = graph.split('-').collect();
            let shape = SHAPES.into_iter().find(|shape| parts.first() == Some(&shape.name()));
            let size = parts.get(1).and_then(|size| size.parse().ok());
            let (Some(shape), Some(size @ 2..), 2) = (shape, size, parts.len()) else {
                return Err(format!("no graph {graph}"));
            };
            let graph_env = crate::allocator::ScopedAllocator::new(Env::current());
            print_graph(graph, &generate(&graph_env, shape, size)?);
            return Ok(());
        }
        let mut best: HashMap<String, f64> = HashMap::new();
        if let Some(path) = &options.best
            && let Ok(text) = std::fs::read_to_string(path)
        {
            for line in text.lines() {
                if let Some((name, cost)) = line.split_once('\t')
                    && let Ok(cost) = cost.parse()
                {
                    best.insert(name.to_string(), cost);
                }
            }
        }

        let mut summaries: Vec<Summary> =
            options.planners.iter().map(|_| Summary::default()).collect();
        println!(
            "{:<20} {:>5} {:<14} {:>11} {:>11} {:>4} {:>9} {:>9} {:>10}  valid",
            "graph", "edges", "planner", "cost", "reference", "of", "ratio", "time", "peak"
        );
        for &shape in &options.shapes {
            for &size in &options.sizes {
                let name = name(shape, size);
                let graph_env = crate::allocator::ScopedAllocator::new(Env::current());
                let graph = generate(&graph_env, shape, size)?;
                let mut reference = None;
                if size <= options.exhaustive {
                    let scoped = crate::allocator::ScopedAllocator::new(Env::current());
                    let (tree, optimum) = exhaustive(&scoped, &graph)?;
                    let costed = cost(&graph, &tree)?;
                    if (costed.cost - optimum).abs() > optimum * 1e-9 || costed.valid.is_err() {
                        return Err(format!(
                            "{name}: the exhaustive search's plan costs {optimum}, but costs {costed:?}"
                        ));
                    }
                    reference = Some((optimum, "opt"));
                }
                let outcomes: Vec<Result<Outcome, String>> =
                    options.planners.iter().map(|&(_, p)| run(p, &graph)).collect();
                let found = outcomes
                    .iter()
                    .filter_map(|o| o.as_ref().ok().filter(|o| o.valid.is_ok()).map(|o| o.cost))
                    .chain(best.get(&name).copied())
                    .reduce(f64::min);
                if reference.is_none() {
                    reference = found.map(|cost| (cost, "best"));
                }
                if let Some(cost) = reference.map(|(cost, _)| cost) {
                    let known = best.entry(name.clone()).or_insert(cost);
                    *known = known.min(cost);
                }
                for ((&(planner, _), outcome), summary) in
                    options.planners.iter().zip(&outcomes).zip(&mut summaries)
                {
                    let outcome = match outcome {
                        Ok(outcome) => outcome,
                        Err(error) => {
                            summary.failed += 1;
                            println!(
                                "{name:<20} {:>5} {planner:<14} failed: {error}",
                                graph.edges.len()
                            );
                            continue;
                        }
                    };
                    let (reference_cost, of) = reference.unwrap_or((f64::NAN, "-"));
                    let ratio = outcome.cost / reference_cost;
                    summary.slowest = summary.slowest.max(outcome.time);
                    match &outcome.valid {
                        Ok(()) if of == "opt" => {
                            (summary.log_optimum, summary.optimum) =
                                (summary.log_optimum + ratio.ln(), summary.optimum + 1);
                            summary.worst = summary.worst.max(ratio);
                        }
                        Ok(()) => {
                            (summary.log_best, summary.best) =
                                (summary.log_best + ratio.ln(), summary.best + 1);
                            summary.worst = summary.worst.max(ratio);
                        }
                        Err(_) => summary.invalid += 1,
                    }
                    println!(
                        "{name:<20} {:>5} {planner:<14} {:>11} {:>11} {of:>4} {:>9} {:>9} {:>10}  {}",
                        graph.edges.len(),
                        format_rows(outcome.cost),
                        format_rows(reference_cost),
                        format_ratio(ratio),
                        format_time(outcome.time),
                        outcome.peak,
                        match &outcome.valid {
                            Ok(()) => "yes".to_string(),
                            Err(why) => format!("no: {why}"),
                        },
                    );
                }
            }
        }
        println!();
        println!(
            "{:<14} {:>10} {:>10} {:>10} {:>8} {:>7} {:>9}",
            "planner", "vs opt", "vs best", "worst", "invalid", "failed", "slowest"
        );
        for (&(planner, _), summary) in options.planners.iter().zip(&summaries) {
            let mean = |log: f64, count: u32| (log / f64::from(count.max(1))).exp();
            println!(
                "{planner:<14} {:>10} {:>10} {:>10} {:>8} {:>7} {:>9}",
                format_ratio(mean(summary.log_optimum, summary.optimum)),
                format_ratio(mean(summary.log_best, summary.best)),
                format_ratio(summary.worst),
                summary.invalid,
                summary.failed,
                format_time(summary.slowest)
            );
        }
        if let Some(path) = &options.best {
            let mut lines: Vec<String> =
                best.iter().map(|(name, cost)| format!("{name}\t{cost}")).collect();
            lines.sort();
            std::fs::write(path, lines.join("\n") + "\n").map_err(fail)?;
        }
        Ok(())
    }
}

/// The join tree: the planner's answer, the order to join a graph's
/// relations in.
mod tree {
    use crate::allocator::AllocError;
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;

    /// A node of a join tree.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum JoinNode {
        /// A relation, by index.
        Relation(u32),
        /// A join of two other nodes, by index.
        Join { left: u32, right: u32 },
    }

    /// A node of a join tree, and its estimated rows, which choosing a join's
    /// build side needs.
    #[derive(Clone, Copy, PartialEq, Debug)]
    pub struct Node {
        pub kind: JoinNode,
        pub rows: f64,
    }

    /// A join tree. Its nodes can be in any order, but the root is last.
    pub struct JoinTree<'p> {
        pub nodes: &'p mut SmallVec<Node>,
    }

    impl<'p> JoinTree<'p> {
        /// An empty tree with room for a join of `relations` relations.
        pub fn new(
            scoped: &'p ScopedAllocator<'_>,
            relations: usize,
        ) -> Result<JoinTree<'p>, AllocError> {
            Ok(JoinTree { nodes: SmallVec::fixed_in(scoped, (2 * relations).saturating_sub(1))? })
        }

        /// Adds a node to a tree that has room for it, and returns it.
        pub(super) fn add(&mut self, kind: JoinNode, rows: f64) -> u32 {
            match self.push(kind, rows) {
                Ok(index) => index,
                Err(_) => failed!(),
            }
        }

        fn push(&mut self, kind: JoinNode, rows: f64) -> Result<u32, AllocError> {
            #[expect(clippy::cast_possible_truncation, reason = "at most a `SmallVec`'s length")]
            let index = self.nodes.len() as u32;
            self.nodes.push(Node { kind, rows })?;
            Ok(index)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::env::Env;

        #[test]
        fn trees_number_their_nodes() {
            let scoped = ScopedAllocator::new(Env::current());
            let mut tree = JoinTree::new(&scoped, 2).unwrap();
            let (a, b) =
                (tree.add(JoinNode::Relation(1), 10.0), tree.add(JoinNode::Relation(0), 20.0));
            assert_eq!(tree.add(JoinNode::Join { left: a, right: b }, 5.0), 2);
            assert_eq!(at!(tree.nodes, 2).kind, JoinNode::Join { left: 0, right: 1 });
            assert_eq!(at!(tree.nodes, 2).rows.to_bits(), 5.0_f64.to_bits());
        }
    }
}

/// Windows: bottom up, the subtrees of a plan under each join, up to
/// `WINDOW` of them, are joined again in the cheapest valid way, which exact
/// search's solver finds.
mod windows {
    use super::estimate::Estimator;
    use super::exact::{self, Link};
    use super::graph::{LIST_MAX, QueryGraph};
    use super::tree::{JoinNode, JoinTree, Node};
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;
    use crate::error::Error;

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
                        (found, rows) =
                            (Some((i, children)), at!(self.tree.nodes, unit as usize).rows);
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
            scoped: &'p crate::allocator::ScopedAllocator<'_>,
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
            let scoped = crate::allocator::ScopedAllocator::new(Env::current());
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
}
