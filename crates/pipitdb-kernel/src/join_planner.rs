//! The join planner: it chooses the order a join region's relations are
//! joined in. `docs/join-planner.md` describes its stages.

mod estimate;
mod exact;
mod graph;
mod greedy;
#[cfg(test)]
mod harness;
mod region;
#[cfg(test)]
mod report;
mod tree;
mod windows;

pub use estimate::Estimator;
pub use graph::{EquivalenceSet, JoinEdge, QueryGraph, Relation};
pub(crate) use region::plan_regions;
pub use tree::{JoinNode, JoinTree};

use crate::error::Error;
use crate::scoped_allocator::ScopedAllocator;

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
