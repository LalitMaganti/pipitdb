//! The query graph: a join region's relations, and the joins between them as
//! edges.

use crate::allocator::AllocError;
use crate::containers::SmallVec;
use crate::scoped_allocator::ScopedAllocator;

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
