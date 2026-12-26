//! The query graph: a join region's relations, and the joins between them as
//! edges.

use crate::allocator::AllocError;
use crate::containers::{BitSlice, SmallVec, Word};
use crate::plan_env::QueryPlanEnv;

/// The most relations, edges or equivalence sets a graph holds.
pub(super) const LIST_MAX: usize = 1 << 24;

/// The most words a `RelationSet` grows to, enough for `LIST_MAX` relations.
const WORDS_MAX: usize = LIST_MAX / 64;

/// A set of relations, by index. The first 64 relations take one word,
/// and the set grows a word at a time past them.
pub struct RelationSet<'p> {
    /// Relations 0 to 63.
    first: u64,
    /// Relations 64 and up, 64 to a word. Words past the end are empty.
    rest: Option<&'p mut SmallVec<u64>>,
}

impl<'p> RelationSet<'p> {
    /// An empty set. It allocates nothing until it holds a relation past 63.
    pub fn new() -> RelationSet<'p> {
        RelationSet { first: 0, rest: None }
    }

    /// Word `i`, which holds relations `64 * i` to `64 * i + 63`.
    #[inline]
    pub fn word(&self, i: usize) -> u64 {
        match i {
            0 => self.first,
            _ => self.rest.as_deref().and_then(|rest| rest.get(i - 1).copied()).unwrap_or(0),
        }
    }

    /// How many words it has. All words past these are empty.
    #[inline]
    pub fn words(&self) -> usize {
        1 + self.rest.as_deref().map_or(0, |rest| rest.len())
    }

    pub fn insert(
        &mut self,
        plan_env: &'p QueryPlanEnv<'_>,
        relation: u32,
    ) -> Result<(), AllocError> {
        let word = relation as usize / 64;
        if word == 0 {
            self.first = self.first.or(relation as usize, true);
            return Ok(());
        }
        let rest = match &mut self.rest {
            Some(rest) => rest,
            None => self.rest.insert(SmallVec::new_in(plan_env, WORDS_MAX)?),
        };
        if word > rest.len() {
            rest.extend_zeroed(word - rest.len())?;
        }
        let bits = at_mut!(rest, word - 1);
        *bits = bits.or(relation as usize % 64, true);
        Ok(())
    }

    /// Whether it has any relation of `set`, given as words, and whether all
    /// its relations are in `set`.
    pub fn meets(&self, set: &[u64]) -> (bool, bool) {
        let (mut some, mut all) = (false, true);
        for (i, set) in set.iter().enumerate() {
            let word = self.word(i);
            some |= word & set != 0;
            all &= word & !set == 0;
        }
        (some, all)
    }
}

impl PartialEq for RelationSet<'_> {
    fn eq(&self, other: &RelationSet<'_>) -> bool {
        (0..self.words().max(other.words())).all(|i| self.word(i) == other.word(i))
    }
}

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

/// A join between two sets of relations. It's an edge of the graph, or a
/// hyperedge if either side has more than one relation.
pub struct JoinEdge<'p> {
    /// The relations that must be on one side of a join for this edge to
    /// apply there: the relations its condition reads.
    pub left: RelationSet<'p>,
    /// The same for the other side.
    pub right: RelationSet<'p>,
    /// The equivalence set it joins on, by index.
    pub equivalence: u32,
}

/// Sets node `slot`'s relations in `sets`, `words` words a node, to those
/// of nodes `left` and `right`.
#[inline(never)]
pub(super) fn union(sets: &mut [u64], words: usize, slot: u32, [left, right]: [u32; 2]) {
    let (left, right, slot) =
        (left as usize * words, right as usize * words, slot as usize * words);
    for i in 0..words {
        let word = *at!(sets, left + i) | *at!(sets, right + i);
        *at_mut!(sets, slot + i) = word;
    }
}

/// What a planner keeps of an edge to tell quickly which sets hold its sides.
#[derive(Clone, Copy)]
pub(super) struct Sides {
    /// The first relation of its left side, then of its right.
    pub(super) first: [u32; 2],
    /// Whether its left side, then its right, has more than one relation.
    pub(super) more: [bool; 2],
}

impl Sides {
    #[inline(never)]
    pub(super) fn of(edge: &JoinEdge<'_>) -> Sides {
        let mut sides = Sides { first: [u32::MAX; 2], more: [false; 2] };
        for (i, side) in [&edge.left, &edge.right].into_iter().enumerate() {
            let mut count = 0;
            for w in (0..side.words()).rev() {
                let word = side.word(w);
                if word != 0 {
                    #[expect(clippy::cast_possible_truncation, reason = "at most `LIST_MAX`")]
                    let relation = w as u32 * 64 + word.trailing_zeros();
                    *at_mut!(sides.first, i) = relation;
                }
                count += word.count_ones();
            }
            *at_mut!(sides.more, i) = count > 1;
        }
        sides
    }

    /// Whether side `right` of `edge`, whose sides these are, has any
    /// relation of `set`, and whether all its relations are in `set`. A side
    /// of one relation is answered from that relation alone.
    pub(super) fn meets(self, edge: &JoinEdge<'_>, right: usize, set: &[u64]) -> (bool, bool) {
        if *at!(self.more, right) {
            return if right == 0 { &edge.left } else { &edge.right }.meets(set);
        }
        let relation = *at!(self.first, right) as usize;
        let has = BitSlice::of(set).get(relation);
        (has, has)
    }
}

/// The relations of a join region and the joins between them.
pub struct QueryGraph<'p> {
    /// The relations, by index.
    pub relations: &'p mut SmallVec<Relation>,
    /// The joins between them.
    pub edges: &'p mut SmallVec<JoinEdge<'p>>,
    /// The equivalence sets the joins join on, by index.
    pub equivalences: &'p mut SmallVec<EquivalenceSet>,
}

impl<'p> QueryGraph<'p> {
    /// An empty graph.
    pub fn new(plan_env: &'p QueryPlanEnv<'_>) -> Result<QueryGraph<'p>, AllocError> {
        Ok(QueryGraph {
            relations: SmallVec::new_in(plan_env, LIST_MAX)?,
            edges: SmallVec::new_in(plan_env, LIST_MAX)?,
            equivalences: SmallVec::new_in(plan_env, LIST_MAX)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Env;

    fn set<'p>(plan_env: &'p QueryPlanEnv<'_>, relations: &[u32]) -> RelationSet<'p> {
        let mut set = RelationSet::new();
        for &relation in relations {
            set.insert(plan_env, relation).unwrap();
        }
        set
    }

    #[test]
    fn sets_grow_past_a_word() {
        let plan_env = QueryPlanEnv::new(Env::current());
        let a = set(&plan_env, &[1, 70, 200]);
        assert_eq!((a.words(), a.word(1), a.word(2)), (4, 1 << 6, 0));
        let b = set(&plan_env, &[1, 70]);
        assert!(b.meets(&[2, 0]) == (true, false) && b.meets(&[2, 1 << 6]) == (true, true));
        assert!(
            set(&plan_env, &[3]) == set(&plan_env, &[3])
                && set(&plan_env, &[3]) != set(&plan_env, &[3, 64])
        );
    }
}
