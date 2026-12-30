//! `Selection`: which rows of a batch are kept.

use crate::containers::RowIndices;
use crate::simd::Halves;

/// The rows a batch keeps: the first of them, or a selection of them by
/// index. Filters narrow it in place, so a batch's columns are never copied.
pub struct Selection {
    /// How many rows are kept.
    len: u32,
    /// Whether the rows kept are the first `len`, so need no indices.
    prefix: bool,
    /// Unless `prefix`, the kept rows, `len` of them, in increasing order.
    /// Each is below the batch's row count, its bound. Kept whatever the
    /// state, so narrowing never sets it up again.
    indices: RowIndices,
}

/// What a `Selection` keeps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kept<'a> {
    /// The first `len()` rows.
    Prefix,
    /// No rows.
    None,
    /// These rows, in increasing order.
    Select(&'a [u16]),
}

impl Kept<'_> {
    /// The `i`th row kept.
    pub fn row(self, i: u32) -> u32 {
        match self {
            Kept::Select(rows) => u32::from(*at!(rows, i as usize)),
            Kept::Prefix | Kept::None => i,
        }
    }
}

impl Selection {
    /// All of `rows` rows.
    pub fn all(rows: u32) -> Selection {
        Selection { len: rows, prefix: true, indices: RowIndices::new(rows) }
    }

    pub fn kept(&self) -> Kept<'_> {
        match (self.len, self.prefix) {
            (0, _) => Kept::None,
            (_, true) => Kept::Prefix,
            (_, false) => Kept::Select(self.indices.as_slice()),
        }
    }

    /// The kept rows by index, or none if they're a prefix, as
    /// `GroupTable::find_or_create` takes them.
    pub fn indices(&self) -> &[u16] {
        match self.kept() {
            Kept::Select(rows) => rows,
            Kept::Prefix | Kept::None => &[],
        }
    }

    /// How many rows the batch has. Every kept row is below it, so a filter
    /// can check its column covers them once, rather than each row.
    pub fn rows(&self) -> u32 {
        self.indices.bound()
    }

    /// The rows kept, as indices below `rows()`: the selection's, or for a
    /// prefix, `every`, written with them.
    pub(crate) fn kept_rows<'a>(&'a self, every: &'a mut RowIndices) -> &'a RowIndices {
        if self.prefix {
            every.write_first(self.rows(), self.len);
            every
        } else {
            &self.indices
        }
    }

    /// How many rows are kept.
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps the rows `keep` says to, in order, writing over the indices as it
    /// goes: it never writes past where it has read.
    pub fn retain(&mut self, keep: impl FnMut(u16) -> bool) {
        let kept = self.indices.retain(self.prefix, self.len, keep);
        self.narrowed(kept);
    }

    /// As `retain`, giving `keep` each row's value of `cells`: checked once
    /// to cover every row, so each row's read needn't be.
    #[inline]
    pub(crate) fn retain_cells<T: Copy>(&mut self, cells: &[T], keep: impl FnMut(T) -> bool) {
        let kept = self.indices.retain_cells(self.prefix, self.len, cells, keep);
        self.narrowed(kept);
    }

    /// As `retain`, giving `keep` each row's bit of `bits` from bit
    /// `start`: checked once to cover every row, so each row's read
    /// needn't be.
    #[inline]
    pub(crate) fn retain_bits(&mut self, bits: &[u8], start: u32, keep: impl FnMut(bool) -> bool) {
        let kept = self.indices.retain_bits(self.prefix, self.len, (bits, start), keep);
        self.narrowed(kept);
    }

    /// Keeps the rows whose bit of `bits` is set at their value of
    /// `cells`: checked once that `cells` covers every row and that `bits`
    /// covers every value, so each row's reads needn't be.
    #[inline]
    pub(crate) fn retain_bits_at(&mut self, cells: &[u32], bits: &[u64]) {
        let kept = self.indices.retain_bits_at(self.prefix, self.len, cells, bits);
        self.narrowed(kept);
    }

    /// Whether the rows kept are the first `len()`, as before any filter.
    pub(crate) fn is_prefix(&self) -> bool {
        self.prefix
    }

    /// As `retain`, for a prefix: `eights` says which rows of each eight to
    /// keep, as `Halves`, for every whole eight, and `one(row)` whether to
    /// keep each row after the last eight. Each eight's kept rows are written
    /// together, at a cost that doesn't depend on how many are kept.
    #[expect(clippy::inline_always, reason = "its loop compiles 12% better in its caller")]
    #[inline(always)]
    pub(crate) fn keep_prefix(
        &mut self,
        eights: impl IntoIterator<Item = Halves>,
        one: impl Fn(usize) -> bool,
    ) {
        check!(self.prefix);
        let kept = self.indices.keep_eights(self.len, eights, one);
        self.narrowed(kept);
    }

    /// As `retain`, for a prefix: keeps the rows whose bits in `marked` are
    /// set, finding each from the last, so at a cost of the words and the
    /// rows kept.
    pub fn keep_marked(&mut self, marked: &[u8]) {
        check!(self.prefix && marked.len() / 8 * 64 >= self.len as usize);
        let kept = self.indices.keep_marked(self.len, marked);
        self.narrowed(kept);
    }

    /// Drops the rows `removed` keeps, which must be among these.
    pub(crate) fn subtract(&mut self, removed: &Selection) {
        check!(removed.rows() == self.rows());
        match removed.kept() {
            Kept::None => {}
            // A prefix among these can only be all of them.
            Kept::Prefix => {
                check!(removed.len == self.len);
                self.len = 0;
            }
            Kept::Select(removed) => {
                // Both are in increasing order, so one pass over each.
                let mut next = 0;
                self.retain(|row| {
                    while next < removed.len() && *at!(removed, next) < row {
                        next += 1;
                    }
                    removed.get(next) != Some(&row)
                });
            }
        }
    }

    /// Keeps `count` of the rows kept, from the `first`.
    pub(crate) fn keep_range(&mut self, first: u32, count: u32) {
        check!(first + count <= self.len);
        if first != 0 {
            self.indices.keep_range(self.prefix, first, count);
            self.prefix = false;
        } else {
            self.indices.truncate(count);
        }
        self.len = count;
    }

    /// Adds the rows `added` keeps, which may be among these too.
    pub fn union(&mut self, added: &Selection) {
        check!(added.rows() == self.rows());
        if self.len == 0 {
            return self.clone_from(added);
        }
        if self.prefix && added.prefix {
            self.len = self.len.max(added.len);
            return;
        }
        let mine = (self.len, self.prefix);
        self.len = self.indices.union(mine, &added.indices, (added.len, added.prefix));
        self.prefix = false;
    }

    /// Back to all of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        self.indices.reset(rows);
        self.len = rows;
        self.prefix = true;
    }

    /// Keeps the first `kept` of the rows, just written: a prefix all of
    /// whose rows are kept stays one, which needs no indices.
    fn narrowed(&mut self, kept: u32) {
        self.prefix &= kept == self.len;
        self.len = kept;
    }
}

impl Clone for Selection {
    fn clone(&self) -> Selection {
        let mut selection = Selection::all(0);
        selection.clone_from(self);
        selection
    }

    /// Copies only the indices in use: none, for a prefix.
    fn clone_from(&mut self, other: &Selection) {
        self.len = other.len;
        self.prefix = other.prefix;
        if other.prefix {
            self.indices.reset(other.rows());
        } else {
            self.indices.copy_from(&other.indices);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(selection: &Selection) -> alloc::vec::Vec<u16> {
        match selection.kept() {
            Kept::Prefix => (0..u16::try_from(selection.len()).unwrap()).collect(),
            Kept::None => alloc::vec::Vec::new(),
            Kept::Select(rows) => rows.to_vec(),
        }
    }

    #[test]
    fn subtracts_and_unites() {
        let mut odd = Selection::all(10);
        odd.retain(|row| row % 2 == 1);
        let mut low = odd.clone();
        low.retain(|row| row < 5);

        let mut high = odd.clone();
        high.subtract(&low);
        assert_eq!(rows(&high), [5, 7, 9]);
        high.union(&low);
        assert_eq!(rows(&high), [1, 3, 5, 7, 9]);

        let mut everything = Selection::all(10);
        everything.subtract(&odd);
        assert_eq!(rows(&everything), [0, 2, 4, 6, 8]);
        everything.union(&odd);
        assert_eq!(rows(&everything), (0..10).collect::<alloc::vec::Vec<_>>());
    }

    #[test]
    fn unites_rows_kept_by_both() {
        let mut odd = Selection::all(10);
        odd.retain(|row| row % 2 == 1);
        let mut threes = Selection::all(10);
        threes.retain(|row| row % 3 == 0);
        threes.union(&odd);
        assert_eq!(rows(&threes), [0, 1, 3, 5, 6, 7, 9]);
        // A prefix's rows are its first.
        let mut first = Selection::all(10);
        first.keep_range(0, 4);
        first.union(&threes);
        assert_eq!(rows(&first), [0, 1, 2, 3, 5, 6, 7, 9]);
    }

    #[test]
    fn keeps_prefixes_shorter_than_the_batch() {
        let prefix = |len| {
            let mut selection = Selection::all(10);
            selection.len = len;
            selection
        };
        let mut odd = prefix(4);
        odd.retain(|row| row % 2 == 1);
        assert_eq!(rows(&odd), [1, 3]);
        let mut kept = prefix(4);
        let mut dropped = prefix(4);
        kept.retain(|row| row > 9);
        dropped.subtract(&kept);
        assert_eq!((kept.kept(), dropped.kept(), dropped.len()), (Kept::None, Kept::Prefix, 4));
        kept.union(&dropped);
        assert_eq!((kept.kept(), kept.len()), (Kept::Prefix, 4));
        kept.subtract(&dropped);
        assert_eq!(kept.kept(), Kept::None);
    }

    #[test]
    fn keeps_a_range() {
        let mut first = Selection::all(10);
        first.keep_range(0, 3);
        assert_eq!((first.kept(), first.len()), (Kept::Prefix, 3));
        first.keep_range(1, 2);
        assert_eq!(rows(&first), [1, 2]);
        let mut even = Selection::all(10);
        even.retain(|row| row % 2 == 0);
        even.keep_range(2, 2);
        assert_eq!(rows(&even), [4, 6]);
    }

    #[test]
    fn narrows_in_place() {
        let mut selection = Selection::all(10);
        assert_eq!((selection.len(), selection.kept()), (10, Kept::Prefix));
        selection.retain(|_| true);
        assert_eq!(selection.kept(), Kept::Prefix);
        selection.retain(|row| row % 2 == 0);
        assert_eq!(selection.kept(), Kept::Select(&[0, 2, 4, 6, 8]));
        selection.retain(|row| row > 3);
        assert_eq!(selection.kept(), Kept::Select(&[4, 6, 8]));
        selection.retain(|_| false);
        assert_eq!((selection.len(), selection.kept()), (0, Kept::None));
    }
}
