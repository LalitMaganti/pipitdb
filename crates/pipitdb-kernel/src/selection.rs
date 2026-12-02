//! `Selection`: which rows of a batch are kept.

#![allow(unsafe_code)]

use core::mem::MaybeUninit;

use crate::containers::BitSlice;
use crate::eight::Halves;
use crate::row_batch::BATCH_ROWS_MAX;

/// For each 4 bits, the rows of four they keep, for the first four of
/// eight, then for the last, and how many. One table, so a loop holds one
/// address for both.
struct Positions {
    /// The positions of those set, from the lowest, then zeros, each in 16
    /// bits; for the last four, 4 more. Adding the eight's first row to each
    /// lane at once gives the rows.
    rows: [u64; 32],
    /// How many are set: a load, where `count_ones` can cost an instruction
    /// more to break a dependency.
    counts: [u8; 32],
}

static POSITIONS: Positions = positions();

const fn positions() -> Positions {
    let mut table = Positions { rows: [0; 32], counts: [0; 32] };
    let mut bits = 0;
    while bits < 16 {
        let (mut bit, mut set) = (0, 0_u8);
        while bit < 4 {
            if bits >> bit & 1 == 1 {
                table.rows[bits] |= bit << (16 * set);
                set += 1;
            }
            bit += 1;
        }
        table.rows[16 + bits] = table.rows[bits] + 0x0004_0004_0004_0004;
        table.counts[bits] = set;
        table.counts[16 + bits] = set;
        bits += 1;
    }
    table
}

/// The rows a batch keeps: the first of them, or a selection of them by
/// index. Filters narrow it in place, so a batch's columns are never copied.
pub struct Selection {
    /// How many rows are kept.
    len: u32,
    /// Whether the rows kept are the first `len`, so need no indices.
    prefix: bool,
    /// How many rows the batch has: every kept row is below it.
    rows: u32,
    /// Unless `prefix`, the first `len` are the kept rows, in increasing
    /// order; only those are written. Kept whatever the state, so narrowing
    /// never sets it up again.
    indices: [MaybeUninit<u16>; BATCH_ROWS_MAX as usize],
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
        check!(rows <= BATCH_ROWS_MAX);
        Selection {
            len: rows,
            prefix: true,
            rows,
            indices: [MaybeUninit::uninit(); BATCH_ROWS_MAX as usize],
        }
    }

    pub fn kept(&self) -> Kept<'_> {
        match (self.len, self.prefix) {
            (0, _) => Kept::None,
            (_, true) => Kept::Prefix,
            (len, false) => {
                let indices = at!(self.indices, ..len as usize);
                // SAFETY: unless `prefix`, the first `len` indices were written.
                Kept::Select(unsafe { &*(core::ptr::from_ref(indices) as *const [u16]) })
            }
        }
    }

    /// How many rows the batch has. Every kept row is below it, so a filter
    /// can check its column covers them once, rather than each row.
    pub fn rows(&self) -> u32 {
        self.rows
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
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub fn retain(&mut self, mut keep: impl FnMut(u16) -> bool) {
        let len = self.len as usize;
        check!(len <= self.indices.len());
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let prefix = self.prefix;
        let mut kept = 0;
        // `kept` never passes `i`, which is below `len`, so every index is in
        // bounds, and unless `prefix` the first `len` were written.
        for i in 0..len {
            // SAFETY: see above.
            let row = if prefix { i as u16 } else { unsafe { indices.add(i).read() } };
            // SAFETY: see above.
            unsafe { indices.add(kept).write(row) };
            kept += usize::from(keep(row));
        }
        // A prefix all of whose rows are kept stays one, which needs no indices.
        self.prefix &= kept == self.len as usize;
        self.len = kept as u32;
    }

    /// As `retain`, giving `keep` each row's value of `cells`: checked once
    /// to cover every row, so each row's read needn't be.
    #[inline]
    pub fn retain_cells<T: Copy>(&mut self, cells: &[T], mut keep: impl FnMut(T) -> bool) {
        check!(cells.len() >= self.rows() as usize);
        // SAFETY: every row kept is below `rows()`, which `cells` covers.
        self.retain(|row| keep(unsafe { *cells.get_unchecked(usize::from(row)) }));
    }

    /// As `retain`, giving `keep` each row's bit of `bits` from bit
    /// `start`: checked once to cover every row, so each row's read
    /// needn't be.
    #[inline]
    pub fn retain_bits(&mut self, bits: &[u8], start: u32, mut keep: impl FnMut(bool) -> bool) {
        check!(bits.len() * 8 >= (start + self.rows()) as usize);
        let bits = BitSlice::of(bits);
        // SAFETY: every row kept is below `rows()`, whose bits `bits` covers.
        self.retain(|row| keep(unsafe { bits.get_unchecked((start + u32::from(row)) as usize) }));
    }

    /// Keeps the rows whose bit of `bits` is set at their value of
    /// `cells`: checked once that `cells` covers every row and that `bits`
    /// covers every value, so each row's reads needn't be.
    #[inline]
    pub fn retain_bits_at(&mut self, cells: &[u32], bits: &[u64]) {
        let cells = at!(cells, ..self.rows() as usize);
        let max = cells.iter().fold(0, |max, &cell| max.max(cell));
        check!(cells.is_empty() || (max as usize) < bits.len() * 64);
        let bits = BitSlice::of(bits);
        // SAFETY: every row kept is below `rows()`, which `cells` covers, and
        // every value of `cells` has a bit, checked above.
        self.retain(|row| unsafe {
            bits.get_unchecked(*cells.get_unchecked(usize::from(row)) as usize)
        });
    }

    /// Whether the rows kept are the first `len()`, as before any filter.
    pub fn is_prefix(&self) -> bool {
        self.prefix
    }

    /// As `retain`, for a prefix: `eights` says which rows of each eight to
    /// keep, as `Halves`, for every whole eight, and `one(row)` whether to
    /// keep each row after the last eight. Each eight's kept rows are written
    /// together, at a cost that doesn't depend on how many are kept.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    #[expect(clippy::inline_always, reason = "its loop compiles 12% better in its caller")]
    #[inline(always)]
    pub fn keep_prefix(
        &mut self,
        eights: impl IntoIterator<Item = Halves>,
        one: impl Fn(usize) -> bool,
    ) {
        check!(self.prefix);
        let len = self.len as usize;
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let mut kept = 0;
        let full = len - len % 8;
        let mut done = 0;
        for (eight, (low, high)) in (0..full / 8).zip(eights) {
            let at = eight * 8;
            // The eight's first row in each 16-bit lane: rows are below 2^11
            // and positions below 8, so no lane carries into the next.
            let first = at as u64 * 0x0001_0001_0001_0001;
            let mut write = |half: usize, bits: u8| {
                let entry = half + usize::from(bits);
                let rows = at!(POSITIONS.rows, entry) + first;
                // SAFETY: `kept` is at most `at`, or `at + 4` for the last
                // four, so the four are below `at + 8`, at most `len`.
                unsafe { indices.add(kept).cast::<u64>().write_unaligned(rows.to_le()) };
                kept += usize::from(*at!(POSITIONS.counts, entry));
            };
            write(0, low);
            write(16, high);
            done += 1;
        }
        check!(done == full / 8);
        for row in full..len {
            // SAFETY: as above.
            unsafe { indices.add(kept).write(row as u16) };
            kept += usize::from(one(row));
        }
        self.prefix = kept == len;
        self.len = kept as u32;
    }

    /// As `retain`, for a prefix: keeps the rows whose bits in `marked` are
    /// set, finding each from the last, so at a cost of the words and the
    /// rows kept.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub fn keep_marked(&mut self, marked: &[u64]) {
        check!(self.prefix && marked.len() * 64 >= self.len as usize);
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let mut kept = 0;
        for (i, &word) in marked.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let row = i * 64 + word.trailing_zeros() as usize;
                if row >= self.len as usize {
                    break;
                }
                // SAFETY: rows are kept in order, each at most `row`, below
                // `len`, so `kept` is below `len` too.
                unsafe { indices.add(kept).write(row as u16) };
                kept += 1;
                word &= word - 1;
            }
        }
        self.prefix = kept == self.len as usize;
        self.len = kept as u32;
    }

    /// Drops the rows `removed` keeps, which must be among these.
    pub fn subtract(&mut self, removed: &Selection) {
        check!(removed.rows == self.rows);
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
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub fn keep_range(&mut self, first: u32, count: u32) {
        check!(first + count <= self.len);
        if first != 0 {
            let indices = self.indices.as_mut_ptr().cast::<u16>();
            for i in 0..count as usize {
                let at = first as usize + i;
                // SAFETY: `at` and `i` are below `len`, checked above, and unless
                // `prefix` the first `len` indices were written. Each is written
                // at or before where it's read.
                unsafe {
                    let row = if self.prefix { at as u16 } else { indices.add(at).read() };
                    indices.add(i).write(row);
                }
            }
            self.prefix = false;
        }
        self.len = count;
    }

    /// Adds the rows `added` keeps, which may be among these too.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "at most `BATCH_ROWS_MAX` rows"
    )]
    pub fn union(&mut self, added: &Selection) {
        check!(added.rows == self.rows);
        let (mine, theirs) = (self.len as usize, added.len as usize);
        if mine == 0 {
            return self.clone_from(added);
        }
        if self.prefix && added.prefix {
            self.len = self.len.max(added.len);
            return;
        }
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let added_at = added.indices.as_ptr().cast::<u16>();
        // The `i`th row of each, a prefix's its position, or -1 before the first.
        let (my_prefix, their_prefix) = (self.prefix, added.prefix);
        let at = |indices: *const u16, prefix: bool, i: usize| match i.checked_sub(1) {
            None => -1,
            Some(i) if prefix => i as i32,
            // SAFETY: `i` is below the selection's `len`, and unless a
            // prefix, its first `len` indices were written.
            Some(i) => i32::from(unsafe { indices.add(i).read() }),
        };
        let mine_at = |i| at(indices, my_prefix, i);
        let theirs_at = |j| at(added_at, their_prefix, j);
        let (mut i, mut j, mut shared) = (mine, theirs, 0);
        while i > 0 && j > 0 {
            let (a, b) = (mine_at(i), theirs_at(j));
            shared += usize::from(a == b);
            i -= usize::from(a >= b);
            j -= usize::from(b >= a);
        }
        let total = mine + theirs - shared;
        check!(total <= self.rows as usize);
        // From the back, so no index is overwritten before it's read.
        let (mut i, mut j) = (mine, theirs);
        for out in (0..total).rev() {
            let (a, b) = (mine_at(i), theirs_at(j));
            let row = a.max(b);
            i -= usize::from(a == row);
            j -= usize::from(b == row);
            // SAFETY: `out` is below `total`, within the indices, and `row` is
            // one of theirs, so not -1.
            unsafe { indices.add(out).write(row as u16) };
        }
        self.prefix = false;
        self.len = total as u32;
    }

    /// Back to all of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        check!(rows <= BATCH_ROWS_MAX);
        self.len = rows;
        self.prefix = true;
        self.rows = rows;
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
        self.rows = other.rows;
        if !other.prefix {
            let len = other.len as usize;
            at_mut!(self.indices, ..len).copy_from_slice(at!(other.indices, ..len));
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
