//! `RowIndices`: rows of a batch by index, written and narrowed in place.
//! It knows how many are written and keeps each below a bound, so
//! they index a column that covers the bound without checking each: the
//! memory core under `Selection`.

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

/// Up to a batch of row indices, each below `bound`.
pub(crate) struct RowIndices {
    /// How many indices there are, from the first, all written.
    len: u32,
    /// Every index written is below it.
    bound: u32,
    /// The indices.
    indices: [MaybeUninit<u16>; BATCH_ROWS_MAX as usize],
}

impl RowIndices {
    /// None written, each to be below `bound`.
    pub(crate) fn new(bound: u32) -> RowIndices {
        check!(bound <= BATCH_ROWS_MAX);
        let indices = [MaybeUninit::uninit(); BATCH_ROWS_MAX as usize];
        RowIndices { len: 0, bound, indices }
    }

    /// Back to none, each to be below `bound`.
    pub(crate) fn reset(&mut self, bound: u32) {
        check!(bound <= BATCH_ROWS_MAX);
        self.len = 0;
        self.bound = bound;
    }

    /// What every index is below: at most a batch, as only `new` and
    /// `reset`, which check it, and `copy_from` set it.
    pub(crate) fn bound(&self) -> u32 {
        // SAFETY: as above.
        unsafe { core::hint::assert_unchecked(self.bound <= BATCH_ROWS_MAX) };
        self.bound
    }

    /// The indices.
    pub(crate) fn as_slice(&self) -> &[u16] {
        // SAFETY: `len` is at most the indices' length, and the first `len`
        // are written: each change to it keeps both.
        unsafe { core::slice::from_raw_parts(self.indices.as_ptr().cast(), self.len as usize) }
    }

    /// Keeps the first `len` indices.
    pub(crate) fn truncate(&mut self, len: u32) {
        self.len = self.len.min(len);
    }

    /// Keeps, in order, the rows `keep` says to of the first `len`, which
    /// are the rows `0..len` if `prefix`, else the first `len` indices;
    /// they become the indices, and returns how many.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    #[inline]
    pub(crate) fn retain(
        &mut self,
        prefix: bool,
        len: u32,
        mut keep: impl FnMut(u16) -> bool,
    ) -> u32 {
        check!(len <= if prefix { self.bound() } else { self.len() });
        let len = len as usize;
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let mut kept = 0;
        // `kept` never passes `i`, which is below `len`, at most a batch, so
        // every index is in bounds; unless `prefix` the first `len` are
        // written, and each row is below `bound`.
        for i in 0..len {
            // SAFETY: see above.
            let row = if prefix { i as u16 } else { unsafe { indices.add(i).read() } };
            // SAFETY: see above.
            unsafe { indices.add(kept).write(row) };
            kept += usize::from(keep(row));
        }
        // SAFETY: each row kept was written, from the first, and at most
        // one row was kept for each read, below `len`.
        unsafe { self.kept(kept) };
        kept as u32
    }

    /// As `retain`, giving `keep` each row's value of `cells`, which must
    /// cover `bound`, read without checking each row.
    #[inline]
    pub(crate) fn retain_cells<T: Copy>(
        &mut self,
        prefix: bool,
        len: u32,
        cells: &[T],
        mut keep: impl FnMut(T) -> bool,
    ) -> u32 {
        check!(cells.len() >= self.bound() as usize);
        // SAFETY: every row is below `bound`, which `cells` covers.
        self.retain(prefix, len, |row| keep(unsafe { *cells.get_unchecked(usize::from(row)) }))
    }

    /// As `retain`, keeping the rows whose bit of `bits` is set at their
    /// value of `cells`, which must cover `bound`, and each of whose values
    /// below `bound` must have a bit: read without checking each row.
    #[inline]
    pub(crate) fn retain_bits_at(
        &mut self,
        prefix: bool,
        len: u32,
        cells: &[u32],
        bits: &[u64],
    ) -> u32 {
        let cells = at!(cells, ..self.bound() as usize);
        let max = cells.iter().fold(0, |max, &cell| max.max(cell));
        check!(cells.is_empty() || (max as usize) < bits.len() * 64);
        let bits = BitSlice::of(bits);
        self.retain(prefix, len, |row| {
            // SAFETY: every row is below `bound`, which `cells` covers, and
            // every value of `cells` has a bit, checked above.
            unsafe { bits.get_unchecked(*cells.get_unchecked(usize::from(row)) as usize) }
        })
    }

    /// As `retain`, giving `keep` each row's bit of `bits` from bit
    /// `start`, which must cover `bound`, read without checking each row.
    #[inline]
    pub(crate) fn retain_bits(
        &mut self,
        prefix: bool,
        len: u32,
        (bits, start): (&[u8], u32),
        mut keep: impl FnMut(bool) -> bool,
    ) -> u32 {
        check!(bits.len() * 8 >= (start + self.bound()) as usize);
        let bits = BitSlice::of(bits);
        self.retain(prefix, len, |row| {
            // SAFETY: every row is below `bound`, whose bits `bits` covers.
            keep(unsafe { bits.get_unchecked((start + u32::from(row)) as usize) })
        })
    }

    /// Keeps of the rows `0..len` those `eights` says to of each whole
    /// eight, as `Halves`, and those `one(row)` says to after the last
    /// eight; writes them from the first, and returns how many. Each eight's
    /// rows are written together, at a cost that doesn't depend on how many
    /// are kept.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    #[expect(clippy::inline_always, reason = "its loop compiles 12% better in its caller")]
    #[inline(always)]
    pub(crate) fn keep_eights(
        &mut self,
        len: u32,
        eights: impl IntoIterator<Item = Halves>,
        one: impl Fn(usize) -> bool,
    ) -> u32 {
        check!(len <= self.bound());
        let len = len as usize;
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
                // four, so the four are below `at + 8`, at most `len`, and
                // each row is below `at + 8`, so below `bound`.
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
        // SAFETY: each row kept was written, from the first, and at most
        // one row was kept for each read, below `len`.
        unsafe { self.kept(kept) };
        kept as u32
    }

    /// Keeps the rows below `len` whose bits in `marked` are set, finding
    /// each from the last; writes them from the first, and returns how
    /// many.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub(crate) fn keep_marked(&mut self, len: u32, marked: &[u64]) -> u32 {
        check!(len <= self.bound());
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let mut kept = 0;
        for (i, &word) in marked.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let row = i * 64 + word.trailing_zeros() as usize;
                if row >= len as usize {
                    break;
                }
                // SAFETY: rows are kept in order, each at most `row`, below
                // `len`, so `kept` is below `len` too, and the row below
                // `bound`.
                unsafe { indices.add(kept).write(row as u16) };
                kept += 1;
                word &= word - 1;
            }
        }
        // SAFETY: each row kept was written, from the first, and at most
        // one row was kept for each read, below `len`.
        unsafe { self.kept(kept) };
        kept as u32
    }

    /// Keeps `count` of the rows, from the `first`: the rows from `first` if
    /// `prefix`, else the indices from the `first`. Writes them from the
    /// first.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub(crate) fn keep_range(&mut self, prefix: bool, first: u32, count: u32) {
        check!(first + count <= if prefix { self.bound() } else { self.len() });
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        for i in 0..count as usize {
            let at = first as usize + i;
            // SAFETY: `at` and `i` are below the checked end, within the
            // indices, and unless `prefix` written. Each is written at or
            // before where it's read, and each row is below `bound`.
            unsafe {
                let row = if prefix { at as u16 } else { indices.add(at).read() };
                indices.add(i).write(row);
            }
        }
        // SAFETY: the first `count` were just written.
        unsafe { self.kept(count as usize) };
    }

    /// Writes from the first the rows of both these, `mine` of them, and
    /// `added`'s, `theirs`: each the rows `0..len` if a prefix, else the
    /// first `len` indices. Both are in increasing order, and so is what's
    /// written; returns how many.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "at most `BATCH_ROWS_MAX` rows"
    )]
    pub(crate) fn union(
        &mut self,
        (mine, my_prefix): (u32, bool),
        added: &RowIndices,
        (theirs, their_prefix): (u32, bool),
    ) -> u32 {
        check!(added.bound == self.bound);
        check!(mine <= if my_prefix { self.bound() } else { self.len() });
        check!(theirs <= if their_prefix { added.bound() } else { added.len() });
        let (mine, theirs) = (mine as usize, theirs as usize);
        let indices = self.indices.as_mut_ptr().cast::<u16>();
        let added_at = added.indices.as_ptr().cast::<u16>();
        // The `i`th row of each, a prefix's its position, or -1 before the first.
        let at = |indices: *const u16, prefix: bool, i: usize| match i.checked_sub(1) {
            None => -1,
            Some(i) if prefix => i as i32,
            // SAFETY: `i` is below the `len` checked above, and unless a
            // prefix, the first `len` indices were written.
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
        check!(total <= self.bound() as usize);
        // From the back, so no index is overwritten before it's read.
        let (mut i, mut j) = (mine, theirs);
        for out in (0..total).rev() {
            let (a, b) = (mine_at(i), theirs_at(j));
            let row = a.max(b);
            i -= usize::from(a == row);
            j -= usize::from(b == row);
            // SAFETY: `out` is below `total`, within the indices, and `row` is
            // one of either's, so not -1, and below `bound`.
            unsafe { indices.add(out).write(row as u16) };
        }
        // SAFETY: the first `total` were just written, below `bound`.
        unsafe { self.kept(total) };
        total as u32
    }

    /// Becomes the rows `0..len`, each below `bound`.
    #[expect(clippy::cast_possible_truncation, reason = "rows are below `BATCH_ROWS_MAX`")]
    pub(crate) fn write_first(&mut self, bound: u32, len: u32) {
        check!(len <= bound);
        self.reset(bound);
        let len = len as usize;
        for (row, slot) in at_mut!(self.indices, ..len).iter_mut().enumerate() {
            slot.write(row as u16);
        }
        // SAFETY: the first `len` were just written, each below `len`, at
        // most `bound`.
        unsafe { self.kept(len) };
    }

    /// Each index, and its value of `cells`, which must cover `bound`, read
    /// without checking each.
    #[inline]
    pub(crate) fn cells<'a, T: Copy>(
        &'a self,
        cells: &'a [T],
    ) -> impl Iterator<Item = (u16, T)> + use<'a, T> {
        check!(cells.len() >= self.bound() as usize);
        self.as_slice().iter().map(move |&row| {
            // SAFETY: every index is below `bound`, which `cells` covers.
            (row, unsafe { *cells.get_unchecked(usize::from(row)) })
        })
    }

    /// Writes each of `values`, one an index, to that index of `out`, which
    /// must cover `bound`, without checking each.
    #[inline]
    pub(crate) fn scatter<T>(&self, out: &mut [T], values: impl Iterator<Item = T>) {
        check!(out.len() >= self.bound() as usize);
        for (&row, value) in self.as_slice().iter().zip(values) {
            // SAFETY: every index is below `bound`, which `out` covers.
            *unsafe { out.get_unchecked_mut(usize::from(row)) } = value;
        }
    }

    /// Becomes a copy of `other`.
    pub(crate) fn copy_from(&mut self, other: &RowIndices) {
        let rows = other.as_slice();
        at_mut!(self.indices, ..rows.len()).write_copy_of_slice(rows);
        (self.len, self.bound) = (other.len, other.bound);
    }

    /// How many indices there are: at most a batch.
    fn len(&self) -> u32 {
        // SAFETY: as `as_slice` says.
        unsafe { core::hint::assert_unchecked(self.len <= BATCH_ROWS_MAX) };
        self.len
    }

    /// Makes the first `kept` indices the indices.
    ///
    /// # Safety
    ///
    /// They must be written, and below `bound`, so `kept` is at most it.
    unsafe fn kept(&mut self, kept: usize) {
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch")]
        let kept = kept as u32;
        self.len = kept;
    }
}
