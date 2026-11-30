//! `RowBatch`: up to `BATCH_ROWS_MAX` rows, as columns of the same length.

#![allow(unsafe_code)]

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::containers::Array;
use crate::env::Env;
use crate::selection::Selection;
use core::ptr::NonNull;

pub const BATCH_ROWS_MAX: u32 = 2048;

/// How many columns a `PlacedBatch` has room for beside it.
const COLUMNS_BESIDE: usize = 16;

/// The row count is set separately from the columns, so a batch can have
/// rows but no columns, e.g. for `COUNT(*)`. Its selection says which of the
/// rows are kept: whoever reads a batch reads only those. Its columns can
/// borrow what they view for `'a`, which costs nothing to add or drop; a
/// clone of one is its own, to keep. Its columns are in room lent to it, as
/// a `PlacedBatch` has, or once that's full, in memory from the `Env` it's
/// given to grow, grown as they're added and kept when it's reset, so it's
/// as wide as the widest it has held.
pub struct RowBatch<'a> {
    row_count: u32,
    column_count: u32,
    // Room for `capacity` columns, the first `column_count` initialized,
    // then a bit for each saying it's a copy of a view it borrows, holding
    // no reference, so never dropped: lent room, or `owned`. Bits past
    // `column_count` are clear.
    columns: NonNull<MaybeUninit<ColumnView>>,
    capacity: u32,
    owned: Option<Array<u8>>,
    selection: Selection,
    // What the columns may borrow, and for how long.
    borrows: PhantomData<&'a ColumnView>,
}

/// A batch made in place, which never moves, with room for its first
/// columns beside it, so it allocates none for them: a pipeline's batches.
#[repr(C)]
pub struct PlacedBatch<'a> {
    batch: RowBatch<'a>,
    room: Room,
}

/// Room for columns, and their bits after them.
#[repr(C)]
struct Room {
    columns: [MaybeUninit<ColumnView>; COLUMNS_BESIDE],
    bits: [u64; COLUMNS_BESIDE.div_ceil(64)],
}

impl<'a> PlacedBatch<'a> {
    /// Makes an empty batch at `placed`, in place.
    ///
    /// # Safety
    ///
    /// `placed` must be valid for writes of a `PlacedBatch`, is then one,
    /// and must not move.
    pub(crate) unsafe fn init(placed: *mut PlacedBatch<'a>) {
        // SAFETY: upheld by the caller: the room is beside the batch, which
        // never moves, so outlives it.
        unsafe {
            (&raw mut (*placed).room.bits).write([0; _]);
            let room = NonNull::new_unchecked((&raw mut (*placed).room).cast());
            #[expect(clippy::cast_possible_truncation, reason = "a constant")]
            RowBatch::init_in(&raw mut (*placed).batch, room, COLUMNS_BESIDE as u32);
        }
    }
}

impl<'a> PlacedBatch<'a> {
    /// The batch at `placed`, borrowed without the room beside it, which its
    /// columns point into: a reference to the room would invalidate theirs.
    ///
    /// # Safety
    ///
    /// `placed` must be a `PlacedBatch`, whose batch nothing else borrows for
    /// `'b`.
    pub(crate) unsafe fn batch<'b>(placed: *mut PlacedBatch<'a>) -> &'b mut RowBatch<'a> {
        // SAFETY: upheld by the caller.
        unsafe { &mut *(&raw mut (*placed).batch) }
    }

    /// Drops the batch at `placed`, as `batch` borrows it: its room holds
    /// nothing to drop.
    ///
    /// # Safety
    ///
    /// `placed` must be a `PlacedBatch`, not used again.
    pub(crate) unsafe fn drop_in_place(placed: *mut PlacedBatch<'a>) {
        // SAFETY: upheld by the caller.
        unsafe { (&raw mut (*placed).batch).drop_in_place() }
    }
}

/// How many words of bits `capacity` columns have.
fn words_for(capacity: u32) -> usize {
    capacity.div_ceil(64) as usize
}

/// How many bytes `capacity` columns take, with their bits.
fn bytes_for(capacity: u32) -> Result<usize, AllocError> {
    let columns = (capacity as usize).checked_mul(size_of::<ColumnView>()).ok_or(AllocError)?;
    columns.checked_add(words_for(capacity) * 8).ok_or(AllocError)
}

impl<'a> RowBatch<'a> {
    /// An empty batch, which allocates room for its columns once it has
    /// any.
    pub fn new() -> RowBatch<'a> {
        RowBatch {
            row_count: 0,
            column_count: 0,
            columns: NonNull::dangling(),
            capacity: 0,
            owned: None,
            selection: Selection::all(0),
            borrows: PhantomData,
        }
    }

    /// Makes an empty batch at `batch`, in place, with room for `capacity`
    /// columns at `room`: only the counts are written, so a big batch isn't
    /// built and then copied there.
    ///
    /// # Safety
    ///
    /// `batch` must be valid for writes of a `RowBatch`, and is then one.
    /// `room` must have room for `capacity` columns, and outlive it.
    unsafe fn init_in(
        batch: *mut RowBatch<'a>,
        room: NonNull<MaybeUninit<ColumnView>>,
        capacity: u32,
    ) {
        // SAFETY: upheld by the caller. The columns need no writing, as none
        // are counted.
        unsafe {
            (&raw mut (*batch).row_count).write(0);
            (&raw mut (*batch).column_count).write(0);
            (&raw mut (*batch).columns).write(room);
            (&raw mut (*batch).capacity).write(capacity);
            (&raw mut (*batch).owned).write(None);
            Selection::init(&raw mut (*batch).selection, 0);
        }
    }

    /// Empties the batch so it can be refilled with `row_count` rows, all
    /// kept. Inlined, as every source and operator calls it for each batch.
    #[inline]
    pub fn reset(&mut self, row_count: u32) {
        check!(row_count <= BATCH_ROWS_MAX);
        self.drop_columns();
        self.row_count = row_count;
        self.selection.reset(row_count);
    }

    /// Which rows are kept.
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    pub fn selection_mut(&mut self) -> &mut Selection {
        &mut self.selection
    }

    /// The columns, to read, and the selection, to narrow, at once.
    pub fn columns_and_selection(&mut self) -> (&[ColumnView], &mut Selection) {
        let (base, count) = (self.columns.as_ptr(), self.column_count as usize);
        // SAFETY: the first `column_count` columns are initialized, and
        // apart from the selection.
        let columns = unsafe { core::slice::from_raw_parts(base.cast::<ColumnView>(), count) };
        (columns, &mut self.selection)
    }

    /// Makes this a copy of `other`, sharing its columns' buffers, as
    /// Perfetto's `CopyFrom` does.
    pub fn copy_from(&mut self, env: &Env, other: &RowBatch) -> Result<(), AllocError> {
        self.reset(other.row_count());
        self.reserve(env, other.column_count())?;
        let count = other.column_count() as usize;
        for (slot, i) in at_mut!(self.slots(), ..count).iter_mut().zip(0..) {
            slot.write(other.column(i).clone());
        }
        self.column_count = other.column_count();
        self.selection_mut().clone_from(other.selection());
        Ok(())
    }

    /// Adds `column`. Fails, dropping it, if the batch can't grow.
    pub fn push_column(&mut self, env: &Env, column: ColumnView) -> Result<(), AllocError> {
        check!(column.row_count() == self.row_count);
        if self.column_count == self.capacity {
            self.grow(env, 1)?;
        }
        // SAFETY: there's room for a column past the `column_count` there.
        unsafe { (*self.columns.as_ptr().add(self.column_count as usize)).write(column) };
        self.column_count += 1;
        Ok(())
    }

    /// Adds a column that borrows each of `columns`, which outlive the
    /// batch, so nothing is counted to add or drop them. Fails, adding
    /// none, if the batch can't grow.
    #[inline]
    pub fn push_borrowed<I>(&mut self, env: &Env, columns: I) -> Result<(), AllocError>
    where
        I: IntoIterator<Item = &'a ColumnView>,
        I::IntoIter: ExactSizeIterator,
    {
        let mut columns = columns.into_iter();
        if columns.len() > (self.capacity - self.column_count) as usize {
            let Ok(added) = u32::try_from(columns.len()) else { return Err(AllocError) };
            self.grow(env, added)?;
        }
        let (start, rows) = (self.column_count, self.row_count);
        let mut count = start;
        for (slot, column) in at_mut!(self.slots(), start as usize..).iter_mut().zip(&mut columns) {
            check!(column.row_count() == rows);
            // SAFETY: a copy of a view that lives for `'a`, longer than the
            // batch, holding no reference of its own: its bit says so, so
            // it's never dropped, and the batch only lends it out.
            slot.write(unsafe { core::ptr::read(column) });
            count += 1;
        }
        check!(columns.next().is_none());
        self.column_count = count;
        self.borrow(start, count);
        Ok(())
    }

    /// Sets the bits of columns `start..end`, as borrowed.
    #[inline(never)]
    fn borrow(&mut self, start: u32, end: u32) {
        let words = self.words_mut();
        for i in start as usize..end as usize {
            *at_mut!(words, i / 64) |= 1 << (i % 64);
        }
    }

    /// Makes room for `additional` more columns.
    pub fn reserve(&mut self, env: &Env, additional: u32) -> Result<(), AllocError> {
        if additional > self.capacity - self.column_count {
            self.grow(env, additional)
        } else {
            Ok(())
        }
    }

    /// Moves the columns to memory with room for `additional` more, at
    /// least doubling.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, env: &Env, additional: u32) -> Result<(), AllocError> {
        let needed = self.column_count.checked_add(additional).ok_or(AllocError)?;
        #[expect(clippy::cast_possible_truncation, reason = "a constant")]
        let doubled = self.capacity.saturating_mul(2).max(COLUMNS_BESIDE as u32);
        let capacity = needed.checked_next_power_of_two().ok_or(AllocError)?.max(doubled);
        // SAFETY: the columns and bits in use are copied in below, the other
        // bits cleared, and the other columns read only once written.
        let memory = unsafe { Array::<u8>::uninit(env, bytes_for(capacity)?)? };
        let count = self.column_count as usize;
        let (bytes, more) = (words_for(self.capacity) * 8, words_for(capacity) * 8);
        let from = self.columns.cast::<u8>().as_ptr();
        let to = memory.as_non_null().as_ptr();
        // SAFETY: both have room for `count` columns, then as many bytes of
        // bits as their capacity has, the new more. They don't overlap.
        // Columns are moved, not dropped, and old memory of the batch's own
        // is freed when replaced.
        unsafe {
            to.copy_from_nonoverlapping(from, count * size_of::<ColumnView>());
            let from_bits = from.add(self.capacity as usize * size_of::<ColumnView>());
            let to_bits = to.add(capacity as usize * size_of::<ColumnView>());
            to_bits.copy_from_nonoverlapping(from_bits, bytes);
            to_bits.add(bytes).write_bytes(0, more - bytes);
        }
        self.columns = memory.as_non_null().cast();
        self.owned = Some(memory);
        self.capacity = capacity;
        Ok(())
    }

    /// The room for columns.
    fn slots(&mut self) -> &mut [MaybeUninit<ColumnView>] {
        // SAFETY: there's room for `capacity` columns there, and `&mut self`
        // makes this the only reference to it.
        unsafe { core::slice::from_raw_parts_mut(self.columns.as_ptr(), self.capacity as usize) }
    }

    /// A bit for each column, set if it's borrowed.
    fn words(&self) -> &[u64] {
        let at = self.capacity as usize * size_of::<ColumnView>();
        // SAFETY: the words are after the room for columns, which leaves
        // them aligned.
        unsafe {
            let words = self.columns.cast::<u8>().add(at).cast::<u64>();
            core::slice::from_raw_parts(words.as_ptr(), words_for(self.capacity))
        }
    }

    fn words_mut(&mut self) -> &mut [u64] {
        let at = self.capacity as usize * size_of::<ColumnView>();
        // SAFETY: as in `words`, and `&mut self` makes this the only
        // reference to them.
        unsafe {
            let words = self.columns.cast::<u8>().add(at).cast::<u64>();
            core::slice::from_raw_parts_mut(words.as_ptr(), words_for(self.capacity))
        }
    }

    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    pub fn column_count(&self) -> u32 {
        self.column_count
    }

    /// Whether column `index` borrows what it views, which outlives the
    /// batch.
    pub(crate) fn is_borrowed(&self, index: u32) -> bool {
        check!(index < self.column_count);
        *at!(self.words(), index as usize / 64) >> (index % 64) & 1 != 0
    }

    pub fn column(&self, index: u32) -> &ColumnView {
        check!(index < self.column_count);
        // SAFETY: columns below `column_count` are initialized.
        unsafe { self.columns.add(index as usize).as_ref().assume_init_ref() }
    }

    /// Drops the last column.
    pub fn pop_column(&mut self) {
        check!(self.column_count > 0);
        self.column_count -= 1;
        let index = self.column_count;
        if !self.take_borrowed(index) {
            // SAFETY: the column was initialized, and the count no longer
            // covers it, so it's dropped once.
            unsafe { at_mut!(self.slots(), index as usize).assume_init_drop() };
        }
    }

    /// Replaces column `index` with `column`, of as many rows.
    pub fn set_column(&mut self, index: u32, column: ColumnView) {
        check!(index < self.column_count && column.row_count() == self.row_count);
        let borrowed = self.take_borrowed(index);
        let slot = at_mut!(self.slots(), index as usize);
        if !borrowed {
            // SAFETY: as in `column`, and it's the batch's own, to drop.
            unsafe { slot.assume_init_drop() };
        }
        slot.write(column);
    }

    /// Whether column `index` borrows what it views, and makes it the
    /// batch's own from now on.
    fn take_borrowed(&mut self, index: u32) -> bool {
        let word = at_mut!(self.words_mut(), index as usize / 64);
        let bit = 1 << (index % 64);
        let borrowed = *word & bit != 0;
        *word &= !bit;
        borrowed
    }

    /// Drops the batch's own columns; borrowed ones are just forgotten.
    #[inline(never)]
    fn drop_columns(&mut self) {
        let count = self.column_count as usize;
        self.column_count = 0;
        let base = self.columns.as_ptr();
        for (start, word) in (0..count).step_by(64).zip(self.words_mut()) {
            let all = if count - start < 64 { (1 << (count - start)) - 1 } else { u64::MAX };
            let mut owned = all & !core::mem::take(word);
            while owned != 0 {
                let i = start + owned.trailing_zeros() as usize;
                owned &= owned - 1;
                // SAFETY: the first `count` columns are initialized, and
                // this one is the batch's own; the count is reset first, so
                // it's dropped once.
                unsafe { (*base.add(i)).assume_init_drop() };
            }
        }
    }
}

impl Default for RowBatch<'_> {
    fn default() -> Self {
        RowBatch::new()
    }
}

impl Drop for RowBatch<'_> {
    fn drop(&mut self) {
        self.drop_columns();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::buffer::Buffer;
    use crate::column::DataType;
    use crate::context::Context;
    use crate::env::Env;

    #[test]
    fn holds_columns_of_the_same_length() {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 3 * 8).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();

        let mut batch = RowBatch::new();
        batch.reset(3);
        assert!(batch.push_column(env, column.clone()).is_ok());
        assert!(batch.push_column(env, column).is_ok());
        assert_eq!(batch.column(1).int64s(), [1, 2, 3]);

        batch.reset(0);
        assert_eq!(batch.column_count(), 0);
    }
}
