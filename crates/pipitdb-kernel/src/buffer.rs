//! `Buffer`: a refcounted block of bytes, aligned to 64 bytes or more.

#![allow(unsafe_code)]

use core::alloc::Layout;
use core::cell::Cell;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::env::{Env, MemoryKind};

pub const BUFFER_ALIGNMENT_BYTES: usize = 64;

/// A number type where any bit pattern is a valid value.
///
/// # Safety
///
/// Only implement this for such types.
pub unsafe trait Primitive: Copy {}

// SAFETY: any bit pattern is a valid value of each of these.
unsafe impl Primitive for u8 {}
// SAFETY: as above.
unsafe impl Primitive for u16 {}
// SAFETY: as above.
unsafe impl Primitive for u32 {}
// SAFETY: as above.
unsafe impl Primitive for u64 {}
// SAFETY: as above.
unsafe impl Primitive for i64 {}
// SAFETY: as above.
unsafe impl Primitive for f64 {}

/// Cloning shares the bytes; the last drop frees them, through the `Env`
/// they came from, which outlives them.
///
/// It's one pointer, to the bytes: what else it needs is in a header right
/// in front of them, so columns, which hold a few, stay small.
pub struct Buffer {
    data: NonNull<u8>,
}

/// Sits in front of the bytes, in the same allocation.
#[repr(C, align(64))]
struct Header {
    /// How many `Buffer`s share the bytes.
    references: Cell<u32>,
    /// How many bytes there are.
    size_bytes: usize,
    /// What the bytes came from.
    env: NonNull<Env>,
    /// Which of its allocators that is.
    kind: MemoryKind,
}

pub(crate) const HEADER_BYTES: usize = size_of::<Header>();

impl Buffer {
    /// Allocates `size_bytes` zeroed bytes from `env`'s base allocator.
    #[inline(never)]
    pub fn allocate(env: &Env, size_bytes: usize) -> Result<Buffer, AllocError> {
        Buffer::allocate_in(env, MemoryKind::Base, size_bytes)
    }

    /// As `allocate`, from `env`'s allocator of `kind`.
    pub fn allocate_in(
        env: &Env,
        kind: MemoryKind,
        size_bytes: usize,
    ) -> Result<Buffer, AllocError> {
        // SAFETY: the bytes come zeroed.
        unsafe { Buffer::allocate_with((env, kind), size_bytes, true) }
    }

    /// Allocates `size_bytes` bytes from `env`'s allocator of `kind`, without
    /// zeroing them.
    ///
    /// # Safety
    ///
    /// No byte may be read, through `as_slice` or otherwise, before it is
    /// written.
    #[inline(never)]
    pub unsafe fn allocate_uninit(
        env: &Env,
        kind: MemoryKind,
        size_bytes: usize,
    ) -> Result<Buffer, AllocError> {
        // SAFETY: upheld by the caller.
        unsafe { Buffer::allocate_with((env, kind), size_bytes, false) }
    }

    /// Allocates `size_bytes` bytes, zeroed if `zeroed`, laid out with the
    /// header in front by `allocator::layout`.
    ///
    /// # Safety
    ///
    /// As for `allocate_uninit` unless `zeroed`.
    unsafe fn allocate_with(
        (env, kind): (&Env, MemoryKind),
        size_bytes: usize,
        zeroed: bool,
    ) -> Result<Buffer, AllocError> {
        const { assert!(align_of::<Header>() == BUFFER_ALIGNMENT_BYTES) };
        let layout = layout(size_bytes)?;
        let allocator = env.allocator(kind);
        let header =
            if zeroed { allocator.allocate_zeroed(layout) } else { allocator.allocate(layout) }?
                .cast::<Header>();
        // SAFETY: the allocation fits a header followed by `size_bytes` bytes.
        let data = unsafe {
            let env = NonNull::from(env);
            header.write(Header { references: Cell::new(1), size_bytes, env, kind });
            header.cast::<u8>().add(HEADER_BYTES)
        };
        Ok(Buffer { data })
    }

    /// What the bytes came from, which frees them.
    fn env(&self) -> &Env {
        // SAFETY: an `Env` outlives what's allocated from it.
        unsafe { self.header().env.as_ref() }
    }

    pub fn size_bytes(&self) -> usize {
        self.header().size_bytes
    }

    pub fn as_slice<T: Primitive>(&self) -> &[T] {
        check!(self.size_bytes().is_multiple_of(size_of::<T>()));
        // SAFETY: the bytes are aligned for any `Primitive`, any bit pattern
        // is a valid `T`, and the bytes live as long as any reference to them.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr().cast(), self.len::<T>()) }
    }

    /// Buffers are written before they are shared.
    pub fn as_mut_slice<T: Primitive>(&mut self) -> &mut [T] {
        check!(self.size_bytes().is_multiple_of(size_of::<T>()));
        check!(self.header().references.get() == 1);
        // SAFETY: as in `as_slice`, and this is the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.data.as_ptr().cast(), self.len::<T>()) }
    }

    /// The first byte, for buffers whose bytes are tracked as written by the
    /// caller, which `as_slice` can't read.
    pub fn as_ptr<T: Primitive>(&self) -> *const T {
        check!(self.size_bytes().is_multiple_of(size_of::<T>()));
        self.data.as_ptr().cast()
    }

    /// The first byte, for writing values that aren't `Primitive`, such as a
    /// `SmallVec`'s or a `Box`'s.
    pub fn as_mut_non_null(&mut self) -> NonNull<u8> {
        check!(self.header().references.get() == 1);
        self.data
    }

    /// As `as_ptr`, for writing.
    pub fn as_mut_ptr<T: Primitive>(&mut self) -> *mut T {
        check!(self.size_bytes().is_multiple_of(size_of::<T>()));
        check!(self.header().references.get() == 1);
        self.data.as_ptr().cast()
    }

    fn len<T: Primitive>(&self) -> usize {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        self.size_bytes() / size_of::<T>()
    }

    fn header(&self) -> &Header {
        // SAFETY: the buffer references its bytes.
        unsafe { header(self.data) }
    }

    /// Whether this is the only reference to the bytes.
    pub fn is_unique(&self) -> bool {
        self.header().references.get() == 1
    }

    /// Where the bytes are.
    pub(crate) fn as_non_null(&self) -> NonNull<u8> {
        self.data
    }

    /// Lets go of the buffer, and if it was the only reference, tells its
    /// allocator its bytes won't be read again, so their pages can go back
    /// to the system now rather than when they're next written.
    pub(crate) fn discard(self) {
        if self.is_unique() {
            let header = self.header();
            let allocator = self.env().allocator(header.kind);
            // SAFETY: the bytes are in the allocation, which isn't freed yet.
            unsafe { allocator.discard(self.data, header.size_bytes) };
        }
    }
}

/// The header of the bytes at `data`.
///
/// # Safety
///
/// `data` must be a buffer's bytes, which haven't been freed.
unsafe fn header<'a>(data: NonNull<u8>) -> &'a Header {
    // SAFETY: the header is right in front of the bytes.
    unsafe { data.sub(HEADER_BYTES).cast::<Header>().as_ref() }
}

/// Frees the bytes at `data`, and their header.
///
/// # Safety
///
/// As for `header`, and nothing may use them again.
unsafe fn deallocate(data: NonNull<u8>) {
    // SAFETY: upheld by the caller.
    let header = unsafe { header(data) };
    let Ok(layout) = layout(header.size_bytes) else { failed!() };
    // SAFETY: an `Env` outlives what's allocated from it.
    let allocator = unsafe { header.env.as_ref() }.allocator(header.kind);
    // SAFETY: the header and bytes were allocated together with this layout,
    // from this allocator.
    unsafe { allocator.deallocate(data.sub(HEADER_BYTES), layout) };
}

/// A header and `size_bytes` bytes after it.
fn layout(size_bytes: usize) -> Result<Layout, AllocError> {
    crate::allocator::layout(HEADER_BYTES.checked_add(size_bytes).ok_or(AllocError)?)
}

/// `len` values of `T` in a buffer not yet written, written in order. Only
/// those written can be read, and it's a `Buffer` once all of them are, so
/// no value is read before it's written.
pub struct Unwritten<T: Primitive> {
    /// The bytes, of which the first `written` values are written.
    bytes: Buffer,
    /// How many values are written.
    written: usize,
    /// How many values there's room for, kept here so writing one reads
    /// nothing from the bytes' header.
    capacity: usize,
    /// The type of its values.
    values: PhantomData<T>,
}

impl<T: Primitive> Unwritten<T> {
    /// Room for `len` values from `env`'s allocator of `kind`.
    pub fn new(env: &Env, kind: MemoryKind, len: usize) -> Result<Unwritten<T>, AllocError> {
        let size_bytes = len.checked_mul(size_of::<T>()).ok_or(AllocError)?;
        // SAFETY: only values written are read, through `written`.
        let bytes = unsafe { Buffer::allocate_with((env, kind), size_bytes, false) }?;
        Ok(Unwritten { bytes, written: 0, capacity: len, values: PhantomData })
    }

    /// Room for `len` values in `bytes`, from the first, to write again:
    /// every byte of a `Buffer` is written, so reusing one reads none that
    /// aren't. Nothing else may hold it.
    pub fn reuse(bytes: Buffer, len: usize) -> Unwritten<T> {
        check!(bytes.is_unique() && len <= bytes.size_bytes() / size_of::<T>());
        Unwritten { bytes, written: 0, capacity: len, values: PhantomData }
    }

    /// How many values it has room for.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The values written.
    pub fn written(&self) -> &[T] {
        // SAFETY: the first `written` values are written, and any bit
        // pattern is a valid `T`.
        unsafe { core::slice::from_raw_parts(self.bytes.data.as_ptr().cast(), self.written) }
    }

    /// As `written`, to change them.
    pub fn written_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `written`, and this is the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.bytes.data.as_ptr().cast(), self.written) }
    }

    /// The values not yet written.
    fn rest(&mut self) -> &mut [MaybeUninit<T>] {
        // SAFETY: the values after `written` are within the bytes, which only
        // this references, and `MaybeUninit` needs nothing written.
        unsafe {
            let rest = self.bytes.data.as_ptr().cast::<MaybeUninit<T>>().add(self.written);
            core::slice::from_raw_parts_mut(rest, self.capacity() - self.written)
        }
    }

    /// Writes `value` next.
    #[inline]
    pub fn push(&mut self, value: T) {
        at_mut!(self.rest(), 0).write(value);
        self.written += 1;
    }

    /// Writes `values` next, as many as there's room for.
    #[inline]
    pub fn extend(&mut self, values: impl IntoIterator<Item = T>) {
        let mut count = 0;
        for (slot, value) in self.rest().iter_mut().zip(values) {
            slot.write(value);
            count += 1;
        }
        self.written += count;
    }

    /// Writes `f` of each pair of values of `a` and `b` next, as many as the
    /// shorter has: one loop over slices, which needs no count of its own.
    #[inline]
    pub fn extend_zip<A: Copy, B: Copy>(&mut self, a: &[A], b: &[B], mut f: impl FnMut(A, B) -> T) {
        let len = a.len().min(b.len());
        for ((slot, &a), &b) in at_mut!(self.rest(), ..len).iter_mut().zip(a).zip(b) {
            slot.write(f(a, b));
        }
        self.written += len;
    }

    /// Lets `write` write values after those written, in place, then counts
    /// as written those it returns. Safe code can only make that slice by
    /// writing them, as `MaybeUninit::write_copy_of_slice` does, so it must
    /// start where `write` was given room: as a host fills memory given it.
    pub fn write_in_place(
        &mut self,
        write: impl for<'a> FnOnce(&'a mut [MaybeUninit<T>]) -> &'a mut [T],
    ) {
        let rest = self.rest();
        let (start, room) = (rest.as_ptr().cast::<T>(), rest.len());
        let written = write(rest);
        check!(written.is_empty() || (written.as_ptr() == start && written.len() <= room));
        self.written += written.len();
    }

    /// Writes copies of `values` next.
    #[inline]
    pub fn extend_from_slice(&mut self, values: &[T]) {
        at_mut!(self.rest(), ..values.len()).write_copy_of_slice(values);
        self.written += values.len();
    }

    /// Writes the values at `indices` of `values` next: checked together, so
    /// each one needn't be.
    #[inline]
    pub fn extend_gathered(&mut self, values: &[T], indices: &[u32]) {
        check!(self.try_extend_gathered(values, indices));
    }

    /// As `extend_gathered`, writing nothing and returning false if an index
    /// is past `values`.
    #[inline]
    pub fn try_extend_gathered(&mut self, values: &[T], indices: &[u32]) -> bool {
        let max = indices.iter().fold(0, |max, &i| max.max(i));
        if !indices.is_empty() && max as usize >= values.len() {
            return false;
        }
        let room = at_mut!(self.rest(), ..indices.len());
        for (slot, &i) in room.iter_mut().zip(indices) {
            // SAFETY: every index is below `values.len()`, checked above.
            slot.write(unsafe { *values.get_unchecked(i as usize) });
        }
        self.written += indices.len();
        true
    }

    /// Writes `count` copies of `value` next.
    #[inline]
    pub fn extend_repeat(&mut self, value: T, count: usize) {
        at_mut!(self.rest(), ..count).fill(MaybeUninit::new(value));
        self.written += count;
    }

    /// Writes `value` to every value not yet written.
    #[inline]
    pub fn fill(&mut self, value: T) {
        let rest = self.rest();
        let count = rest.len();
        rest.fill(MaybeUninit::new(value));
        self.written += count;
    }

    /// Writes zero to every value not yet written, 2 KiB at a time, below
    /// where memset switches to `rep stosb`.
    #[inline]
    pub fn fill_zeroed(&mut self) {
        let rest = self.rest();
        let count = rest.len();
        for chunk in rest.chunks_mut(2048 / size_of::<T>().max(1)) {
            // SAFETY: zero bits are a valid `Primitive`, and `chunk` is its
            // values.
            unsafe { chunk.as_mut_ptr().write_bytes(0, chunk.len()) };
        }
        self.written += count;
    }

    /// The buffer, once every value is written.
    pub fn finish(self) -> Buffer {
        check!(self.written == self.capacity());
        self.bytes
    }
}

impl Clone for Buffer {
    fn clone(&self) -> Buffer {
        let references = &self.header().references;
        check!(references.get() < u32::MAX);
        references.set(references.get() + 1);
        Buffer { data: self.data }
    }
}

impl Drop for Buffer {
    // Out of line: buffers are dropped in many places, each of which would
    // otherwise carry a copy.
    #[inline(never)]
    fn drop(&mut self) {
        let header = self.header();
        let references = header.references.get() - 1;
        header.references.set(references);
        if references == 0 {
            // SAFETY: that was the last reference.
            unsafe { deallocate(self.data) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::Heap;

    #[test]
    fn is_one_pointer() {
        // Columns hold a few, and are moved for every batch.
        assert_eq!(size_of::<Buffer>(), size_of::<usize>());
        assert_eq!(size_of::<Option<Buffer>>(), size_of::<usize>());
    }

    #[test]
    fn allocate_is_zeroed_and_aligned() {
        let env = Env::current();
        let buffer = Buffer::allocate(env, 100).unwrap();
        assert_eq!(buffer.as_slice::<u8>(), [0; 100]);
        assert!(buffer.as_slice::<u8>().as_ptr().addr().is_multiple_of(BUFFER_ALIGNMENT_BYTES));
    }

    #[test]
    fn clone_shares_bytes() {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, 8).unwrap();
        buffer.as_mut_slice::<i64>()[0] = -7;
        let clone = buffer.clone();
        assert_eq!(clone.as_slice::<i64>(), [-7]);
        assert_eq!(clone.as_slice::<u8>().as_ptr(), buffer.as_slice::<u8>().as_ptr());
    }

    #[test]
    fn last_drop_frees() {
        let env = Env::current();
        let empty = env.used();
        let buffer = Buffer::allocate(env, 8).unwrap();
        let clone = buffer.clone();
        drop(buffer);
        assert!(env.used() > empty);
        drop(clone);
        assert_eq!(env.used(), empty);
    }

    #[test]
    fn allocation_past_the_budget_fails() {
        let env = Env::new(crate::env::Memory::new(Heap, 1000)).unwrap();
        assert_eq!(Buffer::allocate(&env, 1000).err(), Some(AllocError));
    }

    #[test]
    fn oversized_allocation_fails() {
        let env = Env::current();
        assert_eq!(Buffer::allocate(env, usize::MAX).err(), Some(AllocError));
    }

    #[test]
    fn reads_only_what_was_written() {
        let env = Env::current();
        let mut values = Unwritten::<i64>::new(env, MemoryKind::Base, 6).unwrap();
        assert!(values.written().is_empty());
        values.push(1);
        values.extend_from_slice(&[2, 3]);
        values.extend([4]);
        assert_eq!(values.written(), [1, 2, 3, 4]);
        values.fill(0);
        values.written_mut()[5] = 9;
        assert_eq!(values.finish().as_slice::<i64>(), [1, 2, 3, 4, 0, 9]);
    }

    #[test]
    fn counts_what_is_written_in_place() {
        let env = Env::current();
        let mut bytes = Unwritten::<u8>::new(env, MemoryKind::Base, 5).unwrap();
        bytes.push(1);
        bytes.write_in_place(|room| room.get_mut(..3).unwrap().write_copy_of_slice(&[2, 3, 4]));
        assert_eq!(bytes.written(), [1, 2, 3, 4]);
        bytes.write_in_place(|_| &mut []);
        assert_eq!(bytes.written().len(), 4);
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "failed"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    #[cfg_attr(miri, ignore = "leaks on purpose, as only leaked memory lives long enough")]
    fn counts_only_values_written_where_it_gave_room() {
        let env = Env::current();
        let mut bytes = Unwritten::<u8>::new(env, MemoryKind::Base, 4).unwrap();
        let elsewhere: &'static mut [u8] = alloc::boxed::Box::leak(alloc::boxed::Box::new([7]));
        bytes.write_in_place(|_| elsewhere);
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "written"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn is_a_buffer_only_once_written() {
        let env = Env::current();
        let mut values = Unwritten::<u32>::new(env, MemoryKind::Base, 2).unwrap();
        values.push(1);
        let _ = values.finish();
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "references"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn writing_shared_bytes_panics() {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, 8).unwrap();
        let _clone = buffer.clone();
        buffer.as_mut_slice::<u8>();
    }
}
