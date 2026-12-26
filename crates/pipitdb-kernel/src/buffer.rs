//! `Buffer`: a refcounted block of bytes, aligned to 64 bytes or more.

#![allow(unsafe_code)]

use core::alloc::Layout;
use core::cell::Cell;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::containers::RowIndices;
use crate::containers::{BitSlice, SmallVec};
use crate::env::{Env, MemoryKind};
use crate::row_batch::BATCH_ROWS_MAX;
use crate::selection::Selection;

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

/// A refcounted `T` allocated in a [`Buffer`], dropped when the last clone
/// drops.
pub(crate) struct Shared<T> {
    buffer: Buffer,
    _marker: PhantomData<T>,
}

impl<T> Shared<T> {
    pub(crate) fn new(env: &Env, kind: MemoryKind, value: T) -> Result<Shared<T>, AllocError> {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        // SAFETY: `value` is written below before anything reads it, and the
        // buffer's bytes are never read as bytes.
        let mut buffer = unsafe { Buffer::allocate_uninit(env, kind, size_of::<T>())? };
        // SAFETY: `buffer` has size `size_of::<T>()` and alignment
        // `BUFFER_ALIGNMENT_BYTES >= align_of::<T>()`, and is uniquely owned.
        unsafe { buffer.as_mut_non_null().cast::<T>().write(value) };
        Ok(Shared { buffer, _marker: PhantomData })
    }

    #[cfg(test)]
    pub(crate) fn is_unique(&self) -> bool {
        self.buffer.is_unique()
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Shared<T> {
        Shared { buffer: self.buffer.clone(), _marker: PhantomData }
    }
}

impl<T> core::ops::Deref for Shared<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `new` wrote a `T` at the start of `buffer`, and it stays
        // live until the last clone drops.
        unsafe { self.buffer.as_non_null().cast::<T>().as_ref() }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        if self.buffer.is_unique() {
            // SAFETY: this is the last clone, so `T` is dropped once before
            // `buffer` frees the memory.
            unsafe { core::ptr::drop_in_place(self.buffer.as_non_null().cast::<T>().as_ptr()) }
        }
    }
}

/// Either fixed-width values (`bytes: None`) or validated `(words, bytes)`
/// strings (`bytes: Some`), with the exact same 16-byte layout as
/// `(Buffer, Option<Buffer>)` and no enum discriminant branch.
#[derive(Clone)]
pub(crate) struct ColumnStorage {
    values: Buffer,
    bytes: Option<Buffer>,
}

impl ColumnStorage {
    pub(crate) fn from_values(values: Buffer) -> ColumnStorage {
        ColumnStorage { values, bytes: None }
    }

    pub(crate) fn from_strings(built: Built) -> ColumnStorage {
        ColumnStorage { values: built.words, bytes: Some(built.bytes) }
    }

    #[inline]
    pub(crate) fn values(&self) -> &Buffer {
        &self.values
    }

    #[inline]
    pub(crate) fn bytes(&self) -> Option<&Buffer> {
        self.bytes.as_ref()
    }

    #[inline]
    pub(crate) fn strings(&self, start: usize, len: usize) -> Strings<'_> {
        let Some(bytes) = &self.bytes else { failed!() };
        Strings {
            words: at!(self.values.as_slice::<u64>(), start..start + len),
            bytes: bytes.as_slice::<u8>(),
        }
    }

    /// Flattens `self` into `out` by gathering `indices` (when `Some`) or
    /// repeating the element at `start` (when `None`), preserving validated
    /// string bytes if present.
    pub(crate) fn flatten(
        &self,
        start: usize,
        len: usize,
        mut out: Unwritten<i64>,
        indices: Option<&[u32]>,
    ) -> ColumnStorage {
        let words = at!(self.values.as_slice::<i64>(), start..start + len);
        match indices {
            Some(indices) => out.extend_gathered(words, indices),
            None => out.fill(*at!(words, 0)),
        }
        ColumnStorage { values: out.finish(), bytes: self.bytes.clone() }
    }
}

/// Validated `(words, bytes)` for a string column: every word's low half is a
/// byte offset in `bytes` where a 4-byte little-endian length and that many
/// bytes live, so strings can be read without per-row bounds checks.
#[derive(Clone)]
pub struct Built {
    words: Buffer,
    bytes: Buffer,
}

impl Built {
    /// Checks every word in `words` against `bytes` and returns a validated
    /// pair.
    pub(crate) fn validate(words: Buffer, bytes: Buffer) -> Built {
        check!(words.size_bytes().is_multiple_of(8));
        check!(strings_valid(words.as_slice(), bytes.as_slice()));
        Built { words, bytes }
    }

    /// Validates that `bytes` has a string at offset 0 and pairs it with
    /// `words`, which must all be 0.
    pub(crate) fn repeated(words: Buffer, bytes: Buffer) -> Built {
        check!(words.size_bytes().is_multiple_of(8));
        check!(strings_valid(&[0], bytes.as_slice()));
        Built { words, bytes }
    }

    /// Pairs `words` with `bytes` when every word was constructed as valid
    /// within this module.
    fn new_valid(words: Buffer, bytes: Buffer) -> Built {
        Built { words, bytes }
    }

    pub(crate) fn words(&self) -> &Buffer {
        &self.words
    }

    /// Scatters words read from `source` at `rows_in` into `out`, sharing
    /// `bytes` from `source`.
    pub(crate) fn scatter_shared<O, I: Iterator<Item = u32>>(
        source: &GatherBuffers<O>,
        bytes: &Buffer,
        (rows, kept): (usize, &RowIndices),
        rows_in: impl Fn() -> I,
        mut out: Unwritten<i64>,
    ) -> Built {
        check!(core::ptr::eq(bytes.as_ptr::<u8>(), source.bytes.as_ptr().cast::<u8>()));
        let Some(first) = rows_in().next() else { failed!() };
        out.fill(source.word(first));
        let mut words = out.finish();
        kept.scatter(
            at_mut!(words.as_mut_slice::<i64>(), ..rows),
            rows_in().map(|row| source.word(row)),
        );
        Built::new_valid(words, bytes.clone())
    }

    /// Copies strings from `strings` into `bytes` and scatters their offsets
    /// into `words` at `kept`.
    pub(crate) fn scatter_copied<'s, I: Iterator<Item = &'s [u8]>>(
        (rows, kept): (usize, &RowIndices),
        strings: impl Fn() -> I,
        mut words: Buffer,
        mut bytes: Unwritten<u8>,
    ) -> Built {
        bytes.extend_from_slice(&[0; 4]);
        let at = strings().map(|string| {
            let at = bytes.written().len();
            let (Ok(at32), Ok(len)) = (u32::try_from(at), u32::try_from(string.len())) else {
                failed!()
            };
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(string);
            i64::from(at32)
        });
        kept.scatter(at_mut!(words.as_mut_slice::<i64>(), ..rows), at);
        Built::new_valid(words, bytes.finish())
    }
}

/// Builds a string column by appending strings into an `Unwritten` byte buffer
/// and recording each string's offset in `words`.
pub(crate) struct StringWriter {
    words: Unwritten<u64>,
    bytes: Unwritten<u8>,
}

impl StringWriter {
    pub(crate) fn new(words: Unwritten<u64>, mut bytes: Unwritten<u8>) -> StringWriter {
        bytes.extend_from_slice(&[0; 4]);
        StringWriter { words, bytes }
    }

    #[inline]
    pub(crate) fn push_empty(&mut self) {
        self.words.push(0);
    }

    #[inline]
    pub(crate) fn push(&mut self, string: &[u8]) {
        self.push_with(|room| at_mut!(room, ..string.len()).write_copy_of_slice(string));
    }

    #[inline]
    pub(crate) fn push_iter(&mut self, bytes: impl Iterator<Item = u8>) {
        let at = self.bytes.written().len();
        self.bytes.extend_from_slice(&[0; 4]);
        self.bytes.extend(bytes);
        self.write_length(at);
    }

    #[inline]
    pub(crate) fn push_with(
        &mut self,
        write: impl for<'a> FnOnce(&'a mut [MaybeUninit<u8>]) -> &'a mut [u8],
    ) {
        let at = self.bytes.written().len();
        self.bytes.extend_from_slice(&[0; 4]);
        self.bytes.write_in_place(write);
        self.write_length(at);
    }

    #[inline]
    fn write_length(&mut self, at: usize) {
        let len = self.bytes.written().len() - at - 4;
        let (Ok(len32), Ok(at32)) = (u32::try_from(len), u32::try_from(at)) else { failed!() };
        at_mut!(self.bytes.written_mut(), at..at + 4).copy_from_slice(&len32.to_le_bytes());
        self.words.push(u64::from(at32));
    }

    pub(crate) fn finish(mut self) -> Built {
        self.bytes.fill(0);
        Built::new_valid(self.words.finish(), self.bytes.finish())
    }
}

/// Finds the words of strings already in bytes one after another, each its
/// length and then its bytes, as Parquet's plain encoding lays them out:
/// each word is checked as it's found, so they're valid by how they're
/// found, and the strings are read where they are.
pub struct PlainStrings<'b> {
    /// A word for each string so far.
    words: Unwritten<u64>,
    /// The bytes the strings are in.
    bytes: &'b [u8],
}

impl<'b> PlainStrings<'b> {
    pub fn new(words: Unwritten<u64>, bytes: &'b [u8]) -> PlainStrings<'b> {
        PlainStrings { words, bytes }
    }

    /// Adds the string at `at`, and returns where the next one starts, or
    /// `None` if it isn't all in the bytes.
    #[inline]
    pub fn push(&mut self, at: usize) -> Option<usize> {
        let (length, rest) = self.bytes.get(at..)?.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*length) as usize;
        if len > rest.len() || at > u32::MAX as usize {
            return None;
        }
        self.words.push(at as u64);
        Some(at + 4 + len)
    }

    /// The words, into `bytes`, which must be the bytes the strings were
    /// found in, once every word is added.
    pub fn finish(self, bytes: Buffer) -> Built {
        let found = bytes.as_slice::<u8>();
        check!(found.as_ptr() == self.bytes.as_ptr() && found.len() >= self.bytes.len());
        Built::new_valid(self.words.finish(), bytes)
    }
}

/// A string column's values: words into bytes, each where a string's length
/// is, its bytes after it.
#[derive(Clone, Copy)]
pub struct Strings<'a> {
    /// Where each value's length is in `bytes`, in its low half.
    words: &'a [u64],
    /// What the words are into.
    bytes: &'a [u8],
}

impl<'a> Strings<'a> {
    pub fn len(self) -> usize {
        self.words.len()
    }

    pub fn is_empty(self) -> bool {
        self.words.is_empty()
    }

    /// The length of string `row`.
    #[inline]
    pub fn len_of(self, row: usize) -> usize {
        // SAFETY: `Strings` is only made from a validated `Built`.
        unsafe { length_at(self.bytes, *at!(self.words, row)) }
    }

    /// Narrows `selection` to the rows whose string `keep` is true for.
    #[inline]
    pub fn retain(self, selection: &mut Selection, mut keep: impl FnMut(&[u8]) -> bool) {
        // SAFETY: `Strings` is only made from a validated `Built`.
        selection.retain_cells(self.words, |word| keep(unsafe { string_at(self.bytes, word) }));
    }

    #[inline]
    pub fn get(self, row: usize) -> &'a [u8] {
        // SAFETY: `Strings` is only made from a validated `Built`.
        unsafe { string_at(self.bytes, *at!(self.words, row)) }
    }

    /// What the strings are in.
    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }
}

/// Whether each of `words` is where a string is in `bytes`, its length and
/// then its bytes, with nothing in its high half, as strings are read
/// without checks.
pub fn strings_valid(words: &[u64], bytes: &[u8]) -> bool {
    words.iter().all(|&word| {
        let Ok(at) = u32::try_from(word) else { return false };
        let at = at as usize;
        let Some(&length) = bytes.get(at..).and_then(<[u8]>::first_chunk::<4>) else {
            return false;
        };
        let end = (at + 4).checked_add(u32::from_le_bytes(length) as usize);
        end.is_some_and(|end| end <= bytes.len())
    })
}

/// The length of the string at `word` of `bytes`, unchecked.
///
/// # Safety
///
/// `word` must be a valid offset from a `Built` whose bytes are `bytes`.
#[inline]
unsafe fn length_at(bytes: &[u8], word: u64) -> usize {
    #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
    let at = word as u32 as usize;
    // SAFETY: the 4 bytes from `at` are in `bytes`, as the caller promises.
    let length = unsafe { bytes.as_ptr().add(at).cast::<[u8; 4]>().read_unaligned() };
    u32::from_le_bytes(length) as usize
}

/// The string at `word` of `bytes`, unchecked.
///
/// # Safety
///
/// `word` must be a valid offset from a `Built` whose bytes are `bytes`.
#[inline]
unsafe fn string_at(bytes: &[u8], word: u64) -> &[u8] {
    #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
    let first = word as u32 as usize + 4;
    // SAFETY: the caller promises the length and the bytes after it are in
    // `bytes`.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().add(first), length_at(bytes, word)) }
}

/// A string of a column, as where its length is, its bytes after it: a word,
/// where the slice it reads as is two.
#[derive(Clone, Copy)]
pub(crate) struct StringRef<'a> {
    length: NonNull<u8>,
    bytes: PhantomData<&'a [u8]>,
}

impl<'a> StringRef<'a> {
    #[inline]
    pub(crate) fn get(self) -> &'a [u8] {
        // SAFETY: made from a valid word of a `Built` that outlives `'a`: its
        // length, then that many bytes.
        unsafe {
            let length = self.length.cast::<[u8; 4]>().read_unaligned();
            core::slice::from_raw_parts(
                self.length.as_ptr().add(4),
                u32::from_le_bytes(length) as usize,
            )
        }
    }
}

/// Direct pointers into an owner's buffers for a single batch, kept in one
/// cache line so gather loops avoid header indirection.
#[repr(align(64))]
pub(crate) struct GatherBuffers<O> {
    owner: O,
    words: NonNull<[i64; BATCH_ROWS_MAX as usize]>,
    validity: Option<NonNull<[u8; BATCH_ROWS_MAX as usize / 8]>>,
    bytes: NonNull<[u8]>,
}

impl<O> GatherBuffers<O> {
    /// Builds direct pointers into `owner`'s batch buffers starting at `start`.
    #[inline(never)]
    pub(crate) fn new(
        owner: O,
        buffers: impl FnOnce(&O) -> (&ColumnStorage, Option<&Buffer>, usize),
    ) -> GatherBuffers<O> {
        let (storage, validity_buf, start) = buffers(&owner);
        let rows = BATCH_ROWS_MAX as usize;
        check!(storage.values.size_bytes() >= (start + rows) * 8);
        if let Some(bits) = validity_buf {
            check!(start.is_multiple_of(8) && bits.size_bytes() >= (start + rows) / 8);
        }
        let at =
            |buffer: &Buffer, offset: usize| buffer.as_ptr::<u8>().wrapping_add(offset).cast_mut();
        let Some(words) = NonNull::new(at(&storage.values, start * 8)) else { failed!() };
        let validity = validity_buf.map(|bits| at(bits, start / 8)).and_then(NonNull::new);
        let bytes = NonNull::from(storage.bytes.as_ref().map_or(&[][..], Buffer::as_slice::<u8>));
        GatherBuffers { owner, words: words.cast(), validity: validity.map(NonNull::cast), bytes }
    }

    pub(crate) fn owner(&self) -> &O {
        &self.owner
    }

    #[inline]
    pub(crate) fn word(&self, row: u32) -> i64 {
        // SAFETY: `owner` keeps the words buffer alive and `new` checked length.
        let words = unsafe { self.words.as_ref() };
        *at!(words, row as usize % BATCH_ROWS_MAX as usize)
    }

    #[inline]
    pub(crate) fn is_valid(&self, row: u32) -> bool {
        let row = row as usize % BATCH_ROWS_MAX as usize;
        self.validity.is_none_or(|bits| {
            // SAFETY: `owner` keeps the validity buffer alive and `new` checked length.
            let bits = unsafe { bits.as_ref() };
            BitSlice::of(bits).get(row)
        })
    }

    #[inline]
    pub(crate) fn string(&self, word: u64) -> &[u8] {
        // SAFETY: `bytes` came from a validated `Built` kept alive by `owner`.
        unsafe { string_at(self.bytes.as_ref(), word) }
    }

    #[inline]
    pub(crate) fn string_ref(&self, word: u64) -> StringRef<'_> {
        #[expect(clippy::cast_possible_truncation, reason = "an offset is its low half")]
        let at = word as u32 as usize;
        // SAFETY: `word` is a valid offset into `self.bytes`.
        let length = unsafe { self.bytes.cast::<u8>().add(at) };
        StringRef { length, bytes: PhantomData }
    }
}

/// Packs strings one at a time into a growing byte buffer, producing a
/// validated [`Built`] without re-scanning.
pub(crate) struct StringPacker {
    words: Unwritten<i64>,
    bytes: SmallVec<u8>,
}

impl StringPacker {
    pub(crate) fn new(env: &Env, words: Unwritten<i64>) -> Result<StringPacker, AllocError> {
        let mut bytes = SmallVec::new(env, 1 << 31)?;
        bytes.extend_from_slice(&[0; 4])?;
        Ok(StringPacker { words, bytes })
    }

    #[inline(never)]
    pub(crate) fn push(&mut self, string: &[u8]) -> Result<(), AllocError> {
        if string.is_empty() {
            self.words.push(0);
            return Ok(());
        }
        let (Ok(at), Ok(len)) = (u32::try_from(self.bytes.len()), u32::try_from(string.len()))
        else {
            return Err(AllocError);
        };
        self.bytes.extend_from_slice(&len.to_le_bytes())?;
        self.bytes.extend_from_slice(string)?;
        self.words.push(i64::from(at));
        Ok(())
    }

    #[cfg(feature = "cast")]
    pub(crate) fn push_written<E>(
        &mut self,
        write: impl FnOnce(&mut SmallVec<u8>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<AllocError>,
    {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(&[0; 4])?;
        write(&mut self.bytes)?;
        let len = self.bytes.len() - start - 4;
        let (Ok(at32), Ok(len32)) = (u32::try_from(start), u32::try_from(len)) else {
            return Err(AllocError.into());
        };
        at_mut!(self.bytes, start..start + 4).copy_from_slice(&len32.to_le_bytes());
        self.words.push(i64::from(at32));
        Ok(())
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn finish(mut self, mut bytes: Unwritten<u8>) -> Built {
        self.words.fill_zeroed();
        bytes.extend_from_slice(&self.bytes);
        Built::new_valid(self.words.finish(), bytes.finish())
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
