//! Containers: what holds values in memory from an `Env`, other than a
//! column's `Buffer`s, which batches share.
//!
//! - `Array`: a fixed number of values, allocated exactly.
//! - `Box` and `ErasedBox`: one value.
//! - `SmallVec`: a growable list, as long as the query, not its data, says.
//! - `InlineVec`: a short list held in place.
//! - `SpillVec`: a list held in place while it's short, and allocated once
//!   it isn't.
//! - `Blocks`: data that grows with the rows, in blocks that never move.
//! - `BitSlice`, `Bitmap` and `RankBitmap`: bits packed in words.

#![allow(unsafe_code)]

use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit};
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use crate::allocator::{AllocError, DeferredDrop, ScopedAllocator, drop_value, layout};
use crate::buffer::{BUFFER_ALIGNMENT_BYTES, Primitive};
use crate::env::{Env, MemoryKind};
/// `len` values, zeroed when made, in one allocation of exactly their size,
/// for data that must be contiguous, such as what a sort splits into slices.
/// It never grows: data that grows goes in `Blocks`.
pub struct Array<T: Primitive> {
    /// Where the values start.
    values: NonNull<T>,
    /// How many values there are.
    len: usize,
    /// What the values came from.
    env: NonNull<Env>,
    /// Says it owns `T`s, for the drop checker.
    owns: PhantomData<T>,
}

impl<T: Primitive> Array<T> {
    /// `len` zeroes: fresh memory from the system is zero already, so a big
    /// one costs nothing to make.
    pub fn zeroed(env: &Env, len: usize) -> Result<Array<T>, AllocError> {
        Array::allocate(env, len, true)
    }

    /// `len` values, value `i` being `value(i)`, each written once.
    pub fn from_fn(
        env: &Env,
        len: usize,
        mut value: impl FnMut(usize) -> T,
    ) -> Result<Array<T>, AllocError> {
        let array = Array::<T>::allocate(env, len, false)?;
        for i in 0..len {
            // SAFETY: there's room for `len` values.
            unsafe { array.values.as_ptr().add(i).write(value(i)) };
        }
        Ok(array)
    }

    /// No values, which allocates nothing.
    pub fn empty(env: &Env) -> Array<T> {
        let values = NonNull::<Aligned>::dangling().cast();
        Array { values, len: 0, env: NonNull::from(env), owns: PhantomData }
    }

    /// Room for `len` values, not written.
    ///
    /// # Safety
    ///
    /// No value may be read before it's written.
    pub unsafe fn uninit(env: &Env, len: usize) -> Result<Array<T>, AllocError> {
        Array::allocate(env, len, false)
    }

    /// The `Env` the values came from, which frees them, and grows a
    /// `SmallVec`'s.
    fn env(&self) -> &Env {
        // SAFETY: an `Env` outlives what's allocated from it.
        unsafe { self.env.as_ref() }
    }

    /// Where the values start, for writing values that aren't `T`, such as
    /// a `SmallVec`'s.
    pub fn as_non_null(&self) -> NonNull<T> {
        self.values
    }

    /// Room for `len` values, zeroed if `zeroed`, else unwritten: callers
    /// that don't zero write each value before it's read.
    fn allocate(env: &Env, len: usize, zeroed: bool) -> Result<Array<T>, AllocError> {
        let bytes = size_of::<T>().checked_mul(len).ok_or(AllocError)?;
        let values = match bytes {
            0 => return Ok(Array::empty(env)),
            _ => allocate_bytes(env, bytes, zeroed)?.cast(),
        };
        Ok(Array { values, len, env: NonNull::from(env), owns: PhantomData })
    }
}

impl<T: Primitive> Deref for Array<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `len` values, all written: zeroed, or by `from_fn`.
        unsafe { core::slice::from_raw_parts(self.values.as_ptr(), self.len) }
    }
}

impl<T: Primitive> DerefMut for Array<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and this is the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.values.as_ptr(), self.len) }
    }
}

impl<T: Primitive> Drop for Array<T> {
    /// Out of line, so dropping one, or a `SmallVec`, is a call.
    #[inline(never)]
    fn drop(&mut self) {
        let bytes = size_of::<T>() * self.len;
        if bytes != 0 {
            // SAFETY: allocated by `allocate_bytes`, with these bytes, from
            // this `Env`, which outlives it.
            unsafe { free_bytes(self.env.as_ref(), self.values.cast(), bytes) };
        }
    }
}

/// A type with the strictest alignment an `Array`'s values can have, even
/// when it holds another type's, as a `SmallVec`'s does. An empty one
/// allocates nothing, but its values must still start at an aligned
/// address, as slices of them need: a dangling pointer to this is that
/// address.
#[repr(align(64))]
struct Aligned;

// `repr(align)` takes only a literal, so this checks it's the buffers'
// alignment.
const _: () = assert!(align_of::<Aligned>() == BUFFER_ALIGNMENT_BYTES);

/// `bytes` of memory, zeroed if `zeroed`. Out of line, and of no type, so
/// every `Array` and `Box` shares it.
#[inline(never)]
pub(crate) fn allocate_bytes(
    env: &Env,
    bytes: usize,
    zeroed: bool,
) -> Result<NonNull<u8>, AllocError> {
    let layout = layout(bytes)?;
    let alloc = env.allocator(MemoryKind::Base);
    if zeroed { alloc.allocate_zeroed(layout) } else { alloc.allocate(layout) }
}

/// Frees `bytes` at `values`.
///
/// # Safety
///
/// They must be from `allocate_bytes`, with `env`.
#[inline(never)]
pub(crate) unsafe fn free_bytes(env: &Env, values: NonNull<u8>, bytes: usize) {
    let Ok(layout) = layout(bytes) else { failed!() };
    // SAFETY: as the caller promises.
    unsafe { env.allocator(MemoryKind::Base).deallocate(values, layout) };
}

/// The value lives in memory taken as an `Array`'s is, and remembers its
/// `Env`, so a `Box` isn't generic over it. It holds no length, as an
/// `Array` would: a `Box<T>`'s is a `T`'s.
pub struct Box<T> {
    value: NonNull<T>,
    env: NonNull<Env>,
}

impl<T> Box<T> {
    pub fn new(env: &Env, value: T) -> Result<Box<T>, AllocError> {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let value_ptr = match size_of::<T>() {
            0 => NonNull::dangling(),
            bytes => allocate_bytes(env, bytes, false)?.cast::<T>(),
        };
        // SAFETY: there's room for a `T`, aligned for it.
        unsafe { value_ptr.write(value) };
        Ok(Box { value: value_ptr, env: NonNull::from(env) })
    }

    /// Forgets the value's type, keeping what's needed to drop it.
    pub fn erase(self) -> ErasedBox {
        let this = ManuallyDrop::new(self);
        ErasedBox { value: this.value.cast(), env: this.env, drop: drop_and_free::<T> }
    }
}

/// Drops the `T` at `value` and frees its memory.
///
/// # Safety
///
/// `value` must be a `Box<T>`'s, from `env`, and not used again.
unsafe fn drop_and_free<T>(value: NonNull<()>, env: &Env) {
    let value = value.cast::<T>();
    // SAFETY: as the caller promises.
    unsafe {
        value.drop_in_place();
        if size_of::<T>() != 0 {
            free_bytes(env, value.cast(), size_of::<T>());
        }
    }
}

impl<T> Deref for Box<T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: the value was written by `new`, and lives as long as `self`.
        unsafe { self.value.as_ref() }
    }
}

impl<T> DerefMut for Box<T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as in `deref`, and this is the only reference.
        unsafe { self.value.as_mut() }
    }
}

impl<T> Drop for Box<T> {
    fn drop(&mut self) {
        // SAFETY: the value is this `Box`'s, from its `Env`, which outlives
        // it, and isn't used again.
        unsafe { drop_and_free::<T>(self.value.cast(), self.env.as_ref()) };
    }
}

/// A value of a type only its maker knows, which it drops.
pub struct ErasedBox {
    /// The value, of the type `drop` was made for.
    value: NonNull<()>,
    /// What the value's memory came from.
    env: NonNull<Env>,
    /// Drops the value and frees its memory.
    drop: unsafe fn(NonNull<()>, &Env),
}

impl ErasedBox {
    /// The value, for code that knows its type to cast back.
    pub fn as_ptr(&self) -> NonNull<()> {
        self.value
    }
}

impl Drop for ErasedBox {
    fn drop(&mut self) {
        // SAFETY: `drop` was made for the value's type, runs once, and the
        // `Env` outlives what's allocated from it.
        unsafe { (self.drop)(self.value, self.env.as_ref()) }
    }
}

/// The most values a `SmallVec` can hold: for lists only the budget bounds.
pub const SMALL_VEC_MAX: usize = 1 << 31;

/// A list of things a query has as many of as its text or its constants
/// say, such as plan nodes, a footer's columns or a pipeline's steps: never
/// as many as its rows. Data that grows with the rows goes in an `Array`,
/// if its size is known, or in `Blocks`. It stays small rather than fast:
/// what doesn't depend on its values' type is shared by every `SmallVec`,
/// not copied for each type.
///
/// Every `SmallVec` has a most values it can hold, `max`, a power of two. One
/// made by `new` grows towards it as needed, doubling; one made by `fixed`
/// has room for `max` from the start, and never grows.
#[repr(transparent)]
pub struct SmallVec<T> {
    raw: RawVec,
    values: PhantomData<T>,
}

/// A `SmallVec`'s memory and counts, which don't depend on its values' type.
/// Its counts are `u32`s, so a `SmallVec` is four words.
pub(crate) struct RawVec {
    /// Room for a power of two values, or none before any are added, the
    /// first `len` of them written. Dropped by `SmallVec`'s drop, so a
    /// `SmallVec` is dropped in one call.
    memory: ManuallyDrop<Array<u8>>,
    /// How many values there are.
    len: u32,
    /// The most values that can ever fit, a power of two.
    max: u32,
}

impl<T> SmallVec<T> {
    /// An empty `SmallVec` that can grow to `max` values. It allocates
    /// nothing until a value is added, so never fails: a `Result` only so
    /// callers can treat every constructor alike.
    #[inline]
    pub fn new(env: &Env, max: usize) -> Result<SmallVec<T>, AllocError> {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        check!(max.is_power_of_two());
        let Ok(max) = u32::try_from(max) else { failed!() };
        let raw = RawVec { memory: ManuallyDrop::new(Array::empty(env)), len: 0, max };
        Ok(SmallVec { raw, values: PhantomData })
    }

    /// An empty `SmallVec` with room for `len` values, rounded up, that never
    /// grows: for lists whose length is known.
    #[inline]
    pub fn fixed(env: &Env, len: usize) -> Result<SmallVec<T>, AllocError> {
        SmallVec::empty(env, len, len)
    }

    /// An empty `SmallVec` owned by `scoped`, growing up to `max` values.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "allocates fresh non-aliasing storage")]
    pub fn new_in<'p>(
        scoped: &'p ScopedAllocator<'_>,
        max: usize,
    ) -> Result<&'p mut SmallVec<T>, AllocError> {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let raw =
            RawVec::new_in(scoped, size_of::<T>(), 0, max, <SmallVec<T> as DeferredDrop>::DROP)?;
        // SAFETY: `SmallVec<T>` is `#[repr(transparent)]` over `RawVec`.
        Ok(unsafe { &mut *raw.cast::<SmallVec<T>>().as_ptr() })
    }

    /// An empty `SmallVec` owned by `scoped`, with room for `len` values,
    /// rounded up, that never grows.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "allocates fresh non-aliasing storage")]
    pub fn fixed_in<'p>(
        scoped: &'p ScopedAllocator<'_>,
        len: usize,
    ) -> Result<&'p mut SmallVec<T>, AllocError> {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let raw =
            RawVec::new_in(scoped, size_of::<T>(), len, len, <SmallVec<T> as DeferredDrop>::DROP)?;
        // SAFETY: `SmallVec<T>` is `#[repr(transparent)]` over `RawVec`.
        Ok(unsafe { &mut *raw.cast::<SmallVec<T>>().as_ptr() })
    }

    /// The `Env` its values come from.
    pub fn env(&self) -> &Env {
        self.raw.memory.env()
    }

    /// An empty `SmallVec` that allocates nothing and never grows.
    pub fn none(env: &Env) -> SmallVec<T> {
        let raw = RawVec { memory: ManuallyDrop::new(Array::empty(env)), len: 0, max: 0 };
        SmallVec { raw, values: PhantomData }
    }

    /// `values`, in a `SmallVec` that never grows.
    #[inline]
    pub fn fixed_from(
        env: &Env,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<SmallVec<T>, AllocError> {
        let mut vec = SmallVec::fixed(env, values.len())?;
        vec.extend_within(values);
        Ok(vec)
    }

    /// Adds `values` at the end, as many as there's room for without
    /// growing: an iterator can claim a wrong length, so it can't overrun.
    #[inline]
    pub fn extend_within(&mut self, values: impl Iterator<Item = T>) {
        for value in values.take(self.capacity() - self.raw.len()) {
            // SAFETY: `len` is below the capacity.
            unsafe { self.slot(self.raw.len()).write(value) };
            self.raw.len += 1;
        }
    }

    pub fn capacity(&self) -> usize {
        self.raw.memory.len() / size_of::<T>()
    }

    /// An empty `SmallVec` with room for `capacity` values, 0 or `max`,
    /// rounded up.
    #[inline]
    fn empty(env: &Env, capacity: usize, max: usize) -> Result<SmallVec<T>, AllocError> {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        Ok(SmallVec { raw: RawVec::new(env, size_of::<T>(), capacity, max)?, values: PhantomData })
    }

    /// Where value `i` goes.
    fn slot(&self, i: usize) -> NonNull<T> {
        // SAFETY: callers only ask for places within the capacity.
        unsafe { self.raw.memory.as_non_null().cast::<T>().add(i) }
    }

    /// Adds `value` at the end, growing if full. Fails, dropping `value`, if
    /// the `SmallVec` holds `max` values or can't grow.
    pub fn push(&mut self, value: T) -> Result<(), AllocError> {
        let slot = self.raw.next_slot(size_of::<T>())?;
        // SAFETY: `next_slot` made room for a value there, and counted it.
        unsafe { slot.cast::<T>().write(value) };
        Ok(())
    }

    /// Adds copies of `values` at the end, in one go, growing if there isn't
    /// room. Fails, adding none, if that would take it past `max` or it
    /// can't grow.
    #[inline]
    pub fn extend_from_slice(&mut self, values: &[T]) -> Result<(), AllocError>
    where
        T: Copy,
    {
        // SAFETY: `values` doesn't borrow `self`, and `T: Copy`.
        unsafe { self.raw.extend_bytes(size_of::<T>(), NonNull::from(values).cast(), values.len()) }
    }

    /// Adds `count` zeros at the end, growing if there isn't room. Fails,
    /// adding none, if that would take it past `max` or it can't grow.
    #[inline]
    pub fn extend_zeroed(&mut self, count: usize) -> Result<(), AllocError>
    where
        T: Primitive,
    {
        self.raw.extend_zeroed_bytes(size_of::<T>(), count)
    }

    /// Empties it and frees its memory, so it holds no more than one made by
    /// `new`.
    #[inline]
    pub fn free(&mut self)
    where
        T: Primitive,
    {
        self.raw.free();
    }

    /// Makes room for `additional` more values, growing if there isn't
    /// any. Fails if that would take it past `max` or it can't grow.
    #[inline]
    pub fn reserve(&mut self, additional: usize) -> Result<(), AllocError> {
        self.raw.reserve(size_of::<T>(), additional)
    }

    /// Empties it, dropping its values and keeping its memory.
    pub fn clear(&mut self) {
        let values = core::ptr::slice_from_raw_parts_mut(self.slot(0).as_ptr(), self.raw.len());
        self.raw.len = 0;
        // SAFETY: the first `len` values were written, and are no longer
        // counted, so they're dropped once.
        unsafe { values.drop_in_place() };
    }

    /// A fixed `SmallVec` copied from `values` via `memcpy`.
    #[inline]
    pub fn from_slice(env: &Env, values: &[T]) -> Result<SmallVec<T>, AllocError>
    where
        T: Copy,
    {
        let mut vec = SmallVec::fixed(env, values.len())?;
        vec.extend_from_slice(values)?;
        Ok(vec)
    }

    /// Keeps the first `len` values, forgetting the rest.
    #[inline]
    pub fn truncate(&mut self, len: usize)
    where
        T: Copy,
    {
        self.raw.truncate(len);
    }

    pub fn pop(&mut self) -> Option<T> {
        self.raw.len = self.raw.len.checked_sub(1)?;
        // SAFETY: the value at the old last place was written, and is no
        // longer counted, so it's moved out once.
        Some(unsafe { self.slot(self.raw.len()).read() })
    }

    /// Keeps the values `keep` says to, in order, dropping the rest.
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let len = self.raw.len();
        // Counted as empty while values move, so a panic in `keep` leaks
        // rather than drops twice.
        self.raw.len = 0;
        let mut kept = 0;
        for i in 0..len {
            // SAFETY: values below `len` were written, and each is read or
            // dropped once here; `kept` never passes `i`.
            unsafe {
                let value = self.slot(i);
                if keep(value.as_ref()) {
                    if kept != i {
                        self.slot(kept).write(value.read());
                    }
                    kept += 1;
                } else {
                    value.drop_in_place();
                }
            }
        }
        self.raw.set_len(kept);
    }
}

impl RawVec {
    /// Room for `capacity` values of `item` bytes, and at most `max`, which
    /// is at least `capacity`: both rounded up to a power of two, but for a
    /// `capacity` of 0.
    #[inline(never)]
    pub(crate) fn new(
        env: &Env,
        item: usize,
        capacity: usize,
        max: usize,
    ) -> Result<RawVec, AllocError> {
        let capacity = if capacity == 0 { 0 } else { capacity.next_power_of_two() };
        let Ok(max) = u32::try_from(max.next_power_of_two()) else { return Err(AllocError) };
        // SAFETY: a `SmallVec` reads only the values below `len`, which it
        // has written.
        let memory = unsafe { RawVec::room(env, item, capacity)? };
        Ok(RawVec { memory: ManuallyDrop::new(memory), len: 0, max })
    }

    /// Allocates a `RawVec` in `scoped` and links its destructor.
    #[inline(never)]
    fn new_in(
        scoped: &ScopedAllocator<'_>,
        item: usize,
        capacity: usize,
        max: usize,
        drop: unsafe fn(NonNull<()>),
    ) -> Result<NonNull<RawVec>, AllocError> {
        let mut raw = RawVec::new(scoped.env_for_container(), item, capacity, max)?;
        let Ok(slot) = scoped.alloc_node(size_of::<RawVec>(), false, Some(drop)) else {
            raw.free();
            return Err(AllocError);
        };
        let ptr = slot.cast::<RawVec>();
        // SAFETY: `ptr` is aligned and writable for one `RawVec`.
        unsafe { ptr.write(raw) };
        Ok(ptr)
    }

    fn len(&self) -> usize {
        self.len as usize
    }

    /// Frees the memory, without dropping the values in it, for `memory`.
    fn replace(&mut self, memory: Array<u8>) {
        // SAFETY: the old memory isn't used again.
        unsafe { ManuallyDrop::drop(&mut self.memory) };
        self.memory = ManuallyDrop::new(memory);
    }

    /// Counts `len` values, at most `max`.
    fn set_len(&mut self, len: usize) {
        check!(len <= self.max as usize);
        #[expect(clippy::cast_possible_truncation, reason = "at most `max`")]
        let len = len as u32;
        self.len = len;
    }

    /// Unwritten memory for `capacity` values of `item` bytes.
    ///
    /// # Safety
    ///
    /// As for `Array::uninit`: no value may be read before it's written.
    unsafe fn room(env: &Env, item: usize, capacity: usize) -> Result<Array<u8>, AllocError> {
        let bytes = item.checked_mul(capacity).ok_or(AllocError)?;
        // SAFETY: upheld by the caller.
        unsafe { Array::uninit(env, bytes) }
    }

    /// Where the next value of `item` bytes goes, growing if full, and
    /// counted: the caller writes it. Out of line, so each type's `push` is
    /// only that write.
    #[inline(never)]
    fn next_slot(&mut self, item: usize) -> Result<NonNull<u8>, AllocError> {
        if self.len() * item == self.memory.len() {
            self.make_room(item, 1)?;
        }
        // SAFETY: there's room for a value at `len`.
        let slot = unsafe { self.memory.as_non_null().add(self.len() * item) };
        self.len += 1;
        Ok(slot)
    }

    /// Empties it and frees its memory without dropping values.
    #[inline(never)]
    pub(crate) fn free(&mut self) {
        self.replace(Array::empty(self.memory.env()));
        self.len = 0;
    }

    /// Keeps the first `len` values without dropping the rest.
    #[inline(never)]
    fn truncate(&mut self, len: usize) {
        check!(len <= self.len());
        #[expect(clippy::cast_possible_truncation, reason = "at most `self.len`")]
        {
            self.len = len as u32;
        }
    }

    /// Drops every element using `drop_elem` and frees the backing allocation.
    ///
    /// # Safety
    ///
    /// `item` must be `size_of::<T>()` and `drop_elem` must be `drop_value::<T>`
    /// for the `SmallVec<T>` owning this `RawVec`.
    #[inline(never)]
    unsafe fn drop_elements(&mut self, item: usize, drop_elem: unsafe fn(NonNull<()>)) {
        let base = self.memory.as_non_null();
        let len = self.len();
        self.len = 0;
        for i in 0..len {
            // SAFETY: element `i` was initialized and is dropped once.
            unsafe { drop_elem(base.add(i * item).cast()) };
        }
        // SAFETY: backing memory is freed once after elements are dropped.
        unsafe { ManuallyDrop::drop(&mut self.memory) };
    }

    /// Makes room for `additional` more values of `item` bytes.
    #[inline(never)]
    fn reserve(&mut self, item: usize, additional: usize) -> Result<(), AllocError> {
        if additional > self.memory.len() / item - self.len() {
            self.make_room(item, additional)?;
        }
        Ok(())
    }

    /// Makes room for `count` more values of `item` bytes and returns where
    /// they go, advancing `len`.
    #[inline(never)]
    fn extend_slots(&mut self, item: usize, count: usize) -> Result<NonNull<u8>, AllocError> {
        self.reserve(item, count)?;
        let at = self.len();
        // SAFETY: `reserve` ensured room for `count` values from `at`.
        let slot = unsafe { self.memory.as_non_null().add(at * item) };
        self.set_len(at + count);
        Ok(slot)
    }

    /// Copies `count` values of `item` bytes from `src` to the end.
    ///
    /// # Safety
    ///
    /// `src` must be valid for `count * item` bytes and not overlap `self`.
    #[inline(never)]
    unsafe fn extend_bytes(
        &mut self,
        item: usize,
        src: NonNull<u8>,
        count: usize,
    ) -> Result<(), AllocError> {
        let dst = self.extend_slots(item, count)?;
        // SAFETY: `extend_slots` made room for `count * item` bytes, and `src`
        // satisfies the caller's contract.
        unsafe { dst.copy_from_nonoverlapping(src, count * item) };
        Ok(())
    }

    /// Appends `count` zeroed values of `item` bytes.
    #[inline(never)]
    fn extend_zeroed_bytes(&mut self, item: usize, count: usize) -> Result<(), AllocError> {
        let dst = self.extend_slots(item, count)?;
        // SAFETY: `extend_slots` made room for `count * item` bytes.
        unsafe { dst.write_bytes(0, count * item) };
        Ok(())
    }

    /// Grows so `additional` more values of `item` bytes fit, unless that's
    /// past `max`.
    #[cold]
    #[inline(never)]
    fn make_room(&mut self, item: usize, additional: usize) -> Result<(), AllocError> {
        let needed = self.len().checked_add(additional).ok_or(AllocError)?;
        if needed > self.max as usize {
            return Err(AllocError);
        }
        // Powers of two up to `max` stay powers of two up to `max`.
        let capacity = self.memory.len() / item;
        let doubled = if capacity == 0 { 4 } else { capacity * 2 };
        let capacity = doubled.max(needed.next_power_of_two()).min(self.max as usize);
        // SAFETY: the first `len` values are copied in below, and the rest
        // are read only once written.
        let to = unsafe { RawVec::room(self.memory.env(), item, capacity)? };
        // SAFETY: both hold at least `len` values. They're moved, not
        // dropped, and the old memory is freed when replaced.
        unsafe {
            to.as_non_null().copy_from_nonoverlapping(self.memory.as_non_null(), self.len() * item);
        }
        self.replace(to);
        Ok(())
    }
}

/// Text in a `SmallVec`, appended a `str` at a time, so it's always whole
/// `str`s and read as one without checking.
pub struct SmallString {
    /// The bytes of the `str`s appended.
    bytes: SmallVec<u8>,
}

impl SmallString {
    /// Room for up to `max` bytes, a power of two.
    pub fn new(env: &Env, max: usize) -> Result<SmallString, AllocError> {
        Ok(SmallString { bytes: SmallVec::new(env, max)? })
    }

    /// Room for exactly `len` bytes, which never grows.
    pub fn fixed(env: &Env, len: usize) -> Result<SmallString, AllocError> {
        Ok(SmallString { bytes: SmallVec::fixed(env, len)? })
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Appends `parts`, one after another, or fails, appending none of them.
    #[inline]
    pub fn push_strs(&mut self, parts: &[&str]) -> Result<(), AllocError> {
        let len = parts.iter().map(|part| part.len()).sum();
        self.bytes.reserve(len)?;
        for part in parts {
            self.bytes.extend_from_slice(part.as_bytes())?;
        }
        Ok(())
    }

    pub fn as_str(&self) -> &str {
        // SAFETY: the bytes are whole `str`s appended one after another.
        unsafe { core::str::from_utf8_unchecked(&self.bytes) }
    }
}

impl<T> Deref for SmallVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: the first `len` values were written by `push`.
        unsafe { core::slice::from_raw_parts(self.slot(0).as_ptr(), self.raw.len()) }
    }
}

impl<T> DerefMut for SmallVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and this is the only reference.
        unsafe { core::slice::from_raw_parts_mut(self.slot(0).as_ptr(), self.raw.len()) }
    }
}

/// Frees a `RawVec`'s backing buffer without dropping its elements. Shared by
/// every `SmallVec<T>` whose `T` has no destructor.
///
/// # Safety
///
/// `this` must point to an initialized `RawVec` (or `SmallVec<T>` where
/// `!core::mem::needs_drop::<T>()`) and must not be used after.
#[inline(never)]
unsafe fn drop_raw_vec(this: NonNull<()>) {
    // SAFETY: upheld by the caller.
    unsafe { this.cast::<RawVec>().as_mut().free() };
}

impl<T> DeferredDrop for SmallVec<T> {
    const DROP: unsafe fn(NonNull<()>) =
        if core::mem::needs_drop::<T>() { drop_value::<Self> } else { drop_raw_vec };
}

impl<T> Drop for SmallVec<T> {
    #[inline(never)]
    fn drop(&mut self) {
        if const { core::mem::needs_drop::<T>() } {
            // SAFETY: `size_of::<T>()` and `drop_value::<T>` match `self`.
            unsafe { self.raw.drop_elements(size_of::<T>(), drop_value::<T>) };
        } else {
            // SAFETY: elements need no drop; memory is freed once.
            unsafe { ManuallyDrop::drop(&mut self.raw.memory) };
        }
    }
}

/// A list that only grows, a value at a time, such as a tree's nodes, in
/// blocks of `N` values, a power of two, that never move: adding a value is
/// a write, and nothing is copied as it grows. A block is added only once
/// every one before it is full, so each value below `len` in a block is
/// written. A value pushed with no room, as when the next block couldn't be
/// had, overwrites one of the last block's, all written before it was full,
/// and reading past the room fails a check.
pub struct BlockList<T: Copy, const N: usize> {
    /// The first block, held directly, so reading it is the fast path.
    first: Array<u8>,
    /// The blocks after the first.
    rest: SmallVec<Array<u8>>,
    /// The last block, which is being filled.
    current: NonNull<T>,
    /// How many values were pushed, counting any past the room.
    len: u32,
    /// How many values the blocks have room for.
    room: u32,
    /// The type of its values, which its blocks hold as bytes.
    values: PhantomData<T>,
}

impl<T: Copy, const N: usize> BlockList<T, N> {
    /// An empty list of up to `blocks` blocks.
    pub fn new(env: &Env, blocks: usize) -> Result<BlockList<T, N>, AllocError> {
        const {
            assert!(N.is_power_of_two() && N >= 2 && size_of::<T>() > 0);
            assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES);
        };
        check!(blocks >= 1 && blocks <= u32::MAX as usize / N);
        let first = BlockList::<T, N>::block(env)?;
        let current = first.as_non_null().cast();
        let rest = SmallVec::new(env, (blocks - 1).max(1).next_power_of_two())?;
        #[expect(clippy::cast_possible_truncation, reason = "checked above")]
        let room = N as u32;
        Ok(BlockList { first, rest, current, len: 0, room, values: PhantomData })
    }

    /// A block's memory, not written.
    fn block(env: &Env) -> Result<Array<u8>, AllocError> {
        // SAFETY: values are read only below `len`, once written.
        unsafe { Array::uninit(env, N * size_of::<T>()) }
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn blocks(&self) -> usize {
        1 + self.rest.len()
    }

    /// Adds `value` to the last block, at its place masked to within it.
    #[inline]
    pub fn push(&mut self, value: T) {
        // SAFETY: the offset is masked to within the last block.
        unsafe { self.current.add(self.len as usize & (N - 1)).write(value) };
        self.len += 1;
    }

    /// Whether the block being filled just became full, so `grow` must come
    /// before the next `push`.
    #[inline]
    pub fn needs_block(&self) -> bool {
        self.len as usize & (N - 1) == 0
    }

    /// Adds a block to fill, from `env`, which the first came from, once
    /// every block is exactly full: else values below `len` in it would
    /// never have been written.
    #[cold]
    pub fn grow(&mut self, env: &Env) -> Result<(), AllocError> {
        if self.len != self.room {
            return Err(AllocError);
        }
        let block = BlockList::<T, N>::block(env)?;
        let current = block.as_non_null().cast();
        self.rest.push(block)?;
        // Only once the block is held, so it can't point at one freed.
        self.current = current;
        #[expect(clippy::cast_possible_truncation, reason = "at most `u32::MAX`, as `new` checks")]
        let n = N as u32;
        self.room += n;
        Ok(())
    }

    /// Value `index`.
    #[inline]
    pub fn get(&self, index: u32) -> T {
        check!(index < self.len && index < self.room);
        let index = index as usize;
        let block = match index / N {
            0 => &self.first,
            block => at!(self.rest, block - 1),
        };
        // SAFETY: values below `len` and `room` are written, each in its
        // block, as a block is added only once the ones before are full.
        unsafe { block.as_non_null().cast::<T>().add(index & (N - 1)).read() }
    }
}

/// A short list with a known most, such as a node's children or a sort's
/// keys: held in place, so there's no memory to allocate or free.
#[derive(Clone, Copy)]
pub struct InlineVec<T: Copy + Default, const N: usize> {
    values: [T; N],
    len: u32,
}

impl<T: Copy + Default, const N: usize> InlineVec<T, N> {
    pub fn new() -> InlineVec<T, N> {
        InlineVec { values: [T::default(); N], len: 0 }
    }

    /// `values`, failing as running out of memory if there are more than
    /// `N`, as a full `SmallVec` does.
    pub fn from_slice(values: &[T]) -> Result<InlineVec<T, N>, AllocError> {
        let mut list = InlineVec::new();
        let Some(room) = list.values.get_mut(..values.len()) else { return Err(AllocError) };
        room.copy_from_slice(values);
        #[expect(clippy::cast_possible_truncation, reason = "at most `N`")]
        let len = values.len() as u32;
        list.len = len;
        Ok(list)
    }
}

impl<T: Copy + Default, const N: usize> Default for InlineVec<T, N> {
    fn default() -> InlineVec<T, N> {
        InlineVec::new()
    }
}

impl<T: Copy + Default, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        at!(self.values, ..self.len as usize)
    }
}

impl<T: Copy + Default, const N: usize> DerefMut for InlineVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        at_mut!(self.values, ..self.len as usize)
    }
}

/// A list most queries keep short but none bound: its first `N` values are
/// held in place, then all of them move to memory from its `Env`.
pub struct SpillVec<'e, T: Copy, const N: usize> {
    /// The values, until it has more than `N`: the first `len` are written.
    inline: [MaybeUninit<T>; N],
    /// How many values `inline` holds.
    len: u32,
    /// Every value, once it has more than `N`.
    spilled: Option<Spilled>,
    /// What it spills into.
    env: &'e Env,
    /// The most values it can hold, a power of two.
    max: usize,
    /// The type of its values, which `spilled` holds as bytes.
    values: PhantomData<T>,
}

/// A `SpillVec`'s values once spilled, of no type, so every `SpillVec`
/// shares the code that grows and frees them. They're `Copy`, so freeing
/// drops none.
struct Spilled(RawVec);

impl Spilled {
    /// Spills the `count` values of `item` bytes at `values` into `into`,
    /// with room for twice as many, and at most `max`.
    ///
    /// # Safety
    ///
    /// `values` must point to `count` values of `item` bytes.
    #[cold]
    #[inline(never)]
    unsafe fn spill(
        into: &mut Option<Spilled>,
        env: &Env,
        (item, max): (usize, usize),
        (values, count): (NonNull<u8>, usize),
    ) -> Result<(), AllocError> {
        let room = Spilled::room(into, env, (item, max), (count, 2 * count))?;
        // SAFETY: there's room for `count` values, guaranteed by the caller
        // to be at `values`.
        unsafe { room.copy_from_nonoverlapping(values, count * item) };
        Ok(())
    }

    /// Room in `into` for `capacity` values of `item` bytes, and at most
    /// `max`, of which the first `len` are counted but not written.
    #[cold]
    #[inline(never)]
    fn room(
        into: &mut Option<Spilled>,
        env: &Env,
        (item, max): (usize, usize),
        (len, capacity): (usize, usize),
    ) -> Result<NonNull<u8>, AllocError> {
        let mut raw = RawVec::new(env, item, capacity, max)?;
        raw.set_len(len);
        let Spilled(raw) = into.insert(Spilled(raw));
        Ok(raw.memory.as_non_null())
    }
}

impl Drop for Spilled {
    fn drop(&mut self) {
        // SAFETY: freed once, here, and the values need no dropping.
        unsafe { ManuallyDrop::drop(&mut self.0.memory) };
    }
}

impl<'e, T: Copy, const N: usize> SpillVec<'e, T, N> {
    /// An empty list that can hold `max` values, rounded up to a power of
    /// two, spilling into `env`.
    pub fn new(env: &'e Env, max: usize) -> SpillVec<'e, T, N> {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let max = max.next_power_of_two();
        let inline = [const { MaybeUninit::uninit() }; N];
        SpillVec { inline, len: 0, spilled: None, env, max, values: PhantomData }
    }

    /// `len` copies of `value`, as a `SpillVec` that can hold `max` values.
    pub fn filled(
        env: &'e Env,
        max: usize,
        len: usize,
        value: T,
    ) -> Result<SpillVec<'e, T, N>, AllocError> {
        let mut list = SpillVec::new(env, max);
        let slots: *mut T = if len <= N {
            #[expect(clippy::cast_possible_truncation, reason = "at most `N`")]
            let held = len as u32;
            list.len = held;
            list.inline.as_mut_ptr().cast()
        } else {
            let room = (size_of::<T>(), list.max);
            Spilled::room(&mut list.spilled, env, room, (len, len))?.cast().as_ptr()
        };
        for i in 0..len {
            // SAFETY: there's room for `len` values at `slots`, and `list`
            // doesn't move until they're written.
            unsafe { slots.add(i).write(value) };
        }
        Ok(list)
    }

    /// Adds `value` at the end, spilling if it has `N`. Fails, dropping
    /// `value`, if it holds `max` values or can't grow.
    #[inline]
    pub fn push(&mut self, value: T) -> Result<(), AllocError> {
        if self.spilled.is_none() {
            if let Some(slot) = self.inline.get_mut(self.len as usize) {
                slot.write(value);
                self.len += 1;
                return Ok(());
            }
            self.spill()?;
        }
        let Some(Spilled(raw)) = &mut self.spilled else { failed!() };
        let slot = raw.next_slot(size_of::<T>())?;
        // SAFETY: `next_slot` made room for a value there, and counted it.
        unsafe { slot.cast::<T>().write(value) };
        Ok(())
    }

    /// Moves the values into memory from the `Env`, which holds them from
    /// then on. `Spilled::spill` does the work, for every type.
    #[cold]
    fn spill(&mut self) -> Result<(), AllocError> {
        let values = (NonNull::from(&self.inline).cast::<u8>(), self.len as usize);
        // SAFETY: the first `len` values are written, and are `Copy`.
        unsafe { Spilled::spill(&mut self.spilled, self.env, (size_of::<T>(), self.max), values) }
    }

    /// The values `inline` holds.
    fn held(&self) -> &[T] {
        let written = at!(self.inline, ..self.len as usize);
        // SAFETY: the first `len` were written, and `MaybeUninit<T>` is laid
        // out as `T`.
        unsafe { &*(core::ptr::from_ref(written) as *const [T]) }
    }

    /// Removes the last value and returns it, if any.
    pub fn pop(&mut self) -> Option<T> {
        let last = *self.last()?;
        self.truncate(self.len() - 1);
        Some(last)
    }

    /// Keeps the first `len` values.
    pub fn truncate(&mut self, len: usize) {
        check!(len <= self.len());
        match &mut self.spilled {
            Some(Spilled(raw)) => raw.set_len(len),
            #[expect(clippy::cast_possible_truncation, reason = "at most `N`")]
            None => self.len = len as u32,
        }
    }
}

impl<T: Copy, const N: usize> Deref for SpillVec<'_, T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match &self.spilled {
            // SAFETY: the first `len` values were written, as `T`s.
            Some(Spilled(raw)) => unsafe {
                core::slice::from_raw_parts(raw.memory.as_non_null().cast().as_ptr(), raw.len())
            },
            None => self.held(),
        }
    }
}

impl<T: Copy, const N: usize> DerefMut for SpillVec<'_, T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if let Some(Spilled(raw)) = &mut self.spilled {
            let values = raw.memory.as_non_null().cast().as_ptr();
            // SAFETY: as in `deref`, and the borrow is unique.
            return unsafe { core::slice::from_raw_parts_mut(values, raw.len()) };
        }
        let written = at_mut!(self.inline, ..self.len as usize);
        // SAFETY: as in `held`.
        unsafe { &mut *(core::ptr::from_mut(written) as *mut [T]) }
    }
}

/// How many records a block holds, as a power of two, so a record's block
/// is its number shifted. A block of 8-byte values is `width` times 2 MB, so
/// huge pages back it whole.
pub(crate) const BLOCK_SHIFT: u32 = if cfg!(test) { 2 } else { 18 };
const BLOCK_RECORDS: usize = 1 << BLOCK_SHIFT;

/// How many records the first block holds at first. It doubles from there
/// until it's a whole block, so small data stays small.
const FIRST_RECORDS: usize = if cfg!(test) { 1 } else { 1 << 10 };

/// The most blocks there can be.
const BLOCKS_MAX: usize = 1 << 16;

/// Where record `i` of `width` values starts, given where each block starts.
///
/// # Safety
///
/// Record `i`'s block must exist.
#[inline]
unsafe fn address<T>(starts: &[*mut T], width: usize, i: usize) -> *mut T {
    if cfg!(debug_assertions) {
        check!(i >> BLOCK_SHIFT < starts.len());
    }
    // SAFETY: as the caller promises, the record's block exists.
    unsafe { starts.get_unchecked(i >> BLOCK_SHIFT).add((i & (BLOCK_RECORDS - 1)) * width) }
}

/// Data that grows, as records of `width` values each, in blocks that never
/// move, so growing never holds the old and the new at once.
pub(crate) struct Blocks<T: Primitive> {
    /// The blocks, as bytes.
    raw: RawBlocks,
    /// How many values a record is.
    width: usize,
    /// Says it holds `T`s.
    holds: PhantomData<T>,
}

/// What `Blocks` keeps that doesn't depend on its values' type, shared by
/// every `Blocks`, as `SmallVec` shares its code.
struct RawBlocks {
    /// The blocks, as bytes: their alignment suits any `Primitive`. `None`
    /// once let go of by `let_go_below` or `free`.
    arrays: SmallVec<Option<Array<u8>>>,
    /// Where each of `arrays` starts.
    starts: SmallVec<*mut u8>,
    /// How many bytes a record is.
    record_bytes: usize,
    /// How many records the first block has room for: `BLOCK_RECORDS` once
    /// there's a second.
    first: usize,
    /// The first block not let go of.
    kept: usize,
    /// How many records there are.
    len: usize,
}

impl RawBlocks {
    fn capacity(&self) -> usize {
        self.first + self.arrays.len().saturating_sub(1) * BLOCK_RECORDS
    }

    /// As `Blocks::reserve`, with a first block of at least `least`
    /// records.
    #[inline(never)]
    fn reserve(&mut self, env: &Env, len: usize, least: usize) -> Result<(), AllocError> {
        while self.capacity() < len {
            // The first block grows, in place of itself, until it's whole.
            let grow = self.first < BLOCK_RECORDS;
            let records = if grow {
                len.next_power_of_two().clamp(least, BLOCK_RECORDS)
            } else {
                BLOCK_RECORDS
            };
            // Everything that can fail comes before anything changes, so a
            // failure leaves the blocks as they were.
            self.arrays.reserve(1)?;
            self.starts.reserve(1)?;
            let mut block = Array::zeroed(env, records * self.record_bytes)?;
            if grow && let Some(Some(old)) = self.arrays.pop() {
                self.starts.pop();
                // All of it, not just the records pushed: any in the room
                // `reserve` made can be written, through `record_ptr`.
                at_mut!(block, ..old.len()).copy_from_slice(&old);
            }
            if grow {
                self.first = records;
            }
            let ptr = block.as_mut_ptr();
            let (Ok(()), Ok(())) = (self.starts.push(ptr), self.arrays.push(Some(block))) else {
                failed!()
            };
        }
        Ok(())
    }

    fn clear(&mut self) {
        check!(self.kept == 0);
        let mut remaining = self.len * self.record_bytes;
        for block in self.arrays.iter_mut() {
            if remaining == 0 {
                break;
            }
            let Some(block) = block else { failed!() };
            let n = remaining.min(block.len());
            at_mut!(block, ..n).fill(0);
            remaining -= n;
        }
        self.len = 0;
    }

    fn let_go_below(&mut self, row: usize) {
        let block = row.min(self.len) >> BLOCK_SHIFT;
        for b in self.kept.min(block)..block {
            *at_mut!(self.arrays, b) = None;
            *at_mut!(self.starts, b) = core::ptr::null_mut();
        }
        self.kept = self.kept.max(block);
    }

    fn free(&mut self) {
        for (block, start) in self.arrays.iter_mut().zip(self.starts.iter_mut()) {
            *block = None;
            *start = core::ptr::null_mut();
        }
        self.kept = self.arrays.len();
    }
}

impl<T: Primitive> Blocks<T> {
    pub(crate) fn new(env: &Env, width: usize) -> Result<Blocks<T>, AllocError> {
        check!(width > 0);
        let raw = RawBlocks {
            arrays: SmallVec::new(env, BLOCKS_MAX)?,
            starts: SmallVec::new(env, BLOCKS_MAX)?,
            record_bytes: width * size_of::<T>(),
            first: 0,
            kept: 0,
            len: 0,
        };
        Ok(Blocks { raw, width, holds: PhantomData })
    }

    /// One record, zeroed, in a block of its own size, as a lone group's
    /// states are.
    pub(crate) fn one(env: &Env, width: usize) -> Result<Blocks<T>, AllocError> {
        let mut blocks = Blocks::new(env, width)?;
        blocks.raw.reserve(env, 1, 1)?;
        blocks.raw.len = 1;
        Ok(blocks)
    }

    pub(crate) fn len(&self) -> usize {
        self.raw.len
    }

    /// Where each block starts: record `i` is `width * (i % BLOCK_RECORDS)`
    /// values into block `i >> BLOCK_SHIFT`.
    fn starts(&self) -> &[*mut T] {
        let starts = &self.raw.starts;
        // SAFETY: pointers to bytes and to `T`s are alike, and every block
        // is aligned for any `Primitive`.
        unsafe { core::slice::from_raw_parts(starts.as_ptr().cast(), starts.len()) }
    }

    /// Drops all records without freeing the backing blocks, re-zeroing
    /// the used portion so future records start zeroed.
    pub(crate) fn clear(&mut self) {
        self.raw.clear();
    }

    /// Extends to at least `len` records, zeroed.
    pub(crate) fn extend_zeroed(&mut self, env: &Env, len: usize) -> Result<(), AllocError> {
        if len > self.raw.len {
            self.reserve(env, len)?;
            self.raw.len = len;
        }
        Ok(())
    }

    /// How many records there's room for.
    pub(crate) fn capacity(&self) -> usize {
        self.raw.capacity()
    }

    /// Makes room for `len` records, zeroed: the first block grows by
    /// doubling until it's whole, then whole blocks are added.
    pub(crate) fn reserve(&mut self, env: &Env, len: usize) -> Result<(), AllocError> {
        self.raw.reserve(env, len, FIRST_RECORDS)
    }

    /// Record `i`'s first value.
    ///
    /// # Safety
    ///
    /// `i` must be below the capacity.
    #[inline]
    unsafe fn record_ptr(&self, i: usize) -> *mut T {
        if cfg!(debug_assertions) {
            check!(i < self.capacity());
        }
        // SAFETY: below the capacity, so its block exists.
        unsafe { address(self.starts(), self.width, i) }
    }

    pub(crate) fn record(&self, i: usize) -> &[T] {
        check!(i >= self.raw.kept * BLOCK_RECORDS && i < self.raw.len);
        // SAFETY: the record exists and its block hasn't been let go of.
        unsafe { core::slice::from_raw_parts(self.record_ptr(i), self.width) }
    }

    /// As `record`, to change it.
    pub(crate) fn record_mut(&mut self, i: usize) -> &mut [T] {
        check!(i >= self.raw.kept * BLOCK_RECORDS && i < self.raw.len);
        // SAFETY: the record exists, its block hasn't been let go of, and the
        // borrow is unique.
        unsafe { core::slice::from_raw_parts_mut(self.record_ptr(i), self.width) }
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Lets go of every block whose records are all below `row`.
    pub(crate) fn let_go_below(&mut self, row: usize) {
        self.raw.let_go_below(row);
    }

    /// Lets go of every block.
    pub(crate) fn free(&mut self) {
        self.raw.free();
    }

    /// Every record there's room for, to read and change by number, and to
    /// add to.
    pub(crate) fn records(&mut self) -> Records<'_, T> {
        check!(self.raw.kept == 0);
        let capacity = self.capacity();
        let RawBlocks { starts, len, .. } = &mut self.raw;
        // SAFETY: as in `starts`, and `kept == 0` so no block was let go of.
        let starts = unsafe { core::slice::from_raw_parts(starts.as_ptr().cast(), starts.len()) };
        let width = self.width;
        Records { starts, stride: width, offset: 0, width, capacity, len, borrows: PhantomData }
    }
}

impl Blocks<u8> {
    /// Appends `count` records, passing each block's slice of whole records
    /// and its first record's number to `write`.
    pub(crate) fn extend(
        &mut self,
        env: &Env,
        count: u32,
        mut write: impl FnMut(u32, &mut [u8]),
    ) -> Result<(), AllocError> {
        check!(self.raw.kept == 0);
        let end = self.raw.len.checked_add(count as usize).ok_or(AllocError)?;
        self.reserve(env, end)?;
        let stride = self.width;
        while self.raw.len < end {
            let block = self.raw.len >> BLOCK_SHIFT;
            let at = self.raw.len & (BLOCK_RECORDS - 1);
            let block_len = if block == 0 { self.raw.first } else { BLOCK_RECORDS };
            let take = (block_len - at).min(end - self.raw.len);
            let Some(bytes) = at_mut!(self.raw.arrays, block) else { failed!() };
            #[expect(clippy::cast_possible_truncation, reason = "callers stay within u32 rows")]
            let first = self.raw.len as u32;
            write(first, at_mut!(bytes, at * stride..(at + take) * stride));
            self.raw.len += take;
        }
        Ok(())
    }

    /// Calls `write` with the written records of each block and its first
    /// record's number.
    pub(crate) fn for_each_block_mut(&mut self, mut write: impl FnMut(u32, &mut [u8])) {
        check!(self.raw.kept == 0);
        let stride = self.width;
        let mut first = 0usize;
        for (i, block) in self.raw.arrays.iter_mut().enumerate() {
            if first >= self.raw.len {
                break;
            }
            let block_len = if i == 0 { self.raw.first } else { BLOCK_RECORDS };
            let rows = block_len.min(self.raw.len - first);
            let Some(bytes) = block else { failed!() };
            #[expect(clippy::cast_possible_truncation, reason = "callers stay within u32 rows")]
            let first_u32 = first as u32;
            write(first_u32, at_mut!(bytes, ..rows * stride));
            first += rows;
        }
    }
}

/// The greatest of `numbers`, or 0: out of line, so each loop that checks
/// numbers shares one copy of its vectorized loop.
#[inline(never)]
fn most(numbers: &[u32]) -> usize {
    numbers.iter().fold(0, |max, &i| max.max(i)) as usize
}

/// The records a `Blocks` has room for, borrowed to read and change by
/// number: `width` values of each from `offset`. Every one exists, zeroed
/// until written, so a batch's numbers are checked once, against how many
/// there are, and each record is then reached without a check.
pub(crate) struct Records<'a, T: Primitive> {
    /// Where each block starts, as `Blocks::starts` says.
    starts: &'a [*mut T],
    /// How many values a whole record is.
    stride: usize,
    /// Where in a record the values reached start.
    offset: usize,
    /// How many values of each record are reached.
    width: usize,
    /// How many records there's room for.
    capacity: usize,
    /// How many records have been added.
    len: &'a mut usize,
    /// Borrows the records, uniquely.
    borrows: PhantomData<&'a mut T>,
}

impl<'a, T: Primitive> Records<'a, T> {
    /// The `width` values from `offset` of each record reached.
    pub(crate) fn fields(self, offset: usize, width: usize) -> Records<'a, T> {
        check!(offset + width <= self.width);
        Records { offset: self.offset + offset, width, ..self }
    }

    /// The same records, borrowed for less long.
    pub(crate) fn reborrow(&mut self) -> Records<'_, T> {
        Records {
            starts: self.starts,
            stride: self.stride,
            offset: self.offset,
            width: self.width,
            capacity: self.capacity,
            len: &mut *self.len,
            borrows: PhantomData,
        }
    }

    /// How many records have been added.
    pub(crate) fn len(&self) -> usize {
        *self.len
    }

    /// How many values each record reached has.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Adds a record, zeroed, in the room there is, and returns its values.
    pub(crate) fn push(&mut self) -> &mut [T] {
        let i = *self.len;
        check!(i < self.capacity);
        *self.len += 1;
        // SAFETY: the record exists, checked above, and the borrow is unique.
        unsafe { core::slice::from_raw_parts_mut(self.at(i), self.width) }
    }

    /// Record `i`'s values.
    pub(crate) fn get(&self, i: usize) -> &[T] {
        check!(i < self.capacity);
        // SAFETY: the record exists, checked above.
        unsafe { core::slice::from_raw_parts(self.at(i), self.width) }
    }

    /// As `get`, to change them.
    pub(crate) fn get_mut(&mut self, i: usize) -> &mut [T] {
        check!(i < self.capacity);
        // SAFETY: the record exists, checked above, and the borrow is unique.
        unsafe { core::slice::from_raw_parts_mut(self.at(i), self.width) }
    }

    /// Copies record `from`'s values into record `to`.
    pub(crate) fn copy_within(&mut self, from: usize, to: usize) {
        check!(from < self.capacity && to < self.capacity);
        // SAFETY: both records exist, checked above, and `copy` handles overlap.
        unsafe { core::ptr::copy(self.at(from), self.at(to), self.width) }
    }

    /// The first `width` values of the record of each of `numbers`.
    #[inline]
    pub(crate) fn each<'s>(
        &'s self,
        numbers: &'s [u32],
        width: usize,
    ) -> impl Iterator<Item = &'s [T]> + 's {
        self.check(numbers, width);
        // SAFETY: each record exists and has `width` values, checked above.
        numbers
            .iter()
            .map(move |&i| unsafe { core::slice::from_raw_parts(self.at(i as usize), width) })
    }

    /// Calls `f` with the first `width` values of the record of each of
    /// `numbers`, to change them, and the item of `items` for its row.
    #[inline]
    pub(crate) fn each_mut<X>(
        &mut self,
        numbers: &[u32],
        width: usize,
        items: impl Iterator<Item = X>,
        mut f: impl FnMut(&mut [T], X),
    ) {
        self.check(numbers, width);
        for (&i, item) in numbers.iter().zip(items) {
            // SAFETY: as in `each`, and the borrow is unique: each record is
            // let go of before the next is reached.
            f(unsafe { core::slice::from_raw_parts_mut(self.at(i as usize), width) }, item);
        }
    }

    /// Checks every one of `numbers` is a record's, and `width` values of it
    /// are reached: together, so the loop over them needn't.
    #[inline]
    fn check(&self, numbers: &[u32], width: usize) {
        check!(width <= self.width && (numbers.is_empty() || most(numbers) < self.capacity));
    }

    /// Where record `i`'s values start.
    ///
    /// # Safety
    ///
    /// `i` must be below the capacity.
    #[inline]
    unsafe fn at(&self, i: usize) -> *mut T {
        // SAFETY: below the capacity, so its block exists, with its record.
        unsafe { address(self.starts, self.stride, i).add(self.offset) }
    }
}

// Bitmaps: bits packed in words, the lowest first, as a column's validity
// is, a byte at a time, and a join's matches are, a `u64` at a time.

/// A word bits are packed in.
pub trait Word: Copy {
    /// How many bits it holds.
    const BITS: usize;

    /// Whether bit `bit` is set.
    fn bit(self, bit: usize) -> bool;

    /// With bit `bit` set too if `value`.
    fn or(self, bit: usize, value: bool) -> Self;

    /// With bit `bit` cleared.
    fn without(self, bit: usize) -> Self;

    fn count_ones(self) -> u32;
}

macro_rules! word {
    ($($t:ty),*) => {$(
        impl Word for $t {
            const BITS: usize = <$t>::BITS as usize;

            #[inline]
            fn bit(self, bit: usize) -> bool {
                self >> bit & 1 != 0
            }

            #[inline]
            fn or(self, bit: usize, value: bool) -> Self {
                self | <$t>::from(value) << bit
            }

            #[inline]
            fn without(self, bit: usize) -> Self {
                self & !(1 << bit)
            }

            #[inline]
            fn count_ones(self) -> u32 {
                <$t>::count_ones(self)
            }
        }
    )*};
}

word!(u8, u64);

/// Bits in words of `W`, borrowed, as a slice is a `Vec`'s.
#[repr(transparent)]
pub struct BitSlice<W: Word = u64>([W]);

/// How many records a `HashedRecords` can hold: a slot keeps a record's
/// number plus one in its low `NUMBER_BITS` bits.
pub(crate) const HASHED_MAX: usize = 1 << 26;

/// How many of a slot's low bits hold its record's number plus one.
const NUMBER_BITS: u32 = 27;

/// How many rows ahead `HashedRecords::find_or_add` fetches a row's slot,
/// and its record.
const SLOT_AHEAD: usize = 16;
const RECORD_AHEAD: usize = 8;

/// The top bits of a hash, which a slot keeps.
#[inline]
fn salt(hash: u64) -> u64 {
    hash >> NUMBER_BITS << NUMBER_BITS
}

/// The slot that `hash` starts probing from, out of `slots`, a power of two,
/// so below it. It's picked by the hash's top bits, which a slot stores, so
/// growing doesn't need to hash any key again.
#[inline]
fn slot_of(hash: u64, slots: usize) -> usize {
    #[expect(clippy::cast_possible_truncation, reason = "below `slots`")]
    let at = (hash >> (u64::BITS - slots.trailing_zeros())) as usize;
    at
}

/// Records found by their hashes, as a group table's groups are: slots, a
/// power of two many, each 0 or a record's number plus one under its hash's
/// top bits, and the records. Only this writes slots, each as its record is
/// added, and records are never taken away, so every slot names a record,
/// and probing reaches records from slots without a check.
pub(crate) struct HashedRecords {
    /// Each slot: 0, or a hash's top bits and a record's number plus one.
    slots: Array<u64>,
    /// The records, of which those named by slots were added by `find_or_add`.
    records: Blocks<i64>,
}

impl HashedRecords {
    /// No records yet, each of `width` words.
    pub(crate) fn new(env: &Env, width: usize) -> Result<HashedRecords, AllocError> {
        Ok(HashedRecords { slots: Array::zeroed(env, 0)?, records: Blocks::new(env, width)? })
    }

    pub(crate) fn len(&self) -> usize {
        self.records.len()
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn record(&self, i: usize) -> &[i64] {
        self.records.record(i)
    }

    /// As `record`, to change it.
    pub(crate) fn record_mut(&mut self, i: usize) -> &mut [i64] {
        self.records.record_mut(i)
    }

    /// The records, to read and change by number, and add to without a slot.
    pub(crate) fn records(&mut self) -> Records<'_, i64> {
        self.records.records()
    }

    /// Makes room for `len` records.
    pub(crate) fn reserve(&mut self, env: &Env, len: usize) -> Result<(), AllocError> {
        self.records.reserve(env, len)
    }

    /// Makes room for `len` records, at most `HASHED_MAX`, and doubles the
    /// slots until at most two thirds are used by them, at least `least`,
    /// putting each slot back where it goes.
    pub(crate) fn grow(&mut self, env: &Env, len: usize, least: usize) -> Result<(), AllocError> {
        self.records.reserve(env, len.min(HASHED_MAX))?;
        let mut capacity = if self.slots.is_empty() { least } else { self.slots.len() };
        while len * 3 > capacity * 2 {
            capacity *= 2;
        }
        if capacity == self.slots.len() {
            return Ok(());
        }
        let mut slots = Array::zeroed(env, capacity)?;
        let mask = capacity - 1;
        // No need to hash the keys again: `slot_of` only uses bits a slot has.
        for &slot in self.slots.iter().filter(|&&slot| slot != 0) {
            let mut at = slot_of(slot, capacity);
            while *at!(slots, at) != 0 {
                at = (at + 1) & mask;
            }
            *at_mut!(slots, at) = slot;
        }
        self.slots = slots;
        Ok(())
    }

    /// Finds the record of each row, given its hash in `hashes`, and writes
    /// its number to `groups`: the one `equal(key(row), record)` says is
    /// its, of the first `width` words, or else a new one, which
    /// `add(key(row), row, record)` writes, or `u32::MAX` if `frozen`.
    /// Fetches rows ahead if `ahead`, for a table too big for the cache.
    /// Room must have been made for every row's record, by `grow`.
    #[inline]
    pub(crate) fn find_or_add<K>(
        &mut self,
        hashes: &[u64],
        groups: &mut [u32],
        (width, frozen, ahead): (usize, bool, bool),
        key: impl Fn(usize) -> K,
        equal: impl Fn(&K, &[i64]) -> bool,
        mut add: impl FnMut(&K, usize, &mut [i64]),
    ) -> Result<(), AllocError> {
        let count = groups.len();
        let hashes = at!(hashes, ..count);
        let HashedRecords { slots, records } = self;
        let slots: &mut [u64] = slots;
        check!(slots.len().is_power_of_two());
        let mask = slots.len() - 1;
        let mut records = records.records();
        check!(width <= records.width);
        for (row, (&hash, group)) in hashes.iter().zip(groups.iter_mut()).enumerate() {
            if ahead {
                fetch_ahead(slots, &records, hashes, row);
            }
            let key = key(row);
            let mut at = slot_of(hash, slots.len());
            *group = loop {
                // SAFETY: `at` is below the slots' count, a power of two, as
                // `slot_of` and the mask make it.
                let slot = unsafe { *slots.get_unchecked(at) };
                if slot == 0 {
                    if frozen {
                        break u32::MAX;
                    }
                    let number = records.len();
                    if number >= HASHED_MAX {
                        return Err(AllocError);
                    }
                    add(&key, row, at_mut!(records.push(), ..width));
                    #[expect(clippy::cast_possible_truncation, reason = "below `HASHED_MAX`")]
                    let number = number as u32;
                    // SAFETY: as above.
                    unsafe { *slots.get_unchecked_mut(at) = salt(hash) | u64::from(number + 1) };
                    break number;
                }
                #[expect(clippy::cast_possible_truncation, reason = "below `HASHED_MAX`")]
                let number = (slot & !salt(slot)) as u32 - 1;
                if salt(slot) == salt(hash) {
                    // SAFETY: every slot names a record, which has `width`
                    // words, checked above.
                    let stored =
                        unsafe { core::slice::from_raw_parts(records.at(number as usize), width) };
                    if equal(&key, stored) {
                        break number;
                    }
                }
                at = (at + 1) & mask;
            };
        }
        Ok(())
    }
}

/// Fetches the slot of the row `SLOT_AHEAD` rows after row `row`, and the
/// record of the slot of the row `RECORD_AHEAD` after: a table too big for
/// the cache misses it twice a row, for its slot and then its record.
#[inline]
fn fetch_ahead(slots: &[u64], records: &Records<i64>, hashes: &[u64], row: usize) {
    if let Some(&next) = hashes.get(row + SLOT_AHEAD) {
        flat_hash_map::prefetch(slots.as_ptr().wrapping_add(slot_of(next, slots.len())));
    }
    if let Some(&next) = hashes.get(row + RECORD_AHEAD) {
        // SAFETY: below the slots' count, as `slot_of` makes it.
        let slot = unsafe { *slots.get_unchecked(slot_of(next, slots.len())) };
        #[expect(clippy::cast_possible_truncation, reason = "below `HASHED_MAX`")]
        let number = (slot & !salt(slot)) as usize;
        if number != 0 {
            // SAFETY: every slot names a record.
            flat_hash_map::prefetch(unsafe { records.at(number - 1) }.cast_const());
        }
    }
}

/// Writes the index of each of `values` that isn't zero to the front of
/// `values`, in order, and returns how many there are: each index is written
/// at or before where its value was read, so none is written over first.
pub(crate) fn compact_nonzero(values: &mut [u32]) -> usize {
    let mut kept = 0;
    for row in 0..values.len() {
        // SAFETY: `kept` is at most `row`, which is below the length.
        unsafe {
            let keep = *values.get_unchecked(row) != 0;
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's rows")]
            let index = row as u32;
            *values.get_unchecked_mut(kept) = index;
            kept += usize::from(keep);
        }
    }
    kept
}

/// `words` as signed words.
pub(crate) fn as_signed(words: &[u64]) -> &[i64] {
    // SAFETY: of one size and alignment, with every bit pattern valid.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), words.len()) }
}

/// The first `len` bits of a `BitSlice`, checked once to be there, so
/// reading one checks only that it's below `len`, which a loop to `len`
/// makes free.
#[derive(Clone, Copy)]
pub struct Prefix<'a, W: Word> {
    /// The words the bits are in, at least `len` bits of them.
    words: &'a [W],
    /// How many bits there are.
    len: usize,
}

impl<W: Word> Prefix<'_, W> {
    /// Whether bit `at` is set.
    #[inline]
    pub fn get(self, at: usize) -> bool {
        check!(at < self.len);
        // SAFETY: below `len`, which the words cover, checked by `prefix`.
        unsafe { self.words.get_unchecked(at / W::BITS) }.bit(at % W::BITS)
    }
}

impl<W: Word> BitSlice<W> {
    /// `words`, as bits.
    #[inline]
    pub fn of(words: &[W]) -> &BitSlice<W> {
        // SAFETY: `BitSlice` is `[W]`, by `repr(transparent)`.
        unsafe { &*(core::ptr::from_ref(words) as *const BitSlice<W>) }
    }

    /// As `of`, to change them.
    #[inline]
    pub fn of_mut(words: &mut [W]) -> &mut BitSlice<W> {
        // SAFETY: as in `of`, and the borrow is unique.
        unsafe { &mut *(core::ptr::from_mut(words) as *mut BitSlice<W>) }
    }

    /// How many words hold `bits` bits.
    #[inline]
    pub fn words_for(bits: usize) -> usize {
        bits.div_ceil(W::BITS)
    }

    /// Whether bit `at` is set.
    #[inline]
    pub fn get(&self, at: usize) -> bool {
        at!(self.0, at / W::BITS).bit(at % W::BITS)
    }

    /// The first `len` bits, checked once to be there.
    #[inline]
    pub fn prefix(&self, len: usize) -> Prefix<'_, W> {
        check!(len <= self.0.len() * W::BITS);
        Prefix { words: &self.0, len }
    }

    /// As `get`, without checking `at` is within the bits.
    ///
    /// # Safety
    ///
    /// `at` must be within the bits.
    #[inline]
    pub unsafe fn get_unchecked(&self, at: usize) -> bool {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.get_unchecked(at / W::BITS) }.bit(at % W::BITS)
    }

    #[inline]
    pub fn set(&mut self, at: usize) {
        self.set_if(at, true);
    }

    /// Sets bit `at` if `value`, so a clear bit comes to hold it.
    #[inline]
    pub fn set_if(&mut self, at: usize, value: bool) {
        let word = at_mut!(self.0, at / W::BITS);
        *word = word.or(at % W::BITS, value);
    }

    #[inline]
    pub fn clear(&mut self, at: usize) {
        let word = at_mut!(self.0, at / W::BITS);
        *word = word.without(at % W::BITS);
    }

    #[inline]
    pub fn words(&self) -> &[W] {
        &self.0
    }

    pub fn count_ones(&self) -> u32 {
        self.0.iter().map(|&word| word.count_ones()).sum()
    }
}

impl BitSlice<u8> {
    /// Sets bits `start..start + count`.
    pub fn set_run(&mut self, start: usize, count: usize) {
        let end = start + count;
        let mut bit = start;
        // Up to a whole byte, then whole bytes, then the rest.
        while bit < end && !bit.is_multiple_of(8) {
            self.set(bit);
            bit += 1;
        }
        let whole = (end - bit) / 8;
        at_mut!(self.0, bit / 8..bit / 8 + whole).fill(0xff);
        bit += whole * 8;
        while bit < end {
            self.set(bit);
            bit += 1;
        }
    }
}

impl BitSlice {
    /// Sets each bit `other` sets.
    pub fn or_with(&mut self, other: &BitSlice) {
        for (word, &other) in self.0.iter_mut().zip(other.words()) {
            *word |= other;
        }
    }
}

/// Bits of its own, a `u64` at a time.
pub struct Bitmap {
    words: Array<u64>,
}

impl Bitmap {
    /// `len` bits, all clear.
    pub fn new(env: &Env, len: usize) -> Result<Bitmap, AllocError> {
        Ok(Bitmap { words: Array::zeroed(env, BitSlice::<u64>::words_for(len))? })
    }
}

impl Deref for Bitmap {
    type Target = BitSlice;

    fn deref(&self) -> &BitSlice {
        BitSlice::of(&self.words)
    }
}

impl DerefMut for Bitmap {
    fn deref_mut(&mut self) -> &mut BitSlice {
        BitSlice::of_mut(&mut self.words)
    }
}

// A bitmap that also says how many bits are set before any bit: its rank,
// which numbers whatever the set bits stand for, in order, without gaps.

/// Bits, with how many are set before each word of them.
pub struct RankBitmap {
    bits: Bitmap,
    before: Array<u32>,
}

impl RankBitmap {
    /// `len` bits, of which those in `set` are set.
    pub fn new(
        env: &Env,
        len: usize,
        set: impl Iterator<Item = usize>,
    ) -> Result<RankBitmap, AllocError> {
        let mut bits = Bitmap::new(env, len)?;
        for at in set {
            bits.set(at);
        }
        let mut before = Array::zeroed(env, bits.words().len())?;
        let mut count = 0;
        for (before, word) in before.iter_mut().zip(bits.words()) {
            *before = count;
            count += word.count_ones();
        }
        Ok(RankBitmap { bits, before })
    }

    /// Whether bit `at` is set.
    #[inline]
    pub fn get(&self, at: usize) -> bool {
        self.bits.get(at)
    }

    /// The underlying bitmap words.
    #[inline]
    pub fn words(&self) -> &[u64] {
        self.bits.words()
    }

    /// How many bits are set.
    pub fn count(&self) -> u32 {
        let last = self.before.len().checked_sub(1);
        last.map_or(0, |last| *at!(self.before, last) + at!(self.bits.words(), last).count_ones())
    }

    /// How many bits are set before bit `at`.
    #[inline]
    pub fn rank(&self, at: usize) -> u32 {
        let word = *at!(self.bits.words(), at / 64);
        *at!(self.before, at / 64) + (word & ((1 << (at % 64)) - 1)).count_ones()
    }
}

#[cfg(test)]
mod tests {
    use alloc::rc::Rc;
    use core::alloc::Layout;
    use core::cell::Cell;
    use core::ptr::NonNull;

    use crate::allocator::{AllocError, Allocator, Heap};

    #[test]
    fn picks_a_slot_by_the_hashs_top_bits() {
        assert_eq!(super::slot_of(u64::MAX, 4096), 4095);
        assert_eq!(super::slot_of(1 << 63, 4096), 2048);
        assert_eq!(super::slot_of((1 << 52) - 1, 4096), 0);
    }

    /// Allows `left` allocations, counting those still live. An `Env`
    /// over it takes one, for itself, and holds it while it lives.
    #[derive(Clone)]
    struct Limited {
        left: Rc<Cell<u32>>,
        live: Rc<Cell<u32>>,
    }

    // SAFETY: forwards to `Heap`.
    unsafe impl Allocator for Limited {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
            if self.left.get() == 0 {
                return Err(AllocError);
            }
            self.left.set(self.left.get() - 1);
            self.live.set(self.live.get() + 1);
            Heap.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            self.live.set(self.live.get() - 1);
            // SAFETY: forwarded from the caller.
            unsafe { Heap.deallocate(ptr, layout) }
        }
    }

    mod array {
        use crate::containers::*;

        #[test]
        fn holds_exactly_its_values() {
            let env = Env::current();
            let mut array = Array::<u32>::from_fn(env, 5, |i| u32::try_from(i).unwrap()).unwrap();
            array[4] = 9;
            assert_eq!(&*array, &[0, 1, 2, 3, 9]);
            assert!(Array::<u64>::zeroed(env, 0).unwrap().is_empty());
        }
    }

    mod boxed {
        use alloc::rc::Rc;

        use crate::containers::*;

        #[test]
        fn holds_and_drops_its_value() {
            let env = Env::current();
            let live = Rc::new(());
            let mut boxed = Box::new(env, (1, live.clone())).unwrap();
            boxed.0 += 1;
            assert_eq!(boxed.0, 2);
            assert_eq!(Rc::strong_count(&live), 2);
            drop(boxed);
            assert_eq!(Rc::strong_count(&live), 1);
        }

        #[test]
        fn drops_its_value_once_erased() {
            let env = Env::current();
            let live = Rc::new(());
            let erased = Box::new(env, live.clone()).unwrap().erase();
            // SAFETY: it holds an `Rc<()>`.
            assert_eq!(unsafe { erased.as_ptr().cast::<Rc<()>>().as_ref() }, &live);
            assert_eq!(Rc::strong_count(&live), 2);
            drop(erased);
            assert_eq!(Rc::strong_count(&live), 1);
        }
    }

    mod small_vec {
        use alloc::rc::Rc;
        use alloc::vec::Vec as StdVec;
        use core::alloc::Layout;
        use core::cell::{Cell, RefCell};
        use core::ptr::NonNull;

        use super::Limited;
        use crate::allocator::{Allocator, Heap, PAGE_BYTES};
        use crate::containers::*;

        #[test]
        fn grows_from_its_allocator() {
            let live = Rc::new(Cell::new(0));
            let allocator = Limited { left: Rc::new(Cell::new(u32::MAX)), live: live.clone() };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let mut values = SmallVec::new(&env, 128).unwrap();
            for i in 0..100 {
                assert!(values.push(i).is_ok());
            }
            assert_eq!(values.iter().sum::<u64>(), 4950);
            assert_eq!(live.get(), 2);
            drop(values);
            assert_eq!(live.get(), 1);
        }

        #[test]
        fn drops_its_values() {
            let env = Env::current();
            let value = Rc::new(());
            let mut values = SmallVec::new(env, 16).unwrap();
            for _ in 0..10 {
                assert!(values.push(value.clone()).is_ok());
            }
            assert_eq!(Rc::strong_count(&value), 11);
            drop(values);
            assert_eq!(Rc::strong_count(&value), 1);
        }

        #[test]
        fn gives_the_value_back_if_it_cant_grow() {
            // An empty `SmallVec` allocates nothing; the second is the room for
            // four.
            let left = Rc::new(Cell::new(2));
            let allocator = Limited { left, live: Rc::new(Cell::new(0)) };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let mut values = SmallVec::new(&env, 128).unwrap();
            for i in 0..4 {
                assert!(values.push(i).is_ok());
            }
            assert_eq!(values.push(4), Err(AllocError));
            assert_eq!(*values, [0, 1, 2, 3]);
        }

        #[test]
        fn stops_at_its_max() {
            let left = Rc::new(Cell::new(2));
            let allocator = Limited { left: left.clone(), live: Rc::new(Cell::new(0)) };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let mut values = SmallVec::fixed(&env, 3).unwrap();
            for i in 0..4 {
                assert!(values.push(i).is_ok());
            }
            assert_eq!(values.push(4), Err(AllocError));
            // Made with room for its max, it never grew.
            assert_eq!(left.get(), 0);
            assert_eq!(values.capacity(), 4);
        }

        /// Records the layouts asked for.
        struct Layouts(Rc<RefCell<StdVec<Layout>>>);

        // SAFETY: forwards to `Heap`.
        unsafe impl Allocator for Layouts {
            fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
                self.0.borrow_mut().push(layout);
                Heap.allocate(layout)
            }

            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                // SAFETY: forwarded from the caller.
                unsafe { Heap.deallocate(ptr, layout) }
            }
        }

        #[test]
        fn asks_for_exact_sizes_and_pages_when_large() {
            let layouts = Rc::new(RefCell::new(StdVec::new()));
            let env =
                Env::new(crate::env::Memory::new(Layouts(layouts.clone()), usize::MAX)).unwrap();
            drop(SmallVec::<u64>::fixed(&env, 100).unwrap());
            drop(SmallVec::<u64>::fixed(&env, 1 << 15).unwrap());
            // After the `Env`'s own.
            let asked: StdVec<_> =
                layouts.borrow()[1..].iter().map(|l| (l.size(), l.align())).collect();
            assert_eq!(asked, [(128 * 8, 64), (1 << 18, PAGE_BYTES)]);
        }

        #[test]
        fn empty_allocates_nothing() {
            let left = Rc::new(Cell::new(1));
            let allocator = Limited { left, live: Rc::new(Cell::new(0)) };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let values = SmallVec::<u64>::new(&env, 16).unwrap();
            assert!(values.is_empty());
        }

        #[test]
        #[cfg_attr(debug_assertions, should_panic(expected = "power_of_two"))]
        #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
        fn max_is_a_power_of_two() {
            let env = Env::current();
            let _ = SmallVec::<u64>::new(env, 100);
        }

        #[test]
        fn frees_and_grows_again() {
            let live = Rc::new(Cell::new(0));
            let allocator = Limited { left: Rc::new(Cell::new(u32::MAX)), live: live.clone() };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let mut values = SmallVec::new(&env, 16).unwrap();
            assert!(values.extend_from_slice(&[1_u64, 2, 3]).is_ok());
            values.free();
            assert!(values.is_empty() && live.get() == 1);
            assert!(values.push(4).is_ok());
            assert_eq!(*values, [4]);
        }

        #[test]
        fn extends_in_one_go() {
            let left = Rc::new(Cell::new(u32::MAX));
            let live = Rc::new(Cell::new(0));
            let allocator = Limited { left: left.clone(), live };
            let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
            let mut values = SmallVec::new(&env, 16).unwrap();
            assert!(values.extend_from_slice(&[1, 2, 3, 4, 5]).is_ok());
            assert!(values.extend_from_slice(&[6]).is_ok());
            assert_eq!(*values, [1, 2, 3, 4, 5, 6]);
            // Nothing to start, then room grown to fit five.
            assert_eq!(u32::MAX - left.get(), 2);
            assert_eq!(values.extend_from_slice(&[0; 11]), Err(AllocError));
            assert_eq!(values.len(), 6);
        }

        #[test]
        fn retains_and_pops() {
            let env = Env::current();
            let value = Rc::new(());
            let mut values = SmallVec::new(env, 8).unwrap();
            for i in 0..6 {
                assert!(values.push((i, value.clone())).is_ok());
            }
            values.retain(|(i, _)| i % 2 == 1);
            assert_eq!(values.iter().map(|(i, _)| *i).collect::<alloc::vec::Vec<_>>(), [1, 3, 5]);
            assert_eq!(Rc::strong_count(&value), 4);
            assert_eq!(values.pop().map(|(i, _)| i), Some(5));
            assert_eq!(Rc::strong_count(&value), 3);
        }

        #[test]
        fn rounds_its_room_up() {
            let env = Env::current();
            let values = SmallVec::<u64>::fixed(env, 5).unwrap();
            assert_eq!(values.capacity(), 8);
        }
    }

    mod block_list {
        use crate::containers::*;

        #[test]
        fn keeps_values_across_blocks() {
            let env = Env::current();
            let mut list = BlockList::<u32, 4>::new(env, 3).unwrap();
            for i in 0..9 {
                list.push(i);
                if list.needs_block() && list.blocks() < 3 {
                    list.grow(env).unwrap();
                }
            }
            assert_eq!(
                (0..9).map(|i| list.get(i)).collect::<alloc::vec::Vec<_>>(),
                (0..9).collect::<alloc::vec::Vec<_>>()
            );
            assert_eq!(list.blocks(), 3);
        }

        #[test]
        fn adds_a_block_only_once_the_last_is_full() {
            let env = Env::current();
            let mut list = BlockList::<u32, 4>::new(env, 3).unwrap();
            // Early: the first block isn't full.
            assert_eq!(list.grow(env), Err(AllocError));
            for i in 0..6 {
                list.push(i);
            }
            // Late: two values were pushed past the room.
            assert_eq!(list.grow(env), Err(AllocError));
            assert_eq!(list.len(), 6);
        }

        #[test]
        #[cfg_attr(debug_assertions, should_panic(expected = "room"))]
        #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
        fn fails_to_read_past_the_room() {
            let env = Env::current();
            let mut list = BlockList::<u32, 4>::new(env, 3).unwrap();
            for i in 0..5 {
                list.push(i);
            }
            let _ = list.get(4);
        }
    }

    mod inline_vec {
        use crate::containers::*;

        #[test]
        fn holds_up_to_its_most() {
            let list = InlineVec::<u32, 3>::from_slice(&[1, 2]).unwrap();
            assert_eq!(*list, [1, 2]);
            assert!(InlineVec::<u32, 1>::from_slice(&[1, 2]).is_err());
        }
    }

    mod spill_vec {
        use crate::containers::*;

        #[test]
        fn spills_past_what_it_holds_in_place() {
            let mut list = SpillVec::<u32, 2>::new(Env::current(), 5);
            for value in 1..=8 {
                assert!(list.push(value).is_ok());
            }
            assert_eq!(*list, [1, 2, 3, 4, 5, 6, 7, 8]);
            // Its most is rounded up to 8.
            assert!(list.push(9).is_err());
            list.truncate(1);
            assert!(list.push(5).is_ok());
            assert_eq!(*list, [1, 5]);
            let mut short = SpillVec::<u32, 2>::new(Env::current(), 2);
            assert!(short.push(1).is_ok());
            short.truncate(0);
            assert!(short.is_empty());
            for len in [2, 3] {
                let mut filled = SpillVec::<u32, 2>::filled(Env::current(), 8, len, 7).unwrap();
                filled[0] = 1;
                assert!(filled.push(9).is_ok());
                assert_eq!(filled[..], [&[1][..], &alloc::vec![7; len - 1], &[9]].concat());
            }
        }
    }

    mod blocks {
        use alloc::rc::Rc;
        use core::cell::Cell;

        use super::Limited;
        use crate::containers::*;

        #[test]
        fn keeps_records_across_blocks() {
            let env = Env::current();
            let mut blocks = Blocks::<u64>::new(env, 2).unwrap();
            for i in 0..11 {
                blocks.reserve(env, i + 1).unwrap();
                blocks.records().push().copy_from_slice(&[i as u64, 0]);
            }
            assert_eq!(blocks.len(), 11);
            assert_eq!(
                (0..11).map(|i| blocks.record(i)[0]).collect::<alloc::vec::Vec<_>>(),
                (0..11).collect::<alloc::vec::Vec<_>>()
            );
            // The first block grew to a whole one; the rest are whole.
            assert_eq!(blocks.starts().len(), 11_usize.div_ceil(BLOCK_RECORDS));
        }

        #[test]
        fn keeps_records_written_in_room_reserved() {
            let env = Env::current();
            let mut blocks = Blocks::<u8>::new(env, 1).unwrap();
            blocks.reserve(env, 1).unwrap();
            // SAFETY: record 0 is in the room reserved.
            unsafe { *blocks.record_ptr(0) = 7 };
            // The first block grows in place of itself, never pushed to.
            blocks.reserve(env, BLOCK_RECORDS).unwrap();
            // SAFETY: as above.
            assert_eq!(unsafe { *blocks.record_ptr(0) }, 7);
        }

        #[test]
        fn has_no_room_it_failed_to_make() {
            // The `Env`'s own, then the block, its start, and not its array.
            for left in 1..4 {
                let allocator = Limited { left: Rc::new(Cell::new(left)), live: Rc::default() };
                let env = Env::new(crate::env::Memory::new(allocator, usize::MAX)).unwrap();
                let mut blocks = Blocks::<u64>::new(&env, 1).unwrap();
                assert_eq!(blocks.reserve(&env, 1), Err(AllocError));
                assert_eq!((blocks.capacity(), blocks.starts().len()), (0, 0));
            }
        }
    }

    mod bitmap {
        use crate::containers::*;

        #[test]
        fn sets_and_clears_bits_of_either_width() {
            let mut bytes = [0_u8; 3];
            let bits = BitSlice::of_mut(&mut bytes);
            bits.set_run(3, 15);
            bits.clear(10);
            bits.set_if(20, false);
            bits.set_if(21, true);
            let set: std::vec::Vec<usize> = (0..24).filter(|&at| bits.get(at)).collect();
            let expected: std::vec::Vec<usize> =
                (3..18).filter(|&at| at != 10).chain([21]).collect();
            assert_eq!(set, expected);

            let mut bitmap = Bitmap::new(Env::current(), 130).unwrap();
            bitmap.set(129);
            assert!(bitmap.get(129) && !bitmap.get(128));
            assert_eq!(bitmap.words().len(), 3);
        }
    }

    mod rank_bitmap {
        use crate::containers::*;

        #[test]
        fn ranks_set_bits_in_order() {
            let set = [3, 64, 65, 200];
            let bitmap = RankBitmap::new(Env::current(), 201, set.into_iter()).unwrap();
            for (rank, &at) in set.iter().enumerate() {
                assert!(bitmap.get(at));
                assert_eq!(bitmap.rank(at) as usize, rank);
            }
            assert!(!bitmap.get(4));
            assert_eq!(bitmap.rank(100), 3);
        }
    }
}

pub(crate) use flat_hash_map::{FlatHashMap, Key, prefetch};
pub(crate) use row_indices::RowIndices;

/// Swiss-table hash map.
mod flat_hash_map {
    use core::alloc::Layout;
    use core::marker::PhantomData;
    use core::mem;
    use core::ptr::NonNull;

    use crate::algorithms::murmur_hash;
    use crate::allocator::AllocError;
    use crate::buffer::BUFFER_ALIGNMENT_BYTES;
    use crate::containers::Array;
    use crate::env::Env;

    /// A key: compared, and hashed as Perfetto's `MurmurHash` hashes it.
    pub trait Key: Copy + Eq {
        fn hash(&self) -> u64;
    }

    impl Key for i64 {
        #[inline]
        fn hash(&self) -> u64 {
            murmur_hash::mix(self.cast_unsigned())
        }
    }

    impl Key for &[u8] {
        #[inline]
        fn hash(&self) -> u64 {
            murmur_hash::bytes(self)
        }
    }

    /// The control byte of a free slot.
    const FREE_SLOT: u8 = 0x80;

    /// The control byte of a slot whose key was erased.
    const TOMBSTONE: u8 = 0xFE;

    /// How full a table gets before it grows, as a percentage.
    const LOAD_LIMIT_PERCENT: usize = 75;

    /// The fewest slots a table has.
    const CAPACITY_MIN: usize = 128;

    /// How many control bytes are copied after the last.
    const CLONES: usize = group::SIZE - 1;

    /// Which slot a probe starts at, before masking.
    #[inline]
    fn h1(hash: u64) -> usize {
        (hash >> 7) as usize
    }

    /// What a used slot's control byte is.
    #[inline]
    fn h2(hash: u64) -> u8 {
        (hash & 0x7f) as u8
    }

    /// Positions in a group: each set bit of the mask, `STRIDE` bits apart.
    struct Matches(group::Mask);

    impl Iterator for Matches {
        type Item = usize;

        #[inline]
        fn next(&mut self) -> Option<usize> {
            if self.0 == 0 {
                return None;
            }
            let at = self.0.trailing_zeros() as usize / group::STRIDE;
            self.0 &= self.0 - 1;
            Some(at)
        }
    }

    /// A group of 16 control bytes, compared with SSE, as Perfetto's x64 builds
    /// do.
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    mod group {
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
            _mm_sign_epi8,
        };

        use super::Matches;

        pub(super) const SIZE: usize = 16;
        pub(super) const STRIDE: usize = 1;
        pub(super) type Mask = u16;

        pub(super) struct Group(__m128i);

        impl Group {
            /// # Safety
            ///
            /// `ctrl` must have `SIZE` bytes from `at`.
            #[inline]
            pub(super) unsafe fn load(ctrl: &[u8], at: usize) -> Group {
                #[expect(clippy::cast_ptr_alignment, reason = "an unaligned load")]
                // SAFETY: as the caller promises, and the build has SSE2.
                Group(unsafe { _mm_loadu_si128(ctrl.as_ptr().add(at).cast::<__m128i>()) })
            }

            /// The bytes that are `h2`.
            #[inline]
            pub(super) fn matching(&self, h2: u8) -> Matches {
                // SAFETY: the build has SSE2.
                mask(unsafe { _mm_cmpeq_epi8(self.0, _mm_set1_epi8(h2.cast_signed())) })
            }

            /// The bytes of free slots: the only bytes `sign` leaves negative.
            #[inline]
            pub(super) fn free(&self) -> Matches {
                // SAFETY: the build has SSSE3.
                mask(unsafe { _mm_sign_epi8(self.0, self.0) })
            }

            /// The bytes of free slots and tombstones: those with their top bit
            /// set.
            #[inline]
            pub(super) fn free_or_tombstone(&self) -> Matches {
                mask(self.0)
            }
        }

        #[inline]
        fn mask(bytes: __m128i) -> Matches {
            // SAFETY: the build has SSE2.
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "16 bits")]
            Matches(unsafe { _mm_movemask_epi8(bytes) } as u16)
        }
    }

    /// A group of 8 control bytes, compared in a word, as Perfetto's builds
    /// without SSE do.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "ssse3")))]
    mod group {
        use super::Matches;

        pub(super) const SIZE: usize = 8;
        pub(super) const STRIDE: usize = 8;
        pub(super) type Mask = u64;

        const LSBS: u64 = 0x0101_0101_0101_0101;
        const MSBS: u64 = 0x8080_8080_8080_8080;

        /// The bytes, little-endian.
        pub(super) struct Group(u64);

        impl Group {
            /// # Safety
            ///
            /// `ctrl` must have `SIZE` bytes from `at`.
            #[inline]
            pub(super) unsafe fn load(ctrl: &[u8], at: usize) -> Group {
                // SAFETY: as the caller promises.
                let word = unsafe { ctrl.as_ptr().add(at).cast::<u64>().read_unaligned() };
                Group(u64::from_le(word))
            }

            /// The bytes that may be `h2`: maybe more, but never fewer.
            #[inline]
            pub(super) fn matching(&self, h2: u8) -> Matches {
                let x = self.0 ^ (LSBS * u64::from(h2));
                Matches(x.wrapping_sub(LSBS) & !x & MSBS)
            }

            /// The bytes of free slots: of those with their top bit set, the ones
            /// whose bit 1 is clear.
            #[inline]
            pub(super) fn free(&self) -> Matches {
                Matches(self.0 & !(self.0 << 6) & MSBS)
            }

            /// The bytes of free slots and tombstones: of those with their top
            /// bit set, the ones whose bit 0 is clear.
            #[inline]
            pub(super) fn free_or_tombstone(&self) -> Matches {
                Matches(self.0 & !(self.0 << 7) & MSBS)
            }
        }
    }

    use group::Group;

    /// Asks for the cache line at `at` to be loaded, where the target can.
    #[inline]
    pub(crate) fn prefetch<T>(at: *const T) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch never faults, wherever it points.
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(at.cast());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = at;
    }

    /// What doesn't depend on a map's key and value types, compiled once for
    /// every map, as Perfetto's `FlatHashMapV2Base` is: its memory, its counts,
    /// and finding free slots.
    struct Base {
        /// A control byte for each slot, then copies of the first `CLONES`, then
        /// the slots: owned here, and reached through `ctrl` and `slots`.
        #[expect(dead_code, reason = "owns the memory")]
        storage: Array<u8>,
        /// Where the control bytes start in `storage`, kept as Perfetto keeps
        /// `ctrl_`, so lookups needn't find them.
        ctrl: NonNull<u8>,
        /// Where the slots start in `storage`.
        slots: NonNull<u8>,
        /// How many slots there are: a power of two.
        capacity: usize,
        /// How many keys there are.
        len: usize,
        /// How many more free slots can be filled before it grows.
        growth_left: usize,
        /// Whether any slot is a tombstone.
        has_tombstones: bool,
    }

    impl Base {
        /// An empty table of `capacity` slots, a power of two, or of 128 if more,
        /// each laid out as `slot`. Out of line, as is all of `Base` that isn't
        /// on a lookup's path, as Perfetto's is in `flat_hash_map.cc`.
        #[inline(never)]
        fn new(env: &Env, capacity: usize, slot: Layout) -> Result<Base, AllocError> {
            check!(capacity.is_power_of_two() && slot.align() <= BUFFER_ALIGNMENT_BYTES);
            let capacity = capacity.max(CAPACITY_MIN);
            let slots_at = (capacity + CLONES).next_multiple_of(slot.align());
            let bytes =
                slot.size().checked_mul(capacity).and_then(|size| size.checked_add(slots_at));
            // SAFETY: the control bytes are written below, and a slot only once
            // a key is put in it, before it's read.
            let storage = unsafe { Array::<u8>::uninit(env, bytes.ok_or(AllocError)?)? };
            let ctrl = storage.as_non_null();
            // SAFETY: within the storage.
            let slots = unsafe { ctrl.add(slots_at) };
            let mut base = Base {
                storage,
                ctrl,
                slots,
                capacity,
                len: 0,
                growth_left: 0,
                has_tombstones: false,
            };
            base.reset();
            Ok(base)
        }

        /// Empties it, keeping its memory.
        #[inline(never)]
        fn reset(&mut self) {
            let capacity = self.capacity;
            // SAFETY: the control bytes are within the storage.
            unsafe { self.ctrl.write_bytes(FREE_SLOT, capacity + CLONES) };
            self.len = 0;
            self.growth_left = capacity * LOAD_LIMIT_PERCENT / 100;
            self.has_tombstones = false;
        }

        /// The control bytes, with the copies after the last.
        #[inline]
        fn ctrl(&self) -> &[u8] {
            // SAFETY: the control bytes are written when it's made.
            unsafe { core::slice::from_raw_parts(self.ctrl.as_ptr(), self.capacity + CLONES) }
        }

        /// Where slot `at` is, laid out as `T`.
        #[inline]
        fn slot<T>(&self, at: usize) -> *mut T {
            // SAFETY: slots are within the storage, and `at` is masked by callers.
            unsafe { self.slots.as_ptr().cast::<T>().add(at) }
        }

        /// The first free slot or tombstone the probe for `hash` reaches.
        #[inline(never)]
        fn first_free_or_tombstone(&self, hash: u64) -> usize {
            self.first_free_or_tombstone_inline(hash)
        }

        #[inline]
        fn first_free_or_tombstone_inline(&self, hash: u64) -> usize {
            let mask = self.capacity - 1;
            let mut offset = h1(hash) & mask;
            let mut probe = 0;
            loop {
                // SAFETY: as in `FlatHashMap::find_slot`.
                let group = unsafe { Group::load(self.ctrl(), offset) };
                if let Some(i) = group.free_or_tombstone().next() {
                    return (offset + i) & mask;
                }
                probe += group::SIZE;
                offset = (offset + probe) & mask;
            }
        }

        /// Sets slot `at`'s control byte, and its copy, if it has one.
        #[inline]
        fn set_ctrl(&mut self, at: usize, ctrl: u8) {
            check!(at < self.capacity);
            // SAFETY: a slot's control byte, and its copy, within the storage.
            unsafe {
                self.ctrl.add(at).write(ctrl);
                if at < CLONES {
                    self.ctrl.add(self.capacity + at).write(ctrl);
                }
            }
        }

        /// Replaces this with an empty table of twice the slots, laid out as
        /// `slot`, and returns the old one, whose keys the caller moves over.
        #[inline(never)]
        fn grow(&mut self, env: &Env, slot: Layout) -> Result<Base, AllocError> {
            let grown = Base::new(env, self.capacity * 2, slot)?;
            Ok(mem::replace(self, grown))
        }

        /// Counts the `len` keys moved over by `grow`.
        fn finish_grow(&mut self, len: usize) {
            check!(self.growth_left >= len);
            self.len = len;
            self.growth_left -= len;
        }
    }

    /// Whether a control byte is a used slot's.
    #[inline]
    fn is_used(ctrl: u8) -> bool {
        ctrl != FREE_SLOT && ctrl != TOMBSTONE
    }

    /// Keys and values are copied in and out, never dropped.
    pub struct FlatHashMap<K, V> {
        base: Base,
        slots: PhantomData<(K, V)>,
    }

    impl<K: Key, V: Copy> FlatHashMap<K, V> {
        /// How a slot is laid out.
        const SLOT: Layout = Layout::new::<(K, V)>();

        /// An empty map of `capacity` slots, a power of two, or 128 if more.
        pub fn new(env: &Env, capacity: usize) -> Result<Self, AllocError> {
            Ok(FlatHashMap { base: Base::new(env, capacity, Self::SLOT)?, slots: PhantomData })
        }

        /// An empty map with room for `len` keys before it grows.
        pub fn for_len(env: &Env, len: usize) -> Result<Self, AllocError> {
            FlatHashMap::new(env, (len * 100 / LOAD_LIMIT_PERCENT + 1).next_power_of_two())
        }

        pub fn len(&self) -> usize {
            self.base.len
        }

        pub fn is_empty(&self) -> bool {
            self.base.len == 0
        }

        /// How many slots it has.
        pub fn capacity(&self) -> usize {
            self.base.capacity
        }

        /// The value of `key`, if it has it. Out of line, as Perfetto's is, so
        /// each call site is a call: it's compiled once for each map type.
        #[inline(never)]
        pub fn find(&self, key: K) -> Option<&V> {
            let at = self.find_slot::<false>(key.hash(), |&held| held == key).ok()?;
            Some(&self.slot(at).1)
        }

        /// The value of the key hashed as `hash` that `equal` is true for, if it
        /// has one: for finding keys by what they stand for, as Perfetto's maps
        /// do with a transparent hasher.
        #[inline(never)]
        pub fn find_by(&self, hash: u64, equal: impl Fn(&K) -> bool) -> Option<&V> {
            let at = self.find_slot::<false>(hash, equal).ok()?;
            Some(&self.slot(at).1)
        }

        /// Starts loading where the probe for `hash` begins, so a lookup of it
        /// soon after finds that in cache.
        #[inline]
        pub fn prefetch(&self, hash: u64) {
            let at = h1(hash) & (self.capacity() - 1);
            prefetch(self.base.ctrl().as_ptr().wrapping_add(at));
            prefetch(self.base.slot::<(K, V)>(at));
        }

        /// As `find_by`, the key found.
        #[inline]
        pub fn find_key_by(&self, hash: u64, equal: impl Fn(&K) -> bool) -> Option<&K> {
            let at = self.find_slot::<false>(hash, equal).ok()?;
            Some(&self.slot(at).0)
        }

        /// Adds `key` with `value`, unless it has it. Returns its value, and
        /// whether it was added. Grows, allocating from `env`, if full.
        #[inline]
        pub fn insert(
            &mut self,
            env: &Env,
            key: K,
            value: V,
        ) -> Result<(&mut V, bool), AllocError> {
            let (at, added) = self.find_or_prepare_insert(env, key)?;
            let slot = self.base.slot::<(K, V)>(at);
            if added {
                // SAFETY: a slot of this map, claimed for `key`.
                unsafe { slot.write((key, value)) };
            }
            // SAFETY: the slot holds a key and value, and the map is borrowed
            // mutably for as long as the value is.
            Ok((unsafe { &mut (*slot).1 }, added))
        }

        /// As `insert`, for a key found by `equal` among those hashed as `hash`,
        /// as `find_by` finds it: adds `key`, hashed as `hash`, and `value` if
        /// there's none. Returns the key and value, and whether they were added.
        #[inline]
        pub fn insert_by(
            &mut self,
            env: &Env,
            hash: u64,
            equal: impl Fn(&K) -> bool,
            key: K,
            value: V,
        ) -> Result<(&mut (K, V), bool), AllocError> {
            check!(key.hash() == hash);
            let (at, added) = self.find_or_prepare_insert_by(env, hash, equal)?;
            let slot = self.base.slot::<(K, V)>(at);
            if added {
                // SAFETY: a slot of this map, claimed for `key`.
                unsafe { slot.write((key, value)) };
            }
            // SAFETY: the slot holds a key and value, and the map is borrowed
            // mutably for as long as they are.
            Ok((unsafe { &mut *slot }, added))
        }

        /// Removes `key`, returning whether it had it.
        #[inline(never)]
        pub fn erase(&mut self, key: K) -> bool {
            let Ok(at) = self.find_slot::<false>(key.hash(), |&held| held == key) else {
                return false;
            };
            self.base.set_ctrl(at, TOMBSTONE);
            self.base.len -= 1;
            self.base.has_tombstones = true;
            true
        }

        /// Removes every key, keeping the memory.
        pub fn clear(&mut self) {
            self.base.reset();
        }

        /// Its keys and values, in no order.
        pub fn iter(&self) -> impl Iterator<Item = &(K, V)> {
            let used = (0..self.capacity()).filter(|&at| is_used(*at!(self.base.ctrl(), at)));
            used.map(|at| self.slot(at))
        }

        /// Slot `at`, which holds a key.
        #[inline]
        fn slot(&self, at: usize) -> &(K, V) {
            // SAFETY: a used slot holds a key and value.
            unsafe { &*self.base.slot::<(K, V)>(at) }
        }

        /// The slot holding the key hashed as `hash` that `equal` is true for,
        /// or else, if `FOR_INSERT`, the first free slot its probe reaches.
        /// Tombstones are passed over.
        #[inline]
        fn find_slot<const FOR_INSERT: bool>(
            &self,
            hash: u64,
            equal: impl Fn(&K) -> bool,
        ) -> Result<usize, usize> {
            let ctrl = self.base.ctrl();
            let mask = self.capacity() - 1;
            let mut offset = h1(hash) & mask;
            let mut probe = 0;
            prefetch(ctrl.as_ptr().wrapping_add(offset));
            loop {
                prefetch(self.base.slot::<(K, V)>(offset));
                // SAFETY: `offset` is a slot, and the control bytes have a group
                // from each, with the copies after the last.
                let group = unsafe { Group::load(ctrl, offset) };
                // Every byte that matches is a used slot's: a free slot's and a
                // tombstone's have their top bit set, and `h2`'s doesn't.
                for i in group.matching(h2(hash)) {
                    let at = (offset + i) & mask;
                    if equal(&self.slot(at).0) {
                        return Ok(at);
                    }
                }
                if let Some(i) = group.free().next() {
                    return Err(if FOR_INSERT { (offset + i) & mask } else { 0 });
                }
                // The load limit leaves free slots, which ends every probe.
                probe += group::SIZE;
                offset = (offset + probe) & mask;
            }
        }

        /// The slot holding `key`, and false, or else a slot claimed for it, and
        /// true. Out of line, as Perfetto's is: compiled once for each map type.
        #[inline(never)]
        fn find_or_prepare_insert(
            &mut self,
            env: &Env,
            key: K,
        ) -> Result<(usize, bool), AllocError> {
            self.find_or_prepare_insert_by(env, key.hash(), |&held| held == key)
        }

        /// As `find_or_prepare_insert`, for the key hashed as `hash` that `equal`
        /// is true for.
        #[inline]
        fn find_or_prepare_insert_by(
            &mut self,
            env: &Env,
            hash: u64,
            equal: impl Fn(&K) -> bool,
        ) -> Result<(usize, bool), AllocError> {
            let mut at = match self.find_slot::<true>(hash, equal) {
                Ok(at) => return Ok((at, false)),
                Err(at) => at,
            };
            if self.base.growth_left == 0 {
                self.grow_and_rehash(env)?;
                at = self.base.first_free_or_tombstone(hash);
            }
            let mut free = true;
            if self.base.has_tombstones {
                at = self.base.first_free_or_tombstone(hash);
                free = *at!(self.base.ctrl(), at) != TOMBSTONE;
            }
            self.base.set_ctrl(at, h2(hash));
            self.base.len += 1;
            if free {
                self.base.growth_left -= 1;
            }
            Ok((at, true))
        }

        /// Moves the keys to a table twice the size, which has no tombstones.
        /// Allocating it is shared by every map, in `Base::grow`: only moving the
        /// keys over is compiled for each map type.
        #[inline(never)]
        fn grow_and_rehash(&mut self, env: &Env) -> Result<(), AllocError> {
            let old = self.base.grow(env, Self::SLOT)?;
            for at in 0..old.capacity {
                if is_used(*at!(old.ctrl(), at)) {
                    // SAFETY: a used slot holds a key and value.
                    let slot = unsafe { old.slot::<(K, V)>(at).read() };
                    let hash = slot.0.hash();
                    let to = self.base.first_free_or_tombstone_inline(hash);
                    // SAFETY: a free slot of this map.
                    unsafe { self.base.slot::<(K, V)>(to).write(slot) };
                    self.base.set_ctrl(to, h2(hash));
                }
            }
            self.base.finish_grow(old.len);
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use alloc::vec::Vec;

        use super::*;
        use crate::allocator::Heap;

        /// A key whose hash is its top half, so keys can share one.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        struct Halves(u64);

        impl Key for Halves {
            fn hash(&self) -> u64 {
                self.0 >> 32
            }
        }

        #[test]
        fn inserts_keys_that_share_a_hash_by_what_equal_says() {
            let env = Env::current();
            let mut map = FlatHashMap::<Halves, u32>::new(env, 1).unwrap();
            for (i, key) in (0_u32..).zip([7 << 32 | 1, 7 << 32 | 2, 7 << 32 | 1, 9 << 32]) {
                let (key, hash) = (Halves(key), key >> 32);
                let ((_, value), added) =
                    map.insert_by(env, hash, |held| *held == key, key, i).unwrap();
                assert_eq!((*value, added), if i == 2 { (0, false) } else { (i, true) });
            }
            assert_eq!(map.len(), 3);
            assert_eq!(map.find_by(7, |held| held.0 == 7 << 32 | 2), Some(&1));
        }

        #[test]
        fn finds_what_it_holds_as_it_grows() {
            let env = Env::current();
            let mut map = FlatHashMap::<i64, i64>::new(env, 1).unwrap();
            // Enough to grow several times, with keys whose low bits are the same.
            for key in (-500..500).map(|i| i * 1024) {
                assert_eq!(map.insert(env, key, key + 1).unwrap(), (&mut (key + 1), true));
            }
            assert_eq!(map.insert(env, 0, 7).unwrap(), (&mut 1, false));
            assert_eq!(map.len(), 1000);
            assert!((-500..500).all(|i| map.find(i * 1024) == Some(&(i * 1024 + 1))));
            assert!((1..1000).all(|i| map.find(i).is_none()));
            assert_eq!(map.find_by(Key::hash(&1024), |&key| key == 1024), Some(&1025));
            assert!(map.find_by(Key::hash(&1024), |&key| key == 2048).is_none());
            assert_eq!(map.iter().map(|&(key, _)| key).sum::<i64>(), -500 * 1024);
        }

        #[test]
        fn reuses_the_slots_of_erased_keys() {
            let env = Env::current();
            let mut map = FlatHashMap::<i64, ()>::new(env, 128).unwrap();
            // Many times what fits, but never more than a few at once. As in
            // Perfetto's, erasing doesn't give back room to grow into: tombstones
            // are filled again only where a probe reaches them first.
            for key in 0..10_000 {
                map.insert(env, key, ()).unwrap();
                if key >= 8 {
                    assert!(map.erase(key - 8));
                }
            }
            assert!(!map.erase(0));
            assert_eq!(map.len(), 8);
            assert!((9992..10_000).all(|key| map.find(key).is_some()));
            assert!(map.find(9991).is_none());
            map.clear();
            assert!(map.is_empty() && map.find(9999).is_none());
        }

        #[test]
        fn keys_strings_by_their_bytes() {
            let env = Env::current();
            let owned = b"ab".to_vec();
            let mut map = FlatHashMap::<&[u8], ()>::for_len(env, 4).unwrap();
            for key in [&b""[..], &b"a"[..], &b"ab"[..], &owned[..]] {
                map.insert(env, key, ()).unwrap();
            }
            assert_eq!(map.len(), 3);
            assert!(map.find(b"ab").is_some() && map.find(b"").is_some());
            assert!(map.find(b"b").is_none());
        }

        #[test]
        fn fails_to_grow_past_its_allocator() {
            let limited = Env::new(crate::env::Memory::new(Heap, 4096)).unwrap();
            let mut map = FlatHashMap::<i64, ()>::new(&limited, 128).unwrap();
            assert!((0..1000).any(|key| map.insert(&limited, key, ()).is_err()));
            // What it held before is still there.
            let held: Vec<i64> = map.iter().map(|&(key, ())| key).collect();
            assert!(!held.is_empty() && held.iter().all(|&key| map.find(key).is_some()));
        }
    }
}

/// Validated batch row indices.
mod row_indices {
    use core::mem::MaybeUninit;

    use crate::containers::BitSlice;
    use crate::row_batch::BATCH_ROWS_MAX;
    use crate::simd::Halves;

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

    /// Up to a batch of row indices, each below `bound`, of which the first `len`
    /// are written.
    pub(crate) struct RowIndices {
        len: u32,
        bound: u32,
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
        pub(crate) fn keep_marked(&mut self, len: u32, marked: &[u8]) -> u32 {
            check!(len <= self.bound());
            let indices = self.indices.as_mut_ptr().cast::<u16>();
            let mut kept = 0;
            for (i, &word) in marked.as_chunks::<8>().0.iter().enumerate() {
                let mut word = u64::from_le_bytes(word);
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
            // The `i`th row of each, a prefix's its position, or -1 before row 0.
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
}
