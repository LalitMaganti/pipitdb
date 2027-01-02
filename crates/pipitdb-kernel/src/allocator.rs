//! `Allocator`, `Heap`, `SlabAllocator`, and `ScopedAllocator`: all memory
//! allocation primitives in one module.

#![allow(unsafe_code)]

use core::alloc::Layout;
use core::cell::Cell;
use core::ptr::NonNull;

use crate::buffer::{BUFFER_ALIGNMENT_BYTES, HEADER_BYTES, Primitive};
use crate::containers::{allocate_bytes, free_bytes};
use crate::env::Env;
use crate::row_batch::BATCH_ROWS_MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AllocError;

/// 16 KB: the largest memory page among the systems we run on (Apple's
/// are 16 KB, most others' 4 KB), so memory aligned to it starts on a page
/// everywhere.
pub(crate) const PAGE_BYTES: usize = 1 << 14;

/// 256 KB: memory this big or bigger is aligned to a page.
const LARGE_BYTES: usize = 1 << 18;

/// 2 MB: Linux's huge page on x86 and on most ARM systems.
const HUGE_PAGE_BYTES: usize = 1 << 21;

/// The layout of `bytes` of memory that one owner holds, such as an
/// `Array`'s or a `SmallVec`'s.
///
/// From `LARGE_BYTES` up, it's aligned to a page, as a hint to the
/// allocator: a big block that one owner keeps for a long time, such as a
/// hash table, is best taken from the system as whole pages and given back
/// when freed, rather than kept in a heap. On Linux, from a huge page up,
/// it's aligned to one, so the system backs it with huge pages and reading
/// it at random doesn't also miss the TLB. Elsewhere that would only waste
/// memory, as WebAssembly's, which is all one heap.
pub(crate) fn layout(bytes: usize) -> Result<Layout, AllocError> {
    let huge = cfg!(any(target_os = "linux", target_os = "android")) && bytes >= HUGE_PAGE_BYTES;
    let align = match bytes {
        _ if huge => HUGE_PAGE_BYTES,
        LARGE_BYTES.. => PAGE_BYTES,
        _ => BUFFER_ALIGNMENT_BYTES,
    };
    Layout::from_size_align(bytes, align).map_err(|_| AllocError)
}

/// # Safety
///
/// `allocate` must return memory valid for `layout` until it is passed to
/// `deallocate`, and `allocate_zeroed` such memory with every byte zero.
pub unsafe trait Allocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError>;

    /// As `allocate`, with the bytes zeroed. An allocator whose fresh memory
    /// is zero already, such as pages from the system, can skip writing.
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        let ptr = self.allocate(layout)?;
        // SAFETY: the allocation holds `layout.size()` bytes.
        unsafe { ptr.write_bytes(0, layout.size()) };
        Ok(ptr)
    }

    /// # Safety
    ///
    /// `ptr` and `layout` must come from a matching call to `allocate` or
    /// `allocate_zeroed`.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout);

    /// Says the `len` bytes at `ptr` won't be read before they're written
    /// again, so the whole pages among them can go back to the system.
    ///
    /// # Safety
    ///
    /// They must be within an allocation from this allocator, not yet
    /// deallocated.
    unsafe fn discard(&self, _ptr: NonNull<u8>, _len: usize) {}
}

/// Allocates a block aligned to huge pages and asks Linux to back it with
/// them: many systems give them only to memory that asks. Out of line, so
/// small allocations only pay for the check before it.
#[cold]
fn allocate_huge(layout: Layout) -> Result<NonNull<u8>, AllocError> {
    // SAFETY: a layout this aligned has a size of at least a huge page.
    let ptr = NonNull::new(unsafe { alloc::alloc::alloc(layout) }).ok_or(AllocError)?;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        // Only whole huge pages, so none reaches past the allocation.
        let len = layout.size() & !(HUGE_PAGE_BYTES - 1);
        // SAFETY: within the allocation, and it doesn't change its bytes.
        // It's a hint, so failing is harmless.
        unsafe { madvise(ptr.as_ptr(), len, MADV_HUGEPAGE) };
    }
    Ok(ptr)
}

#[derive(Clone, Copy)]
pub struct Heap;

// SAFETY: forwards to the global allocator.
unsafe impl Allocator for Heap {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        check!(layout.size() > 0);
        if layout.align() == HUGE_PAGE_BYTES {
            return allocate_huge(layout);
        }
        // SAFETY: the size is non-zero.
        NonNull::new(unsafe { alloc::alloc::alloc(layout) }).ok_or(AllocError)
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        check!(layout.size() > 0);
        if layout.align() == HUGE_PAGE_BYTES {
            // `alloc_zeroed` would write it all too, but before it's advised.
            let ptr = allocate_huge(layout)?;
            // SAFETY: the allocation holds `layout.size()` bytes.
            unsafe { ptr.write_bytes(0, layout.size()) };
            return Ok(ptr);
        }
        // SAFETY: the size is non-zero.
        NonNull::new(unsafe { alloc::alloc::alloc_zeroed(layout) }).ok_or(AllocError)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: guaranteed by the caller.
        unsafe { alloc::alloc::dealloc(ptr.as_ptr(), layout) }
    }
}

/// Hands out slots of one size, carved from slabs taken from the
/// allocator under it, and takes each back to hand out again, the last
/// freed first, while it's likely still in cache. Slabs are given back
/// when it's dropped, which must be after every slot is freed.
///
/// Any layout up to its slot size gets a whole slot. It's one type for
/// every size, so its code isn't copied for each.
pub(crate) struct SlabAllocator<'a> {
    /// What slabs are taken from.
    allocator: &'a dyn Allocator,
    /// How many bytes each slot has.
    slot_bytes: usize,
    /// Slots freed, each holding the next.
    free: Cell<Option<NonNull<u8>>>,
    /// Where the next slot is carved from in the newest slab, and how
    /// many bytes are left after it.
    next: Cell<Option<(NonNull<u8>, usize)>>,
    /// The newest slab, which holds the one before it, and so on.
    slabs: Cell<Option<NonNull<u8>>>,
    /// How many slabs were taken: each is twice the one before, up to
    /// `SLAB_BYTES_MAX`, so a short run takes little and a long one few.
    slab_count: Cell<u8>,
    /// Slots handed out and not freed.
    live: Cell<usize>,
}

/// A first slab's size, at least, and the most a slab takes, at least a
/// slot's size more.
const SLAB_BYTES_MIN: usize = 4 << 10;
const SLAB_BYTES_MAX: usize = 1 << 20;

/// What a slab's first bytes hold: the slab taken before it, and its size.
type Link = (Option<NonNull<u8>>, usize);

impl<'a> SlabAllocator<'a> {
    pub(crate) fn new(allocator: &'a dyn Allocator, slot_bytes: usize) -> SlabAllocator<'a> {
        check!(slot_bytes.is_multiple_of(BUFFER_ALIGNMENT_BYTES));
        SlabAllocator {
            allocator,
            slot_bytes,
            free: Cell::new(None),
            next: Cell::new(None),
            slabs: Cell::new(None),
            slab_count: Cell::new(0),
            live: Cell::new(0),
        }
    }

    /// Whether no slot is handed out, and so the bytes it holds are all
    /// its slabs', `slab_bytes`.
    pub(crate) fn is_idle(&self) -> bool {
        self.live.get() == 0
    }

    /// The bytes of the slabs it took.
    pub(crate) fn slab_bytes(&self) -> usize {
        let (mut bytes, mut slab) = (0, self.slabs.get());
        while let Some(at) = slab {
            // SAFETY: a slab's first bytes hold its link.
            let (before, size) = unsafe { at.cast::<Link>().read() };
            (bytes, slab) = (bytes + size, before);
        }
        bytes
    }

    /// The layout of the `slab_count`th slab: four slots, and the link,
    /// at first, then twice the one before.
    fn slab_layout(&self) -> Layout {
        let first = (4 * self.slot_bytes + BUFFER_ALIGNMENT_BYTES).max(SLAB_BYTES_MIN);
        let max = SLAB_BYTES_MAX.max(first);
        let bytes = (first << self.slab_count.get().min(16)).min(max);
        let Ok(layout) = Layout::from_size_align(bytes, BUFFER_ALIGNMENT_BYTES) else { failed!() };
        layout
    }

    /// Takes a new slab, and returns where its first slot is and the
    /// bytes after it.
    #[cold]
    fn take_slab(&self) -> Result<(NonNull<u8>, usize), AllocError> {
        let layout = self.slab_layout();
        let slab = self.allocator.allocate(layout)?;
        self.slab_count.set(self.slab_count.get().saturating_add(1));
        // SAFETY: a slab's first bytes hold its link.
        unsafe { slab.cast::<Link>().write((self.slabs.get(), layout.size())) };
        self.slabs.set(Some(slab));
        // SAFETY: slots start after the link, within the slab.
        Ok((unsafe { slab.add(BUFFER_ALIGNMENT_BYTES) }, layout.size() - BUFFER_ALIGNMENT_BYTES))
    }
}

// SAFETY: slots are carved from slabs that live until it's dropped, which
// checks none is still handed out.
unsafe impl Allocator for SlabAllocator<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        // Asking for more than a slot is a caller's mistake, not running out
        // of memory, which `AllocError` would say, and spilling can't fix.
        check!(layout.size() <= self.slot_bytes && layout.align() <= BUFFER_ALIGNMENT_BYTES);
        let slot = if let Some(slot) = self.free.get() {
            // SAFETY: a freed slot holds the next one.
            self.free.set(unsafe { slot.cast::<Option<NonNull<u8>>>().read() });
            slot
        } else {
            let (next, left) = match self.next.get() {
                Some((next, left)) if left >= self.slot_bytes => (next, left),
                _ => self.take_slab()?,
            };
            // SAFETY: a slot's bytes are left after `next`, in its slab.
            let after = unsafe { next.add(self.slot_bytes) };
            self.next.set(Some((after, left - self.slot_bytes)));
            next
        };
        self.live.set(self.live.get() + 1);
        Ok(slot)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, _: Layout) {
        // SAFETY: the slot is freed, so it can hold the next free one.
        unsafe { ptr.cast::<Option<NonNull<u8>>>().write(self.free.get()) };
        self.free.set(Some(ptr));
        self.live.set(self.live.get() - 1);
    }

    unsafe fn discard(&self, ptr: NonNull<u8>, len: usize) {
        // SAFETY: a slot is within a slab taken from the allocator under it.
        unsafe { self.allocator.discard(ptr, len) };
    }
}

impl Drop for SlabAllocator<'_> {
    fn drop(&mut self) {
        check!(self.live.get() == 0);
        let mut slab = self.slabs.take();
        while let Some(at) = slab {
            // SAFETY: a slab's first bytes hold its link.
            let (before, bytes) = unsafe { at.cast::<Link>().read() };
            slab = before;
            let Ok(layout) = Layout::from_size_align(bytes, BUFFER_ALIGNMENT_BYTES) else {
                failed!()
            };
            // SAFETY: taken with this layout, and no slot in it is used.
            unsafe { self.allocator.deallocate(at, layout) };
        }
    }
}

/// A slot for a batch's 8-byte values, with their buffer's header.
pub(crate) const VALUES_BYTES: usize = HEADER_BYTES + BATCH_ROWS_MAX as usize * 8;

/// A slot for a batch's 4-byte values, such as dictionary indices, or
/// string offsets, of which there's one more than rows.
pub(crate) const INDICES_BYTES: usize =
    (HEADER_BYTES + (BATCH_ROWS_MAX as usize + 1) * 4).next_multiple_of(BUFFER_ALIGNMENT_BYTES);

/// A slot for the small things a batch's columns need: their headers,
/// validity bitmaps, lazy columns' handles.
pub(crate) const SMALL_BYTES: usize = 512;

/// Allocates from a base allocator while total allocated bytes stay within
/// `limit`, tracking current usage and peak.
pub(crate) struct Budget {
    base: NonNull<dyn Allocator>,
    limit: usize,
    used: Cell<usize>,
    peak: Cell<usize>,
}

impl Budget {
    fn charge(&self, layout: Layout, zeroed: bool) -> Result<NonNull<u8>, AllocError> {
        let used = self.used.get().checked_add(layout.size()).ok_or(AllocError)?;
        if used > self.limit {
            return Err(AllocError);
        }
        // SAFETY: `base` lives in the same `SelfAllocation` as this `Budget`.
        let base = unsafe { self.base.as_ref() };
        let ptr = if zeroed { base.allocate_zeroed(layout) } else { base.allocate(layout) }?;
        self.used.set(used);
        self.peak.set(self.peak.get().max(used));
        Ok(ptr)
    }

    pub(crate) fn used(&self) -> usize {
        self.used.get()
    }

    pub(crate) fn peak(&self) -> usize {
        self.peak.get()
    }

    pub(crate) fn left(&self) -> usize {
        self.limit.saturating_sub(self.used.get())
    }
}

// SAFETY: forwards to the backing allocator in the same `SelfAllocation`.
unsafe impl Allocator for Budget {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        self.charge(layout, false)
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        self.charge(layout, true)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: forwarded from the caller; `base` lives as long as `self`.
        unsafe { self.base.as_ref().deallocate(ptr, layout) };
        self.used.set(self.used.get() - layout.size());
    }

    unsafe fn discard(&self, ptr: NonNull<u8>, len: usize) {
        // SAFETY: forwarded from the caller; `base` lives as long as `self`.
        unsafe { self.base.as_ref().discard(ptr, len) }
    }
}

/// `value`, its `Budget`, and the `base` allocator it was allocated from, in
/// one pinned allocation. `value` comes first so `NonNull<T>` points directly
/// to the allocation.
#[repr(C)]
struct SelfAllocation<A, T> {
    value: T,
    budget: Budget,
    base: A,
}

/// Owns a `T` allocated together with a `Budget` and its backing allocator `A`
/// in a single pinned allocation from `A`.
pub(crate) struct SelfOwned<T> {
    value: NonNull<T>,
    is_idle: fn(&T) -> bool,
    free: unsafe fn(NonNull<T>),
}

impl<T> SelfOwned<T> {
    /// Allocates `T` alongside a `Budget` backed by `base` (up to `limit`
    /// bytes, including this allocation). Calls `init` with the pinned
    /// `Budget` and the allocation's byte size.
    pub(crate) fn new<A: Allocator + 'static>(
        base: A,
        limit: usize,
        init: impl FnOnce(&'static Budget, usize) -> T,
        is_idle: fn(&T) -> bool,
    ) -> Result<SelfOwned<T>, AllocError> {
        let layout = Layout::new::<SelfAllocation<A, T>>();
        if layout.size() > limit {
            return Err(AllocError);
        }
        let allocation = base.allocate(layout)?.cast::<SelfAllocation<A, T>>();
        // SAFETY: `allocation` holds a `SelfAllocation<A, T>`, each field is
        // written before being read, and `budget` lives until `free_self`
        // drops `value` first and then frees the allocation.
        unsafe {
            let at = allocation.as_ptr();
            (&raw mut (*at).base).write(base);
            let base_ref: &dyn Allocator = &(*at).base;
            let budget_ptr = &raw mut (*at).budget;
            budget_ptr.write(Budget {
                base: NonNull::from(base_ref),
                limit,
                used: Cell::new(layout.size()),
                peak: Cell::new(layout.size()),
            });
            let budget: &'static Budget = &*budget_ptr;
            (&raw mut (*at).value).write(init(budget, layout.size()));
        }
        Ok(SelfOwned { value: allocation.cast(), is_idle, free: free_self::<A, T> })
    }

    /// Drops and frees the allocation if `is_idle`, or leaks it for good if
    /// something allocated from it is still held.
    pub(crate) fn release(self) {
        if !(self.is_idle)(&self) {
            core::mem::forget(self);
        }
    }
}

impl<T> core::ops::Deref for SelfOwned<T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: `self` owns the live `T` until dropped.
        unsafe { self.value.as_ref() }
    }
}

impl<T> Drop for SelfOwned<T> {
    #[inline(never)]
    fn drop(&mut self) {
        // Checked before freeing so anything still live never dangles.
        check!((self.is_idle)(self));
        // SAFETY: `free` matches this allocation and nothing is still held.
        unsafe { (self.free)(self.value) }
    }
}

/// Drops `value` in place and deallocates the enclosing `SelfAllocation<A, T>`
/// using its `base` allocator.
///
/// # Safety
///
/// `value` must come from `SelfOwned::new::<A>` with nothing still allocated
/// from its `Budget`.
unsafe fn free_self<A: Allocator, T>(value: NonNull<T>) {
    let allocation = value.cast::<SelfAllocation<A, T>>();
    // SAFETY: `value` is dropped first (returning any slab memory to `budget`),
    // then `base` is moved out and frees the allocation.
    unsafe {
        (&raw mut (*allocation.as_ptr()).value).drop_in_place();
        let base = (&raw const (*allocation.as_ptr()).base).read();
        base.deallocate(allocation.cast(), Layout::new::<SelfAllocation<A, T>>());
    }
}

/// Holds a `SelfOwned<T>` in a `thread_local!`, lending `&'static T` while the
/// thread lives and calling `release` on thread exit.
#[cfg(test)]
pub(crate) struct ThreadPinned<T>(core::mem::ManuallyDrop<SelfOwned<T>>);

#[cfg(test)]
impl<T> ThreadPinned<T> {
    pub(crate) fn new(owned: SelfOwned<T>) -> ThreadPinned<T> {
        ThreadPinned(core::mem::ManuallyDrop::new(owned))
    }

    pub(crate) fn get(&self) -> &'static T {
        // SAFETY: kept in a thread-local and freed only on thread exit if idle.
        unsafe { self.0.value.as_ref() }
    }
}

#[cfg(test)]
impl<T> Drop for ThreadPinned<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here.
        unsafe { core::mem::ManuallyDrop::take(&mut self.0) }.release();
    }
}

/// A value whose destruction can be deferred to a `ScopedAllocator`.
pub trait DeferredDrop: Sized {
    /// Drops a value of `Self` in place.
    ///
    /// # Safety
    ///
    /// `this` must point to an initialized `Self` and must not be used after.
    const DROP: unsafe fn(NonNull<()>) = drop_value::<Self>;
}

/// Drops a value of `T` in place.
///
/// # Safety
///
/// `this` must point to an initialized `T` and must not be used after.
pub(crate) unsafe fn drop_value<T>(this: NonNull<()>) {
    // SAFETY: upheld by the caller.
    unsafe { this.cast::<T>().drop_in_place() };
}

/// Header placed before every allocation owned by a `ScopedAllocator`.
/// Aligned to `BUFFER_ALIGNMENT_BYTES` so the payload immediately following
/// it satisfies any alignment up to `BUFFER_ALIGNMENT_BYTES`.
#[repr(C, align(64))]
struct ScopedHeader {
    /// Previously allocated node, if any.
    prev: Option<NonNull<ScopedHeader>>,
    /// Total allocated size in bytes, including this header.
    bytes: usize,
    /// Virtual destructor for the payload, if any.
    drop: Option<unsafe fn(NonNull<()>)>,
}

const _: () = assert!(size_of::<ScopedHeader>() == BUFFER_ALIGNMENT_BYTES);

/// Scoped environment for query planning. Owns temporary allocations and
/// objects, hands out plain `&mut` references, and frees everything in one
/// pass when dropped.
pub struct ScopedAllocator<'e> {
    /// The `Env` every allocation comes from and returns to.
    env: &'e Env,
    /// Most recent allocation, if any.
    head: Cell<Option<NonNull<ScopedHeader>>>,
}

impl<'e> ScopedAllocator<'e> {
    /// An empty `ScopedAllocator` backed by `env`. Allocates nothing until used.
    pub fn new(env: &'e Env) -> ScopedAllocator<'e> {
        ScopedAllocator { env, head: Cell::new(None) }
    }

    /// Moves `value` into this `ScopedAllocator` and returns a mutable reference
    /// to it. Its destructor runs when this `ScopedAllocator` drops.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "allocates fresh non-aliasing storage")]
    pub fn own<T: DeferredDrop>(&self, value: T) -> Result<&mut T, AllocError> {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let drop = if const { core::mem::needs_drop::<T>() } { Some(T::DROP) } else { None };
        let ptr = self.alloc_node(size_of::<T>(), false, drop)?.cast::<T>();
        // SAFETY: `ptr` is aligned and writable for one `T`, and lives until
        // `self` drops.
        unsafe {
            ptr.write(value);
            Ok(&mut *ptr.as_ptr())
        }
    }

    /// A zero-initialized slice of `len` `T`s, freed when this `ScopedAllocator`
    /// drops.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "allocates fresh non-aliasing storage")]
    pub fn slice_zeroed<T: Primitive>(&self, len: usize) -> Result<&mut [T], AllocError> {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let ptr = self.alloc_slice(len, size_of::<T>(), true)?;
        // SAFETY: `ptr` points to `len` zeroed `T`s, valid until `self` drops.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr.cast::<T>().as_ptr(), len) })
    }

    /// A slice of `len` copies of `value`, freed when this `ScopedAllocator`
    /// drops.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "allocates fresh non-aliasing storage")]
    pub fn slice_fill<T: Copy>(&self, len: usize, value: T) -> Result<&mut [T], AllocError> {
        const { assert!(align_of::<T>() <= BUFFER_ALIGNMENT_BYTES) };
        let ptr = self.alloc_slice(len, size_of::<T>(), false)?.cast::<T>();
        for i in 0..len {
            // SAFETY: `ptr` has room for `len` `T`s.
            unsafe { ptr.as_ptr().add(i).write(value) };
        }
        // SAFETY: all `len` elements were just written.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), len) })
    }

    /// Underlying `Env`, visible only to container constructors in this crate.
    pub(crate) fn env_for_container(&self) -> &'e Env {
        self.env
    }

    /// Allocates space for `len` elements of `size` bytes.
    #[inline(never)]
    fn alloc_slice(
        &self,
        len: usize,
        size: usize,
        zeroed: bool,
    ) -> Result<NonNull<u8>, AllocError> {
        let bytes = len.checked_mul(size).ok_or(AllocError)?;
        self.alloc_node(bytes, zeroed, None)
    }

    /// Allocates `bytes` of payload preceded by a `ScopedHeader` and links it at
    /// `self.head`.
    #[inline(never)]
    pub(crate) fn alloc_node(
        &self,
        bytes: usize,
        zeroed: bool,
        drop: Option<unsafe fn(NonNull<()>)>,
    ) -> Result<NonNull<u8>, AllocError> {
        if bytes == 0 && drop.is_none() {
            // SAFETY: `BUFFER_ALIGNMENT_BYTES` is non-zero and aligned for
            // every `T` accepted by `ScopedAllocator`.
            return Ok(unsafe { NonNull::new_unchecked(BUFFER_ALIGNMENT_BYTES as *mut u8) });
        }
        let total = size_of::<ScopedHeader>().checked_add(bytes).ok_or(AllocError)?;
        let raw = allocate_bytes(self.env, total, zeroed)?;
        let header = raw.cast::<ScopedHeader>();
        let prev = self.head.get();
        // SAFETY: `raw` is 64-byte aligned and at least `size_of::<ScopedHeader>()`
        // bytes.
        unsafe {
            header.write(ScopedHeader { prev, bytes: total, drop });
        }
        self.head.set(Some(header));
        // SAFETY: payload begins immediately after `ScopedHeader`.
        Ok(unsafe { NonNull::new_unchecked(header.as_ptr().add(1).cast()) })
    }
}

impl Drop for ScopedAllocator<'_> {
    #[inline(never)]
    fn drop(&mut self) {
        let mut cur = self.head.get();
        while let Some(header) = cur {
            // SAFETY: every node was allocated by `alloc_node` from `self.env`
            // and no references to its payload remain (`&mut self`).
            unsafe {
                let record = header.read();
                cur = record.prev;
                if let Some(drop) = record.drop {
                    drop(NonNull::new_unchecked(header.as_ptr().add(1).cast()));
                }
                free_bytes(self.env, header.cast(), record.bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::buffer::Buffer;
    use crate::containers::SmallVec;
    use crate::env::{Env, MemoryKind};

    #[test]
    fn aligns_large_memory_to_pages() {
        let align = |bytes| layout(bytes).unwrap().align();
        assert_eq!(align(LARGE_BYTES - 1), BUFFER_ALIGNMENT_BYTES);
        assert_eq!(align(LARGE_BYTES), PAGE_BYTES);
        let huge = if cfg!(target_os = "linux") { HUGE_PAGE_BYTES } else { PAGE_BYTES };
        assert_eq!(align(HUGE_PAGE_BYTES), huge);
    }

    #[test]
    fn carves_blocks_exactly_and_hands_them_out_again() {
        let env = Env::current();
        let words = BATCH_ROWS_MAX as usize * 8;
        let before = env.used();
        let a = Buffer::allocate_in(env, MemoryKind::Values, words).unwrap();
        let b = Buffer::allocate_in(env, MemoryKind::Values, words).unwrap();
        // One slab counts, and the second slot is right after the first.
        let slab = env.used() - before;
        let (pa, pb) = (a.as_slice::<u8>().as_ptr(), b.as_slice::<u8>().as_ptr());
        assert_eq!(pb.addr() - pa.addr(), VALUES_BYTES);
        drop(b);
        let c = Buffer::allocate_in(env, MemoryKind::Values, words).unwrap();
        assert_eq!(c.as_slice::<u8>().as_ptr(), pb);
        assert_eq!(env.used() - before, slab);
        drop((a, c));
    }

    #[test]
    fn hands_out_a_whole_block_for_less() {
        let env = Env::current();
        let rows = BATCH_ROWS_MAX as usize;
        let offsets = Buffer::allocate_in(env, MemoryKind::Indices, (rows + 1) * 4).unwrap();
        let short = Buffer::allocate_in(env, MemoryKind::Indices, 10 * 4).unwrap();
        assert_eq!(short.size_bytes(), 40);
        drop((offsets, short));
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "slot_bytes"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn checks_nothing_asks_for_more_than_a_block() {
        let env = Env::current();
        // With its header, it's more than a small slot.
        let _ = Buffer::allocate_in(env, MemoryKind::Small, SMALL_BYTES);
    }

    #[test]
    fn zeroes_blocks_handed_out_again_when_asked() {
        let env = Env::current();
        let mut a = Buffer::allocate_in(env, MemoryKind::Small, 100).unwrap();
        a.as_mut_slice::<u8>().fill(7);
        drop(a);
        let b = Buffer::allocate_in(env, MemoryKind::Small, 100).unwrap();
        assert_eq!(b.as_slice::<u8>(), [0; 100]);
    }

    #[test]
    fn chunks_count_against_a_limit() {
        let env = Env::new(crate::env::Memory::new(Heap, 1000)).unwrap();
        let before = env.used();
        assert!(Buffer::allocate_in(&env, MemoryKind::Small, 100).is_err());
        assert_eq!(env.used(), before);
    }

    #[test]
    fn frees_all_allocations_and_vecs_on_drop() {
        let env = Env::current();
        let before = env.used();
        {
            let scoped = ScopedAllocator::new(env);
            let slice = scoped.slice_zeroed::<u64>(200).unwrap();
            assert!(slice.iter().all(|&x| x == 0));
            *at_mut!(slice, 199) = 42;

            let filled = scoped.slice_fill(64, 7u32).unwrap();
            assert!(filled.iter().all(|&x| x == 7));

            let vec = SmallVec::<u64>::new_in(&scoped, 1024).unwrap();
            for i in 0..500u64 {
                vec.push(i).unwrap();
            }
            assert_eq!(vec.len(), 500);
            assert_eq!(*at!(vec, 499), 499);
            assert!(env.used() > before);
        }
        assert_eq!(env.used(), before);
    }

    #[test]
    fn drops_owned_values_in_lifo_order() {
        struct Tracked<'a> {
            id: u32,
            log: &'a Cell<[u32; 4]>,
            count: &'a Cell<usize>,
        }

        impl DeferredDrop for Tracked<'_> {}

        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                let mut entries = self.log.get();
                let i = self.count.get();
                *at_mut!(entries, i) = self.id;
                self.log.set(entries);
                self.count.set(i + 1);
            }
        }

        let env = Env::current();
        let log = Cell::new([0u32; 4]);
        let count = Cell::new(0usize);
        {
            let scoped = ScopedAllocator::new(env);
            scoped.own(Tracked { id: 1, log: &log, count: &count }).unwrap();
            scoped.own(Tracked { id: 2, log: &log, count: &count }).unwrap();
            scoped.own(Tracked { id: 3, log: &log, count: &count }).unwrap();
            assert_eq!(count.get(), 0);
        }
        assert_eq!(count.get(), 3);
        assert_eq!(log.get(), [3, 2, 1, 0]);
    }

    /// A static block, which `Bump` hands out, so what's allocated from it
    /// can be kept for good without leaking heap memory.
    #[repr(align(64))]
    struct Arena {
        bytes: core::cell::UnsafeCell<[u8; 4096]>,
        next: core::sync::atomic::AtomicUsize,
    }

    // SAFETY: each allocation is a distinct part of the block.
    unsafe impl Sync for Arena {}

    impl Arena {
        const fn new() -> Arena {
            Arena {
                bytes: core::cell::UnsafeCell::new([0; 4096]),
                next: core::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    /// Hands out an `Arena`, bump by bump, and never takes any back.
    struct Bump(&'static Arena);

    // SAFETY: each allocation is a distinct part of the arena, which lives
    // for the program.
    unsafe impl Allocator for Bump {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
            use core::sync::atomic::Ordering::Relaxed;
            let start = self.0.next.load(Relaxed).next_multiple_of(layout.align());
            if start + layout.size() > 4096 {
                return Err(AllocError);
            }
            self.0.next.store(start + layout.size(), Relaxed);
            // SAFETY: within the block.
            NonNull::new(unsafe { self.0.bytes.get().cast::<u8>().add(start) }).ok_or(AllocError)
        }

        unsafe fn deallocate(&self, _: NonNull<u8>, _: Layout) {}
    }

    static KEPT: Arena = Arena::new();

    static OUTLIVED: Arena = Arena::new();

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "is_idle"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn checks_nothing_outlives_env() {
        let env = Env::new(crate::env::Memory::new(Bump(&OUTLIVED), usize::MAX)).unwrap();
        core::mem::forget(Buffer::allocate(&env, 8).unwrap());
        drop(env);
    }

    #[test]
    fn keeps_env_while_something_is_held() {
        let env = Env::new(crate::env::Memory::new(Bump(&KEPT), usize::MAX)).unwrap();
        let buffer = Buffer::allocate(&env, 8).unwrap();
        assert!(!env.holds_nothing());
        env.release();
        assert_eq!(buffer.as_slice::<u64>(), [0]);
        core::mem::forget(buffer);
    }
}
