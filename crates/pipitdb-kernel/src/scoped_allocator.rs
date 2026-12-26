//! `ScopedAllocator`: a planning-scoped environment that owns temporary objects
//! and hands out mutable references to them.
//!
//! Callers hold plain `&mut` references (never owning containers directly), so
//! planning code emits no per-object destructors or error-path cleanup blocks.
//! Every type placed in a `ScopedAllocator` implements `DeferredDrop`; when the
//! `ScopedAllocator` drops at the end of planning, it walks its live allocations
//! once, running each registered destructor and freeing the memory back to
//! `Env`.

#![allow(unsafe_code)]

use core::cell::Cell;
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::buffer::{BUFFER_ALIGNMENT_BYTES, Primitive};
use crate::containers::{allocate_bytes, free_bytes};
use crate::env::Env;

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
struct Header {
    /// Previously allocated node, if any.
    prev: Option<NonNull<Header>>,
    /// Total allocated size in bytes, including this header.
    bytes: usize,
    /// Virtual destructor for the payload, if any.
    drop: Option<unsafe fn(NonNull<()>)>,
}

const _: () = assert!(size_of::<Header>() == BUFFER_ALIGNMENT_BYTES);

/// Scoped environment for query planning. Owns temporary allocations and
/// objects, hands out plain `&mut` references, and frees everything in one
/// pass when dropped.
pub struct ScopedAllocator<'e> {
    /// The `Env` every allocation comes from and returns to.
    env: &'e Env,
    /// Most recent allocation, if any.
    head: Cell<Option<NonNull<Header>>>,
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

    /// Allocates `bytes` of payload preceded by a `Header` and links it at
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
        let total = size_of::<Header>().checked_add(bytes).ok_or(AllocError)?;
        let raw = allocate_bytes(self.env, total, zeroed)?;
        let header = raw.cast::<Header>();
        let prev = self.head.get();
        // SAFETY: `raw` is 64-byte aligned and at least `size_of::<Header>()`
        // bytes.
        unsafe {
            header.write(Header { prev, bytes: total, drop });
        }
        self.head.set(Some(header));
        // SAFETY: payload begins immediately after `Header`.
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
    use crate::containers::SmallVec;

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
}
