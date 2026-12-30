//! `Env`: the environment queries run in, which every part of them is
//! passed: the resources they use, each a piece of its own, such as its
//! `Memory`.
//!
//! What's allocated from an `Env` points back to it, without a lifetime,
//! so it must be dropped before its `Env`. Dropping an `Env` while
//! something allocated from it is held is a bug, which fails a check before
//! anything is freed, so nothing is left pointing to freed memory.

use core::ops::Deref;

pub use crate::allocator::{AllocError, Allocator, Heap, ScopedAllocator};
use crate::allocator::{
    Budget, INDICES_BYTES, SMALL_BYTES, SelfOwned, SlabAllocator, VALUES_BYTES,
};

/// A query's environment. Its memory is its budget, which plans, states,
/// lists and column data of no fixed size come from, and a `SlabAllocator`
/// for each kind of column buffer its batches are made of, taking their slabs
/// from it, so everything a query takes counts against its budget, this
/// included.
///
/// It lives in memory from the allocator it was made with, so it never
/// moves.
pub struct Env {
    /// Where plans, states, lists and column data of no fixed size come
    /// from, and the slab allocators' slabs.
    budget: &'static Budget,
    /// Slots for a batch's 8-byte values.
    values: SlabAllocator<'static>,
    /// Slots for a batch's 4-byte values.
    indices: SlabAllocator<'static>,
    /// Slots for the small things a batch's columns need.
    small: SlabAllocator<'static>,
    /// The bytes of the allocation this is in.
    allocation_bytes: usize,
}

/// Which of an `Env`'s allocators memory comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum MemoryKind {
    /// Its budget.
    Base,
    /// Slots for a batch's 8-byte values, with their buffer's header.
    Values,
    /// Slots for a batch's 4-byte values, such as dictionary indices.
    Indices,
    /// Slots for the small things a batch's columns need.
    Small,
}

/// An `Env`'s memory: the allocator it comes from, and the most bytes of
/// it the `Env` takes, itself included.
pub struct Memory<A> {
    /// Where the memory comes from.
    allocator: A,
    /// The most bytes taken at once.
    limit: usize,
}

impl<A: Allocator + 'static> Memory<A> {
    pub fn new(allocator: A, limit: usize) -> Memory<A> {
        Memory { allocator, limit }
    }
}

impl Env {
    /// An environment with `memory`, which it owns.
    #[expect(clippy::new_ret_no_self, reason = "it lives in memory it owns, held by the owner")]
    pub fn new<A: Allocator + 'static>(memory: Memory<A>) -> Result<OwnedEnv, AllocError> {
        let owned = SelfOwned::new(
            memory.allocator,
            memory.limit,
            |budget, allocation_bytes| Env {
                budget,
                values: SlabAllocator::new(budget, VALUES_BYTES),
                indices: SlabAllocator::new(budget, INDICES_BYTES),
                small: SlabAllocator::new(budget, SMALL_BYTES),
                allocation_bytes,
            },
            Env::holds_nothing,
        )?;
        Ok(OwnedEnv(owned))
    }

    /// This thread's `Env`, for the kernel's own tests, which can't use
    /// `pipitdb-testing`'s: it's made from the system's heap, without a
    /// limit, the first time it's asked for, and freed when the thread exits
    /// unless something allocated from it is still held.
    #[cfg(test)]
    pub(crate) fn current() -> &'static Env {
        use crate::allocator::{Heap, ThreadPinned};
        std::thread_local! {
            static CURRENT: ThreadPinned<Env> = {
                let Ok(env) = Env::new(Memory::new(Heap, usize::MAX)) else { failed!() };
                ThreadPinned::new(env.0)
            };
        }
        CURRENT.with(ThreadPinned::get)
    }

    /// The allocator memory of `kind` comes from.
    pub(crate) fn allocator(&self, kind: MemoryKind) -> &dyn Allocator {
        match kind {
            MemoryKind::Base => self.budget,
            MemoryKind::Values => &self.values,
            MemoryKind::Indices => &self.indices,
            MemoryKind::Small => &self.small,
        }
    }

    /// Whether nothing allocated from it is held: only its own allocation and
    /// its slab allocators' slabs are.
    pub(crate) fn holds_nothing(&self) -> bool {
        let fixed = [&self.values, &self.indices, &self.small];
        let slabs: usize = fixed.iter().map(|fixed| fixed.slab_bytes()).sum();
        fixed.iter().all(|fixed| fixed.is_idle()) && self.used() == self.allocation_bytes + slabs
    }

    /// The bytes allocated now, this included.
    pub fn used(&self) -> usize {
        self.budget.used()
    }

    /// The most bytes allocated at once.
    pub fn peak(&self) -> usize {
        self.budget.peak()
    }

    /// How many more bytes can be allocated.
    pub fn left(&self) -> usize {
        self.budget.left()
    }
}

/// Owns an `Env` from `Env::new`, and frees it when dropped, checking first
/// that nothing allocated from it is held.
pub struct OwnedEnv(SelfOwned<Env>);

impl Deref for OwnedEnv {
    type Target = Env;

    fn deref(&self) -> &Env {
        &self.0
    }
}

impl OwnedEnv {
    /// Frees the `Env` if nothing allocated from it is held, and keeps it
    /// for good if something is, which can then still use it: for a
    /// thread's `Env`, which may hold what's kept for the whole program.
    pub fn release(self) {
        self.0.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::Heap;
    use crate::buffer::Buffer;

    #[test]
    fn fails_past_its_limit_and_counts_the_peak() {
        let env = Env::new(Memory::new(Heap, 2000)).unwrap();
        let empty = env.used();
        let first = Buffer::allocate(&env, 600).unwrap();
        // A buffer's header counts too.
        let one = env.used() - empty;
        assert!(one > 600);
        assert!(Buffer::allocate(&env, 1200).is_err());
        assert_eq!(env.used() - empty, one);

        // What's freed can be allocated again.
        drop(first);
        assert_eq!(env.used(), empty);
        let second = Buffer::allocate(&env, 1000).unwrap();
        let two = env.used();
        drop(second);
        assert_eq!((env.used(), env.peak()), (empty, two));
    }

    #[test]
    fn cannot_be_made_past_its_limit() {
        assert!(Env::new(Memory::new(Heap, 16)).is_err());
    }

    #[test]
    fn freed_once_nothing_is_held() {
        let env = Env::new(Memory::new(Heap, usize::MAX)).unwrap();
        let empty = env.used();
        drop(Buffer::allocate_in(&env, MemoryKind::Small, 8).unwrap());
        assert!(env.holds_nothing());
        assert!(env.used() > empty);
        drop(env);
    }

    #[test]
    fn each_thread_has_its_own() {
        let here = core::ptr::from_ref(Env::current());
        assert!(core::ptr::eq(here, Env::current()));
        let there = std::thread::spawn(|| core::ptr::from_ref(Env::current()).addr());
        assert_ne!(here.addr(), there.join().unwrap());
    }
}
