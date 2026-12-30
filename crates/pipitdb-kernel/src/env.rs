//! TODO(#1087)

use core::ops::Deref;

use crate::allocator::{
    AllocError, Allocator, Budget, INDICES_BYTES, SMALL_BYTES, SelfOwned, SlabAllocator,
    VALUES_BYTES,
};

/// TODO(#1087)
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

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum MemoryKind {
    /// TODO(#1087)
    Base,
    /// TODO(#1087)
    Values,
    /// TODO(#1087)
    Indices,
    /// TODO(#1087)
    Small,
}

/// TODO(#1087)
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
    /// TODO(#1087)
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

    /// TODO(#1087)
    pub fn used(&self) -> usize {
        self.budget.used()
    }

    /// TODO(#1087)
    pub fn peak(&self) -> usize {
        self.budget.peak()
    }

    /// TODO(#1087)
    pub fn left(&self) -> usize {
        self.budget.left()
    }
}

/// TODO(#1087)
pub struct OwnedEnv(SelfOwned<Env>);

impl Deref for OwnedEnv {
    type Target = Env;

    fn deref(&self) -> &Env {
        &self.0
    }
}

impl OwnedEnv {
    /// TODO(#1087)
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
