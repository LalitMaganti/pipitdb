//! What tests and tools use but pipitdb's own code mustn't: an `Env` for
//! each thread, from the system's heap, without a limit. Code that runs
//! queries is given its `Env`, so it's never made behind its back.

#![allow(unsafe_code)]

use pipit_kernel::allocator::Heap;
use pipit_kernel::env::{Env, Memory, OwnedEnv};
use pipit_kernel::ready::Ready;

/// This thread's `Env`, made the first time it's asked for, and freed when
/// the thread exits unless something allocated from it is still held.
///
/// Not quite `'static`: a thread-local's destructor that runs after this
/// one's mustn't use what was allocated from it.
pub fn env() -> &'static Env {
    std::thread_local! {
        static ENV: ThreadEnv = ThreadEnv::new();
    }
    ENV.with(|thread| {
        let Some(env) = &thread.0 else { unreachable!("taken only when dropped") };
        // SAFETY: the `Env` is freed only when the thread exits, after which
        // nothing on it runs but other thread-locals' destructors.
        unsafe { &*core::ptr::from_ref::<Env>(env) }
    })
}

/// A thread's `Env`, released when the thread exits.
struct ThreadEnv(Option<OwnedEnv>);

impl ThreadEnv {
    fn new() -> ThreadEnv {
        let Ok(env) = Env::new(Memory::new(Heap, usize::MAX)) else {
            panic!("no memory for a thread's Env");
        };
        ThreadEnv(Some(env))
    }
}

impl Drop for ThreadEnv {
    fn drop(&mut self) {
        if let Some(env) = self.0.take() {
            env.release();
        }
    }
}

/// What a test calls on a step's result that mustn't pend: its value, or
/// its error.
pub trait ExpectReady<T, E> {
    fn expect_ready(self) -> Result<T, E>;
}

impl<T, E> ExpectReady<T, E> for Result<Ready<T>, E> {
    fn expect_ready(self) -> Result<T, E> {
        match self? {
            Ready::Now(value) => Ok(value),
            Ready::Later(_) => panic!("pended"),
        }
    }
}
