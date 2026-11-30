//! `Ready`: what a step that may wait on I/O the host does makes, inside the
//! `Result` it fails with. Waiting isn't failing: an error ends a run, and a
//! pend only stops it until the host has done the I/O.
//!
//! A pend carries a `Wait`, which only a build with the `wait` feature can
//! make. Without it, `Wait` has no values, so nothing pends, and the code
//! that handles a pend, and what it keeps, isn't built.

use core::task::Poll;

/// What a pend carries: made by a source whose reads wait.
#[cfg(feature = "wait")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Wait;

/// What a pend carries: none, as without `wait` nothing pends.
#[cfg(not(feature = "wait"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wait {}

/// A value now, or `Later` if it waits on I/O the host does. Not
/// `core::task::Poll`: `Later` carries a `Wait`, which has no values without
/// `wait`, so every path that waits compiles away. It converts into a
/// `Poll` for hosts that drive runs from async code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[must_use]
pub enum Ready<T> {
    Now(T),
    Later(Wait),
}

impl<T> From<Ready<T>> for Poll<T> {
    fn from(ready: Ready<T>) -> Poll<T> {
        match ready {
            Ready::Now(value) => Poll::Ready(value),
            Ready::Later(_) => Poll::Pending,
        }
    }
}

/// `T`, kept because something pended: with no values or size where
/// nothing can.
#[cfg(feature = "wait")]
pub type Waited<T> = T;

/// `T`, kept because something pended: with no values or size where
/// nothing can.
#[cfg(not(feature = "wait"))]
pub type Waited<T> = (Wait, core::marker::PhantomData<T>);

/// `value`, to keep because of `wait`, a pend: always there, but an
/// `Option`, so code after it isn't unreachable where nothing pends.
#[cfg(feature = "wait")]
pub fn keep<T>(Wait: Wait, value: T) -> Option<Waited<T>> {
    Some(value)
}

/// `value`, to keep because of `wait`, a pend: always there, but an
/// `Option`, so code after it isn't unreachable where nothing pends.
#[cfg(not(feature = "wait"))]
pub fn keep<T>(wait: Wait, _: T) -> Option<Waited<T>> {
    match wait {}
}

/// What `keep` kept.
#[cfg(feature = "wait")]
pub fn kept<T>(waited: Waited<T>) -> T {
    waited
}

/// What `keep` kept.
#[cfg(not(feature = "wait"))]
pub fn kept<T>((wait, _): Waited<T>) -> T {
    match wait {}
}

/// The value of `$e`, a `Result<Ready<T>, E>`, if it's there now, returning
/// its error, or returning `Later` if it waits.
#[macro_export]
macro_rules! now {
    ($e:expr) => {
        match $e? {
            $crate::ready::Ready::Now(value) => value,
            $crate::ready::Ready::Later(wait) => return Ok($crate::ready::Ready::Later(wait)),
        }
    };
}
