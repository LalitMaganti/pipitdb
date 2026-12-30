//! Sans-I/O byte range requests yielded by sources and transforms.
//!
//! When a step needs bytes from a file, it calls
//! [`Context::read_bytes`](crate::context::Context::read_bytes), which allocates
//! a [`Buffer`] from the query's [`Env`](crate::env::Env) and yields
//! [`NeedBytes`] to the caller. The caller fills [`NeedBytes::dst`], calls
//! [`NeedBytes::complete`], and resumes stepping.

use crate::buffer::Buffer;
use crate::containers::SmallVec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

/// An in-flight byte range read requested by a step, held in [`Context`].
pub(crate) struct PendingIo {
    /// Opaque file identifier chosen by the table or caller.
    pub(crate) file: u32,
    /// Byte offset in `file`.
    pub(crate) offset: u64,
    /// Destination buffer allocated from `Env`; `0..len` is filled by caller.
    pub(crate) buffer: Buffer,
    /// Number of bytes to fill in `buffer` (`len <= buffer.size_bytes()`).
    pub(crate) len: usize,
    /// Optional upcoming ranges the reader expects to read next.
    pub(crate) plan: SmallVec<ByteRange>,
    /// Whether the caller has filled `buffer[..len]`.
    pub(crate) filled: bool,
}

/// A byte range a sans-I/O step needs filled before continuing.
pub struct NeedBytes<'a> {
    file: u32,
    offset: u64,
    dst: &'a mut [u8],
    plan: &'a [ByteRange],
    filled: &'a mut bool,
}

impl<'a> NeedBytes<'a> {
    /// Creates a request for `(file, offset)` into `dst`, marking `filled` on
    /// [`NeedBytes::complete`].
    pub fn new(file: u32, offset: u64, dst: &'a mut [u8], filled: &'a mut bool) -> NeedBytes<'a> {
        NeedBytes { file, offset, dst, plan: &[], filled }
    }

    pub(crate) fn from_pending(pending: &'a mut PendingIo) -> NeedBytes<'a> {
        let dst = at_mut!(pending.buffer.as_mut_slice::<u8>(), ..pending.len);
        NeedBytes {
            file: pending.file,
            offset: pending.offset,
            dst,
            plan: &pending.plan,
            filled: &mut pending.filled,
        }
    }

    /// Opaque file identifier chosen by the table or caller.
    pub fn file(&self) -> u32 {
        self.file
    }

    /// Byte offset in the file to read from.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Destination slice inside the engine's `Env`-budgeted `Buffer`.
    pub fn dst(&mut self) -> &mut [u8] {
        self.dst
    }

    /// Copies the requested range from `bytes`, returning false if out of bounds.
    pub fn copy_from(&mut self, bytes: &[u8]) -> bool {
        let Ok(start) = usize::try_from(self.offset) else { return false };
        let Some(end) = start.checked_add(self.dst.len()) else { return false };
        let Some(src) = bytes.get(start..end) else { return false };
        self.dst.copy_from_slice(src);
        true
    }

    /// Upcoming ranges the reader expects to read next (prefetch hint).
    pub fn plan(&self) -> &[ByteRange] {
        self.plan
    }

    /// Marks the request as filled so the next `step()` resumes with it.
    pub fn complete(self) {
        *self.filled = true;
    }
}

/// Result of one sans-I/O step that either needs bytes or finishes with `T`.
pub enum ReadStep<'r, T> {
    /// Fill `dst()` with bytes from `(file(), offset())` and call `complete()`.
    NeedBytes(NeedBytes<'r>),
    /// Step finished with `T`.
    Done(T),
}

/// Drives a sans-I/O state machine synchronously until [`ReadStep::Done`].
pub fn drive<S, T, E>(
    mut state: S,
    mut step: impl FnMut(&mut S) -> Result<ReadStep<'_, T>, E>,
    mut read: impl FnMut(&mut NeedBytes<'_>) -> Result<(), E>,
) -> Result<T, E> {
    loop {
        match step(&mut state)? {
            ReadStep::NeedBytes(mut req) => {
                read(&mut req)?;
                req.complete();
            }
            ReadStep::Done(done) => return Ok(done),
        }
    }
}
