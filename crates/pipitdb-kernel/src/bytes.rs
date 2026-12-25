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

/// A byte range a step needs filled before a sans-I/O run can continue.
pub struct NeedBytes<'a>(pub(crate) &'a mut PendingIo);

impl NeedBytes<'_> {
    /// Opaque file identifier chosen by the table or caller.
    pub fn file(&self) -> u32 {
        self.0.file
    }

    /// Byte offset in the file to read from.
    pub fn offset(&self) -> u64 {
        self.0.offset
    }

    /// Destination slice inside the engine's `Env`-budgeted `Buffer`.
    pub fn dst(&mut self) -> &mut [u8] {
        at_mut!(self.0.buffer.as_mut_slice::<u8>(), ..self.0.len)
    }

    /// Upcoming ranges the reader expects to read next (prefetch hint).
    pub fn plan(&self) -> &[ByteRange] {
        &self.0.plan
    }

    /// Marks the request as filled so the next `step()` resumes with it.
    pub fn complete(self) {
        self.0.filled = true;
    }
}

/// A byte range an open state machine needs filled before continuing.
pub struct ReadRequest<'a> {
    file: u32,
    offset: u64,
    dst: &'a mut [u8],
    filled: &'a mut bool,
}

impl<'a> ReadRequest<'a> {
    /// Creates a request for `(file, offset)` into `dst`, marking `filled` on
    /// [`ReadRequest::complete`].
    pub fn new(file: u32, offset: u64, dst: &'a mut [u8], filled: &'a mut bool) -> ReadRequest<'a> {
        ReadRequest { file, offset, dst, filled }
    }

    /// Opaque file identifier chosen by the caller.
    pub fn file(&self) -> u32 {
        self.file
    }

    /// Byte offset in the file to read from.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Destination slice inside an `Env`-budgeted buffer.
    pub fn dst(&mut self) -> &mut [u8] {
        self.dst
    }

    /// Marks the request as filled so the next `step()` consumes it.
    pub fn complete(self) {
        *self.filled = true;
    }
}
