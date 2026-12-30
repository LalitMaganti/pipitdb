//! TODO(#1087)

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

/// TODO(#1087)
pub struct NeedBytes<'a>(pub(crate) &'a mut PendingIo);

impl NeedBytes<'_> {
    /// TODO(#1087)
    pub fn file(&self) -> u32 {
        self.0.file
    }

    /// TODO(#1087)
    pub fn offset(&self) -> u64 {
        self.0.offset
    }

    /// TODO(#1087)
    pub fn dst(&mut self) -> &mut [u8] {
        at_mut!(self.0.buffer.as_mut_slice::<u8>(), ..self.0.len)
    }

    /// TODO(#1087)
    pub fn plan(&self) -> &[ByteRange] {
        &self.0.plan
    }

    /// TODO(#1087)
    pub fn complete(self) {
        self.0.filled = true;
    }
}

/// TODO(#1087)
pub struct ReadRequest<'a> {
    file: u32,
    offset: u64,
    dst: &'a mut [u8],
    filled: &'a mut bool,
}

impl<'a> ReadRequest<'a> {
    /// TODO(#1087)
    pub fn new(file: u32, offset: u64, dst: &'a mut [u8], filled: &'a mut bool) -> ReadRequest<'a> {
        ReadRequest { file, offset, dst, filled }
    }

    /// TODO(#1087)
    pub fn file(&self) -> u32 {
        self.file
    }

    /// TODO(#1087)
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// TODO(#1087)
    pub fn dst(&mut self) -> &mut [u8] {
        self.dst
    }

    /// TODO(#1087)
    pub fn complete(self) {
        *self.filled = true;
    }
}
