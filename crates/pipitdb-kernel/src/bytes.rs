//! `ByteSource`: bytes read by range, such as a file's, on local disk or in
//! object storage. Readers, such as Parquet's, read through it, so where the
//! bytes are is the source's business. Calls block, and readers own the
//! memory read into.
//!
//! A reader tells its source what it will read, as a `Plan`, and each source
//! fetches as suits it: a local file as it's read, a remote one ahead.

use crate::buffer::Unwritten;
use crate::env::Env;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadError;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

pub trait ByteSource {
    /// How many bytes there are.
    fn len(&self) -> u64;

    /// Writes `len` bytes from `offset` next in `into`, or fails if there
    /// aren't that many. By default the room is zeroed and then `read`
    /// fills it; a source with the bytes in memory copies them in directly.
    fn read_into(
        &self,
        offset: u64,
        len: usize,
        into: &mut Unwritten<u8>,
    ) -> Result<(), ReadError> {
        let at = into.written().len();
        into.extend(core::iter::repeat_n(0, len));
        self.read(offset, at_mut!(into.written_mut(), at..))
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills `into` with the bytes from `offset`, or fails if there aren't
    /// that many.
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError>;

    /// Hears what a reader will read next, in place of what it said before,
    /// so the source can read it ahead into memory from `env`, the reader's,
    /// and fill `read`s from there. By default nothing is read ahead, which
    /// suits local files.
    fn plan(&self, env: &Env, plan: Plan<'_>) {
        let _ = (env, plan);
    }

    /// Whether every range in `ranges` is already held in memory and can be
    /// read without blocking. Blocking sources always return `true`; a
    /// host-fed source records any missing ranges and returns `false` until
    /// the host feeds them.
    #[cfg(feature = "wait")]
    fn ready(&self, _env: &Env, _ranges: &[ByteRange]) -> bool {
        true
    }

    /// Hears that the reader is done with its plan, so the source frees what
    /// it read ahead: a reader says so before its `env` is freed.
    fn done(&self) {}
}

/// What a reader will read next.
#[derive(Clone, Copy)]
pub struct Plan<'p> {
    /// The ranges, in the order it reads them.
    pub ranges: &'p [ByteRange],
    /// How many of the first ranges it waits on now.
    pub now: usize,
    /// How many bytes it read in a row before them.
    pub before: u64,
}

impl ByteSource for &[u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
        let start = usize::try_from(offset).map_err(|_| ReadError)?;
        let end = start.checked_add(into.len()).ok_or(ReadError)?;
        into.copy_from_slice(self.get(start..end).ok_or(ReadError)?);
        Ok(())
    }

    fn read_into(
        &self,
        offset: u64,
        len: usize,
        into: &mut Unwritten<u8>,
    ) -> Result<(), ReadError> {
        let start = usize::try_from(offset).map_err(|_| ReadError)?;
        let end = start.checked_add(len).ok_or(ReadError)?;
        into.extend_from_slice(self.get(start..end).ok_or(ReadError)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ranges_of_bytes_in_memory() {
        let bytes: &[u8] = b"pipitdb";
        let source: &dyn ByteSource = &bytes;
        let mut into = [0; 3];
        assert_eq!(source.len(), 7);
        assert_eq!(source.read(2, &mut into), Ok(()));
        assert_eq!(&into, b"pit");
        assert_eq!(source.read(5, &mut into), Err(ReadError));
    }
}
