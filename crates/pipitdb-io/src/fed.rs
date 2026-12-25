//! `FedSource`: a host-fed `ByteSource` for sans-I/O and Wasm hosts.
//!
//! A scan declares the byte ranges it needs via [`ByteSource::ready`]; any
//! missing ranges are recorded for the host to fetch and hand back with
//! [`FedSource::feed`]. Fed bytes live in [`Buffer`]s allocated from the
//! query's [`Env`], so they count against the memory budget and are freed
//! when a new unit no longer needs them or when the scan ends.

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;

use pipit_kernel::allocator::AllocError;
use pipit_kernel::buffer::{Buffer, Unwritten};
use pipit_kernel::bytes::{ByteRange, ByteSource, ReadError};
use pipit_kernel::env::Env;

struct Chunk {
    offset: u64,
    bytes: Buffer,
}

impl Chunk {
    fn end(&self) -> u64 {
        self.offset.saturating_add(self.bytes.as_slice::<u8>().len() as u64)
    }

    fn overlaps(&self, range: ByteRange) -> bool {
        let end = range.offset.saturating_add(range.len);
        self.offset < end && range.offset < self.end()
    }
}

struct State {
    held: Vec<Chunk>,
    needed: Vec<ByteRange>,
}

struct Inner {
    len: u64,
    state: RefCell<State>,
}

/// A host-fed `ByteSource` whose buffered bytes count against an `Env` budget.
/// Cloning shares the same underlying buffer state so the host and table can
/// hold handles to it.
#[derive(Clone)]
pub struct FedSource(Rc<Inner>);

impl FedSource {
    pub fn new(len: u64) -> FedSource {
        FedSource(Rc::new(Inner {
            len,
            state: RefCell::new(State { held: Vec::new(), needed: Vec::new() }),
        }))
    }

    /// Stores `bytes` for `offset..offset + bytes.len()` in a buffer charged
    /// to `env`. Fails with [`AllocError`] if `env`'s budget cannot hold them.
    pub fn feed(&self, env: &Env, offset: u64, bytes: &[u8]) -> Result<(), AllocError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut buffer = Buffer::allocate(env, bytes.len())?;
        buffer.as_mut_slice::<u8>().copy_from_slice(bytes);
        let mut state = self.0.state.borrow_mut();
        state.held.push(Chunk { offset, bytes: buffer });
        let end = offset.saturating_add(bytes.len() as u64);
        state.needed.retain(|r| !(r.offset >= offset && r.offset.saturating_add(r.len) <= end));
        Ok(())
    }

    /// Copies the currently needed ranges into `out`.
    pub fn extend_needed(&self, out: &mut Vec<ByteRange>) {
        out.extend_from_slice(&self.0.state.borrow().needed);
    }

    /// Frees all held buffers and clears pending requests.
    pub fn clear(&self) {
        let mut state = self.0.state.borrow_mut();
        state.held.clear();
        state.needed.clear();
    }

    fn covers(held: &[Chunk], range: ByteRange) -> bool {
        if range.len == 0 {
            return true;
        }
        let mut cursor = range.offset;
        let target = range.offset.saturating_add(range.len);
        while cursor < target {
            let Some(next) = held
                .iter()
                .filter(|c| c.offset <= cursor && c.end() > cursor)
                .map(Chunk::end)
                .max()
            else {
                return false;
            };
            cursor = next;
        }
        true
    }

    fn read_slice(&self, offset: u64, mut into: &mut [u8]) -> Result<(), ReadError> {
        let state = self.0.state.borrow();
        let mut cursor = offset;
        while !into.is_empty() {
            let chunk = state
                .held
                .iter()
                .find(|c| c.offset <= cursor && c.end() > cursor)
                .ok_or(ReadError)?;
            let start = usize::try_from(cursor - chunk.offset).map_err(|_| ReadError)?;
            let slice = chunk.bytes.as_slice::<u8>();
            let avail = slice.len() - start;
            let take = avail.min(into.len());
            into[..take].copy_from_slice(&slice[start..start + take]);
            cursor += take as u64;
            into = &mut into[take..];
        }
        Ok(())
    }
}

impl ByteSource for FedSource {
    fn len(&self) -> u64 {
        self.0.len
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
        if offset.checked_add(into.len() as u64).is_none_or(|end| end > self.0.len) {
            return Err(ReadError);
        }
        self.read_slice(offset, into)
    }

    fn read_into(
        &self,
        offset: u64,
        len: usize,
        into: &mut Unwritten<u8>,
    ) -> Result<(), ReadError> {
        if offset.checked_add(len as u64).is_none_or(|end| end > self.0.len) {
            return Err(ReadError);
        }
        let state = self.0.state.borrow();
        let mut cursor = offset;
        let mut remaining = len;
        while remaining > 0 {
            let chunk = state
                .held
                .iter()
                .find(|c| c.offset <= cursor && c.end() > cursor)
                .ok_or(ReadError)?;
            let start = usize::try_from(cursor - chunk.offset).map_err(|_| ReadError)?;
            let slice = chunk.bytes.as_slice::<u8>();
            let avail = slice.len() - start;
            let take = avail.min(remaining);
            into.extend_from_slice(&slice[start..start + take]);
            cursor += take as u64;
            remaining -= take;
        }
        Ok(())
    }

    fn ready(&self, _env: &Env, ranges: &[ByteRange]) -> bool {
        let mut state = self.0.state.borrow_mut();
        // Drop buffers from prior units that aren't needed by `ranges`.
        state.held.retain(|chunk| ranges.iter().any(|&r| chunk.overlaps(r)));
        state.needed.clear();
        for &range in ranges {
            if range.len > 0 && !Self::covers(&state.held, range) {
                state.needed.push(range);
            }
        }
        state.needed.is_empty()
    }

    fn done(&self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use pipit_kernel::allocator::Heap;
    use pipit_kernel::env::Memory;

    use super::*;

    #[test]
    fn tracks_needed_ranges_and_budget() {
        let env = Env::new(Memory::new(Heap, 64 << 10)).unwrap();
        let source = FedSource::new(100);
        let range = ByteRange { offset: 10, len: 5 };
        assert!(!source.ready(&env, &[range]));
        let mut needed = Vec::new();
        source.extend_needed(&mut needed);
        assert_eq!(needed, [range]);

        source.feed(&env, 10, b"hello").unwrap();
        assert!(source.ready(&env, &[range]));
        let mut out = [0u8; 5];
        source.read(10, &mut out).unwrap();
        assert_eq!(&out, b"hello");

        // Feeding more than the budget fails with AllocError.
        let huge = alloc::vec![0u8; 128 << 10];
        assert!(source.feed(&env, 0, &huge).is_err());

        // Switching to a new range drops the previous buffer.
        let used_with = env.used();
        assert!(!source.ready(&env, &[ByteRange { offset: 50, len: 4 }]));
        assert!(env.used() < used_with);
        source.done();
    }
}
