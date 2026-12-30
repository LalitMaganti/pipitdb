//! Blocking I/O sources and read-ahead for driving pipitdb's sans-I/O
//! [`NeedBytes`](pipit_kernel::bytes::NeedBytes) requests from local files or
//! HTTP(S). Without features this is `no_std`; `file` and `http` use `std`.

#[cfg(feature = "file")]
pub(crate) mod file;
#[cfg(feature = "http")]
pub(crate) mod http;
#[cfg(feature = "http")]
mod read_ahead;

#[cfg(feature = "file")]
pub use file::FileSource;
#[cfg(all(feature = "https", not(target_family = "wasm")))]
pub use http::Ureq;
#[cfg(feature = "http")]
pub use http::{HttpSource, Part, Transport};

use pipit_kernel::bytes::{ByteRange, NeedBytes};
use pipit_kernel::env::Env;

/// A blocking byte read failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadError;

/// What a reader will read next, used for read-ahead.
#[derive(Clone, Copy)]
pub struct Plan<'p> {
    /// The ranges, in the order it reads them.
    pub ranges: &'p [ByteRange],
    /// How many of the first ranges it waits on now.
    pub now: usize,
    /// How many bytes it read in a row before them.
    pub before: u64,
}

/// A blocking source of byte ranges used by synchronous drivers to fulfill
/// [`NeedBytes`] requests.
pub trait Source {
    /// How many bytes there are.
    fn len(&self) -> u64;

    /// Whether the source has zero bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills `into` with the bytes from `offset`, or fails if there aren't
    /// that many.
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError>;

    /// Hears what a reader will read next so a remote source can prefetch into
    /// `env`. Local sources ignore this.
    fn plan(&self, env: &Env, plan: Plan<'_>) {
        let _ = (env, plan);
    }

    /// Frees any prefetched buffers held in `env`.
    fn done(&self) {}

    /// Fulfills a sans-I/O [`NeedBytes`] request (forwarding its prefetch plan
    /// if present).
    fn fill(&self, env: &Env, req: &mut NeedBytes<'_>) -> Result<(), ReadError> {
        let plan = req.plan();
        if !plan.is_empty() {
            self.plan(env, Plan { ranges: plan, now: 1, before: 0 });
        }
        self.read(req.offset(), req.dst())
    }
}

impl Source for &[u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
        let start = usize::try_from(offset).map_err(|_| ReadError)?;
        let end = start.checked_add(into.len()).ok_or(ReadError)?;
        into.copy_from_slice(self.get(start..end).ok_or(ReadError)?);
        Ok(())
    }
}
