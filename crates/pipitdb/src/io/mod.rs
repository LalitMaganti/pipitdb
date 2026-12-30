//! TODO(#1087)

#[cfg(feature = "file")]
pub mod file;
#[cfg(feature = "http")]
pub mod http;
#[cfg(feature = "http")]
mod read_ahead;

use pipit_kernel::bytes::{ByteRange, NeedBytes};
use pipit_kernel::env::Env;

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadError;

/// TODO(#1087)
#[derive(Clone, Copy)]
pub struct Plan<'p> {
    /// TODO(#1087)
    pub ranges: &'p [ByteRange],
    /// TODO(#1087)
    pub now: usize,
    /// TODO(#1087)
    pub before: u64,
}

/// TODO(#1087)
pub trait Source {
    /// TODO(#1087)
    fn len(&self) -> u64;

    /// TODO(#1087)
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// TODO(#1087)
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError>;

    /// TODO(#1087)
    fn plan(&self, env: &Env, plan: Plan<'_>) {
        let _ = (env, plan);
    }

    /// TODO(#1087)
    fn done(&self) {}

    /// TODO(#1087)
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
