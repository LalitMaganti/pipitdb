//! `PendingSource`: a file in memory whose reads pend, as reads of a source
//! the host feeds do, so tests and fuzzers can check runs go on where they
//! stopped.

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use pipit_kernel::bytes::{ByteRange, ByteSource, Plan, ReadError};
use pipit_kernel::env::Env;
use pipit_kernel::ready::{Ready, Wait};

/// A file in memory whose reads of bytes not fed yet pend, noting them as
/// wanted; `feed` then makes every wanted byte readable until `done` frees
/// them, as a source the host feeds does. At random,
/// any read pends too, fed or not. A clone is the same file.
#[derive(Clone)]
pub struct PendingSource(Rc<Pending>);

struct Pending {
    /// The file's bytes.
    bytes: Vec<u8>,
    /// What's fed, sorted, with no two ranges touching.
    fed: RefCell<Vec<ByteRange>>,
    /// What reads and plans wanted since the last `feed`.
    wanted: RefCell<Vec<ByteRange>>,
    /// Out of 256, how likely any read is to pend, and a plan to want what
    /// it waits on.
    chance: u32,
    /// The state of a xorshift, for `chance`.
    seed: Cell<u64>,
    /// How many reads pended, in all.
    pends: Cell<u64>,
    /// Whether a read pended since the last `feed`.
    pended: Cell<bool>,
}

impl PendingSource {
    /// `bytes`, whose reads pend once for each range not fed yet.
    pub fn once(bytes: &[u8]) -> PendingSource {
        PendingSource::random(bytes, 0, 0)
    }

    /// As `once`, but any read pends with a chance of `chance` in 256,
    /// seeded with `seed`, and a plan wants what it waits on only half the
    /// time, so pends land between a batch's columns too.
    pub fn random(bytes: &[u8], seed: u64, chance: u32) -> PendingSource {
        PendingSource(Rc::new(Pending {
            bytes: bytes.to_vec(),
            fed: RefCell::new(Vec::new()),
            wanted: RefCell::new(Vec::new()),
            chance,
            seed: Cell::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1),
            pends: Cell::new(0),
            pended: Cell::new(false),
        }))
    }

    /// Feeds what's wanted, and says whether a read pended since the last
    /// feed: if none did, feeding can't help a run that pends.
    pub fn feed(&self) -> bool {
        let wanted = self.0.wanted.take();
        let mut fed = self.0.fed.borrow_mut();
        fed.extend(wanted);
        fed.sort_unstable_by_key(|range| range.offset);
        let mut merged: Vec<ByteRange> = Vec::with_capacity(fed.len());
        for &range in fed.iter() {
            match merged.last_mut() {
                Some(last) if range.offset <= last.offset + last.len => {
                    last.len = last.len.max(range.offset + range.len - last.offset);
                }
                _ => merged.push(range),
            }
        }
        *fed = merged;
        self.0.pended.replace(false)
    }

    /// How many reads have pended.
    pub fn pends(&self) -> u64 {
        self.0.pends.get()
    }

    /// Whether to pend now, at random.
    fn roll(&self) -> bool {
        ((self.next_random() >> 56) as u32) < self.0.chance
    }

    /// The xorshift's next number.
    fn next_random(&self) -> u64 {
        let mut x = self.0.seed.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0.seed.set(x);
        x
    }

    fn pend(&self) -> Ready<()> {
        self.0.pends.set(self.0.pends.get() + 1);
        self.0.pended.set(true);
        Ready::Later(Wait)
    }
}

impl ByteSource for PendingSource {
    fn len(&self) -> u64 {
        self.0.bytes.len() as u64
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<Ready<()>, ReadError> {
        let len = into.len() as u64;
        if self.roll() {
            return Ok(self.pend());
        }
        let fed = self
            .0
            .fed
            .borrow()
            .iter()
            .any(|r| r.offset <= offset && offset + len <= r.offset + r.len);
        if !fed {
            self.0.wanted.borrow_mut().push(ByteRange { offset, len });
            return Ok(self.pend());
        }
        self.0.bytes.as_slice().read(offset, into)
    }

    fn plan(&self, _: &Env, plan: Plan<'_>) {
        if self.0.chance > 0 && self.next_random() & 1 == 0 {
            return;
        }
        let now = &plan.ranges[..plan.now.min(plan.ranges.len())];
        self.0.wanted.borrow_mut().extend_from_slice(now);
    }

    fn done(&self) {
        self.0.fed.borrow_mut().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pends_once_for_each_range_until_fed() {
        let source = PendingSource::once(b"pipitdb");
        let mut into = [0; 3];
        assert_eq!(source.read(2, &mut into), Ok(Ready::Later(Wait)));
        assert!(source.feed());
        assert_eq!(source.read(2, &mut into), Ok(Ready::Now(())));
        assert_eq!(&into, b"pit");
        assert!(!source.feed());
        assert_eq!(source.read(4, &mut into), Ok(Ready::Later(Wait)));
        assert_eq!(source.pends(), 2);
    }
}
