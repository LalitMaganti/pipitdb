//! `ReadAhead`: what of a reader's plan to read ahead, for a source where
//! each read waits a round trip, such as a file in object storage.

use core::cell::Cell;

use pipit_kernel::buffer::Buffer;
use pipit_kernel::bytes::{ByteRange, Plan, ReadError};
use pipit_kernel::containers::{SMALL_VEC_MAX, SmallVec};
use pipit_kernel::env::Env;
use pipit_kernel::{at, at_mut};

/// `ReadAhead` reads at least this many bytes more than a reader waits on.
const AHEAD_MIN_BYTES: u64 = 64 << 10;
/// It reads at most an eighth of the budget left, within these.
const WINDOW_MIN_BYTES: u64 = 256 << 10;
const WINDOW_MAX_BYTES: u64 = 64 << 20;
/// Ranges this close or closer it reads as one.
const GAP_BYTES: u64 = 64 << 10;

/// Reads ahead what of a reader's plan suits a source where each read waits
/// a round trip, and fills reads from it: for such a source's `plan`, `read`
/// and `done`. It reads what the reader waits on, then twice as many bytes as
/// it read in a row before, so a scan that goes on takes few reads, and one
/// that stops early reads at most twice what it used. A read of a planned
/// range that wasn't read ahead reads ahead the rest of the range likewise.
///
/// It reads at most an eighth of the budget left, which the ranges waited on
/// share if they don't all fit. Ranges close together are read as one, with
/// `fetch`, into one buffer from the plan's `Env`. Short of memory, it reads
/// nothing, and the source reads on demand.
#[derive(Default)]
pub struct ReadAhead(Cell<Option<Ahead>>);

/// Fills its buffer with each range's bytes in turn.
pub trait Fetch: Fn(&[ByteRange], &mut [u8]) -> Result<(), ReadError> {}

impl<F: Fn(&[ByteRange], &mut [u8]) -> Result<(), ReadError>> Fetch for F {}

/// The last plan, and what was read ahead of it.
struct Ahead {
    /// The plan's ranges.
    ranges: SmallVec<ByteRange>,
    /// What was read ahead, each from where a range or a read starts.
    windows: SmallVec<Window>,
}

/// `len` bytes read ahead from `at` in the source, which start at `from` in
/// `bytes`.
#[derive(Clone)]
struct Window {
    bytes: Buffer,
    from: usize,
    at: u64,
    len: u64,
}

impl ReadAhead {
    /// For `ByteSource::plan`: reads ahead what of `plan` suits, keeping what
    /// was read ahead of the last plan that this one reads too.
    pub fn plan(&self, env: &Env, plan: Plan<'_>, fetch: impl Fetch) {
        let last = self.0.take();
        let (Ok(ranges), Ok(windows)) =
            (SmallVec::new(env, SMALL_VEC_MAX), SmallVec::new(env, SMALL_VEC_MAX))
        else {
            return;
        };
        let mut ahead = Ahead { ranges, windows };
        if ahead.ranges.extend_from_slice(plan.ranges).is_err() {
            return;
        }
        for window in last.iter().flat_map(|last| last.windows.iter()) {
            let read =
                plan.ranges.iter().any(|r| r.offset < window.end() && window.at < range_end(r));
            if read && ahead.windows.push(window.clone()).is_err() {
                return;
            }
        }
        drop(last);
        // A read of what this failed to read ahead says why.
        let _ = read_ahead(env, &mut ahead.windows, plan, &fetch);
        self.0.set(Some(ahead));
    }

    /// For `ByteSource::read`: fills `into` with the bytes from `offset` if
    /// they were read ahead, or are planned and can be now, and says whether
    /// it did. If not, the source reads them itself.
    pub fn read(&self, offset: u64, into: &mut [u8], fetch: impl Fetch) -> Result<bool, ReadError> {
        let Some(mut ahead) = self.0.take() else { return Ok(false) };
        let read = ahead.read(offset, into, &fetch);
        self.0.set(Some(ahead));
        read
    }

    /// For `ByteSource::done`: frees what was read ahead.
    pub fn done(&self) {
        self.0.set(None);
    }
}

impl Ahead {
    fn read(
        &mut self,
        offset: u64,
        into: &mut [u8],
        fetch: &impl Fetch,
    ) -> Result<bool, ReadError> {
        let end = offset.checked_add(into.len() as u64).ok_or(ReadError)?;
        if !self.copy(offset, into)? {
            let planned = self.ranges.iter().find(|r| r.offset <= offset && offset < range_end(r));
            let Some(&range) = planned else { return Ok(false) };
            // What was read ahead of the range up to here is passed.
            self.windows.retain(|w| !(range.offset <= w.at && w.at <= offset));
            let ranges = [
                ByteRange { offset, len: end - offset },
                ByteRange { offset: end, len: range_end(&range).saturating_sub(end) },
            ];
            let plan = Plan { ranges: &ranges, now: 1, before: offset - range.offset };
            read_ahead(self.ranges.env(), &mut self.windows, plan, fetch)?;
            return self.copy(offset, into);
        }
        Ok(true)
    }

    /// Fills `into` with the bytes from `offset`, if windows that follow on
    /// from each other hold them all.
    fn copy(&self, offset: u64, into: &mut [u8]) -> Result<bool, ReadError> {
        let mut done = 0;
        while done < into.len() {
            let at = offset + done as u64;
            let Some(w) = self.windows.iter().find(|w| w.at <= at && at < w.end()) else {
                return Ok(false);
            };
            let skip = usize::try_from(at - w.at).map_err(|_| ReadError)?;
            let len = usize::try_from(w.end() - at).map_err(|_| ReadError)?.min(into.len() - done);
            let from = w.from + skip;
            let to = at_mut!(into, done..done + len);
            to.copy_from_slice(at!(w.bytes.as_slice::<u8>(), from..from + len));
            done += len;
        }
        Ok(true)
    }
}

impl Window {
    fn end(&self) -> u64 {
        self.at + self.len
    }
}

/// Where `range` ends.
fn range_end(range: &ByteRange) -> u64 {
    range.offset + range.len
}

/// Reads ahead what of `plan` suits into `windows`, skipping what they hold.
fn read_ahead(
    env: &Env,
    windows: &mut SmallVec<Window>,
    plan: Plan<'_>,
    fetch: &impl Fetch,
) -> Result<(), ReadError> {
    // What's held counts towards the most, as left and held.
    let held = held_bytes(windows);
    let most = ((env.left() as u64 + held) / 8).clamp(WINDOW_MIN_BYTES, WINDOW_MAX_BYTES);
    let most = most.saturating_sub(held);
    let Ok(mut taken) = SmallVec::new(env, SMALL_VEC_MAX) else { return Ok(()) };
    // Where what's held from the start of `range` ends, in windows that
    // follow on from each other.
    let held = |range: &ByteRange| {
        let mut from = range.offset;
        while let Some(w) = windows.iter().find(|w| w.at <= from && from < w.end()) {
            from = w.end();
        }
        from.min(range_end(range))
    };
    let (now, later) = plan.ranges.split_at(plan.now.min(plan.ranges.len()));
    for range in now {
        let from = held(range);
        if from < range_end(range)
            && taken.push(ByteRange { offset: from, len: range_end(range) - from }).is_err()
        {
            return Ok(());
        }
    }
    // Reading waits a round trip: only worth it when the reader would wait.
    if taken.is_empty() {
        return Ok(());
    }
    let mut total = taken.iter().map(|range| range.len).sum::<u64>();
    if total > most {
        // One range alone the reader reads whole anyway.
        if taken.len() < 2 {
            return Ok(());
        }
        let share = most / taken.len() as u64;
        for range in taken.iter_mut() {
            range.len = range.len.min(share);
        }
        total = taken.iter().map(|range| range.len).sum();
    }
    let mut left = (2 * plan.before).max(AHEAD_MIN_BYTES).min(most.saturating_sub(total));
    for range in later {
        // What's held was read ahead already.
        let from = held(range);
        left = left.saturating_sub(from - range.offset);
        if left == 0 {
            break;
        }
        let len = (range_end(range) - from).min(left);
        if len > 0 && taken.push(ByteRange { offset: from, len }).is_err() {
            return Ok(());
        }
        left -= len;
    }
    read_windows(env, windows, &taken, fetch)
}

/// The bytes of the buffers `windows` hold.
fn held_bytes(windows: &[Window]) -> u64 {
    let mut held = 0;
    for (i, w) in windows.iter().enumerate() {
        let shared = at!(windows, ..i).iter().any(|v| v.bytes.as_ptr::<u8>() == w.bytes.as_ptr());
        if !shared {
            held += w.bytes.size_bytes() as u64;
        }
    }
    held
}

/// Reads `taken` into `windows`, with ranges close together read as one.
fn read_windows(
    env: &Env,
    windows: &mut SmallVec<Window>,
    taken: &[ByteRange],
    fetch: &impl Fetch,
) -> Result<(), ReadError> {
    let (Ok(mut sorted), Ok(mut merged)) =
        (SmallVec::new(env, SMALL_VEC_MAX), SmallVec::<ByteRange>::new(env, SMALL_VEC_MAX))
    else {
        return Ok(());
    };
    if sorted.extend_from_slice(taken).is_err() {
        return Ok(());
    }
    sorted.sort_unstable_by_key(|range: &ByteRange| range.offset);
    for &range in sorted.iter() {
        if let Some(last) = merged.last_mut()
            && range.offset <= range_end(last) + GAP_BYTES
        {
            last.len = last.len.max(range_end(&range) - last.offset);
        } else if merged.push(range).is_err() {
            return Ok(());
        }
    }
    let size = merged.iter().map(|range| range.len).sum::<u64>();
    let Ok(Ok(mut bytes)) = usize::try_from(size).map(|size| Buffer::allocate(env, size)) else {
        return Ok(());
    };
    fetch(&merged, bytes.as_mut_slice::<u8>())?;
    for range in taken {
        // The merged range holding it, and where that starts in `bytes`: its
        // window holds the rest of it too.
        let mut from = 0;
        for m in merged.iter() {
            if m.offset <= range.offset && range.offset < range_end(m) {
                let skip =
                    usize::try_from(from + range.offset - m.offset).map_err(|_| ReadError)?;
                let window = Window {
                    bytes: bytes.clone(),
                    from: skip,
                    at: range.offset,
                    len: range_end(m) - range.offset,
                };
                if windows.push(window).is_err() {
                    return Ok(());
                }
                break;
            }
            from += m.len;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pipit_testing::ExpectReady;

    #[test]
    fn reads_ahead_close_ranges_as_one_and_as_much_as_was_read() {
        extern crate std;
        use std::cell::RefCell;
        use std::vec::Vec;

        use pipit_kernel::allocator::Heap;
        use pipit_kernel::bytes::ByteSource;
        use pipit_kernel::env::Memory;

        let env = Env::new(Memory::new(Heap, 64 << 20)).unwrap();
        let data: Vec<u8> = (0..1 << 20).map(|i: u32| i.to_le_bytes()[1]).collect();
        let reads = RefCell::new(Vec::new());
        let fetch = |ranges: &[ByteRange], mut into: &mut [u8]| {
            for range in ranges {
                reads.borrow_mut().push(*range);
                let (to, rest) = into.split_at_mut(usize::try_from(range.len).unwrap());
                (&data[..]).read(range.offset, to).expect_ready()?;
                into = rest;
            }
            Ok(())
        };
        let ahead = ReadAhead::default();
        let range = |offset, len| ByteRange { offset, len };
        let read = |offset: u64, len: usize| {
            let mut into = std::vec![0; len];
            let read = ahead.read(offset, &mut into, fetch).unwrap();
            let at = usize::try_from(offset).unwrap();
            read.then(|| assert_eq!(into, data[at..at + len]))
        };
        let used = env.used();
        // What's waited on, and what follows within 64 KB, in two reads.
        let wanted = [range(0, 100), range(200, 100), range(500_000, 100), range(600_000, 1)];
        ahead.plan(&env, Plan { ranges: &wanted, now: 1, before: 0 }, fetch);
        assert_eq!(reads.take(), [range(0, 300), range(500_000, 100), range(600_000, 1)]);
        assert!([read(0, 100), read(200, 100), read(500_000, 100)].iter().all(Option::is_some));
        assert_eq!(read(100_000, 1), None);
        assert!(reads.take().is_empty());
        // Twice as much as was read before, and a read past it reads ahead
        // the rest of its range likewise.
        let rest = [range(400, 10), range(410, 900_000)];
        ahead.plan(&env, Plan { ranges: &rest, now: 1, before: 100_000 }, fetch);
        assert_eq!(reads.take(), [range(400, 200_010)]);
        assert!(read(410, 200_000).is_some() && read(200_410, 100).is_some());
        assert_eq!(reads.take(), [range(200_410, 400_100)]);
        // Nothing is read ahead while what's waited on is held, and what's
        // held of a range isn't read again.
        let left = [range(200_510, 100), range(200_610, 699_800)];
        ahead.plan(&env, Plan { ranges: &left, now: 1, before: 0 }, fetch);
        assert!(reads.take().is_empty());
        let left = [range(600_510, 100), range(600_610, 299_800)];
        ahead.plan(&env, Plan { ranges: &left, now: 1, before: 0 }, fetch);
        assert_eq!(reads.take(), [range(600_510, 65_636)]);
        ahead.done();
        assert_eq!(env.used(), used);
    }
}
