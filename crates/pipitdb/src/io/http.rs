//! `HttpSource`: a file read over HTTP(S) with range requests. It reads
//! ahead as `ReadAhead` does, in parts a `Transport` fetches. How requests
//! are sent, and how many at once, is the transport's business: on threads,
//! with a host's own concurrency such as `fetch` on Wasm, or one after
//! another where there's neither.

#[cfg(all(feature = "https", not(target_family = "wasm")))]
mod client;

#[cfg(all(feature = "https", not(target_family = "wasm")))]
pub use self::client::Ureq;

use std::io;
use std::string::{String, ToString};
use std::sync::Arc;
#[cfg(all(feature = "https", not(target_family = "wasm")))]
use std::sync::Mutex;
#[cfg(all(feature = "https", not(target_family = "wasm")))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::vec::Vec;

use pipit_kernel::bytes::ByteRange;
use pipit_kernel::env::Env;

use super::read_ahead::ReadAhead;
use super::{Plan, ReadError, Source};

/// Ranges read ahead are fetched in parts of at most this many bytes.
pub const PART_BYTES: usize = 8 << 20;

/// `into.len()` bytes of a URL, from `offset`.
pub struct Part<'a> {
    pub offset: u64,
    pub into: &'a mut [u8],
}

/// Sends requests for a URL's bytes, from any thread.
pub trait Transport: Send + Sync {
    /// How many bytes `url` has.
    fn len(&self, url: &str) -> io::Result<u64>;

    /// Fills `into` with `url`'s bytes from `offset`.
    fn get(&self, url: &str, offset: u64, into: &mut [u8]) -> io::Result<()>;

    /// Fills each of `parts` with `url`'s bytes, as many at once as the
    /// transport can: one after another unless it says otherwise, such as
    /// with `get_on_threads`.
    fn get_parts(&self, url: &str, parts: &mut [Part<'_>]) -> io::Result<()> {
        parts.iter_mut().try_for_each(|part| self.get(url, part.offset, part.into))
    }
}

/// Fills `parts` with `transport`'s `get`, on this thread and up to
/// `threads - 1` more, started for this call: a `get_parts` for hosts with
/// threads. If threads can't be started, this thread fetches every part.
#[cfg(all(feature = "https", not(target_family = "wasm")))]
pub(crate) fn get_on_threads<T: Transport + ?Sized>(
    transport: &T,
    url: &str,
    parts: &mut [Part<'_>],
    threads: usize,
) -> io::Result<()> {
    let started = threads.min(parts.len()).saturating_sub(1);
    let parts = Mutex::new(parts.iter_mut());
    let failed = AtomicBool::new(false);
    let fetch = || -> io::Result<()> {
        while !failed.load(Ordering::Relaxed) {
            let next = parts.lock().map_err(|_| io::Error::other("a fetch panicked"))?.next();
            let Some(part) = next else { return Ok(()) };
            if let Err(error) = transport.get(url, part.offset, part.into) {
                failed.store(true, Ordering::Relaxed);
                return Err(error);
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (0..started)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, fetch).ok())
            .collect();
        let mut result = fetch();
        for other in others {
            let other = other.join().unwrap_or_else(|_| Err(io::Error::other("a fetch panicked")));
            result = result.and(other);
        }
        result
    })
}

/// A file at a URL, how to ask for its bytes, and what was read ahead.
pub struct HttpSource {
    transport: Arc<dyn Transport>,
    url: String,
    len: u64,
    ahead: ReadAhead,
}

impl HttpSource {
    /// The file at `url`, sent for with `transport`.
    pub fn open(transport: Arc<dyn Transport>, url: &str) -> io::Result<HttpSource> {
        let len = transport.len(url)?;
        Ok(HttpSource { transport, url: url.to_string(), len, ahead: ReadAhead::default() })
    }

    /// Fills `into` with each of `ranges`' bytes, one after another, in parts
    /// the transport fetches.
    fn read_ranges(&self, ranges: &[ByteRange], into: &mut [u8]) -> Result<(), ReadError> {
        let mut parts = Vec::new();
        let mut rest = into;
        for range in ranges {
            let len = usize::try_from(range.len).map_err(|_| ReadError)?;
            let (mut bytes, after) = rest.split_at_mut_checked(len).ok_or(ReadError)?;
            rest = after;
            let mut offset = range.offset;
            while !bytes.is_empty() {
                let (into, after) = bytes.split_at_mut(bytes.len().min(PART_BYTES));
                bytes = after;
                parts.push(Part { offset, into });
                offset += PART_BYTES as u64;
            }
        }
        self.transport.get_parts(&self.url, &mut parts).map_err(|_| ReadError)
    }
}

impl Source for HttpSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ReadError> {
        let fits = offset.checked_add(into.len() as u64).is_some_and(|end| end <= self.len);
        if !fits {
            return Err(ReadError);
        }
        if into.is_empty() || self.ahead.read(offset, into, |r, i| self.read_ranges(r, i))? {
            return Ok(());
        }
        self.transport.get(&self.url, offset, into).map_err(|_| ReadError)
    }

    fn plan(&self, env: &Env, plan: Plan<'_>) {
        self.ahead.plan(env, plan, |ranges, into| self.read_ranges(ranges, into));
    }

    fn done(&self) {
        self.ahead.done();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::vec;

    use super::*;

    /// A file in memory, counting the requests for it, fetched on as many
    /// threads as it says.
    #[cfg_attr(not(all(feature = "https", not(target_family = "wasm"))), allow(dead_code))]
    struct Memory(Vec<u8>, Mutex<usize>, usize);

    impl Transport for Memory {
        fn len(&self, _: &str) -> io::Result<u64> {
            Ok(self.0.len() as u64)
        }

        fn get(&self, _: &str, offset: u64, into: &mut [u8]) -> io::Result<()> {
            *self.1.lock().unwrap() += 1;
            let start = usize::try_from(offset).unwrap();
            into.copy_from_slice(&self.0[start..start + into.len()]);
            Ok(())
        }

        #[cfg(all(feature = "https", not(target_family = "wasm")))]
        fn get_parts(&self, url: &str, parts: &mut [Part<'_>]) -> io::Result<()> {
            get_on_threads(self, url, parts, self.2)
        }
    }

    #[test]
    fn reads_ranges_in_parts() {
        for threads in [1, 4] {
            reads_ranges_in_parts_on(threads);
        }
    }

    fn reads_ranges_in_parts_on(threads: usize) {
        let bytes: Vec<u8> = (0..3 * PART_BYTES).map(|i| u8::try_from(i % 251).unwrap()).collect();
        let memory = Arc::new(Memory(bytes.clone(), Mutex::new(0), threads));
        let source = HttpSource::open(memory.clone(), "http://host/file").unwrap();
        assert_eq!(source.len(), bytes.len() as u64);
        let ranges =
            [ByteRange { offset: 1, len: 2 * PART_BYTES as u64 }, ByteRange { offset: 5, len: 3 }];
        let mut into = vec![0; 2 * PART_BYTES + 3];
        source.read_ranges(&ranges, &mut into).unwrap();
        assert_eq!(into[..2 * PART_BYTES], bytes[1..=2 * PART_BYTES]);
        assert_eq!(into[2 * PART_BYTES..], bytes[5..8]);
        assert_eq!(*memory.1.lock().unwrap(), 3);
        assert_eq!(source.read(3 * PART_BYTES as u64, &mut [0]), Err(ReadError));
    }

    #[test]
    fn reads_what_it_read_ahead_without_asking_again() {
        let env = pipit_testing::env();
        let bytes: Vec<u8> = (0..1 << 20).map(|i| u8::try_from(i % 251).unwrap()).collect();
        let memory = Arc::new(Memory(bytes.clone(), Mutex::new(0), 1));
        let source = HttpSource::open(memory.clone(), "http://host/file").unwrap();
        let ranges = [ByteRange { offset: 0, len: 100 }, ByteRange { offset: 200, len: 100 }];
        let used = env.used();
        source.plan(env, Plan { ranges: &ranges, now: 1, before: 0 });
        let mut into = [0; 100];
        for range in ranges {
            source.read(range.offset, &mut into).unwrap();
            assert_eq!(into[..], bytes[usize::try_from(range.offset).unwrap()..][..100]);
        }
        assert_eq!(*memory.1.lock().unwrap(), 1);
        source.read(1000, &mut into).unwrap();
        assert_eq!(*memory.1.lock().unwrap(), 2);
        source.done();
        assert_eq!(env.used(), used);
    }
}
