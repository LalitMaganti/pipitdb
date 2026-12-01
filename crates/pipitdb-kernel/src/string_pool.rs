//! `StringPool`: interns strings, handing out compact ids that give each one
//! back in O(1), ported from Perfetto's.

use crate::allocator::AllocError;
use crate::buffer::{HEADER_BYTES, Unwritten};
use crate::containers::{Array, SmallVec};
use crate::env::{Env, MemoryKind};
use crate::flat_hash_map::{FlatHashMap, Key, prefetch};
use crate::murmur_hash;
use crate::row_batch::BATCH_ROWS_MAX;

/// How many bits of an id say where in its block its string is.
const BLOCK_OFFSET_BITS: u32 = 21;

/// How many bits of an id say which block its string is in: the rest of 31.
const BLOCK_INDEX_BITS: u32 = 31 - BLOCK_OFFSET_BITS;

const LARGE_STRING_FLAG_MASK: u32 = 1 << 31;
const BLOCK_OFFSET_MASK: u32 = (1 << BLOCK_OFFSET_BITS) - 1;
const BLOCK_INDEX_MASK: u32 = !LARGE_STRING_FLAG_MASK & !BLOCK_OFFSET_MASK;

/// The most a block's allocation takes, its buffer's header and its
/// strings: 2 MB, so on Linux it's aligned to a huge page, which holds it.
const BLOCK_BYTES: usize = BLOCK_OFFSET_MASK as usize + 1;

/// What the first block's allocation takes. Each next one takes twice the
/// last's, up to `BLOCK_BYTES`, so a pool of a few strings costs a few KB
/// of the budget, not 2 MB.
const FIRST_BLOCK_BYTES: usize = 4096;

/// Fewer in tests, so they can fill every block.
const BLOCKS_MAX: usize = if cfg!(test) { 8 } else { 1 << BLOCK_INDEX_BITS };

/// Strings this long or longer aren't put in a block, but stored apart.
const LARGE_STRING_BYTES_MIN: usize = BLOCK_BYTES / 4;

/// The bytes a string in a block takes besides its own: its size, and a nul
/// after it.
const METADATA_BYTES: usize = 5;

/// The most slots an index has while it's taken to fit in cache: 512 KB of
/// them, as a core's L2.
pub(crate) const CACHED_SLOTS: usize = 1 << 15;

/// The number of the null string, which has none.
pub const NO_NUMBER: u32 = u32::MAX;

/// How many strings a batch is interned in at a time: each step's loads
/// are started for all of them before the next step waits for any.
const CHUNK_ROWS: usize = 512;

/// How many slots the index starts with.
const INDEX_CAPACITY: usize = 4096;

/// A string's id. If its top bit is set, the rest are an index into the
/// large strings. Otherwise the next 9 bits are the index of the block it's
/// in, and the last 22 bits where in the block it starts:
///
/// ```text
/// [31] [30:22] [21:0]
///  |      |       +---- offset in block (or LSB of large string index).
///  |      +------------ block index (or MSB of large string index).
///  +------------------- 1: large string, 0: string in a block.
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Id(u32);

impl Id {
    /// The null string's id.
    pub const NULL: Id = Id(0);

    #[inline]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn is_large_string(self) -> bool {
        self.0 & LARGE_STRING_FLAG_MASK != 0
    }

    #[inline]
    pub fn block_offset(self) -> u32 {
        self.0 & BLOCK_OFFSET_MASK
    }

    #[inline]
    pub fn block_index(self) -> u32 {
        (self.0 & BLOCK_INDEX_MASK) >> BLOCK_OFFSET_BITS
    }

    #[inline]
    pub fn large_string_index(self) -> u32 {
        check!(self.is_large_string());
        self.0 & !LARGE_STRING_FLAG_MASK
    }

    #[inline]
    pub fn raw_id(self) -> u32 {
        self.0
    }

    #[inline]
    pub fn raw(raw: u32) -> Id {
        Id(raw)
    }

    fn large_string(index: usize) -> Id {
        let index = u32::try_from(index).unwrap_or(u32::MAX);
        check!(index & LARGE_STRING_FLAG_MASK == 0);
        Id(LARGE_STRING_FLAG_MASK | index)
    }

    #[inline]
    fn block_string(index: usize, offset: u32) -> Id {
        #[expect(clippy::cast_possible_truncation, reason = "below `BLOCKS_MAX`")]
        let index = index as u32;
        Id(!LARGE_STRING_FLAG_MASK & (index << BLOCK_OFFSET_BITS | offset & BLOCK_OFFSET_MASK))
    }
}

pub struct StringPool {
    /// Where the strings are.
    store: Store,
    /// Each string's id and number, found by its hash and then its bytes.
    string_index: FlatHashMap<Interned, ()>,
}

/// Where a pool's strings are, apart from its index, so a string can be
/// stored while its slot in the index is held.
struct Store {
    /// The blocks, each twice as big as the one before up to `BLOCK_BYTES`.
    /// Only what's written of each is read, so an id from another pool can't
    /// reach bytes never written.
    blocks: SmallVec<Unwritten<u8>>,
    /// Each string too large for a block, with a nul after it.
    large_strings: SmallVec<Array<u8>>,
}

/// A string's hash, which the index takes as already hashed, its id, and
/// its number: strings are numbered from 0 in the order first interned. The
/// number fits in what would be padding.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Interned {
    hash: u64,
    id: Id,
    number: u32,
}

impl Key for Interned {
    #[inline]
    fn hash(&self) -> u64 {
        self.hash
    }
}

impl StringPool {
    /// A pool holding only the null string. `env` must outlive it.
    pub fn new(env: &Env) -> Result<StringPool, AllocError> {
        let mut store = Store {
            blocks: SmallVec::new(env, BLOCKS_MAX)?,
            large_strings: SmallVec::new(env, 1 << 31)?,
        };
        store.add_block(env, 0)?;
        // The null string's slot, so no string's id is 0.
        store.insert_in_current_block(&[]);
        Ok(StringPool { store, string_index: FlatHashMap::new(env, INDEX_CAPACITY)? })
    }

    /// Interns `str` and returns its id: the same each time it's interned.
    /// After an error, the pool mustn't be used again.
    #[inline]
    pub fn intern_string(&mut self, env: &Env, str: Option<&[u8]>) -> Result<Id, AllocError> {
        let Some(str) = str else { return Ok(Id::NULL) };
        Ok(self.intern_numbered(env, str)?.0)
    }

    /// As `intern_string`, also returning the string's number: strings are
    /// numbered from 0 in the order first interned.
    #[inline]
    pub fn intern_numbered(&mut self, env: &Env, str: &[u8]) -> Result<(Id, u32), AllocError> {
        self.intern_hashed(env, str, murmur_hash::bytes(str))
    }

    /// Interns `count` strings, `string(i)` for each, giving each one's id
    /// and number to `out(i, id, number)`, the number `NO_NUMBER` for null: as `intern_string` for each, but a batch at a time, so
    /// the memory each needs is loaded for all of them at once rather than
    /// waited for one by one.
    pub fn intern_strings<'s>(
        &mut self,
        env: &Env,
        count: usize,
        string: impl Fn(usize) -> Option<&'s [u8]>,
        mut out: impl FnMut(usize, Id, u32),
    ) -> Result<(), AllocError> {
        check!(count <= BATCH_ROWS_MAX as usize);
        // While the index fits in cache, there's no wait to hide.
        if self.string_index.capacity() <= CACHED_SLOTS {
            for i in 0..count {
                let (id, number) = match string(i) {
                    Some(str) => self.intern_numbered(env, str)?,
                    None => (Id::NULL, NO_NUMBER),
                };
                out(i, id, number);
            }
            return Ok(());
        }
        for first in (0..count).step_by(CHUNK_ROWS) {
            let rows = CHUNK_ROWS.min(count - first);
            self.intern_chunk(env, first, rows, &string, &mut out)?;
        }
        Ok(())
    }

    /// As `intern_strings`, for the `rows` strings from `first`: their
    /// slots are loaded, then the strings they hold, then they're compared.
    fn intern_chunk<'s>(
        &mut self,
        env: &Env,
        first: usize,
        rows: usize,
        string: &impl Fn(usize) -> Option<&'s [u8]>,
        out: &mut impl FnMut(usize, Id, u32),
    ) -> Result<(), AllocError> {
        let mut strs: [Option<&[u8]>; CHUNK_ROWS] = [None; CHUNK_ROWS];
        let mut hashes = [0_u64; CHUNK_ROWS];
        let mut found = [(Id::NULL, NO_NUMBER); CHUNK_ROWS];
        let strs = at_mut!(strs, ..rows);
        for (i, (str, hash)) in strs.iter_mut().zip(&mut hashes).enumerate() {
            *str = string(first + i);
            if let Some(str) = str {
                *hash = murmur_hash::bytes(str);
                self.string_index.prefetch(*hash);
            }
        }
        for ((str, &hash), found) in strs.iter().zip(&hashes).zip(&mut found) {
            if str.is_some() {
                let held = self.string_index.find_key_by(hash, |held| held.hash == hash);
                *found = held.map_or((Id::NULL, NO_NUMBER), |held| (held.id, held.number));
                self.store.prefetch(found.0);
            }
        }
        for (i, ((str, &hash), &found)) in strs.iter().zip(&hashes).zip(&found).enumerate() {
            let (id, number) = match *str {
                None => (Id::NULL, NO_NUMBER),
                Some(str) if !found.0.is_null() && self.store.equals(found.0, str) => found,
                Some(str) => self.intern_hashed(env, str, hash)?,
            };
            out(first + i, id, number);
        }
        Ok(())
    }

    /// As `intern_numbered`, for `str`, hashed as `hash`.
    #[inline]
    fn intern_hashed(&mut self, env: &Env, str: &[u8], hash: u64) -> Result<(Id, u32), AllocError> {
        // Inserts the null id just to see if the string is already in, and
        // if it isn't, overwrites it with the string's. Strings with the
        // same hash are told apart by their bytes, unlike in Perfetto.
        let store = &self.store;
        let equal = |held: &Interned| held.hash == hash && store.equals(held.id, str);
        #[expect(clippy::cast_possible_truncation, reason = "ids are 32 bits too")]
        let number = self.string_index.len() as u32;
        let key = Interned { hash, id: Id::NULL, number };
        let ((held, ()), inserted) = self.string_index.insert_by(env, hash, equal, key, ())?;
        if inserted {
            held.id = self.store.insert_string(env, str)?;
        }
        Ok((held.id, held.number))
    }

    /// The string whose id is `id`, or `None` for the null string's.
    #[inline]
    pub fn get(&self, id: Id) -> Option<&[u8]> {
        self.store.get(id)
    }

    /// How many strings it has, besides the null string.
    pub fn size(&self) -> usize {
        self.string_index.len()
    }
}

impl Store {
    /// Whether the string whose id is `id`, not the null string's, is `str`.
    #[inline]
    fn equals(&self, id: Id, str: &[u8]) -> bool {
        if id.is_large_string() {
            return self.get_large_string(id) == str;
        }
        self.block_string(id) == str
    }

    /// Starts loading the string whose id is `id`, unless it's null or large.
    #[inline]
    fn prefetch(&self, id: Id) {
        if !id.is_null()
            && !id.is_large_string()
            && let Some(block) = self.blocks.get(id.block_index() as usize)
        {
            prefetch(block.written().as_ptr().wrapping_add(id.block_offset() as usize));
        }
    }

    #[inline]
    fn get(&self, id: Id) -> Option<&[u8]> {
        if id.is_null() {
            return None;
        }
        if id.is_large_string() {
            return Some(self.get_large_string(id));
        }
        Some(self.block_string(id))
    }

    /// The string whose id is `id`, one in a block. Its size is checked to
    /// be in the block with one comparison, `offset + 4 <= len`.
    #[inline]
    fn block_string(&self, id: Id) -> &[u8] {
        let block = at!(self.blocks, id.block_index() as usize).written();
        let offset = id.block_offset() as usize;
        let start = offset + 4;
        let Some(size) = block.get(offset..start).and_then(<[u8]>::first_chunk::<4>) else {
            failed!()
        };
        at!(block, start..start + u32::from_ne_bytes(*size) as usize)
    }

    /// Adds a block of room for at least `bytes`, which must fit in the
    /// biggest.
    #[inline(never)]
    fn add_block(&mut self, env: &Env, bytes: usize) -> Result<(), AllocError> {
        let last = self.blocks.last().map_or(0, |block| block.capacity() + HEADER_BYTES);
        let mut size = (2 * last).clamp(FIRST_BLOCK_BYTES, BLOCK_BYTES);
        while size - HEADER_BYTES < bytes {
            size *= 2;
        }
        check!(size <= BLOCK_BYTES);
        self.blocks.push(Unwritten::new(env, MemoryKind::Base, size - HEADER_BYTES)?)?;
        Ok(())
    }

    fn insert_string(&mut self, env: &Env, str: &[u8]) -> Result<Id, AllocError> {
        if str.len() >= LARGE_STRING_BYTES_MIN {
            return self.insert_large_string(env, str);
        }
        let bytes = str.len() + METADATA_BYTES;
        let Some(block) = self.blocks.last() else { failed!() };
        if block.written().len() + bytes > block.capacity() {
            // Once every block is taken, a string is stored apart, as a
            // large one is, so the pool holds more than its blocks do.
            if self.blocks.len() == BLOCKS_MAX {
                return self.insert_large_string(env, str);
            }
            self.add_block(env, bytes)?;
        }
        Ok(Id::block_string(self.blocks.len() - 1, self.insert_in_current_block(str)))
    }

    #[inline(never)]
    fn insert_large_string(&mut self, env: &Env, str: &[u8]) -> Result<Id, AllocError> {
        // Zeroed, so the nul is already there.
        let mut bytes = Array::zeroed(env, str.len() + 1)?;
        at_mut!(bytes, ..str.len()).copy_from_slice(str);
        self.large_strings.push(bytes)?;
        Ok(Id::large_string(self.large_strings.len() - 1))
    }

    /// Writes `str` at the end of the last block, which has room for it, and
    /// returns where it starts.
    #[inline(never)]
    fn insert_in_current_block(&mut self, str: &[u8]) -> u32 {
        let Some(block) = self.blocks.last_mut() else { failed!() };
        let start = block.written().len();
        #[expect(clippy::cast_possible_truncation, reason = "below `LARGE_STRING_BYTES_MIN`")]
        block.extend_from_slice(&(str.len() as u32).to_ne_bytes());
        block.extend_from_slice(str);
        block.push(0);
        #[expect(clippy::cast_possible_truncation, reason = "below `BLOCK_BYTES`")]
        let start = start as u32;
        start
    }

    #[inline(never)]
    fn get_large_string(&self, id: Id) -> &[u8] {
        let bytes = &**at!(self.large_strings, id.large_string_index() as usize);
        at!(bytes, ..bytes.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec::Vec;

    use super::*;
    use crate::allocator::Heap;

    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "failed"))]
    #[cfg_attr(not(debug_assertions), should_panic(expected = "check failed"))]
    fn stops_at_an_id_past_what_its_pool_wrote() {
        let env = Env::current();
        let mut short = StringPool::new(env).unwrap();
        short.intern_string(env, Some(b"a")).unwrap();
        let mut long = StringPool::new(env).unwrap();
        long.intern_string(env, Some(b"a")).unwrap();
        let second = long.intern_string(env, Some(b"b")).unwrap();
        // Past the one string `short` wrote, in bytes it never wrote.
        let _ = short.get(second);
    }

    #[test]
    fn interns_strings() {
        let env = Env::current();
        let mut pool = StringPool::new(env).unwrap();
        let large = alloc::vec![b'x'; LARGE_STRING_BYTES_MIN];
        let strings: [Option<&[u8]>; 7] =
            [Some(b"b"), None, Some(b""), Some(b"a"), Some(b"b"), Some(&large), Some(b"a")];
        let ids: Vec<Id> =
            strings.iter().map(|&str| pool.intern_string(env, str).unwrap()).collect();
        assert_eq!(ids[1], Id::NULL);
        assert_eq!([ids[4], ids[6]], [ids[0], ids[3]]);
        assert!(ids[5].is_large_string() && !ids[0].is_large_string());
        for (&id, str) in ids.iter().zip(strings) {
            assert_eq!(pool.get(id), str);
        }
        assert_eq!(pool.size(), 4);
        // Enough to fill every block, then be stored apart, each found again.
        let mut ids = Vec::new();
        for i in 0..400_000_u32 {
            let str = format!("{i:08}");
            ids.push(pool.intern_string(env, Some(str.as_bytes())).unwrap());
        }
        assert!(ids.iter().any(|id| !id.is_large_string() && id.block_index() > 0));
        assert!(ids.last().unwrap().is_large_string());
        for (i, &id) in ids.iter().enumerate() {
            let str = format!("{i:08}");
            assert_eq!(pool.get(id), Some(str.as_bytes()));
            assert_eq!(pool.intern_string(env, Some(str.as_bytes())).unwrap(), id);
        }
    }

    #[test]
    fn interns_a_batch_as_one_at_a_time() {
        let env = Env::current();
        // Small enough to intern a row at a time, then past `CACHED_SLOTS`,
        // when a batch is looked up at once.
        let mut pool = StringPool::new(env).unwrap();
        let mut one_at_a_time = StringPool::new(env).unwrap();
        let mut ids = alloc::vec![Id::NULL; BATCH_ROWS_MAX as usize];
        for batch in 0..40_u32 {
            let strings: Vec<Option<Vec<u8>>> = (0..BATCH_ROWS_MAX)
                .map(|i| {
                    (i % 9 != 4).then(|| format!("{}", (batch * 1000 + i) % 30_000).into_bytes())
                })
                .collect();
            let string = |i: usize| strings[i].as_deref();
            pool.intern_strings(env, strings.len(), string, |i, id, _| ids[i] = id).unwrap();
            for (i, &id) in ids.iter().enumerate() {
                assert_eq!(pool.get(id), string(i));
                let expected = one_at_a_time.intern_string(env, string(i)).unwrap();
                assert_eq!(pool.get(id), one_at_a_time.get(expected));
            }
        }
        assert!(pool.string_index.capacity() > CACHED_SLOTS);
        assert_eq!(pool.size(), one_at_a_time.size());
    }

    /// A pool of a few strings takes a block of a few KB, not 2 MB, so it
    /// fits a budget smaller than one.
    #[test]
    fn starts_with_a_small_block() {
        let limited = Env::new(crate::env::Memory::new(Heap, 1 << 20)).unwrap();
        let mut pool = StringPool::new(&limited).unwrap();
        let id = pool.intern_string(&limited, Some(b"kept")).unwrap();
        assert_eq!(pool.get(id), Some(&b"kept"[..]));
    }

    #[test]
    fn fails_past_its_allocator() {
        let limited = Env::new(crate::env::Memory::new(Heap, BLOCK_BYTES + (1 << 20))).unwrap();
        let mut pool = StringPool::new(&limited).unwrap();
        let long = alloc::vec![b'y'; LARGE_STRING_BYTES_MIN - 2];
        let ids: Vec<_> = (0..4_u8)
            .map(|i| pool.intern_string(&limited, Some(&[&long[..], &[i]].concat())))
            .collect();
        // A block of 1 MB holds the first, and the second needs 2 MB more.
        assert!(ids[0].is_ok());
        assert!(ids[1].is_err());
    }
}
