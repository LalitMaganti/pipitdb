//! `GroupTable`: numbers rows by their keys, as Perfetto's does, for the
//! operators that group rows. A string key is grouped by its id in the
//! run's `StringPool`.

#![allow(unsafe_code)]

use crate::aggregate_function::{gathered, is_valid};
use crate::allocator::AllocError;
use crate::buffer::{Buffer, Unwritten};
use crate::column::{ColumnView, DataType, Form};
use crate::containers::{Array, BitSlice, Blocks, SmallVec, address};
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;
use crate::flat_hash_map::prefetch;
use crate::murmur_hash::{SEED, combine};
use crate::ordered::canonical;
use crate::row_batch::BATCH_ROWS_MAX;
use crate::string_pool::{CACHED_SLOTS, Id, NO_NUMBER};

/// The most keys a grouping can have: one bit each says which are null.
pub(crate) const KEYS_MAX: usize = 64;

/// The most groups a table can hold.
pub(crate) const GROUPS_MAX: usize = 1 << 26;

/// The top bits of a hash, which a slot keeps.
fn salt(hash: u64) -> u64 {
    hash >> GROUP_BITS << GROUP_BITS
}

/// How many of a slot's low bits hold the group number plus one.
const GROUP_BITS: u32 = 27;

/// How many rows ahead `fetch_ahead` fetches a row's slot, and its group's
/// record.
const SLOT_AHEAD: usize = 16;
const RECORD_AHEAD: usize = 8;

/// The slot that `hash` starts probing from, out of `slots`, a power of two.
/// It's picked by the hash's top bits, which a slot stores, so growing the
/// table doesn't need to hash any key again.
#[inline]
fn slot_of(hash: u64, slots: usize) -> usize {
    #[expect(clippy::cast_possible_truncation, reason = "below `slots`")]
    let at = (hash >> (u64::BITS - slots.trailing_zeros())) as usize;
    at
}

/// Hash table that assigns a number to each distinct key, in the order keys
/// are first seen. As in DuckDB's aggregate hash table, each slot stores the
/// top bits of the group's hash, and keys are only compared when those match.
/// Nulls are equal to each other and to nothing else.
pub(crate) struct GroupTable {
    /// The hash table. An empty slot is 0. A used slot holds the top bits
    /// of the group's hash, then the group number plus one in the low
    /// `GROUP_BITS` bits.
    slots: Array<u64>,
    /// Each group's null bits, then its keys, then its payload, `stride`
    /// words each. Keeping them together means comparing a group reads one
    /// cache line.
    records: Blocks<i64>,
    /// How many words each group takes.
    stride: usize,
    /// Where a record's keys start: after its null word, if a key can be
    /// null, else first.
    first: usize,
    /// Bit `k` set if key `k` isn't a string and can be null. Others' null
    /// bits are never kept, even if their batches carry them.
    nullable: u64,
    /// How many keys there are.
    keys: usize,
    /// Bit `k` set if key `k` is a string, stored as its word in the run's
    /// pool: as in Perfetto, a null string is a key, not a null one.
    string_keys: u64,
    /// Bit `k` set if key `k` is a double, stored as its `canonical` bits,
    /// so -0 and 0 are one group, and every NaN another.
    float_keys: u64,
    /// For each key, the last dictionary it came in, if it's a string key.
    dictionaries: SmallVec<Option<Interned>>,
    /// With a single key, a string, each string's group plus one, 0 until it
    /// has one, at its number in the run's pool plus one, and the null
    /// string's at 0: so a row's group is found without hashing again.
    number_groups: SmallVec<u32>,
    /// Whether a key not found gets no group, `NONE`, rather than a new
    /// one: a join's build side, once built.
    frozen: bool,
    /// Each run's group, as `find_or_create` finds them: kept between
    /// batches, so it's written before it's read without being allocated
    /// for each.
    run_groups: SmallVec<u32>,
}

/// No group.
pub(crate) const NONE: u32 = u32::MAX;

/// A string key's dictionary, and the words of its entries: kept while
/// batches share it, as a chunk's do, so each entry is interned once.
pub(crate) struct Interned {
    /// A column of the dictionary, kept so its values aren't freed, and
    /// their address reused, while the words are.
    dictionary: ColumnView,
    /// Each entry's word, or 0 until a row with it is found.
    words: Array<u64>,
}

impl GroupTable {
    /// A table of `keys` keys, those in `string_keys` strings and those in
    /// `nullable_keys` possibly null, with `payload_words` zeroed words after
    /// each group's keys for the caller to store per-group data.
    pub(crate) fn new(
        env: &Env,
        keys: usize,
        string_keys: u64,
        nullable_keys: u64,
        payload_words: usize,
    ) -> Result<GroupTable, AllocError> {
        check!(keys <= KEYS_MAX);
        // A null string is a key of its own, so only other keys need the word.
        let all = if keys == KEYS_MAX { u64::MAX } else { (1 << keys) - 1 };
        let nullable = nullable_keys & !string_keys & all;
        let first = usize::from(nullable != 0);
        let stride = first + keys + payload_words;
        Ok(GroupTable {
            slots: Array::zeroed(env, 0)?,
            records: Blocks::new(env, stride)?,
            stride,
            first,
            nullable,
            keys,
            string_keys,
            float_keys: 0,
            dictionaries: SmallVec::fixed_from(env, (0..keys).map(|_| None))?,
            number_groups: SmallVec::new(env, 1 << 31)?,
            frozen: false,
            run_groups: SmallVec::new(env, BATCH_ROWS_MAX as usize)?,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.records.len()
    }

    /// Group `group`'s first payload word.
    pub(crate) fn payload(&self, group: u32) -> i64 {
        *at!(self.records.record(group as usize), self.first + self.keys)
    }

    /// Sets group `group`'s first payload word to `value`.
    pub(crate) fn set_payload(&mut self, group: u32, value: i64) {
        check!((group as usize) < self.len() && self.stride > self.first + self.keys);
        // SAFETY: the group has a record, of `stride` words, checked above.
        unsafe { *self.records.record_ptr(group as usize).add(self.first + self.keys) = value };
    }

    /// From now on, `find_or_create` finds groups only, and gives a key not
    /// found `NONE`.
    pub(crate) fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Where each block of records starts, as `Blocks::starts`, and where a
    /// record's payload starts in it.
    pub(crate) fn payloads(&mut self) -> (&[*mut i64], usize) {
        (self.records.starts(), self.first + self.keys)
    }

    /// How many words apart consecutive groups' payloads are.
    pub(crate) fn row_stride(&self) -> usize {
        self.stride
    }

    /// Writes the group of each row `select` keeps of `columns`, all if it's
    /// empty, to `groups`, with `columns` as the key. New keys get new
    /// groups. Each column is flat, or a dictionary or a constant for a string
    /// key, of strings for a string key, else of `Int64`s or `Float64`s.
    pub(crate) fn find_or_create(
        &mut self,
        context: &mut Context,
        columns: &[&ColumnView],
        select: &[u16],
        groups: &mut [u32],
    ) -> Result<(), Error> {
        check!(columns.len() == self.keys);
        let count = groups.len();
        if (self.keys, self.string_keys) == (1, 1) {
            self.records.reserve(context.env(), self.len() + count)?;
            let (interned, column) = (at_mut!(self.dictionaries, 0), at!(columns, 0));
            let words = load_string_words(context, interned, column, select, count)?;
            return self.find_numbered(at!(words.as_slice(), ..count), groups);
        }
        // Each key as a word a row, 0 where null, and a word a row of which
        // keys are null, unless none are.
        let mut copies = [const { None }; KEYS_MAX];
        let mut nulls: Option<Buffer> = None;
        for (k, (column, copy)) in columns.iter().zip(copies.iter_mut()).enumerate() {
            if self.string_keys >> k & 1 != 0 {
                let interned = at_mut!(self.dictionaries, k);
                *copy = Some(load_string_words(context, interned, column, select, count)?);
            } else {
                let nulls = if self.nullable >> k & 1 != 0 { Some(&mut nulls) } else { None };
                load_key_words(context, column, select, count, k, copy, nulls)?;
                if column.data_type() == DataType::Float64 {
                    self.float_keys |= 1 << k;
                    canonical_words(context, column, select, count, copy)?;
                }
            }
        }
        let mut keys: [&[i64]; KEYS_MAX] = [&[]; KEYS_MAX];
        for ((keys, copy), column) in keys.iter_mut().zip(&copies).zip(columns) {
            *keys = match copy {
                Some(copy) => copy.as_slice(),
                None => at!(column.int64s(), ..count),
            };
        }
        let keys = at!(keys, ..self.keys);
        let nulls = nulls.as_ref().map(Buffer::as_slice);
        // Only a table with null words takes keys that can be null.
        check!(self.first == 1 || nulls.is_none());
        self.grow(context.env(), self.len() + count)?;
        // Rows often come in runs of one key, as a session's do: then only
        // each run's first row is found, and the rest take its group.
        let mut starts = context.indices::<u32>(count)?;
        let runs = run_starts(keys, nulls, &mut starts);
        if runs * 4 > count * 3 {
            return self.find_rows(context, keys, nulls, groups);
        }
        let starts = at!(starts.written(), ..runs);
        let mut firsts = [const { None }; KEYS_MAX];
        for (first, keys) in firsts.iter_mut().zip(keys) {
            let mut words = context.values::<i64>(runs)?;
            words.extend_gathered(keys, starts);
            *first = Some(words.finish());
        }
        let mut first_nulls = None;
        if let Some(nulls) = nulls {
            let mut words = context.values::<i64>(runs)?;
            words.extend_gathered(as_signed(nulls), starts);
            first_nulls = Some(words.finish());
        }
        let mut first_keys: [&[i64]; KEYS_MAX] = [&[]; KEYS_MAX];
        for (keys, first) in first_keys.iter_mut().zip(&firsts) {
            *keys = first.as_ref().map_or(&[], |first| at!(first.as_slice(), ..runs));
        }
        let first_nulls = first_nulls.as_ref().map(|nulls| at!(nulls.as_slice(), ..runs));
        let first_keys = at!(first_keys, ..self.keys);
        self.find_runs(context, first_keys, first_nulls, runs)?;
        for (i, (&start, &group)) in starts.iter().zip(self.run_groups.iter()).enumerate() {
            let end = starts.get(i + 1).map_or(count, |&end| end as usize);
            at_mut!(groups, start as usize..end).fill(group);
        }
        Ok(())
    }

    /// As `find_rows`, for each of `runs` runs' first row, to `run_groups`.
    fn find_runs(
        &mut self,
        context: &mut Context,
        keys: &[&[i64]],
        nulls: Option<&[u64]>,
        runs: usize,
    ) -> Result<(), Error> {
        if self.run_groups.len() < runs {
            self.run_groups.extend_zeroed(runs - self.run_groups.len())?;
        }
        let mut groups = core::mem::replace(&mut self.run_groups, SmallVec::none(context.env()));
        let found = self.find_rows(context, keys, nulls, at_mut!(groups, ..runs));
        self.run_groups = groups;
        found
    }

    /// As `find_or_create`, given each key as a word a row, and each row's
    /// null word unless none are null.
    fn find_rows(
        &mut self,
        context: &mut Context,
        keys: &[&[i64]],
        nulls: Option<&[u64]>,
        groups: &mut [u32],
    ) -> Result<(), Error> {
        let count = groups.len();
        let mut hashes = context.values::<u64>(count)?;
        hash_rows(&mut hashes, keys, nulls);
        let hashes = hashes.written_mut();
        match (keys, nulls) {
            (&[a], None) => self.find_values(hashes, [a], groups),
            (&[a, b], None) => self.find_values(hashes, [a, b], groups),
            _ => self.find_hashed(hashes, keys, nulls, groups),
        }
    }

    /// As `find_or_create`, given each key as a word a row, and each row's
    /// null word unless none are null, and each row's hash.
    #[inline(never)]
    fn find_hashed(
        &mut self,
        hashes: &[u64],
        keys: &[&[i64]],
        nulls: Option<&[u64]>,
        groups: &mut [u32],
    ) -> Result<(), Error> {
        let count = groups.len();
        check!(keys.iter().all(|keys| keys.len() >= count));
        check!(nulls.is_none_or(|nulls| nulls.len() >= count));
        check!(hashes.len() == count);
        // A record may have no payload, when no aggregate is read.
        check!(self.stride >= self.first + keys.len());
        // SAFETY: checked above.
        let null = |row: usize| nulls.map_or(0, |nulls| unsafe { *nulls.get_unchecked(row) });
        let ahead = cfg!(target_arch = "x86_64") && self.slots.len() > CACHED_SLOTS;
        let hash_of = |i: usize| hashes.get(i).copied();
        for (row, group) in groups.iter_mut().enumerate() {
            if ahead {
                fetch_ahead(&self.slots, self.records.starts(), self.stride, hash_of, row);
            }
            let hash = *at!(hashes, row);
            let first = self.first;
            // SAFETY: a group in a slot has a record, and each key a word for
            // each row, checked above.
            let equal = |group: usize| unsafe {
                let stored = self.records.record_ptr(group).cast_const();
                (first == 0 || (*stored).cast_unsigned() == null(row))
                    && keys
                        .iter()
                        .enumerate()
                        .all(|(k, keys)| *stored.add(first + k) == *keys.get_unchecked(row))
            };
            *group = match probe(&self.slots, hash, equal) {
                Ok(group) => group,
                Err(_) if self.frozen => NONE,
                Err(at) => self.add_row(at, hash, keys, row, null(row))?,
            };
        }
        Ok(())
    }

    /// As `find_or_create`, for a single key, a string, given each row's
    /// word in the run's pool: a string's group is found by its number,
    /// without hashing it again.
    #[inline(never)]
    fn find_numbered(&mut self, words: &[i64], groups: &mut [u32]) -> Result<(), Error> {
        // `NO_NUMBER` plus one wraps to 0, the null string's.
        let place = |word: i64| ((word.cast_unsigned() >> 32) as u32).wrapping_add(1) as usize;
        let most = words.iter().map(|&word| place(word)).max().unwrap_or(0);
        // Other tables share the pool, so numbers can be skipped. Saturating,
        // as on 32-bit targets `most` can be `usize::MAX`: past the cap,
        // extending fails.
        let len = most.saturating_add(1);
        if len > self.number_groups.len() {
            self.number_groups.extend_zeroed(len - self.number_groups.len())?;
        }
        for (&word, group) in words.iter().zip(groups.iter_mut()) {
            let place = place(word);
            *group = match at!(self.number_groups, place).checked_sub(1) {
                Some(known) => known,
                None if self.frozen => NONE,
                None => self.add_numbered(place, word)?,
            };
        }
        Ok(())
    }

    /// Adds a group for the string with word `word`, whose place in
    /// `number_groups` is `place`, and returns its number.
    fn add_numbered(&mut self, place: usize, word: i64) -> Result<u32, Error> {
        // A string key is never null, so there's no null word.
        let group = push(&mut self.records, 0, [word])?;
        *at_mut!(self.number_groups, place) = group + 1;
        Ok(group)
    }

    /// As `find_or_create`, for `N` keys with no nulls, given each row's
    /// hash: compares the key values directly. `N` is a constant, so the
    /// loop compares them in registers.
    fn find_values<const N: usize>(
        &mut self,
        hashes: &[u64],
        keys: [&[i64]; N],
        groups: &mut [u32],
    ) -> Result<(), Error> {
        let first = self.first;
        check!(self.stride >= first + N);
        // Masks a record's first word to its null bits, if it has them.
        let nulls = if first == 0 { 0 } else { -1 };
        let count = groups.len();
        check!(hashes.len() == count && keys.iter().all(|keys| keys.len() >= count));
        // `prefetch` does nothing on other targets, so they don't look ahead.
        let ahead = cfg!(target_arch = "x86_64") && self.slots.len() > CACHED_SLOTS;
        let hash_of = |i: usize| hashes.get(i).copied();
        // Locals, so the loop keeps them in registers across its writes.
        let GroupTable { slots, records, stride, frozen, .. } = self;
        let (slots, stride): (&mut [u64], usize) = (slots, *stride);
        // `grow` made room for every row, so no block moves while adding.
        let starts: *const [*mut i64] = records.starts();
        for (i, (&hash, group)) in hashes.iter().zip(groups).enumerate() {
            // SAFETY: as above.
            let starts = unsafe { &*starts };
            if ahead {
                fetch_ahead(slots, starts, stride, hash_of, i);
            }
            // A stored group is its null bits, zero here, if it has them, then
            // its key.
            // SAFETY: each key has a word for each row, checked above.
            let key = keys.map(|keys| unsafe { *keys.get_unchecked(i) });
            // SAFETY: a group in a slot has a record, with its keys.
            let equal = |group: usize| unsafe {
                let stored = address(starts, stride, group).cast_const();
                *stored & nulls == 0 && *stored.add(first).cast::<[i64; N]>() == key
            };
            *group = match probe(slots, hash, equal) {
                Ok(group) => group,
                Err(_) if *frozen => NONE,
                Err(at) => {
                    let group = push(records, first, key)?;
                    *at_mut!(slots, at) = salt(hash) | (u64::from(group) + 1);
                    group
                }
            };
        }
        Ok(())
    }

    /// Adds a group for row `row` of `keys`, with null word `null`, hashed as
    /// `hash`, in slot `at`, and returns its number.
    fn add_row(
        &mut self,
        at: usize,
        hash: u64,
        keys: &[&[i64]],
        row: usize,
        null: u64,
    ) -> Result<u32, Error> {
        let group = self.len();
        if group == GROUPS_MAX {
            return Err(Error::OutOfMemory);
        }
        let first = self.first;
        let record = self.records.push();
        if first == 1 {
            *at_mut!(record, 0) = null.cast_signed();
        }
        for (word, keys) in at_mut!(record, first..).iter_mut().zip(keys) {
            *word = *at!(keys, row);
        }
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        let group = group as u32;
        *at_mut!(self.slots, at) = salt(hash) | (u64::from(group) + 1);
        Ok(group)
    }

    /// Doubles the slots until at most two thirds are used by `groups`
    /// groups, and puts each group back in its slot.
    fn grow(&mut self, env: &Env, groups: usize) -> Result<(), Error> {
        self.records.reserve(env, groups.min(GROUPS_MAX))?;
        let mut capacity =
            if self.slots.is_empty() { 2 * BATCH_ROWS_MAX as usize } else { self.slots.len() };
        while groups * 3 > capacity * 2 {
            capacity *= 2;
        }
        if capacity == self.slots.len() {
            return Ok(());
        }
        let mut slots = Array::zeroed(env, capacity)?;
        let mask = capacity - 1;
        // No need to hash the keys again: `slot_of` only uses bits a slot has.
        for &slot in self.slots.iter().filter(|&&slot| slot != 0) {
            let mut at = slot_of(slot, capacity);
            while *at!(slots, at) != 0 {
                at = (at + 1) & mask;
            }
            *at_mut!(slots, at) = slot;
        }
        self.slots = slots;
        Ok(())
    }

    /// Key `k` of the groups in `range`, as a column of its type.
    pub(crate) fn write_keys(
        &self,
        context: &mut Context,
        k: usize,
        range: core::ops::Range<usize>,
    ) -> Result<ColumnView, Error> {
        let rows = range.len();
        let mut values = if rows > BATCH_ROWS_MAX as usize {
            context.bytes::<i64>(rows)?
        } else {
            context.values::<i64>(rows)?
        };
        let mut nulls = false;
        values.extend(range.clone().map(|group| {
            let record = self.records.record(group);
            nulls |= self.first == 1 && *at!(record, 0) >> k & 1 != 0;
            *at!(record, self.first + k)
        }));
        let values = values.finish();
        if self.string_keys >> k & 1 != 0 {
            return write_strings(context, values.as_slice::<i64>());
        }
        let data_type =
            if self.float_keys >> k & 1 != 0 { DataType::Float64 } else { DataType::Int64 };
        if !nulls {
            return Ok(ColumnView::new(context, data_type, values, None)?);
        }
        let mut validity = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        validity.extend(range.clone().step_by(8).map(|start| {
            let groups = (start..range.end.min(start + 8)).enumerate();
            groups.fold(0, |bits, (i, group)| {
                bits | u8::from(*at!(self.records.record(group), 0) >> k & 1 == 0) << i
            })
        }));
        Ok(ColumnView::new(context, data_type, values, Some(validity.finish()))?)
    }
}

/// Loads `count` rows that `select` keeps of string key column `column`, flat,
/// a dictionary or a constant, all if `select` is empty, as their words in
/// the run's string pool. A dictionary's entries are each interned once, when
/// a row with it is first found, and their words kept in `interned` while
/// batches share the dictionary. A constant is interned once a batch.
#[inline(never)]
pub(crate) fn load_string_words(
    context: &mut Context,
    interned: &mut Option<Interned>,
    column: &ColumnView,
    select: &[u16],
    count: usize,
) -> Result<Buffer, Error> {
    check!(column.data_type() == DataType::String);
    let values = column.values();
    let strings = values.strings();
    let mut words = context.values::<u64>(count)?;
    let env = context.env();
    let pool = context.string_pool()?;
    let row_of = |i: usize| if select.is_empty() { i } else { usize::from(*at!(select, i)) };
    match column.form() {
        Form::Flat => {
            let validity = column.validity();
            let string = |i: usize| {
                let row = row_of(i);
                validity.is_none_or(|validity| is_valid(validity, row)).then(|| strings.get(row))
            };
            // Each row's, in order.
            pool.intern_strings(env, count, string, |_, id, number| words.push(word(id, number)))?;
        }
        Form::Dictionary(indices) => {
            if !interned.as_ref().is_some_and(|interned| interned.dictionary.shares_values(column))
            {
                let words = Array::zeroed(env, values.len() as usize)?;
                *interned = Some(Interned { dictionary: column.clone(), words });
            }
            let Some(Interned { words: entries, .. }) = interned else { failed!() };
            for i in 0..count {
                let entry = *at!(indices, row_of(i));
                let known = at_mut!(entries, entry as usize);
                if *known == 0 {
                    *known = if values.is_null(entry) {
                        word(Id::NULL, NO_NUMBER)
                    } else {
                        let (id, number) =
                            pool.intern_numbered(env, strings.get(entry as usize))?;
                        word(id, number)
                    };
                }
                words.push(*known);
            }
        }
        Form::Constant => {
            let known = if values.is_null(0) {
                word(Id::NULL, NO_NUMBER)
            } else {
                let (id, number) = pool.intern_numbered(env, strings.get(0))?;
                word(id, number)
            };
            words.fill(known);
        }
        Form::Sequence(_) => failed!(),
    }
    Ok(words.finish())
}

/// A string's word: its number in the run's pool above its id, so the word
/// is a key on its own, and its low half is its id. Never 0.
fn word(id: Id, number: u32) -> u64 {
    u64::from(id.raw_id()) | u64::from(number) << 32
}

/// The strings of `ids`, ids in the run's pool in their low halves, 0 for
/// null, as a string column: of more rows than a batch's, its buffers are
/// bytes.
#[inline(never)]
pub(crate) fn write_strings(context: &mut Context, ids: &[i64]) -> Result<ColumnView, Error> {
    let rows = ids.len();
    let large = rows > BATCH_ROWS_MAX as usize;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "an id")]
    let id = |row: usize| Id::raw(*at!(ids, row) as u32);
    let mut validity = None;
    if (0..rows).any(|row| id(row).is_null()) {
        let size = BitSlice::<u8>::words_for(rows);
        let mut bits =
            if large { context.bytes::<u8>(size)? } else { context.small::<u8>(size)? };
        bits.extend((0..size).map(|start| {
            let row = start * 8;
            let valid = |i: usize| u8::from(row + i < rows && !id(row + i).is_null()) << i;
            (0..8).fold(0, |bits, i| bits | valid(i))
        }));
        validity = Some(bits.finish());
    }
    let mut words =
        if large { context.bytes::<u64>(rows)? } else { context.values::<u64>(rows)? };
    // An empty string first, which every null and empty string is.
    let pool = context.string_pool()?;
    let mut bytes = 4_u32;
    for row in 0..rows {
        let len = pool.get(id(row)).map_or(0, <[u8]>::len);
        let len = u32::try_from(len).map_err(|_| Error::OutOfMemory)?;
        words.push(if len == 0 { 0 } else { u64::from(bytes) });
        let taken = if len == 0 { 0 } else { 4 + len };
        bytes = bytes.checked_add(taken).ok_or(Error::OutOfMemory)?;
    }
    let mut stored = context.bytes::<u8>(bytes as usize)?;
    let pool = context.string_pool()?;
    stored.extend_from_slice(&[0; 4]);
    // In order, each where its word says, as the words were made in order.
    for row in 0..rows {
        let string = pool.get(id(row)).unwrap_or_default();
        if string.is_empty() {
            continue;
        }
        #[expect(clippy::cast_possible_truncation, reason = "checked above")]
        stored.extend_from_slice(&(string.len() as u32).to_le_bytes());
        stored.extend_from_slice(string);
    }
    let (words, stored) = (words.finish(), stored.finish());
    // SAFETY: each word was written where its string is, just above.
    Ok(unsafe { ColumnView::strings_unchecked(context, words, stored, validity)? })
}

/// Makes `copy` the `count` rows that `select` keeps of `column`, a double
/// key's, as `load_key_words` loads them, each made `canonical`.
fn canonical_words(
    context: &mut Context,
    column: &ColumnView,
    select: &[u16],
    count: usize,
    copy: &mut Option<Buffer>,
) -> Result<(), Error> {
    if copy.is_none() {
        let mut words = context.values::<i64>(count)?;
        let values = column.values().words();
        words.extend((0..count).map(|i| {
            let row = if select.is_empty() { i } else { usize::from(*at!(select, i)) };
            *at!(values, row)
        }));
        *copy = Some(words.finish());
    }
    let Some(copy) = copy else { failed!() };
    for word in at_mut!(copy.as_mut_slice::<i64>(), ..count) {
        *word = canonical(*word);
    }
    Ok(())
}

/// Loads `count` rows that `select` keeps of key column `column`, all if
/// it's empty, as words: copied to `copy` unless every row is kept and none
/// is null, and 0 where null. Sets bit `k` of each null row's word in
/// `nulls`, made when the first column with nulls is, unless it's `None`, for
/// a key that can't be null: then its validity, if any, isn't read.
fn load_key_words(
    context: &mut Context,
    column: &ColumnView,
    select: &[u16],
    count: usize,
    k: usize,
    copy: &mut Option<Buffer>,
    nulls: Option<&mut Option<Buffer>>,
) -> Result<(), Error> {
    let values = column.values().words();
    // A key that can't be null is read without its validity, if it has one.
    let (Some(validity), Some(nulls)) = (column.validity(), nulls) else {
        gathered(context, select, values, copy)?;
        return Ok(());
    };
    if nulls.is_none() {
        let mut words = context.values::<u64>(count)?;
        words.fill(0);
        *nulls = Some(words.finish());
    }
    let Some(nulls) = nulls else { failed!() };
    let mut out = context.values::<i64>(count)?;
    for (i, null) in nulls.as_mut_slice::<u64>().iter_mut().enumerate().take(count) {
        let row = if select.is_empty() { i } else { usize::from(*at!(select, i)) };
        let valid = is_valid(validity, row);
        out.push(if valid { *at!(values, row) } else { 0 });
        *null |= u64::from(!valid) << k;
    }
    *copy = Some(out.finish());
    Ok(())
}

/// Appends to `records` a group of keys `key` that aren't null, from word
/// `first`, and returns its number.
fn push<const N: usize>(
    records: &mut Blocks<i64>,
    first: usize,
    key: [i64; N],
) -> Result<u32, Error> {
    let group = records.len();
    if group == GROUPS_MAX {
        return Err(Error::OutOfMemory);
    }
    // A record starts zeroed, so its null word says the keys aren't null.
    at_mut!(records.push(), first..first + N).copy_from_slice(&key);
    #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
    Ok(group as u32)
}

/// Fetches the slot of the row `SLOT_AHEAD` rows after row `i`, and the
/// record of the group in the first slot of the row `RECORD_AHEAD` after,
/// given each row's hash by `hash_of`, and where each block of records of
/// `stride` words starts. A table too big for the cache misses it twice a
/// row, for its slot and then its group's record.
#[inline]
fn fetch_ahead(
    slots: &[u64],
    starts: &[*mut i64],
    stride: usize,
    hash_of: impl Fn(usize) -> Option<u64>,
    i: usize,
) {
    if let Some(next) = hash_of(i + SLOT_AHEAD) {
        prefetch(slots.as_ptr().wrapping_add(slot_of(next, slots.len())));
    }
    if let Some(next) = hash_of(i + RECORD_AHEAD) {
        let slot = *at!(slots, slot_of(next, slots.len()));
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        let group = (slot & !salt(slot)) as usize;
        if group != 0 {
            // SAFETY: a slot holds its group plus one, and a group in a slot
            // has a record, so its block exists.
            prefetch(unsafe { address(starts, stride, group - 1) }.cast_const());
        }
    }
}

/// The group `equal` says is the one hashed as `hash`, or the empty slot to
/// put it in. `slots` are a power of two many.
#[inline]
fn probe(slots: &[u64], hash: u64, equal: impl Fn(usize) -> bool) -> Result<u32, usize> {
    check!(slots.len().is_power_of_two());
    let mask = slots.len() - 1;
    let mut at = slot_of(hash, slots.len());
    loop {
        // SAFETY: masked below the slots' count, a power of two.
        let slot = unsafe { *slots.get_unchecked(at) };
        if slot == 0 {
            return Err(at);
        }
        #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
        let group = (slot & !salt(slot)) as u32 - 1;
        if salt(slot) == salt(hash) && equal(group as usize) {
            return Ok(group);
        }
        at = (at + 1) & mask;
    }
}

/// Writes the rows of `keys`, whose null words are `nulls` unless none are
/// null, that start a run of one key to `starts`, and returns how many there
/// are. Marks each row a key at a time, so each pass is a tight loop.
fn run_starts(keys: &[&[i64]], nulls: Option<&[u64]>, starts: &mut Unwritten<u32>) -> usize {
    let count = starts.capacity();
    check!(count > 0);
    check!(keys.iter().all(|keys| keys.len() >= count));
    check!(nulls.is_none_or(|nulls| nulls.len() >= count));
    // First whether each row differs from the one before, in `starts`: the
    // first row starts a run, the first column's are written in order, and
    // the rest's or'd in.
    let mut columns = keys.iter().copied().chain(nulls.map(as_signed));
    starts.push(1);
    match columns.next() {
        Some(first) => starts.extend(differs(first, count)),
        None => starts.fill(0),
    }
    let starts = starts.written_mut();
    for words in columns {
        for (start, differ) in at_mut!(starts, 1..).iter_mut().zip(differs(words, count)) {
            *start |= differ;
        }
    }
    let mut runs = 0;
    for row in 0..count {
        let start = *at!(starts, row) != 0;
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch's rows")]
        let row_index = row as u32;
        // SAFETY: `runs` is at most `row`, which is below `count`.
        unsafe { *starts.get_unchecked_mut(runs) = row_index };
        runs += usize::from(start);
    }
    runs
}

/// Whether each of the first `count` of `words` after the first differs
/// from the one before, as 1 or 0.
fn differs(words: &[i64], count: usize) -> impl Iterator<Item = u32> + '_ {
    let pairs = at!(words, ..count - 1).iter().zip(at!(words, 1..count));
    pairs.map(|(before, word)| u32::from(before != word))
}

/// `words` as signed words.
fn as_signed(words: &[u64]) -> &[i64] {
    // SAFETY: of one size and alignment, with every bit pattern valid.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), words.len()) }
}

/// The hash of each row of `keys`, whose null words are `nulls` unless none
/// are null, to `hashes`, as Perfetto's `GroupTable::Hash`: a key at a time,
/// so each pass is a tight loop.
fn hash_rows(hashes: &mut Unwritten<u64>, keys: &[&[i64]], nulls: Option<&[u64]>) {
    fn words(keys: &[i64]) -> impl Iterator<Item = u64> + '_ {
        keys.iter().map(|&key| key.cast_unsigned())
    }
    let count = hashes.capacity();
    check!(keys.iter().all(|keys| keys.len() >= count));
    check!(nulls.is_none_or(|nulls| nulls.len() >= count));
    // The first key's are written, the rest combined with them.
    let rest = if let Some((first, rest)) = keys.split_first() {
        hashes.extend(words(at!(first, ..count)).map(|key| combine(SEED, key)));
        rest
    } else {
        hashes.fill(SEED);
        &[]
    };
    let hashes = hashes.written_mut();
    for keys in rest {
        for (hash, key) in hashes.iter_mut().zip(words(keys)) {
            *hash = combine(*hash, key);
        }
    }
    for (hash, &null) in hashes.iter_mut().zip(nulls.unwrap_or_default()) {
        if null != 0 {
            *hash = combine(*hash, null);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Doubles group as filters compare them: -0 with 0, and every NaN as
    /// one, and come back as doubles.
    #[test]
    fn groups_doubles_by_their_canonical_value() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let other_nan = f64::from_bits(f64::NAN.to_bits() | 1);
        let values = [0.0, -0.0, f64::NAN, other_nan, -f64::NAN, 1.5];
        let mut buffer = Buffer::allocate(env, values.len() * 8).unwrap();
        buffer.as_mut_slice::<f64>().copy_from_slice(&values);
        let column = ColumnView::new(&mut context, DataType::Float64, buffer, None).unwrap();
        let mut table = GroupTable::new(env, 1, 0, 0, 0).unwrap();
        let mut groups = [0; 6];
        table.find_or_create(&mut context, &[&column], &[], &mut groups).unwrap();
        assert_eq!(groups, [0, 0, 1, 1, 1, 2]);
        let keys = table.write_keys(&mut context, 0, 0..3).unwrap();
        assert!(keys.data_type() == DataType::Float64);
        assert!(keys.float64s()[1].is_nan());
    }

    #[test]
    fn picks_a_slot_by_the_hashs_top_bits() {
        assert_eq!(slot_of(u64::MAX, 4096), 4095);
        assert_eq!(slot_of(1 << 63, 4096), 2048);
        assert_eq!(slot_of((1 << 52) - 1, 4096), 0);
    }
}
