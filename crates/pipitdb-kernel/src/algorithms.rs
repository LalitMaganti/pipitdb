//! Pure algorithms: hashing, order-preserving key encoding, byte-comparable row layout, and radix sort.

/// Hashes, as Perfetto's `MurmurHash` makes them.
pub(crate) mod murmur_hash {
    /// `fmix64` from Murmur hash 3: Perfetto's hash of an integer.
    #[inline]
    pub(crate) fn mix(word: u64) -> u64 {
        let mut h = word ^ word >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ h >> 33
    }

    /// What a hash starts from, before any bytes or words are put in.
    pub(crate) const SEED: u64 = 0xe17a_1465;

    /// `hash` with `word` combined in, as Perfetto's `MurmurHashCombiner` does.
    #[inline]
    pub(crate) fn combine(hash: u64, word: u64) -> u64 {
        hash ^ mix(word).wrapping_add(0x9e37_79b9).wrapping_add(hash << 6).wrapping_add(hash >> 2)
    }

    /// Murmur hash 2's 64-bit hash of `bytes`: Perfetto's hash of a string.
    pub(crate) fn bytes(bytes: &[u8]) -> u64 {
        const MULTIPLY: u64 = 0xc6a4_a793_5bd1_e995;
        const SHIFT: u32 = 47;
        let mut h = SEED ^ (bytes.len() as u64).wrapping_mul(MULTIPLY);
        let (words, tail) = bytes.as_chunks::<8>();
        for &word in words {
            let mut k = u64::from_le_bytes(word).wrapping_mul(MULTIPLY);
            k ^= k >> SHIFT;
            h ^= k.wrapping_mul(MULTIPLY);
            h = h.wrapping_mul(MULTIPLY);
        }
        if !tail.is_empty() {
            for (i, &byte) in tail.iter().enumerate() {
                h ^= u64::from(byte) << (8 * i);
            }
            h = h.wrapping_mul(MULTIPLY);
        }
        h ^= h >> SHIFT;
        h = h.wrapping_mul(MULTIPLY);
        h ^ h >> SHIFT
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn hashes_as_perfetto_does() {
            // From a build of Perfetto's `MurmurHashMix` and `MurmurHashBytes`.
            assert_eq!(mix(1), 0xb456_bcfc_34c2_cb2c);
            assert_eq!(mix((-1_i64).cast_unsigned()), 0x64b5_720b_4b82_5f21);
            assert_eq!(bytes(b""), 0x9bfa_e0a4_e613_fc3c);
            assert_eq!(bytes(b"a"), 0x081c_cc83_1546_66a7);
            assert_eq!(bytes(b"hello world!"), 0x16b1_7bea_7cc4_027e);
            assert_eq!(bytes(b"0123456789abcdef"), 0xa56e_4ce8_3ead_c694);
        }
    }
}

/// Words that order as integers do as their values do: a double's bits, so
/// sorts, filters and aggregates compare doubles as integers, and a sort
/// key's, which orders unsigned.
pub(crate) mod ordered {
    /// A double's `bits`, with a negative's flipped but its sign, so they order
    /// as integers as the doubles do. Undoes itself.
    #[inline]
    pub(crate) const fn ordered(bits: i64) -> i64 {
        bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
    }

    /// A double's `bits` as SQL engines like DuckDB compare doubles: -0 is 0,
    /// and every NaN is one NaN.
    #[inline]
    pub(crate) fn canonical(bits: i64) -> i64 {
        let value = f64::from_bits(bits.cast_unsigned());
        // Adding 0 turns -0 into 0.
        let value = if value.is_nan() { f64::NAN } else { value + 0.0 };
        value.to_bits().cast_signed()
    }

    /// A double's place in the order `canonical` compares doubles in, where NaN
    /// is above every other number: what filters, comparisons, `IN`, sorts and
    /// extremes order doubles by. `ordered` undoes it, to the canonical double.
    #[inline]
    pub fn float_key(value: f64) -> i64 {
        ordered(canonical(value.to_bits().cast_signed()))
    }

    /// Monotonic 8-byte prefix key of `bytes` in unsigned lexicographic order,
    /// padded with `pad`: `a <= b` implies `string_key(a) <= string_key(b)`.
    #[inline(never)]
    pub(crate) fn string_key_padded(bytes: &[u8], pad: u8) -> i64 {
        let mut buf = [pad; 8];
        for (dst, &src) in buf.iter_mut().zip(bytes) {
            *dst = src;
        }
        (u64::from_be_bytes(buf) ^ (1_u64 << 63)).cast_signed()
    }

    /// Monotonic 8-byte prefix key of `bytes` in unsigned lexicographic order.
    #[inline]
    pub fn string_key(bytes: &[u8]) -> i64 {
        string_key_padded(bytes, 0)
    }

    /// As `ordered` if `float`, and `bits` as they are if not. Takes whether
    /// they're a double's as a flag, so a loop over one type compiles to one
    /// without the other's work.
    #[inline]
    pub(crate) const fn ordered_if(bits: i64, float: bool) -> i64 {
        if float { ordered(bits) } else { bits }
    }

    /// `float_key` of the double of `bits` if `float`, and `bits` if not.
    #[inline]
    pub(crate) fn key_if(bits: i64, float: bool) -> i64 {
        if float { ordered(canonical(bits)) } else { bits }
    }

    /// The value of sort key `key`, an integer, which orders unsigned once
    /// `invert`, all ones for a descending key, is undone.
    #[inline]
    pub(crate) const fn key_value(key: u64, invert: u64) -> i64 {
        (key ^ invert).cast_signed() ^ i64::MIN
    }

    /// A word that's 0 if not `valid`, and all ones if so, to mask a value by.
    #[inline]
    pub(crate) fn mask(valid: bool) -> i64 {
        -i64::from(valid)
    }

    /// The double whose bits are `bits`, or 0.0 if not `valid`.
    #[inline]
    pub(crate) fn double(bits: i64, valid: bool) -> f64 {
        f64::from_bits((bits & mask(valid)).cast_unsigned())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn orders_doubles_as_integers() {
            let doubles = [f64::NEG_INFINITY, -2.5, -0.0, 0.0, 1.0, 3.5, f64::INFINITY];
            let words = doubles.map(|d| ordered(d.to_bits().cast_signed()));
            assert!(words.is_sorted());
            for (&word, d) in words.iter().zip(doubles) {
                assert_eq!(ordered(word).cast_unsigned(), d.to_bits());
            }
            assert_eq!(ordered_if(-5, false), -5);
            // Ordered by, every NaN is the greatest, and -0 is 0.
            let order = float_key;
            assert!(order(f64::INFINITY) < order(-f64::NAN) && order(-f64::NAN) == order(f64::NAN));
            assert_eq!(order(-0.0), order(0.0));
            assert_eq!(key_if(-5, false), -5);
        }
    }
}

/// Sorting rows' words in place, most significant digit first, partitioning
/// whole blocks at a time, and sorting strings by their bytes.
pub(crate) mod radix_sort {
    use crate::allocator::AllocError;
    use crate::allocator::ScopedAllocator;
    use crate::containers::SmallVec;

    /// How many bits one partition splits on.
    const DIGIT_BITS: u32 = 8;

    /// How many buckets one partition splits into.
    const BUCKETS: usize = 1 << DIGIT_BITS;

    /// How many words a block holds, the unit partitioning moves.
    const BLOCK: usize = 128;

    /// Up to this many words are sorted by insertion.
    const INSERTION_MAX: usize = 24;

    /// Up to this many words are sorted by copying them to their buckets, which
    /// costs far less per call than partitioning in place.
    const SMALL: usize = 4096;

    /// What sorting words works in, one after another: by bucket, a block
    /// being filled then any block that had nowhere to go, which `sort_small`
    /// also copies through; the block being carried to its bucket; and by block
    /// of the input, whether it's been moved. Partitioning is done before
    /// the buckets are sorted, so one is enough for every level.
    pub(crate) struct Scratch<'p>(&'p mut [u64]);

    impl<'p> Scratch<'p> {
        /// For sorting up to `count` words.
        pub(crate) fn new(
            scoped: &'p ScopedAllocator<'_>,
            count: usize,
        ) -> Result<Scratch<'p>, AllocError> {
            let len = if count <= SMALL {
                count
            } else {
                BUCKETS * 2 * BLOCK + BLOCK + count / BLOCK + 2
            };
            Ok(Scratch(scoped.slice_zeroed(len)?))
        }
    }

    /// The bits to split `words`, which all differ, on: the highest that differ.
    fn top_digit(words: &[u64]) -> u32 {
        let first = *at!(words, 0);
        let differ = words.iter().fold(0, |differ, &word| differ | (word ^ first));
        differ.ilog2().saturating_sub(DIGIT_BITS - 1)
    }

    /// Sorts up to `SMALL` `words`, which all differ, through `spare`.
    fn sort_small(words: &mut [u64], spare: &mut [u64]) {
        if words.len() <= INSERTION_MAX {
            insertion_sort(words);
            return;
        }
        let shift = top_digit(words);
        #[expect(clippy::cast_possible_truncation, reason = "masked to a digit")]
        let digit = |word: u64| (word >> shift) as usize & (BUCKETS - 1);
        let mut start = [0_u32; BUCKETS + 1];
        for &word in words.iter() {
            *at_mut!(start, digit(word) + 1) += 1;
        }
        for b in 0..BUCKETS {
            *at_mut!(start, b + 1) += *at!(start, b);
        }
        let copy = at_mut!(spare, ..words.len());
        copy.copy_from_slice(words);
        let mut next = start;
        for &word in copy.iter() {
            let at = at_mut!(next, digit(word));
            *at_mut!(words, *at as usize) = word;
            *at += 1;
        }
        for b in 0..BUCKETS {
            let bucket = at_mut!(words, *at!(start, b) as usize..*at!(start, b + 1) as usize);
            if bucket.len() > 1 {
                sort_small(bucket, spare);
            }
        }
    }

    fn insertion_sort(words: &mut [u64]) {
        for i in 1..words.len() {
            let word = *at!(words, i);
            let mut j = i;
            while j > 0 && word < *at!(words, j - 1) {
                *at_mut!(words, j) = *at!(words, j - 1);
                j -= 1;
            }
            *at_mut!(words, j) = word;
        }
    }

    /// Puts `words` into blocks of one bucket each, written back over the words
    /// already read, and returns how many words are left in each bucket's
    /// buffer, how many each bucket has, and how many blocks were written.
    fn fill_blocks(
        words: &mut [u64],
        digit: impl Fn(u64) -> usize,
        buffers: &mut [u64],
    ) -> ([usize; BUCKETS], [usize; BUCKETS], usize) {
        let (mut filled, mut total, mut written) = ([0_usize; BUCKETS], [0_usize; BUCKETS], 0);
        for i in 0..words.len() {
            let word = *at!(words, i);
            let bucket = digit(word);
            *at_mut!(buffers, bucket * 2 * BLOCK + *at!(filled, bucket)) = word;
            *at_mut!(filled, bucket) += 1;
            *at_mut!(total, bucket) += 1;
            if *at!(filled, bucket) == BLOCK {
                let block = at!(buffers, bucket * 2 * BLOCK..bucket * 2 * BLOCK + BLOCK);
                at_mut!(words, written..written + BLOCK).copy_from_slice(block);
                written += BLOCK;
                *at_mut!(filled, bucket) = 0;
            }
        }
        (filled, total, written / BLOCK)
    }

    /// Splits `words` in place by the digit at `shift`, and returns where each
    /// bucket starts, then their end. Whole blocks are moved to the blocks
    /// inside their bucket, and what's left fills each bucket's ends.
    fn partition(words: &mut [u64], shift: u32, scratch: &mut [u64]) -> [usize; BUCKETS + 1] {
        #[expect(clippy::cast_possible_truncation, reason = "masked to a digit")]
        let digit = |word: u64| (word >> shift) as usize & (BUCKETS - 1);
        let n = words.len();
        let Some((buffers, rest)) = scratch.split_at_mut_checked(BUCKETS * 2 * BLOCK) else {
            failed!()
        };
        let Some((carried, moved)) = rest.split_at_mut_checked(BLOCK) else { failed!() };
        let (filled, total, full) = fill_blocks(words, digit, buffers);
        // A bucket's slots are the blocks inside it: from `next`, the next to
        // fill, to `end`.
        let mut start = [0_usize; BUCKETS + 1];
        let (mut next, mut end) = ([0_usize; BUCKETS], [0_usize; BUCKETS]);
        for b in 0..BUCKETS {
            *at_mut!(start, b + 1) = *at!(start, b) + *at!(total, b);
            *at_mut!(next, b) = at!(start, b).div_ceil(BLOCK);
            *at_mut!(end, b) = (*at!(next, b)).max(*at!(start, b + 1) / BLOCK);
        }
        at_mut!(moved, ..n / BLOCK + 2).fill(0);
        for g in 0..full {
            if *at!(moved, g) != 0 {
                continue;
            }
            carried.copy_from_slice(at!(words, g * BLOCK..(g + 1) * BLOCK));
            *at_mut!(moved, g) = 1;
            loop {
                let b = digit(*at!(carried, 0));
                if *at!(next, b) == *at!(end, b) {
                    // At most one block of a bucket's has no slot inside it.
                    let at = b * 2 * BLOCK + *at!(filled, b);
                    at_mut!(buffers, at..at + BLOCK).copy_from_slice(carried);
                    break;
                }
                let target = *at!(next, b);
                *at_mut!(next, b) += 1;
                let range = target * BLOCK..(target + 1) * BLOCK;
                let free = target >= full || *at!(moved, target) != 0;
                *at_mut!(moved, target) = 1;
                if free {
                    at_mut!(words, range).copy_from_slice(carried);
                    break;
                }
                at_mut!(words, range).swap_with_slice(carried);
            }
        }
        // Each bucket's words before and after its slots are the ones left in
        // its buffer.
        for b in 0..BUCKETS {
            let (low, high) = (*at!(start, b), *at!(start, b + 1));
            let from = (low.div_ceil(BLOCK) * BLOCK).min(high);
            let to = (*at!(end, b) * BLOCK).min(high);
            let left = at!(buffers, b * 2 * BLOCK..);
            at_mut!(words, low..from).copy_from_slice(at!(left, ..from - low));
            at_mut!(words, to..high).copy_from_slice(at!(left, from - low..from - low + high - to));
        }
        start
    }

    /// Sorts `words`, which must all differ, in `scratch`, made for at least as
    /// many: each level partitions on the highest bits that differ among them,
    /// so a level always makes progress and few words are ever left to
    /// insertion sort.
    pub(crate) fn sort_words(words: &mut [u64], scratch: &mut Scratch<'_>) {
        if words.len() <= SMALL {
            sort_small(words, scratch.0);
            return;
        }
        let start = partition(words, top_digit(words), scratch.0);
        let mut rest = words;
        for b in 0..BUCKETS {
            let Some((bucket, tail)) =
                rest.split_at_mut_checked(*at!(start, b + 1) - *at!(start, b))
            else {
                failed!()
            };
            rest = tail;
            if bucket.len() > 1 {
                sort_words(bucket, scratch);
            }
        }
    }

    /// Below this many, a bucket of strings is sorted by insertion.
    const MSD_INSERTION_SORT: usize = 24;

    /// A bucket of `msd_radix_sort`'s still to sort: `elements[start..end]`, by
    /// their keys' bytes from `depth` on.
    #[derive(Clone, Copy)]
    struct Bucket {
        start: usize,
        end: usize,
        depth: usize,
    }

    /// Sorts `elements` by `key`, a string of bytes, with a most significant
    /// digit first radix sort, as Perfetto's `MsdRadixSort` does: the elements
    /// are split into buckets by their key's byte at a depth, each then by the
    /// next, from a stack rather than by recursion. Equal keys end up in any
    /// order. `scratch` must be at least as long.
    pub(crate) fn msd_radix_sort<'k, T: Copy>(
        scoped: &ScopedAllocator<'_>,
        elements: &mut [T],
        scratch: &mut [T],
        key: impl Fn(&T) -> &'k [u8],
    ) -> Result<(), AllocError> {
        if elements.len() <= 1 {
            return Ok(());
        }
        let suffix = |element: &T, depth: usize| key(element).get(depth..).unwrap_or_default();
        // The byte of `key` at `depth`, plus one, or 0 for keys that short.
        let digit = |e: &T, depth| suffix(e, depth).first().map_or(0, |&b| usize::from(b) + 1);
        let stack = SmallVec::new_in(scoped, 1 << 24)?;
        stack.push(Bucket { start: 0, end: elements.len(), depth: 0 })?;
        while let Some(bucket) = stack.pop() {
            let (depth, items) = (bucket.depth, at_mut!(elements, bucket.start..bucket.end));
            // The bytes every key shares, skipped in one pass, not a pass each.
            let first = suffix(at!(items, 0), depth);
            let shared = items.iter().fold(first.len(), |shared, element| {
                let key = suffix(element, depth);
                first.iter().zip(key).take(shared).take_while(|(a, b)| a == b).count()
            });
            let depth = depth + shared;
            if items.len() <= MSD_INSERTION_SORT {
                for i in 1..items.len() {
                    let mut j = i;
                    while j > 0 && suffix(at!(items, j - 1), depth) > suffix(at!(items, j), depth) {
                        items.swap(j - 1, j);
                        j -= 1;
                    }
                }
                continue;
            }
            let copy = at_mut!(scratch, bucket.start..bucket.end);
            copy.copy_from_slice(items);
            let mut counts = [0_usize; 257];
            for element in copy.iter() {
                *at_mut!(counts, digit(element, depth)) += 1;
            }
            let mut total = 0;
            for c in &mut counts {
                (*c, total) = (total, total + *c);
            }
            for element in copy.iter() {
                let at = at_mut!(counts, digit(element, depth));
                *at_mut!(items, *at) = *element;
                *at += 1;
            }
            // Each count is now where the next digit's bucket starts. Keys that
            // end at this depth are all equal: only longer ones go on.
            for d in (0..256).rev() {
                let (start, end) =
                    (bucket.start + *at!(counts, d), bucket.start + *at!(counts, d + 1));
                if end - start > 1 {
                    stack.push(Bucket { start, end, depth: depth + 1 })?;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use alloc::vec::Vec;

        use super::*;
        use crate::env::Env;

        #[test]
        fn sorts_words_of_any_spread() {
            let scoped = ScopedAllocator::new(Env::current());
            for (count, mask) in
                [(100_000_u64, u64::MAX), (50_000, 0xFF << 24), (9000, 0), (10, u64::MAX)]
            {
                let mut seed = 0x2545_f491_4f6c_dd1d_u64;
                let mut words: Vec<u64> = (0..count)
                    .map(|row| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed & mask) << 24 >> 24 & !0xFF_FFFF | row
                    })
                    .collect();
                let mut expected = words.clone();
                expected.sort_unstable();
                let mut scratch = Scratch::new(&scoped, words.len()).unwrap();
                sort_words(&mut words, &mut scratch);
                assert_eq!(words, expected);
            }
        }

        #[test]
        fn sorts_strings_by_their_bytes() {
            let scoped = ScopedAllocator::new(Env::current());
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            let strings: Vec<Vec<u8>> = (0..2000)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    // Short strings of a few bytes, so many share prefixes or tie.
                    let len = (seed % 6) as usize;
                    (0..len).map(|i| b"ab\xffz"[((seed >> (8 * i)) % 4) as usize]).collect()
                })
                .collect();
            let mut order: Vec<u32> = (0..2000).collect();
            let mut scratch = order.clone();
            msd_radix_sort(&scoped, &mut order, &mut scratch, |&i| strings[i as usize].as_slice())
                .unwrap();
            let sorted: Vec<&Vec<u8>> = order.iter().map(|&i| &strings[i as usize]).collect();
            let mut expected: Vec<&Vec<u8>> = strings.iter().collect();
            expected.sort();
            assert_eq!(sorted, expected);
        }
    }
}

/// `RowLayout`: rows laid out in fixed-width slots whose bytes compare as
/// their values do, as Perfetto's `core/common/row_layout.h` lays them out.
/// After Arrow's row format:
/// <https://arrow.apache.org/blog/2022/11/07/multi-column-sorts-in-arrow-rust-part-2/>
pub(crate) mod row_layout {
    use super::ordered::{float_key, key_if, key_value};
    use crate::allocator::AllocError;
    use crate::containers::SmallVec;
    use crate::env::Env;

    /// What a slot holds.
    #[derive(Clone, Copy)]
    pub(crate) enum Type {
        /// A string's rank among the strings sorted.
        Uint32,
        /// An integer.
        Int64,
        /// A float.
        Float64,
    }

    /// A column to lay out.
    #[derive(Clone, Copy)]
    pub(crate) struct Column {
        pub(crate) data_type: Type,
        pub(crate) descending: bool,
        pub(crate) nulls_first: bool,
    }

    /// Where a column is in each row. Small enough to pass in a register:
    /// `write` takes it by value, so its fields stay in registers while row
    /// bytes are written.
    #[derive(Clone, Copy)]
    pub(crate) struct Slot {
        pub(crate) offset: u16,
        pub(crate) stride: u16,
        pub(crate) descending: bool,
        pub(crate) nulls_first: bool,
    }

    /// A slot for each column, one after another in each row. Each slot starts
    /// with 0xFF if the row has a value and 0 if not, inverted when nulls sort
    /// last; a descending slot's value bits are inverted.
    pub(crate) struct RowLayout {
        slots: SmallVec<Slot>,
        stride: u32,
    }

    impl RowLayout {
        pub(crate) fn new(
            env: &Env,
            columns: impl ExactSizeIterator<Item = Column>,
        ) -> Result<RowLayout, AllocError> {
            let mut slots = SmallVec::fixed(env, columns.len())?;
            let mut stride = 0_u32;
            for column in columns {
                let Ok(offset) = u16::try_from(stride) else { return Err(AllocError) };
                let (descending, nulls_first) = (column.descending, column.nulls_first);
                slots.push(Slot { offset, stride: 0, descending, nulls_first })?;
                stride += 1 + value_size(column.data_type);
            }
            let Ok(slot_stride) = u16::try_from(stride) else { return Err(AllocError) };
            for slot in slots.iter_mut() {
                slot.stride = slot_stride;
            }
            Ok(RowLayout { slots, stride })
        }

        pub(crate) fn stride(&self) -> u32 {
            self.stride
        }

        pub(crate) fn slot(&self, column: usize) -> Slot {
            *at!(self.slots, column)
        }

        /// Writes `slot` of the first `count` rows of `rows`, each row `i`'s
        /// value `get(i)`, `None` if it has none.
        #[inline]
        pub(crate) fn write<T: Encode>(
            slot: Slot,
            count: u32,
            get: impl Fn(u32) -> Option<T>,
            rows: &mut [u8],
        ) {
            let (offset, stride) = (usize::from(slot.offset), usize::from(slot.stride));
            check!(count as usize * stride <= rows.len());
            for i in 0..count {
                let to = at_mut!(rows, i as usize * stride + offset..);
                let (flag, bits) = encode_nullable(slot, get(i));
                *at_mut!(to, 0) = flag;
                let bits = bits.to_be_bytes();
                at_mut!(to, 1..=T::SIZE).copy_from_slice(at!(bits, 8 - T::SIZE..));
            }
        }
    }

    /// The flag and value bits `write` lays out in `slot` for `value`: as a
    /// pair, they order as the bytes do.
    pub(crate) fn encode_nullable<T: Encode>(slot: Slot, value: Option<T>) -> (u8, u64) {
        let invert = if slot.descending { u64::MAX } else { 0 };
        let flag_invert = if slot.nulls_first { 0 } else { u8::MAX };
        let flag = u8::from(value.is_some()).wrapping_neg() ^ flag_invert;
        (flag, value.map_or(0, |value| value.encode() ^ invert))
    }

    /// The integer `write` laid out in `slot` of `row`; `None` if it has none.
    /// A double's isn't decoded: its key is of its canonical value.
    pub(crate) fn decode(slot: Slot, row: &[u8]) -> Option<i64> {
        let at = usize::from(slot.offset);
        let flag_invert = if slot.nulls_first { 0 } else { u8::MAX };
        if *at!(row, at) ^ flag_invert == 0 {
            return None;
        }
        Some(decode_value(slot, at!(row, at + 1..at + 9)))
    }

    /// The word `write` laid out in `slot` of a row from its value's `bytes`,
    /// after any flag.
    #[inline]
    pub(crate) fn decode_value(slot: Slot, bytes: &[u8]) -> i64 {
        let invert = if slot.descending { u64::MAX } else { 0 };
        let mut be = [0; 8];
        be.copy_from_slice(bytes);
        key_value(u64::from_be_bytes(be), invert)
    }

    fn value_size(data_type: Type) -> u32 {
        match data_type {
            Type::Uint32 => 4,
            Type::Int64 | Type::Float64 => 8,
        }
    }

    /// A value as bits whose unsigned order is the value's, in the low `SIZE`
    /// bytes.
    pub(crate) trait Encode: Copy {
        const SIZE: usize;
        fn encode(self) -> u64;
    }

    impl Encode for u32 {
        const SIZE: usize = 4;
        fn encode(self) -> u64 {
            u64::from(self)
        }
    }

    impl Encode for i64 {
        const SIZE: usize = 8;
        fn encode(self) -> u64 {
            (self ^ i64::MIN).cast_unsigned()
        }
    }

    /// An integer, or a float's bits, as a column of either holds it.
    #[derive(Clone, Copy)]
    pub(crate) struct Word {
        pub(crate) bits: i64,
        pub(crate) float: bool,
    }

    impl Encode for Word {
        const SIZE: usize = 8;
        /// As `f64`'s if a float, and `i64`'s if not.
        fn encode(self) -> u64 {
            key_if(self.bits, self.float).encode()
        }
    }

    impl Encode for f64 {
        const SIZE: usize = 8;
        /// As `float_key`'s.
        fn encode(self) -> u64 {
            float_key(self).encode()
        }
    }

    #[cfg(test)]
    mod tests {
        use alloc::vec::Vec;
        use core::cmp::Ordering;

        use super::*;

        fn expect_ordered<T: Encode>(data_type: Type, ascending: &[Option<T>]) {
            let env = Env::current();
            let count = u32::try_from(ascending.len()).unwrap();
            for (descending, expected) in [(false, Ordering::Less), (true, Ordering::Greater)] {
                let layout = RowLayout::new(
                    env,
                    [Column { data_type, descending, nulls_first: !descending }].into_iter(),
                )
                .unwrap();
                let mut rows = alloc::vec![0; layout.stride() as usize * ascending.len()];
                RowLayout::write(layout.slot(0), count, |i| ascending[i as usize], &mut rows);
                let rows: Vec<_> = rows.chunks(layout.stride() as usize).collect();
                for (i, pair) in rows.windows(2).enumerate() {
                    assert_eq!(pair[0].cmp(pair[1]), expected, "{i}");
                }
            }
        }

        #[test]
        fn bytes_sort_as_values() {
            let ints = [i64::MIN, -(1 << 40), -1, 0, 1, 1 << 40, i64::MAX];
            expect_ordered(Type::Int64, &ints.map(Some));
            let floats = [f64::NEG_INFINITY, -1e300, -1.5, -0.0, 1e-300, 1.5, 1e300, f64::INFINITY];
            expect_ordered(Type::Float64, &floats.map(Some));
            expect_ordered(Type::Uint32, &[0, 1, 255, 256, u32::MAX].map(Some));
            // Nulls sort first.
            expect_ordered(Type::Int64, &[None, Some(i64::MIN), Some(0)]);
        }

        #[test]
        fn slots_sit_one_after_another() {
            let env = Env::current();
            let columns = [
                Column { data_type: Type::Int64, descending: false, nulls_first: true },
                Column { data_type: Type::Float64, descending: false, nulls_first: true },
                Column { data_type: Type::Int64, descending: true, nulls_first: false },
            ];
            let layout = RowLayout::new(env, columns.into_iter()).unwrap();
            assert_eq!(layout.slot(0).offset, 0);
            assert_eq!(layout.slot(1).offset, 9);
            assert_eq!(layout.slot(2).offset, 18);
            assert_eq!(layout.stride(), 27);
            assert_eq!(layout.slot(1).stride, 27);
        }

        #[test]
        fn decodes_what_it_lays_out() {
            let env = Env::current();
            let values = [Some(-3), None, Some(0), Some(i64::MAX), Some(i64::MIN)];
            for descending in [false, true] {
                for nulls_first in [false, true] {
                    let column = Column { data_type: Type::Int64, descending, nulls_first };
                    let layout = RowLayout::new(env, [column].into_iter()).unwrap();
                    let stride = layout.stride() as usize;
                    let get = |i: u32| values[i as usize].map(|bits| Word { bits, float: false });
                    let mut rows = alloc::vec![0; stride * values.len()];
                    RowLayout::write(layout.slot(0), 5, get, &mut rows);
                    for (i, row) in (0..).zip(rows.chunks(stride)) {
                        assert_eq!(decode(layout.slot(0), row), values[i as usize], "{i}");
                        let (flag, value) = encode_nullable(layout.slot(0), get(i));
                        assert_eq!((row[0], &row[1..]), (flag, &value.to_be_bytes()[..]), "{i}");
                    }
                }
            }
        }
    }
}
