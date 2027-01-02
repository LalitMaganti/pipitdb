//! Moving values to the rows a validity bitmap says aren't null.

use pipit_kernel::containers::BitSlice;

/// As many bits as eight bytes have from any bit of the first.
const WORD_BITS: usize = 56;

/// The `count` bits of `bytes` from bit `at`, at most 8 of them, with the
/// rest clear.
fn bits_at(bytes: &[u8], at: usize, count: usize) -> u8 {
    let byte = |i: usize| u16::from(bytes.get(i).copied().unwrap_or(0));
    let two = byte(at / 8) | byte(at / 8 + 1) << 8;
    let [low, _] = (two >> (at % 8) & ((1 << count) - 1)).to_le_bytes();
    low
}

/// The 56 bits of `bytes` from bit `at`, if there are eight bytes there.
fn word_at(bytes: &[u8], at: usize) -> Option<u64> {
    let word = bytes.get(at / 8..).and_then(<[u8]>::first_chunk)?;
    Some(u64::from_le_bytes(*word) >> (at % 8) & ((1 << WORD_BITS) - 1))
}

/// Sets bits of `out`, from bit `to` on, that are clear, to the `count` bits
/// of `bytes` from bit `from`, a byte of `out` at a time, and returns how many
/// of them are set.
pub(crate) fn copy(
    out: &mut [u8],
    mut to: usize,
    bytes: &[u8],
    mut from: usize,
    count: usize,
) -> usize {
    let (end, mut set) = (to + count, 0);
    while to < end {
        if to.is_multiple_of(8)
            && end - to >= WORD_BITS
            && let Some(bits) = word_at(bytes, from)
            && let Some(out) = at_mut!(out, to / 8..).first_chunk_mut::<7>()
        {
            let [low @ .., _] = bits.to_le_bytes();
            *out = low;
            set += bits.count_ones() as usize;
            (to, from) = (to + WORD_BITS, from + WORD_BITS);
            continue;
        }
        let n = (8 - to % 8).min(end - to);
        let bits = bits_at(bytes, from, n);
        *at_mut!(out, to / 8) |= bits << (to % 8);
        set += bits.count_ones() as usize;
        (to, from) = (to + n, from + n);
    }
    set
}

/// How many of the `count` bits of `bytes` from bit `from` are set.
pub(crate) fn count(bytes: &[u8], from: usize, count: usize) -> usize {
    let (mut at, end, mut set) = (from, from + count, 0);
    while end - at >= WORD_BITS
        && let Some(bits) = word_at(bytes, at)
    {
        set += bits.count_ones() as usize;
        at += WORD_BITS;
    }
    let starts = (at..end).step_by(8);
    set + starts
        .map(|at| bits_at(bytes, at, (end - at).min(8)).count_ones() as usize)
        .sum::<usize>()
}

/// For each four rows' validity, which of the values that aren't null each
/// row takes, in order. A null row's is any.
#[expect(clippy::cast_possible_truncation, reason = "a bit")]
static PLACES: [[u8; 4]; 16] = {
    let mut places = [[0; 4]; 16];
    let mut bits = 0;
    while bits < 16 {
        let (mut row, mut next) = (0, 0);
        while row < 4 {
            places[bits][row] = next & 3;
            next += (bits >> row & 1) as u8;
            row += 1;
        }
        bits += 1;
    }
    places
};

/// Moves the first `valid` of `values` to the rows `validity` says aren't
/// null, in order, and sets the rest to `null`. From the end, so none is
/// written over before it's moved, and four rows at a time without a branch
/// on their validity, as nulls can be anywhere.
pub(crate) fn spread<T: Copy>(
    values: &mut [T],
    mut valid: usize,
    validity: &[u8],
    null: T,
    four: impl Fn(&[T; 4], u8) -> [T; 4],
) {
    let whole = values.len() / 8 * 8;
    for row in (whole..values.len()).rev() {
        let set = BitSlice::of(validity).get(row);
        valid -= usize::from(set);
        let value = *at!(values, valid);
        *at_mut!(values, row) = if set { value } else { null };
    }
    for (group, &bits) in at!(validity, ..whole / 8).iter().enumerate().rev() {
        // All in place already: no row before here is null.
        let start = group * 8;
        if valid == start + 8 {
            return;
        }
        let low = valid - bits.count_ones() as usize;
        let high = low + (bits & 15).count_ones() as usize;
        valid = low;
        let Some(&from) = at!(values, high..).first_chunk::<4>() else { failed!() };
        let after = four(&from, bits >> 4);
        let Some(&from) = at!(values, low..).first_chunk::<4>() else { failed!() };
        let before = four(&from, bits & 15);
        let Some(to) = at_mut!(values, start..).first_chunk_mut::<8>() else { failed!() };
        let (first, last) = to.split_at_mut(4);
        first.copy_from_slice(&before);
        last.copy_from_slice(&after);
    }
}

/// Four rows: each that `bits` says isn't null takes the next of `from`, and
/// the others are `null`.
pub(crate) fn four<T: Copy>(from: &[T; 4], bits: u8, null: T) -> [T; 4] {
    let places = PLACES[usize::from(bits & 15)];
    core::array::from_fn(|row| {
        if bits >> row & 1 == 1 { from[usize::from(places[row] & 3)] } else { null }
    })
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec::Vec;

    use super::*;

    /// `count` bytes of any bits.
    fn random(count: usize) -> Vec<u8> {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let next = |_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed.to_le_bytes()[0]
        };
        (0..count).map(next).collect()
    }

    #[test]
    fn copies_and_counts_bits_from_any_bit() {
        let bytes = random(40);
        for (to, from, len) in [(0, 0, 320), (0, 3, 300), (5, 0, 200), (7, 6, 1), (16, 9, 57)] {
            let mut out = [0; 48];
            let set = copy(&mut out, to, &bytes, from, len);
            let bit = |i: usize| BitSlice::of(&bytes[..]).get(from + i);
            assert!((0..len).all(|i| BitSlice::of(&out[..]).get(to + i) == bit(i)));
            assert_eq!(set, (0..len).filter(|&i| bit(i)).count());
            assert_eq!(count(&bytes, from, len), set);
            assert_eq!(out.iter().map(|byte| byte.count_ones() as usize).sum::<usize>(), set);
        }
    }

    #[test]
    fn spreads_values_to_rows_not_null() {
        // The second of these has its first bytes' rows all valid.
        for validity in [random(5), [&[0xff, 0xff][..], &random(3)].concat()] {
            for rows in [40, 37, 8, 3] {
                let set = |row: usize| BitSlice::of(&validity[..]).get(row);
                let mut next = 0..;
                let want: Vec<i64> =
                    (0..rows).map(|row| if set(row) { next.next().unwrap() } else { 0 }).collect();
                let valid = (0..rows).filter(|&row| set(row)).count();
                let mut values: Vec<i64> = (0..40).take(rows).collect();
                let wide = |from: &[i64; 4], bits| pipit_kernel::decode::spread(from, bits);
                spread(&mut values, valid, &validity, 0, wide);
                assert_eq!(values, want);
                let mut values: Vec<i64> = (0..40).take(rows).collect();
                spread(&mut values, valid, &validity, 0, |from, bits| four(from, bits, 0));
                assert_eq!(values, want);
            }
        }
    }
}
