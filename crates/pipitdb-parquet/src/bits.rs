//! Moving values to the rows a validity bitmap says aren't null.

use pipit_kernel::containers::BitSlice;

/// Moves the first `valid` of `values` to the rows `validity` says aren't
/// null, in order, and sets the rest to `null`. From the end, a byte of
/// validity at a time, so none is written over before it's moved: a byte
/// of rows all null or all not is filled or moved at once.
pub(crate) fn spread<T: Copy>(values: &mut [T], mut valid: usize, validity: &[u8], null: T) {
    let mut end = values.len();
    while end > 0 {
        let start = (end - 1) / 8 * 8;
        let n = end - start;
        let all = low_bits(n);
        let byte = *at!(validity, start / 8) & all;
        if byte == all {
            valid -= n;
            values.copy_within(valid..valid + n, start);
        } else if byte == 0 {
            at_mut!(values, start..end).fill(null);
        } else {
            for row in (start..end).rev() {
                let value = if BitSlice::of(validity).get(row) {
                    valid -= 1;
                    *at!(values, valid)
                } else {
                    null
                };
                *at_mut!(values, row) = value;
            }
        }
        end = start;
    }
}

/// ORs `n` bits of `from`, from bit `at`, into `to`, from bit `into`, whose
/// bits there are 0, 8 at a time, and returns how many are set.
#[expect(clippy::cast_possible_truncation, reason = "bytes of a window")]
pub(crate) fn copy_bits(to: &mut [u8], into: usize, from: &[u8], at: usize, n: usize) -> usize {
    let mut ones = 0;
    let mut i = 0;
    while i < n {
        let take = (n - i).min(8);
        let (byte, bit) = ((at + i) / 8, (at + i) % 8);
        let next = from.get(byte + 1).copied().unwrap_or(0);
        let window = u16::from(*at!(from, byte)) | u16::from(next) << 8;
        let bits = (window >> bit) as u8 & low_bits(take);
        ones += bits.count_ones() as usize;
        let (byte, bit) = ((into + i) / 8, (into + i) % 8);
        let wide = u16::from(bits) << bit;
        *at_mut!(to, byte) |= wide as u8;
        if bit + take > 8 {
            *at_mut!(to, byte + 1) |= (wide >> 8) as u8;
        }
        i += take;
    }
    ones
}

/// A byte with its low `n` bits set, `n` at most 8.
fn low_bits(n: usize) -> u8 {
    u8::MAX >> (8 - n)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    /// Validity patterns of 0 to 30 rows, mixing whole bytes of each kind.
    fn patterns() -> std::vec::Vec<std::vec::Vec<bool>> {
        (0..30)
            .flat_map(|rows| {
                (0..6_usize).map(move |seed| {
                    (0..rows)
                        .map(|row| match seed {
                            0 => true,
                            1 => false,
                            2 => row % 3 != 0,
                            3 => !(9..=20).contains(&row),
                            4 => row % 8 >= 4,
                            _ => (row * 7 + seed) % 5 < 2,
                        })
                        .collect()
                })
            })
            .collect()
    }

    fn bitmap(bits: &[bool]) -> std::vec::Vec<u8> {
        let mut out = std::vec![0_u8; bits.len().div_ceil(8) + 1];
        for (i, &bit) in bits.iter().enumerate() {
            BitSlice::of_mut(&mut out).set_if(i, bit);
        }
        out
    }

    #[test]
    fn spreads_values_to_rows_not_null() {
        for valid in patterns() {
            let count = valid.iter().filter(|&&v| v).count();
            let mut values: std::vec::Vec<i64> = (0..).take(valid.len()).collect();
            spread(&mut values, count, &bitmap(&valid), -1);
            let mut next = 0;
            let want: std::vec::Vec<i64> = valid
                .iter()
                .map(|&v| {
                    if v {
                        next += 1;
                        next - 1
                    } else {
                        -1
                    }
                })
                .collect();
            assert_eq!(values, want, "{valid:?}");
        }
    }

    #[test]
    fn copies_bits_between_any_offsets() {
        for bits in patterns() {
            let from = bitmap(&bits);
            for into in 0..10 {
                let mut to = std::vec![0_u8; (into + bits.len()).div_ceil(8) + 1];
                let ones = copy_bits(&mut to, into, &from, 0, bits.len());
                assert_eq!(ones, bits.iter().filter(|&&b| b).count());
                for (i, &bit) in bits.iter().enumerate() {
                    assert_eq!(BitSlice::of(&to).get(into + i), bit);
                }
            }
        }
        // From an offset into the source too.
        let from = [0b1011_0110_u8, 0b0000_0101];
        let mut to = [0_u8; 2];
        assert_eq!(copy_bits(&mut to, 3, &from, 1, 9), 6);
        assert_eq!(to, [0b1101_1000, 0b0000_0110]);
    }
}
