//! Moving values to the rows a validity bitmap says aren't null.

use pipit_kernel::containers::BitSlice;

/// Moves the first `valid` of `values` to the rows `validity` says aren't
/// null, in order, and sets the rest to `null`. From the end, so none is
/// written over before it's moved. Each value is `w` bytes.
pub(crate) fn spread(values: &mut [u8], w: usize, mut valid: usize, validity: &[u8], null: u64) {
    let (null, mut row) = (null.to_le_bytes(), values.len() / w);
    // Once the rows left are all valid, their values are already there.
    while row > valid {
        let n = if row.is_multiple_of(8) && *at!(validity, row / 8 - 1) == 0xFF { 8 } else { 1 };
        if n == 8 || BitSlice::of(validity).get(row - 1) {
            let (from, to) = ((valid - n) * w, (row - n) * w);
            match n * w {
                4 => values.copy_within(from..from + 4, to),
                8 => values.copy_within(from..from + 8, to),
                32 => values.copy_within(from..from + 32, to),
                64 => values.copy_within(from..from + 64, to),
                len => values.copy_within(from..from + len, to),
            }
            (valid, row) = (valid - n, row - n);
        } else {
            row -= 1;
            at_mut!(values, row * w..(row + 1) * w).copy_from_slice(at!(null, ..w));
        }
    }
}
