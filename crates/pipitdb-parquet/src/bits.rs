//! Moving values to the rows a validity bitmap says aren't null.

use pipit_kernel::containers::BitSlice;

/// Moves the first `valid` of `values` to the rows `validity` says aren't
/// null, in order, and sets the rest to `null`. From the end, so none is
/// written over before it's moved.
pub(crate) fn spread<T: Copy>(values: &mut [T], mut valid: usize, validity: &[u8], null: T) {
    let mut row = values.len();
    // Once the rows left are all valid, their values are already there.
    while row > valid {
        if row.is_multiple_of(8) && *at!(validity, row / 8 - 1) == 0xFF {
            values.copy_within(valid - 8..valid, row - 8);
            valid -= 8;
            row -= 8;
            continue;
        }
        row -= 1;
        let value = if BitSlice::of(validity).get(row) {
            valid -= 1;
            *at!(values, valid)
        } else {
            null
        };
        *at_mut!(values, row) = value;
    }
}
