//! `RowLayout`: rows laid out in fixed-width slots whose bytes compare as
//! their values do, as Perfetto's `core/common/row_layout.h` lays them out.
//! After Arrow's row format:
//! <https://arrow.apache.org/blog/2022/11/07/multi-column-sorts-in-arrow-rust-part-2/>

use crate::allocator::AllocError;
use crate::containers::SmallVec;
use crate::env::Env;
use crate::ordered::{float_key, key_if, key_value};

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
