//! Words that order as integers do as their values do: a double's bits, so
//! sorts, filters and aggregates compare doubles as integers, and a sort
//! key's, which orders unsigned.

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
