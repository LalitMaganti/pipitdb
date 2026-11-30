//! The float functions the SQL ones are built on: libm's, plus rounding to
//! a number of decimal places.

pub use libm::{ceil, exp, floor, log as ln, log2, log10, pow, round, sqrt, trunc};

/// `round(x, digits)`: `x` rounded to `digits` decimal places, or to tens,
/// hundreds and so on if `digits` is negative.
pub fn round_to(x: f64, digits: f64) -> f64 {
    to_digits(x, digits, round)
}

/// `trunc(x, digits)`, as `round_to`, towards 0.
pub fn trunc_to(x: f64, digits: f64) -> f64 {
    to_digits(x, digits, trunc)
}

/// `x` to `digits` decimal places, as `whole` takes a double to a whole
/// number.
fn to_digits(x: f64, digits: f64, whole: fn(f64) -> f64) -> f64 {
    let digits = trunc(digits);
    if digits.is_nan() || digits == 0.0 {
        return whole(x);
    }
    if digits < 0.0 {
        // Past 10^308, a double is no number of tens.
        if digits < -308.0 {
            return 0.0;
        }
        let scale = libm::pow(10.0, -digits);
        return whole(x / scale) * scale;
    }
    if digits >= 22.0 {
        return x;
    }
    let scale = libm::pow(10.0, digits);
    let scaled = x * scale;
    // Past 2^52, a double has no fraction to take off.
    if scaled.is_nan() || scaled.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }
    whole(scaled) / scale
}
