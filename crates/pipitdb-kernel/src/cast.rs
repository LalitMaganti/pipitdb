//! `CAST(x AS type)`: conversions between integer, double, string, and
//! boolean types, behind the `cast` feature so minimal builds don't pay for
//! float parsing and formatting.

use core::fmt::{self, Write as _};

use crate::column::{ColumnView, DataType};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::error::Error;
use crate::expression::validity_of;
use crate::query::SMALL_VEC_MAX;
use crate::selection::{Kept, Selection};

/// Target type of [`Builder::cast`](crate::query::Builder::cast).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum CastTarget {
    /// 64-bit signed integer (`INT64` / `BIGINT` / `INT` / `INTEGER`).
    Int64 = 0,
    /// 64-bit IEEE-754 float (`FLOAT64` / `DOUBLE` / `FLOAT` / `REAL`).
    Float64 = 1,
    /// UTF-8 byte string (`STRING` / `VARCHAR` / `TEXT`).
    String = 2,
    /// Boolean stored as `Int64` `0` or `1` (`BOOL` / `BOOLEAN`).
    Bool = 3,
}

impl CastTarget {
    /// The kernel [`DataType`] produced by casting to `self`.
    pub const fn data_type(self) -> DataType {
        match self {
            CastTarget::Int64 | CastTarget::Bool => DataType::Int64,
            CastTarget::Float64 => DataType::Float64,
            CastTarget::String => DataType::String,
        }
    }

    pub(crate) fn from_u32(value: u32) -> CastTarget {
        match value {
            0 => CastTarget::Int64,
            1 => CastTarget::Float64,
            2 => CastTarget::String,
            3 => CastTarget::Bool,
            _ => failed!(),
        }
    }
}

/// Evaluates `CAST(input AS target)`, skipping conversion errors on rows that
/// are null or not kept by `selection`.
pub(crate) fn eval(
    context: &mut Context,
    input: &ColumnView,
    target: CastTarget,
    selection: &Selection,
) -> Result<ColumnView, Error> {
    match (input.data_type(), target) {
        (DataType::Int64, CastTarget::Int64)
        | (DataType::Float64, CastTarget::Float64)
        | (DataType::String, CastTarget::String) => Ok(input.clone()),
        (_, CastTarget::Int64) => cast_to_int64(context, input, selection),
        (_, CastTarget::Float64) => cast_to_float64(context, input, selection),
        (_, CastTarget::Bool) => cast_to_bool(context, input, selection),
        (_, CastTarget::String) => cast_to_string(context, input, selection),
    }
}

/// Linear cursor over `selection` for scanning rows `0..rows` in O(N) time.
enum KeptCursor<'a> {
    Prefix(u32),
    Select(&'a [u16], usize),
    None,
}

impl<'a> KeptCursor<'a> {
    fn new(selection: &'a Selection) -> KeptCursor<'a> {
        match selection.kept() {
            Kept::Prefix => KeptCursor::Prefix(selection.len()),
            Kept::Select(kept) => KeptCursor::Select(kept, 0),
            Kept::None => KeptCursor::None,
        }
    }

    #[inline]
    fn next_is_kept(&mut self, row: u32) -> bool {
        match self {
            KeptCursor::Prefix(len) => row < *len,
            KeptCursor::Select(kept, cursor) => {
                if *cursor < kept.len() && u32::from(*at!(*kept, *cursor)) == row {
                    *cursor += 1;
                    true
                } else {
                    false
                }
            }
            KeptCursor::None => false,
        }
    }
}

/// Rounds `x` half away from zero into `i64`, returning `None` if non-finite
/// or out of `i64` range.
fn float_to_int64(x: f64) -> Option<i64> {
    if !x.is_finite() || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&x) {
        return None;
    }
    if !(-4_503_599_627_370_496.0..4_503_599_627_370_496.0).contains(&x) {
        #[expect(clippy::cast_possible_truncation, reason = "exact integer in i64 range")]
        return Some(x as i64);
    }
    #[expect(clippy::cast_possible_truncation, reason = "|x| < 2^52")]
    let trunc = x as i64;
    #[expect(clippy::cast_precision_loss, reason = "|trunc| < 2^52, exact")]
    let frac = x - trunc as f64;
    Some(if frac >= 0.5 {
        trunc + 1
    } else if frac <= -0.5 {
        trunc - 1
    } else {
        trunc
    })
}

fn cast_to_int64(
    context: &mut Context,
    input: &ColumnView,
    selection: &Selection,
) -> Result<ColumnView, Error> {
    let rows = input.row_count() as usize;
    let validity = validity_of(context, &[input])?;
    let mut out = context.values::<i64>(rows)?;
    let mut kept = KeptCursor::new(selection);
    match input.data_type() {
        DataType::Float64 => {
            let src = input.float64s();
            for row in 0..rows {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                let r = row as u32;
                if !kept.next_is_kept(r) || input.is_null(r) {
                    out.push(0);
                } else {
                    out.push(float_to_int64(*at!(src, row)).ok_or(Error::Overflow)?);
                }
            }
        }
        DataType::String => {
            let strings = input.string_values();
            for row in 0..rows {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                let r = row as u32;
                if !kept.next_is_kept(r) || input.is_null(r) {
                    out.push(0);
                } else {
                    let s = core::str::from_utf8(strings.get(row)).map_err(|_| Error::Overflow)?;
                    let v = s.trim_ascii().parse::<i64>().map_err(|_| Error::Overflow)?;
                    out.push(v);
                }
            }
        }
        DataType::Int64 => failed!(),
    }
    Ok(ColumnView::new(context, DataType::Int64, out.finish(), validity)?)
}

fn cast_to_float64(
    context: &mut Context,
    input: &ColumnView,
    selection: &Selection,
) -> Result<ColumnView, Error> {
    let rows = input.row_count() as usize;
    let validity = validity_of(context, &[input])?;
    let mut out = context.values::<f64>(rows)?;
    match input.data_type() {
        DataType::Int64 => {
            let src = input.int64s();
            #[expect(clippy::cast_precision_loss, reason = "SQL INT64 to DOUBLE")]
            out.extend(src.iter().map(|&v| v as f64));
        }
        DataType::String => {
            let strings = input.string_values();
            let mut kept = KeptCursor::new(selection);
            for row in 0..rows {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                let r = row as u32;
                if !kept.next_is_kept(r) || input.is_null(r) {
                    out.push(0.0);
                } else {
                    let s = core::str::from_utf8(strings.get(row)).map_err(|_| Error::Overflow)?;
                    let v = s.trim_ascii().parse::<f64>().map_err(|_| Error::Overflow)?;
                    out.push(v);
                }
            }
        }
        DataType::Float64 => failed!(),
    }
    Ok(ColumnView::new(context, DataType::Float64, out.finish(), validity)?)
}

fn parse_bool(bytes: &[u8]) -> Option<i64> {
    let trimmed = bytes.trim_ascii();
    if trimmed.eq_ignore_ascii_case(b"true")
        || trimmed.eq_ignore_ascii_case(b"t")
        || trimmed == b"1"
        || trimmed.eq_ignore_ascii_case(b"yes")
        || trimmed.eq_ignore_ascii_case(b"y")
        || trimmed.eq_ignore_ascii_case(b"on")
    {
        Some(1)
    } else if trimmed.eq_ignore_ascii_case(b"false")
        || trimmed.eq_ignore_ascii_case(b"f")
        || trimmed == b"0"
        || trimmed.eq_ignore_ascii_case(b"no")
        || trimmed.eq_ignore_ascii_case(b"n")
        || trimmed.eq_ignore_ascii_case(b"off")
    {
        Some(0)
    } else {
        None
    }
}

fn cast_to_bool(
    context: &mut Context,
    input: &ColumnView,
    selection: &Selection,
) -> Result<ColumnView, Error> {
    let rows = input.row_count() as usize;
    let validity = validity_of(context, &[input])?;
    let mut out = context.values::<i64>(rows)?;
    match input.data_type() {
        DataType::Int64 => out.extend(input.int64s().iter().map(|&v| i64::from(v != 0))),
        DataType::Float64 => out.extend(input.float64s().iter().map(|&v| i64::from(v != 0.0))),
        DataType::String => {
            let strings = input.string_values();
            let mut kept = KeptCursor::new(selection);
            for row in 0..rows {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                let r = row as u32;
                if !kept.next_is_kept(r) || input.is_null(r) {
                    out.push(0);
                } else {
                    out.push(parse_bool(strings.get(row)).ok_or(Error::Overflow)?);
                }
            }
        }
    }
    Ok(ColumnView::new(context, DataType::Int64, out.finish(), validity)?)
}

/// `fmt::Write` adapter into a `SmallVec<u8>` backed by the query's `Env`.
struct Writer<'a>(&'a mut SmallVec<u8>);

impl fmt::Write for Writer<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.extend_from_slice(s.as_bytes()).map_err(|_| fmt::Error)
    }
}

fn cast_to_string(
    context: &mut Context,
    input: &ColumnView,
    selection: &Selection,
) -> Result<ColumnView, Error> {
    let rows = input.row_count() as usize;
    let validity = validity_of(context, &[input])?;
    let mut words = context.values::<u64>(rows)?;
    let mut out = SmallVec::<u8>::new(context.env(), SMALL_VEC_MAX)?;
    out.extend_from_slice(&[0; 4])?;
    let mut kept = KeptCursor::new(selection);
    for row in 0..rows {
        #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
        let r = row as u32;
        if !kept.next_is_kept(r) || input.is_null(r) {
            words.push(0);
            continue;
        }
        let start = out.len();
        out.extend_from_slice(&[0; 4])?;
        match input.data_type() {
            DataType::Int64 => {
                write!(Writer(&mut out), "{}", *at!(input.int64s(), row))
                    .map_err(|_| Error::OutOfMemory)?;
            }
            DataType::Float64 => {
                let v = *at!(input.float64s(), row);
                write!(Writer(&mut out), "{v}").map_err(|_| Error::OutOfMemory)?;
                let written = at!(&*out, start + 4..);
                if v.is_finite() && !written.iter().any(|&b| matches!(b, b'.' | b'e' | b'E')) {
                    out.extend_from_slice(b".0")?;
                }
            }
            DataType::String => failed!(),
        }
        let len = out.len() - start - 4;
        #[expect(clippy::cast_possible_truncation, reason = "at most `1 << 31` bytes")]
        at_mut!(out, start..start + 4).copy_from_slice(&(len as u32).to_le_bytes());
        words.push(start as u64);
    }
    let mut bytes = context.bytes::<u8>(out.len())?;
    bytes.extend_from_slice(&out);
    Ok(ColumnView::strings(context, words.finish(), bytes.finish(), validity)?)
}
