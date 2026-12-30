//! Parquet's plain encoding: values one after another, fixed-width ones as
//! they are, strings each after its length.

use pipit_kernel::containers::Unwritten;

use crate::Error;
use crate::footer::{Column, Logical, Physical};

/// Decodes `count` plain fixed-width values of `column` from `bytes` at
/// `at` (a bit offset for `Boolean`, byte offset otherwise), writing them
/// next to `out` as words, and returns where they end.
pub(crate) fn words(
    column: Column,
    bytes: &[u8],
    at: usize,
    count: usize,
    out: &mut Unwritten<i64>,
) -> Result<usize, Error> {
    if column.physical == Physical::Boolean {
        let end = at.checked_add(count).ok_or(Error::Corrupt)?;
        if end.div_ceil(8) > bytes.len() {
            return Err(Error::Corrupt);
        }
        for b in at..end {
            out.push(i64::from((*at!(bytes, b / 8) >> (b % 8)) & 1));
        }
        return Ok(end);
    }
    let end = at + count * width(column.physical);
    let bytes = bytes.get(at..end).ok_or(Error::Corrupt)?;
    let (fours, eights) = (bytes.as_chunks::<4>().0.iter(), bytes.as_chunks::<8>().0.iter());
    match column.physical {
        Physical::Int32 if column.logical == Logical::Unsigned => {
            out.extend(fours.map(|&value| i64::from(u32::from_le_bytes(value))));
        }
        Physical::Int32 => out.extend(fours.map(|&value| i64::from(i32::from_le_bytes(value)))),
        Physical::Float => out.extend(
            fours.map(|&value| f64::from(f32::from_le_bytes(value)).to_bits().cast_signed()),
        ),
        _ => out.extend(eights.map(|&value| i64::from_le_bytes(value))),
    }
    Ok(end)
}

/// The plain fixed-width value of `column` at `at` (a bit offset for
/// `Boolean`, byte offset otherwise) in `bytes`, as a word.
#[inline(never)]
pub(crate) fn word(column: Column, bytes: &[u8], at: usize) -> Result<i64, Error> {
    if column.physical == Physical::Boolean {
        let byte = *bytes.get(at / 8).ok_or(Error::Corrupt)?;
        return Ok(i64::from((byte >> (at % 8)) & 1));
    }
    let four = || bytes.get(at..).and_then(<[u8]>::first_chunk::<4>).ok_or(Error::Corrupt);
    Ok(match column.physical {
        Physical::Int32 if column.logical == Logical::Unsigned => {
            i64::from(u32::from_le_bytes(*four()?))
        }
        Physical::Int32 => i64::from(i32::from_le_bytes(*four()?)),
        Physical::Float => f64::from(f32::from_le_bytes(*four()?)).to_bits().cast_signed(),
        _ => {
            let eight = bytes.get(at..).and_then(<[u8]>::first_chunk::<8>);
            i64::from_le_bytes(*eight.ok_or(Error::Corrupt)?)
        }
    })
}

/// How many units a plain fixed-width value takes: bits for `Boolean`, bytes
/// otherwise.
pub(crate) fn width(physical: Physical) -> usize {
    match physical {
        Physical::Boolean => 1,
        Physical::Int32 | Physical::Float => 4,
        _ => 8,
    }
}

/// The little-endian `u32` length at `at`.
pub(crate) fn length(bytes: &[u8], at: usize) -> Result<usize, Error> {
    let len = bytes.get(at..at + 4).ok_or(Error::Corrupt)?;
    Ok(u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize)
}
