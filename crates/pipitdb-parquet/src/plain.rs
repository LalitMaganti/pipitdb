//! Parquet's plain encoding: values one after another, fixed-width ones as
//! they are, strings each after its length.

use pipit_kernel::buffer::Unwritten;

use crate::Error;
use crate::footer::{Column, Logical, Physical};

/// Decodes `count` plain fixed-width values of `column` from `bytes` at
/// `at`, writing them next to `out` as words, and returns where they end.
pub(crate) fn words(
    column: Column,
    bytes: &[u8],
    at: usize,
    count: usize,
    out: &mut Unwritten<i64>,
) -> Result<usize, Error> {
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

/// The plain fixed-width value of `column` at `at` in `bytes`, as a word.
pub(crate) fn word(column: Column, bytes: &[u8], at: usize) -> Result<i64, Error> {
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

/// Finds the first `valid` plain strings in `bytes` from `at`, a length and
/// then its bytes each, writing where each is next to `words`, and returns
/// where they end.
pub(crate) fn string_words(
    bytes: &[u8],
    mut at: usize,
    words: &mut Unwritten<u64>,
    valid: usize,
) -> Result<usize, Error> {
    for _ in 0..valid {
        let len = length(bytes, at)?;
        // `length` found `at + 4` in `bytes`, and a sum could overflow on
        // 32-bit targets.
        if len > bytes.len() - at - 4 {
            return Err(Error::Corrupt);
        }
        let Ok(start) = u32::try_from(at) else { return Err(Error::Unsupported) };
        words.push(u64::from(start));
        at += 4 + len;
    }
    Ok(at)
}

/// How many bytes a plain fixed-width value takes.
pub(crate) fn width(physical: Physical) -> usize {
    if matches!(physical, Physical::Int32 | Physical::Float) { 4 } else { 8 }
}

/// The little-endian `u32` length at `at`.
pub(crate) fn length(bytes: &[u8], at: usize) -> Result<usize, Error> {
    let len = bytes.get(at..at + 4).ok_or(Error::Corrupt)?;
    Ok(u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize)
}
