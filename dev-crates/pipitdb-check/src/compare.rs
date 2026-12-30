//! Value encoding, hashing, and DuckDB-vs-pipitdb result comparison.
//!
//! Cell wire encoding (shared with the Python recorder):
//! - `n` — NULL
//! - `i<signed decimal>` — 64-bit integer
//! - `d<16 lowercase hex chars>` — big-endian IEEE 754 `f64` bits
//! - `s<lowercase hex>` — UTF-8 / raw bytes

use std::fmt::Write as _;

use pipitdb::Value;

/// Relative tolerance for floating-point comparisons (absorbs summation order
/// differences in aggregates and transcendental math).
const FLOAT_REL_TOL: f64 = 1e-12;
/// Absolute tolerance near zero.
const FLOAT_ABS_TOL: f64 = 1e-12;

/// Decoded cell value for comparison.
#[derive(Clone, Debug)]
pub enum Cell {
    /// SQL NULL.
    Null,
    /// 64-bit signed integer.
    Int(i64),
    /// 64-bit floating-point number (with `-0.0` normalized to `+0.0`).
    Float(f64),
    /// Byte string.
    Bytes(Vec<u8>),
}

/// Encodes a `pipitdb::Value` into the shared wire representation.
pub fn encode_value(value: &Value) -> String {
    match value {
        Value::Null => "n".into(),
        Value::Int64(v) => format!("i{v}"),
        Value::Float64(v) => {
            let normalized = if *v == 0.0 { 0.0_f64 } else { *v };
            format!("d{:016x}", normalized.to_bits())
        }
        Value::String(bytes) => {
            let mut out = String::with_capacity(1 + bytes.len() * 2);
            out.push('s');
            for &b in bytes {
                let _ = write!(out, "{b:02x}");
            }
            out
        }
    }
}

/// Decodes a wire-encoded cell string.
pub fn decode_cell(raw: &str) -> Result<Cell, String> {
    let mut chars = raw.chars();
    let Some(tag) = chars.next() else {
        return Err("empty cell encoding".into());
    };
    let rest = chars.as_str();
    match tag {
        'n' => Ok(Cell::Null),
        'i' => rest.parse::<i64>().map(Cell::Int).map_err(|e| format!("bad int cell `{raw}`: {e}")),
        'd' => u64::from_str_radix(rest, 16)
            .map(|bits| {
                let f = f64::from_bits(bits);
                Cell::Float(if f == 0.0 { 0.0 } else { f })
            })
            .map_err(|e| format!("bad float cell `{raw}`: {e}")),
        's' => {
            if !rest.len().is_multiple_of(2) {
                return Err(format!("odd hex length in string cell `{raw}`"));
            }
            let mut bytes = Vec::with_capacity(rest.len() / 2);
            for i in (0..rest.len()).step_by(2) {
                let byte = u8::from_str_radix(&rest[i..i + 2], 16)
                    .map_err(|e| format!("bad hex in string cell `{raw}`: {e}"))?;
                bytes.push(byte);
            }
            Ok(Cell::Bytes(bytes))
        }
        _ => Err(format!("unknown cell tag `{tag}` in `{raw}`")),
    }
}

/// Computes a deterministic 64-bit FNV-1a hash of one encoded row.
pub fn hash_row(row: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for cell in row {
        for &b in cell.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        // Field separator.
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Order-independent multiset hash of rows (wrapping sum of per-row hashes),
/// formatted as 16 lowercase hex digits.
pub fn multiset_hash(rows: &[Vec<String>]) -> String {
    let mut acc: u64 = 0;
    for row in rows {
        acc = acc.wrapping_add(hash_row(row));
    }
    format!("{acc:016x}")
}

/// Checks whether two decoded cells are equal under our differential rules:
/// - `NULL == NULL`
/// - `NaN == NaN`, `-0.0 == +0.0`
/// - Finite floats within `FLOAT_ABS_TOL` or `FLOAT_REL_TOL`
/// - Int vs Float comparison when DuckDB widens an aggregate (e.g. `SUM` / `AVG`)
pub fn cells_match(expected: &Cell, actual: &Cell) -> bool {
    match (expected, actual) {
        (Cell::Null, Cell::Null) => true,
        (Cell::Int(a), Cell::Int(b)) => a == b,
        (Cell::Float(a), Cell::Float(b)) => floats_match(*a, *b),
        (Cell::Bytes(a), Cell::Bytes(b)) => a == b,
        (Cell::Float(a), Cell::Int(b)) | (Cell::Int(b), Cell::Float(a)) => {
            #[expect(clippy::cast_precision_loss, reason = "cross-type float tolerance check")]
            let bf = *b as f64;
            floats_match(*a, bf)
        }
        _ => false,
    }
}

fn floats_match(a: f64, b: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.to_bits() == b.to_bits() {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let diff = (a - b).abs();
    diff <= FLOAT_ABS_TOL || diff <= FLOAT_REL_TOL * a.abs().max(b.abs())
}

fn cell_sort_key(cell: &Cell) -> (u8, i64, u64, &[u8]) {
    match cell {
        Cell::Null => (0, 0, 0, &[]),
        Cell::Int(v) => (1, *v, 0, &[]),
        Cell::Float(v) => {
            // Total ordering for floats: NaN last, -0.0 already normalized.
            let bits = if v.is_nan() {
                u64::MAX
            } else {
                let b = v.to_bits();
                if b & (1_u64 << 63) != 0 { !b } else { b ^ (1_u64 << 63) }
            };
            (2, 0, bits, &[])
        }
        Cell::Bytes(b) => (3, 0, 0, b.as_slice()),
    }
}

fn rows_match_slice(expected: &[Cell], actual: &[Cell]) -> bool {
    expected.len() == actual.len()
        && expected.iter().zip(actual.iter()).all(|(e, a)| cells_match(e, a))
}

fn format_row(row: &[Cell]) -> String {
    let parts: Vec<String> = row
        .iter()
        .map(|c| match c {
            Cell::Null => "NULL".into(),
            Cell::Int(v) => v.to_string(),
            Cell::Float(v) => format!("{v}"),
            Cell::Bytes(b) => format!("'{}'", String::from_utf8_lossy(b)),
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

/// Compares encoded DuckDB rows against encoded `pipitdb` rows.
/// Returns `Ok(())` on match, or `Err(diff_summary)` on mismatch.
pub fn compare_rows(
    expected_raw: &[Vec<String>],
    actual_raw: &[Vec<String>],
    ordered: bool,
) -> Result<(), String> {
    if expected_raw.len() != actual_raw.len() {
        return Err(format!(
            "row count mismatch: duckdb={} pipitdb={}",
            expected_raw.len(),
            actual_raw.len()
        ));
    }
    let mut expected: Vec<Vec<Cell>> = expected_raw
        .iter()
        .map(|r| r.iter().map(|c| decode_cell(c)).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    let mut actual: Vec<Vec<Cell>> = actual_raw
        .iter()
        .map(|r| r.iter().map(|c| decode_cell(c)).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;

    if !ordered {
        let cmp = |a: &Vec<Cell>, b: &Vec<Cell>| {
            for (ca, cb) in a.iter().zip(b.iter()) {
                let ord = cell_sort_key(ca).cmp(&cell_sort_key(cb));
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            a.len().cmp(&b.len())
        };
        expected.sort_by(cmp);
        actual.sort_by(cmp);
    }

    for (idx, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        if !rows_match_slice(e, a) {
            return Err(format!(
                "mismatch at row {idx} (ordered={ordered}):\n  duckdb : {}\n  pipitdb: {}",
                format_row(e),
                format_row(a)
            ));
        }
    }
    Ok(())
}
