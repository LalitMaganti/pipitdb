//! `Value`: one cell, and comparing results as rows of them.

use std::cmp::Ordering;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, serde::Serialize, serde::Deserialize)]
pub enum Type {
    Int,
    Double,
    Str,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Value {
    Null,
    Int(i64),
    Double(#[serde(with = "bits")] f64),
    Str(Vec<u8>),
}

impl Value {
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// The text a report shows, a double's sign and NaN kept.
    pub fn show(&self) -> String {
        match self {
            Value::Null => "NULL".into(),
            Value::Int(i) => i.to_string(),
            Value::Double(d) if d.is_nan() && d.is_sign_negative() => "-NaN".into(),
            Value::Double(d) => format!("{d:?}"),
            Value::Str(s) if s.len() > 40 => format!("'{}...'({} bytes)", lossy(&s[..40]), s.len()),
            Value::Str(s) => format!("'{}'", lossy(s)),
        }
    }

    fn number(&self) -> f64 {
        match self {
            Value::Int(i) => *i as f64,
            Value::Double(d) => *d,
            _ => f64::NAN,
        }
    }
}

fn lossy(s: &[u8]) -> String {
    String::from_utf8_lossy(s).escape_debug().to_string().replace('\'', "''")
}

/// A total order for sorting rows: NULL first, numbers by value with -0 as 0
/// and NaN above all, as DuckDB orders them, then strings by bytes.
pub fn order(a: &Value, b: &Value) -> Ordering {
    let rank = |v: &Value| match v {
        Value::Null => 0,
        Value::Int(_) | Value::Double(_) => 1,
        Value::Str(_) => 2,
    };
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Str(x), Value::Str(y)) => x.cmp(y),
        (Value::Int(_) | Value::Double(_), Value::Int(_) | Value::Double(_)) => {
            let (x, y) = (a.number(), b.number());
            x.is_nan().cmp(&y.is_nan()).then(x.partial_cmp(&y).unwrap_or(Ordering::Equal))
        }
        _ => rank(a).cmp(&rank(b)),
    }
}

fn row_order(a: &[Value], b: &[Value]) -> Ordering {
    a.iter().zip(b).map(|(x, y)| order(x, y)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
}

/// Whether `a`, pipitdb's, and `b`, DuckDB's, are the same value. A sum or
/// average of doubles may differ by its `scale`, the sum of the magnitudes
/// added, times a small factor.
#[expect(clippy::float_cmp, reason = "equal is the first test, tolerance the next")]
pub fn same(a: &Value, b: &Value, scale: Option<&Value>) -> bool {
    // Adding in another order may overflow, or not, past huge magnitudes.
    let unbounded = matches!(scale, Some(Value::Double(s)) if !(s.is_finite() && *s < 1e300));
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Int(_) | Value::Double(_), Value::Int(_) | Value::Double(_)) => {
            let (x, y) = (a.number(), b.number());
            if x == y || (x.is_nan() && y.is_nan()) || unbounded {
                return true;
            }
            if !x.is_finite() || !y.is_finite() {
                return false;
            }
            let tolerance = match scale {
                Some(Value::Double(s)) => 1e-10 * s,
                _ => 0.0,
            };
            (x - y).abs() <= (1e-9 * x.abs().max(y.abs())).max(tolerance)
        }
        _ => false,
    }
}

fn same_row(a: &[Value], b: &[Value], scales: &[Option<usize>]) -> bool {
    a.len() == scales.len()
        && a.iter().zip(b).zip(scales).all(|((x, y), s)| same(x, y, s.and_then(|s| b.get(s))))
}

pub fn show_row(row: &[Value]) -> String {
    let cells: Vec<String> = row.iter().map(Value::show).collect();
    format!("({})", cells.join(", "))
}

/// Whether pipitdb's rows match DuckDB's as multisets. DuckDB's rows end in
/// the bounds `scales` points at; with `subset`, pipitdb's need only be some.
pub fn compare(
    ours: &[Vec<Value>],
    theirs: &[Vec<Value>],
    scales: &[Option<usize>],
    subset: bool,
) -> Result<(), String> {
    let width = scales.len();
    if let Some(row) = ours.iter().find(|r| r.len() != width) {
        return Err(format!("pipitdb row has {} columns, expected {width}", row.len()));
    }
    if !subset && ours.len() != theirs.len() {
        return Err(format!("{} rows, DuckDB has {}", ours.len(), theirs.len()));
    }
    // Rows that match exactly first, so one within tolerance of another
    // doesn't take the row that matches exactly.
    // -0 as 0 and every NaN alike, as `same` takes them.
    let key = |row: &[Value]| -> Vec<String> {
        let plain = |v: &Value| match v {
            Value::Double(d) if *d == 0.0 || d.is_nan() => Value::Double(d.abs()).show(),
            v => v.show(),
        };
        row.iter().take(width).map(plain).collect()
    };
    let mut exact = std::collections::HashMap::<Vec<String>, Vec<usize>>::new();
    for (i, t) in theirs.iter().enumerate() {
        exact.entry(key(t)).or_default().push(i);
    }
    let mut used = vec![false; theirs.len()];
    let mut rest = Vec::new();
    for row in ours {
        match exact.get_mut(&key(row)).and_then(Vec::pop) {
            Some(i) => used[i] = true,
            None => rest.push(row),
        }
    }
    for row in rest {
        let found = (0..theirs.len()).find(|&i| !used[i] && same_row(row, &theirs[i], scales));
        match found {
            Some(i) => used[i] = true,
            None => return Err(format!("pipitdb row {} not in DuckDB's", show_row(row))),
        }
    }
    Ok(())
}

/// Whether two results of pipitdb's are the same multiset, `approx` columns
/// skipped.
pub fn same_rows(a: &[Vec<Value>], b: &[Vec<Value>], approx: &[bool]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{} rows against {}", a.len(), b.len()));
    }
    let strip = |rows: &[Vec<Value>]| {
        let mut out: Vec<Vec<Value>> = rows
            .iter()
            .map(|r| {
                let skip = |i: usize| approx.get(i).copied().unwrap_or(false);
                r.iter()
                    .enumerate()
                    .map(move |(i, v)| if skip(i) { Value::Null } else { v.clone() })
            })
            .map(Iterator::collect)
            .collect();
        out.sort_by(|x, y| row_order(x, y));
        out
    };
    for (r, s) in strip(a).iter().zip(&strip(b)) {
        if !r.iter().zip(s).all(|(p, q)| same(p, q, None)) {
            return Err(format!("{} against {}", show_row(r), show_row(s)));
        }
    }
    Ok(())
}

/// A double as its bits, so NaN and -0 survive JSON.
mod bits {
    #[expect(clippy::trivially_copy_pass_by_ref, reason = "serde passes a reference")]
    pub fn serialize<S: serde::Serializer>(d: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(d.to_bits())
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        <u64 as serde::Deserialize>::deserialize(deserializer).map(f64::from_bits)
    }
}
