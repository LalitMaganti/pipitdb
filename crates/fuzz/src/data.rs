//! Random tables, biased toward edge values, and the layouts they're
//! stored in.

use crate::rng::Rng;
use crate::value::{Type, Value};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Column {
    pub name: String,
    pub ty: Type,
    pub values: Vec<Value>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Table {
    pub name: String,
    pub columns: Vec<Column>,
    pub rows: usize,
}

/// How a table's rows are stored: as Parquet files DuckDB writes, or as a
/// kernel `Table` in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Layout {
    /// Rows in each row group, at most a batch's in memory. DuckDB ends a
    /// row group at the first chunk of 2048 rows that reaches it.
    pub row_group_rows: usize,
    /// How many files the rows are split across, in order.
    pub files: usize,
    /// Whether pages are compressed with Snappy.
    pub snappy: bool,
    /// DuckDB's `DICTIONARY_SIZE_LIMIT`, or 0 for no dictionaries.
    pub dictionary: usize,
    /// Whether integers that fit are stored as Parquet's INT32.
    pub int32: bool,
    /// Whether pipitdb reads a kernel `Table` in memory instead, its columns
    /// in forms where they fit: constants, sequences, and dictionaries of
    /// few strings.
    pub memory: bool,
}

impl Layout {
    pub const PLAIN: Layout = Layout {
        row_group_rows: 1 << 20,
        files: 1,
        snappy: false,
        dictionary: 0,
        int32: false,
        memory: false,
    };

    pub fn random(rng: &mut Rng, rows: usize) -> Layout {
        let row_group_rows = match rng.below(4) {
            0 => 1 << 20,
            1 => rng.range(1, 10),
            2 => *rng.pick(&[1000, 2047, 2048, 2049, 4096, 10_000]),
            _ => rng.range(1, rows.max(1)),
        };
        Layout {
            row_group_rows,
            files: if rows > 1 && rng.chance(0.3) { rng.range(2, 6) } else { 1 },
            snappy: rng.chance(0.4),
            dictionary: *rng.pick(&[0, 0, 1, 10, 1000, 20_000]),
            int32: rng.chance(0.3),
            memory: rng.chance(0.3),
        }
    }
}

/// Which edge values a set of tables leans on, as chances.
#[derive(Clone, Copy, Debug)]
pub struct DataWeights {
    /// Of a value being NULL.
    null: f64,
    /// Of a value being an edge value.
    edge: f64,
    /// Of a string being non-ASCII.
    non_ascii: f64,
    /// Of a string being long.
    long: f64,
    /// Of an edge double being NaN. If 0, there are none.
    nan: f64,
    /// Of a NaN having its sign bit set.
    negative_nan: f64,
}

#[rustfmt::skip]
const INT_EDGES: &[i64] = &[
    0, 1, -1, 2, 7, 100, -100, 255, i32::MAX as i64, i32::MIN as i64, i64::MAX, i64::MIN,
    i64::MAX - 1, i64::MIN + 1, 1 << 53, (1 << 53) + 1, 1 << 62, 3_037_000_499,
];

#[rustfmt::skip]
const DOUBLE_EDGES: &[f64] = &[
    0.0, -0.0, 1.0, -1.0, 0.5, -7.0, 0.1, 1e-300, f64::MIN_POSITIVE, 5e-324, f64::MAX, -f64::MAX,
    9_007_199_254_740_992.0, 9_223_372_036_854_775_808.0, -9_223_372_036_854_775_808.0,
    f64::INFINITY, f64::NEG_INFINITY,
];

const STRING_EDGES: &[&str] =
    &["", "a", "A", "ab", "abc", "ba", " ", "a ", "%", "_", "a%b", "a_b", "x'y", "10", "9", "NULL"];

const NON_ASCII: &[&str] = &["é", "ü", "日本", "日本語", "😀", "aé", "ñandú", "ß", "é%"];

impl DataWeights {
    pub fn random(rng: &mut Rng) -> DataWeights {
        DataWeights {
            null: *rng.pick(&[0.0, 0.05, 0.2, 0.5]),
            edge: *rng.pick(&[0.05, 0.2, 0.5]),
            non_ascii: *rng.pick(&[0.0, 0.15]),
            long: *rng.pick(&[0.0, 0.0, 0.05]),
            nan: *rng.pick(&[0.0, 0.1, 0.1]),
            negative_nan: *rng.pick(&[0.0, 0.0, 0.0, 0.5]),
        }
    }

    fn int(self, rng: &mut Rng) -> i64 {
        if rng.chance(self.edge) {
            return *rng.pick(INT_EDGES);
        }
        match rng.below(4) {
            0 => rng.range(0, 20) as i64 - 10,
            1 => rng.range(0, 2000) as i64 - 1000,
            2 => rng.next_u64() as i64 >> rng.below(64),
            _ => rng.next_u64() as i64,
        }
    }

    fn double(self, rng: &mut Rng) -> f64 {
        let d = if rng.chance(self.edge) {
            if rng.chance(self.nan) { f64::NAN } else { *rng.pick(DOUBLE_EDGES) }
        } else {
            match rng.below(5) {
                0 => rng.range(0, 40) as f64 - 20.0,
                1 => (rng.range(0, 2000) as f64 - 1000.0) / 8.0,
                2 => (rng.unit() - 0.5) * 1e6,
                3 => (rng.unit() - 0.5) * 10f64.powi(rng.below(600) as i32 - 300),
                _ => f64::from_bits(rng.next_u64()),
            }
        };
        match d.is_nan() {
            true if self.nan == 0.0 => 0.25,
            true if rng.chance(self.negative_nan) => -f64::NAN,
            true => f64::NAN,
            false => d,
        }
    }

    fn string(self, rng: &mut Rng) -> Vec<u8> {
        if rng.chance(self.long) {
            return rng.pick(&["x", "ab", "é"]).repeat(rng.range(20, 5000)).into_bytes();
        }
        if rng.chance(self.non_ascii) {
            return rng.pick(NON_ASCII).as_bytes().to_vec();
        }
        if rng.chance(self.edge) {
            return rng.pick(STRING_EDGES).as_bytes().to_vec();
        }
        let letters = if rng.chance(0.9) { 9 } else { 12 };
        (0..rng.range(0, 8)).map(|_| *rng.pick(&b"abcxyz019 %_"[..letters])).collect()
    }

    fn value(self, rng: &mut Rng, ty: Type) -> Value {
        match ty {
            Type::Int => Value::Int(self.int(rng)),
            Type::Double => Value::Double(self.double(rng)),
            Type::Str => Value::Str(self.string(rng)),
        }
    }
}

fn random_rows(rng: &mut Rng) -> usize {
    match rng.below(10) {
        // Now and then a big table, for sorts, aggregates and joins of many
        // batches, and budgets that make them spill.
        0 if rng.chance(0.04) => rng.range(20_000, 100_000),
        0 => rng.range(0, 2),
        1 | 2 => rng.range(3, 20),
        3 => *rng.pick(&[2047, 2048, 2049, 4095, 4096]),
        4..=6 => rng.range(20, 500),
        _ => rng.range(500, 3000),
    }
}

/// A column of `rows` values of `ty`: all null, a few distinct values,
/// ascending, sorted in runs, or each drawn anew.
fn column(rng: &mut Rng, weights: DataWeights, name: String, ty: Type, rows: usize) -> Column {
    let shape = rng.below(12);
    let null = match shape {
        0 => 1.0,
        _ if rng.chance(0.3) => 0.0,
        _ => weights.null,
    };
    let distinct = match shape {
        1 => 1,
        2..=5 => rng.range(2, 12),
        _ => 0,
    };
    let pool: Vec<Value> = (0..distinct).map(|_| weights.value(rng, ty)).collect();
    let start = weights.int(rng) >> 8;
    let step = *rng.pick(&[1, 1, 2, -1, 7]);
    let mut values: Vec<Value> = (0..rows)
        .map(|row| {
            let i = start.wrapping_add(step * row as i64);
            match shape {
                _ if rng.chance(null) => Value::Null,
                _ if !pool.is_empty() => rng.pick(&pool).clone(),
                6 => match ty {
                    Type::Int => Value::Int(i),
                    Type::Double => Value::Double(i as f64 / 4.0),
                    Type::Str => Value::Str(format!("{i:012}").into_bytes()),
                },
                _ => weights.value(rng, ty),
            }
        })
        .collect();
    if shape == 7 {
        for chunk in values.chunks_mut(rng.range(1, rows.max(1))) {
            chunk.sort_by(crate::value::order);
        }
    }
    Column { name, ty, values }
}

/// A table of a few columns, named by `prefix` and their position, of types
/// drawn by `types`: Int, Double, Str.
pub fn table(
    rng: &mut Rng,
    weights: DataWeights,
    name: &str,
    prefix: char,
    types: &[f64],
) -> Table {
    let rows = random_rows(rng);
    let columns = (0..rng.range(1, 5))
        .map(|i| {
            let ty = [Type::Int, Type::Double, Type::Str][rng.weighted(types)];
            column(rng, weights, format!("{prefix}{i}"), ty, rows)
        })
        .collect();
    Table { name: name.into(), columns, rows }
}
