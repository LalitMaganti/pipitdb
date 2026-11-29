//! DuckDB, in-process: the oracle, and the writer of the Parquet files both
//! engines read.

use std::path::PathBuf;

use crate::data::{Layout, Table};
use crate::value::Value;

#[cfg(feature = "oracle")]
pub struct Duck {
    /// An in-memory database.
    connection: duckdb::Connection,
    /// Where its files go.
    dir: PathBuf,
    /// Files written, to name the next.
    written: u64,
}

/// Without the `oracle` feature, there's no DuckDB to make.
#[cfg(not(feature = "oracle"))]
pub struct Duck;

#[cfg(not(feature = "oracle"))]
impl Duck {
    pub fn new(_: PathBuf) -> Result<Duck, String> {
        Err("built without the oracle feature".into())
    }

    pub fn parquet(&mut self, _: &Table, _: Layout) -> Result<Vec<Vec<u8>>, String> {
        unreachable!("never made")
    }

    pub fn query(&self, _: &str) -> Result<Vec<Vec<Value>>, String> {
        unreachable!("never made")
    }
}

/// Integer division and remainder as pipitdb's, and SQLite's: by zero is
/// NULL, and the remainder by -1 is 0, even of the smallest integer. DuckDB
/// 1.5 pushes a join's filter into a `LIMIT` below it, which loses rows.
#[cfg(feature = "oracle")]
const MACROS: &str = "
SET threads = 1;
SET disabled_optimizers = 'join_filter_pushdown';
CREATE MACRO idiv(a, b) AS CASE WHEN b = 0 THEN NULL ELSE a // b END;
CREATE MACRO imod(a, b) AS CASE WHEN b = 0 THEN NULL WHEN b = -1 THEN a * 0 ELSE a % b END;
CREATE MACRO fdiv(a, b) AS CASE WHEN b = 0 THEN NULL ELSE a / b END;
";

#[cfg(feature = "oracle")]
impl Duck {
    pub fn new(dir: PathBuf) -> Result<Duck, String> {
        let connection = duckdb::Connection::open_in_memory().map_err(|e| e.to_string())?;
        connection.execute_batch(MACROS).map_err(|e| e.to_string())?;
        Ok(Duck { connection, dir, written: 0 })
    }

    /// Writes `table` as `layout`'s Parquet files, and makes it a view over
    /// them: returns their bytes.
    pub fn parquet(&mut self, table: &Table, layout: Layout) -> Result<Vec<Vec<u8>>, String> {
        let ty = |c: &crate::data::Column| match c.ty {
            crate::value::Type::Int => "BIGINT",
            crate::value::Type::Double => "DOUBLE",
            crate::value::Type::Str => "VARCHAR",
        };
        let columns: Vec<String> =
            table.columns.iter().map(|c| format!("{} {}", c.name, ty(c))).collect();
        let c = &self.connection;
        c.execute_batch(&format!("CREATE OR REPLACE TABLE data ({})", columns.join(", ")))
            .map_err(|e| e.to_string())?;
        let mut appender = c.appender("data").map_err(|e| e.to_string())?;
        for row in 0..table.rows {
            let cells = table.columns.iter().map(|c| match &c.values[row] {
                Value::Null => duckdb::types::Value::Null,
                Value::Int(i) => duckdb::types::Value::BigInt(*i),
                Value::Double(d) => duckdb::types::Value::Double(*d),
                Value::Str(s) => duckdb::types::Value::Text(String::from_utf8_lossy(s).into()),
            });
            appender
                .append_row(duckdb::appender_params_from_iter(cells))
                .map_err(|e| e.to_string())?;
        }
        appender.flush().map_err(|e| e.to_string())?;
        drop(appender);
        let fits = |c: &crate::data::Column| {
            c.values.iter().all(|v| !matches!(v, Value::Int(i) if i32::try_from(*i).is_err()))
        };
        let select: Vec<String> = table
            .columns
            .iter()
            .map(|c| match c.ty {
                crate::value::Type::Int if layout.int32 && fits(c) => {
                    format!("CAST({0} AS INTEGER) AS {0}", c.name)
                }
                _ => c.name.clone(),
            })
            .collect();
        // No file is empty but an empty table's one.
        let files = layout.files.clamp(1, table.rows.max(1));
        let mut paths = Vec::new();
        let mut out = Vec::new();
        for i in 0..files {
            let (start, end) = (i * table.rows / files, (i + 1) * table.rows / files);
            self.written += 1;
            let path = self.dir.join(format!("f{}.parquet", self.written % 64));
            let codec = if layout.snappy { "snappy" } else { "uncompressed" };
            c.execute_batch(&format!(
                "COPY (SELECT {} FROM data LIMIT {} OFFSET {start}) TO '{}' (FORMAT parquet, \
                 ROW_GROUP_SIZE {}, COMPRESSION {codec}, DICTIONARY_SIZE_LIMIT {})",
                select.join(", "),
                end - start,
                path.display(),
                layout.row_group_rows,
                layout.dictionary,
            ))
            .map_err(|e| e.to_string())?;
            out.push(std::fs::read(&path).map_err(|e| e.to_string())?);
            paths.push(format!("'{}'", path.display()));
        }
        let casts: Vec<String> = table
            .columns
            .iter()
            .map(|c| format!("CAST({0} AS {1}) AS {0}", c.name, ty(c)))
            .collect();
        c.execute_batch(&format!(
            "CREATE OR REPLACE VIEW {} AS SELECT {} FROM read_parquet([{}])",
            table.name,
            casts.join(", "),
            paths.join(", ")
        ))
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// The rows of `sql`.
    pub fn query(&self, sql: &str) -> Result<Vec<Vec<Value>>, String> {
        use duckdb::types::ValueRef;
        let mut statement = self.connection.prepare(sql).map_err(|e| e.to_string())?;
        let mut rows = statement.query([]).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            let values = (0..row.as_ref().column_count()).map(|i| {
                Ok(match row.get_ref(i).map_err(|e| e.to_string())? {
                    ValueRef::Null => Value::Null,
                    ValueRef::Boolean(b) => Value::Int(i64::from(b)),
                    ValueRef::Int(i) => Value::Int(i64::from(i)),
                    ValueRef::BigInt(i) => Value::Int(i),
                    ValueRef::HugeInt(i) => Value::Int(i64::try_from(i).map_err(|_| "HUGEINT")?),
                    ValueRef::Double(d) => Value::Double(d),
                    ValueRef::Text(s) => Value::Str(s.to_vec()),
                    other => return Err(format!("unexpected DuckDB value {other:?}")),
                })
            });
            out.push(values.collect::<Result<_, String>>()?);
        }
        Ok(out)
    }
}
