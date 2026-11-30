//! pipitdb to embed, over the kernel's and PipeSQL's own APIs: name tables,
//! run PipeSQL over them, and read the rows as values.
//!
//! **Not audited, and not stable.** This API is a first, thin wrapper. Its
//! shape, its errors and what it promises haven't been reviewed or
//! verified, and will change: don't rely on it yet.
//!
//! ```ignore
//! let mut db = Database::new(Env::current());
//! db.add_parquet("hits", &[&file])?;
//! let result = db.query("FROM hits |> AGGREGATE count(*)", 1 << 30)?;
//! ```

#![no_std]

extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use pipit_kernel::allocator::Heap;
use pipit_kernel::column::{ColumnView, DataType, Form};
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::scannable::{Catalog, DynScannable, Scannable};
use pipit_kernel::selection::Kept;
use pipit_kernel::session::Session;
use pipit_pipesql::compile::compile;
use pipit_pipesql::registry::Registry;

/// Every stage and function PipeSQL has, and the string and math functions.
static REGISTRY: Registry = Registry::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
])
.with_functions(&[
    pipit_pipesql::choices::CHOICES,
    pipit_strings::STRING_FUNCTIONS,
    #[cfg(feature = "math")]
    pipit_math::MATH_FUNCTIONS,
]);

/// Why something failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The query isn't one PipeSQL takes, with where in it.
    Query(pipit_pipesql::error::Error),
    /// Opening a table, or preparing or running the query, failed.
    Run(pipit_kernel::error::Error),
    /// File `file`, by index, of a table being added is compressed with
    /// `codec`, a codec this build can't decompress.
    Codec { file: usize, codec: &'static str },
}

impl From<pipit_kernel::error::Error> for Error {
    fn from(error: pipit_kernel::error::Error) -> Error {
        Error::Run(error)
    }
}

impl From<pipit_kernel::allocator::AllocError> for Error {
    fn from(_: pipit_kernel::allocator::AllocError) -> Error {
        Error::Run(pipit_kernel::error::Error::OutOfMemory)
    }
}

/// A value of a result.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Int64(i64),
    Float64(f64),
    String(Vec<u8>),
}

/// A query's result: its columns' names, and its rows.
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
}

/// Tables by name, opened once, and the memory they're opened in.
pub struct Database<'e> {
    env: &'e Env,
    tables: Vec<(String, DynScannable<'e>)>,
}

impl<'e> Database<'e> {
    pub fn new(env: &'e Env) -> Database<'e> {
        Database { env, tables: Vec::new() }
    }

    /// Names `table`, as any `Scannable`.
    pub fn add(&mut self, name: &str, table: impl Scannable + 'e) -> Result<(), Error> {
        let table = DynScannable::new(self.env, table)?;
        self.tables.push((name.to_string(), table));
        Ok(())
    }

    /// Names the Parquet files `files`, read as one table.
    #[cfg(feature = "parquet")]
    pub fn add_parquet(
        &mut self,
        name: &str,
        files: &[&'e dyn pipit_kernel::bytes::ByteSource],
    ) -> Result<(), Error> {
        let codecs = &pipit_parquet::codecs::Codecs;
        let table = pipit_parquet::table::ParquetTable::open(self.env, codecs, files)?;
        if let Some((file, codec)) = table.missing_codec() {
            return Err(Error::Codec { file, codec: pipit_parquet::footer::codec_name(codec) });
        }
        self.add(name, table)
    }

    /// Runs `pipesql` within a budget of `bytes`, which every allocation of
    /// the query's counts against.
    pub fn query(&self, pipesql: &str, bytes: usize) -> Result<Output, Error> {
        let env = Env::new(Memory::new(Heap, bytes))?;
        let mut session = Session::new(&env);
        let query = compile(&env, &REGISTRY, self, pipesql.as_bytes()).map_err(Error::Query)?;
        let prepared = session.prepare(query)?;
        let columns = prepared.columns();
        let mut output = Output {
            columns: columns.iter().map(|&c| prepared.name(c).to_string()).collect(),
            rows: Vec::new(),
        };
        let mut rows = prepared.run(&mut session)?;
        while let Some(batch) = rows.next()? {
            let selection = batch.selection();
            let kept: Vec<u32> = match selection.kept() {
                Kept::Prefix => (0..selection.len()).collect(),
                Kept::None => Vec::new(),
                Kept::Select(rows) => rows.iter().map(|&row| u32::from(row)).collect(),
            };
            for row in kept {
                output
                    .rows
                    .push(columns.iter().map(|c| value(batch.column(c.position), row)).collect());
            }
        }
        Ok(output)
    }
}

impl Catalog for Database<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.tables.iter().find(|(table, _)| table == name).map(|(_, table)| table)
    }
}

/// Row `row` of `column`, read through its form.
fn value(column: &ColumnView, row: u32) -> Value {
    if column.is_null(row) {
        return Value::Null;
    }
    let at = match column.form() {
        Form::Sequence(first) => return Value::Int64(first + i64::from(row)),
        Form::Flat => row as usize,
        Form::Constant => 0,
        Form::Dictionary(indices) => indices[row as usize] as usize,
    };
    let values = column.values();
    match column.data_type() {
        DataType::Int64 => Value::Int64(values.int64s()[at]),
        DataType::Float64 => Value::Float64(values.float64s()[at]),
        DataType::String => Value::String(values.strings().get(at).to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pipit_kernel::buffer::Buffer;
    use pipit_kernel::context::Context;
    use pipit_kernel::table::Table;

    /// `ids`: `id` 10, 11 and 12, as a sequence, and `v` 1, 2 and 3.
    fn database() -> Database<'static> {
        let env = Env::current();
        let id = ColumnView::sequence(&mut Context::new(env, None), 10, 3).unwrap();
        let mut values = Buffer::allocate(env, 24).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let v =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();
        let schema = [("id", DataType::Int64), ("v", DataType::Int64)];
        let mut db = Database::new(env);
        db.add("ids", Table::new(env, &schema, &[&[id, v]]).unwrap()).unwrap();
        db
    }

    /// Found by fuzzing: a scan nothing read a column of kept one anyway,
    /// lazy, which a sort above a join met and held.
    #[test]
    #[cfg(feature = "parquet")]
    fn sorts_what_reads_no_column_of_a_table() {
        let file: &[u8] = include_bytes!("../../pipitdb-parquet/tests/data/small.parquet");
        let mut db = database();
        db.add_parquet("small", &[&file]).unwrap();
        let query = "FROM small |> SELECT 'x' AS c |> CROSS JOIN ids |> ORDER BY id |> LIMIT 2";
        let output = db.query(query, 1 << 26).unwrap();
        let x = || Value::String(b"x".to_vec());
        assert_eq!(
            output.rows,
            [[x(), Value::Int64(10), Value::Int64(1)], [x(), Value::Int64(10), Value::Int64(1)]]
        );
    }

    /// A file compressed with a codec this build lacks, the second here,
    /// fails as it's added, saying which and with what.
    #[test]
    #[cfg(feature = "parquet")]
    fn names_a_file_of_a_codec_it_lacks() {
        let small: &[u8] = include_bytes!("../../pipitdb-parquet/tests/data/small.parquet");
        let zstd: &[u8] = include_bytes!("../../pipitdb-parquet/tests/data/zstd.parquet");
        let added = database().add_parquet("t", &[&small, &zstd]);
        assert_eq!(added.err(), Some(Error::Codec { file: 1, codec: "ZSTD" }));
    }

    /// A cross join of tables nothing reads a column of makes batches of no
    /// columns, which `count(*)` read its column of anyway.
    #[test]
    fn counts_a_cross_join_of_no_columns() {
        let output =
            database().query("FROM ids |> CROSS JOIN ids AS u |> AGGREGATE count(*) AS n", 1 << 20);
        assert_eq!(output.unwrap().rows, [[Value::Int64(9)]]);
    }

    /// A table's name, or its alias, can be quoted wherever it's written,
    /// with any bytes but a quote, dots too, as qualified names' halves.
    #[test]
    fn reads_tables_by_quoted_names() {
        let mut db = database();
        let id = ColumnView::sequence(&mut Context::new(Env::current(), None), 10, 3).unwrap();
        let table = Table::new(Env::current(), &[("id", DataType::Int64)], &[&[id]]).unwrap();
        db.add("my-table.v2", table).unwrap();
        for query in [
            r#"FROM "my-table.v2" |> SELECT "my-table.v2".id"#,
            r#"FROM "my-table.v2" AS "my t" |> SELECT "my t"."id""#,
            r#"FROM ids |> JOIN "my-table.v2" AS "b b" ON ids.id = "b b".id |> SELECT "b b".id"#,
        ] {
            let rows = db.query(query, 1 << 20).unwrap().rows;
            assert_eq!(
                rows,
                [[Value::Int64(10)], [Value::Int64(11)], [Value::Int64(12)]],
                "{query}"
            );
        }
    }

    /// The string and math functions are there to call.
    #[test]
    fn computes_functions() {
        let db = database();
        let query = "FROM ids |> LIMIT 1 |> SELECT upper('é') AS s, floor(2.5) AS f";
        let rows = db.query(query, 1 << 26).unwrap().rows;
        assert_eq!(rows, [[Value::String("É".into()), Value::Float64(2.0)]]);
    }

    #[test]
    fn runs_queries() {
        let db = database();
        let output = db.query("FROM ids |> WHERE v > 1 |> SELECT id, v * 2 AS w", 1 << 20).unwrap();
        assert_eq!(output.columns, ["id", "w"]);
        assert_eq!(
            output.rows,
            [[Value::Int64(11), Value::Int64(4)], [Value::Int64(12), Value::Int64(6)]]
        );
        assert!(matches!(db.query("FROM nowhere", 1 << 20), Err(Error::Query(_))));
        assert_eq!(
            db.query("FROM ids", 0).err(),
            Some(Error::Run(pipit_kernel::error::Error::OutOfMemory))
        );
    }
}
