//! Sans-I/O interface for hosts without blocking I/O (such as Wasm or async
//! runtimes).
//!
//! Opening a table and running a query are driven by explicit `step()` loops.
//! Whenever the engine needs bytes, `step()` returns a `NeedBytes` request
//! whose `dst()` points directly into the engine's `Env`-budgeted `Buffer`;
//! the caller fills `dst()`, calls `complete()`, and calls `step()` again.
//!
//! No intermediate staging buffer or extra copy is used, and every buffer
//! counts against the caller's [`Env`] budget.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub use pipit_kernel::bytes::{ByteRange, NeedBytes, ReadStep, drive};
use pipit_kernel::env::Env;
#[cfg(feature = "parquet")]
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::scannable::{Catalog, DynScannable, Scannable};
use pipit_kernel::selection::Kept;
use pipit_kernel::session::{self, OutputColumn, Prepared as KernelPrepared, Session};
use pipit_syntax::compile::{compile, compile_next};

#[cfg(any(feature = "parquet", feature = "csv"))]
use crate::RunError;
#[cfg(feature = "parquet")]
use crate::describe;
#[cfg(feature = "csv")]
use crate::describe_csv;
use crate::{Column, Error, REGISTRY, Row};

/// Format of files opened through [`Database::open_table`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Parquet,
    Csv,
}

/// Result of one [`Run::step`] call.
pub enum Step<'a> {
    /// Fill `dst()` with bytes from `(file(), offset())` and call `complete()`.
    NeedBytes(NeedBytes<'a>),
    /// Next output row, borrowed until the next `step()` call.
    Row(Row<'a>),
    /// Query finished.
    Done,
}

/// A sans-I/O database: tables are opened and queried by stepping and filling
/// `NeedBytes` requests directly into `Env`-budgeted buffers.
pub struct Database<'e> {
    env: &'e Env,
    tables: Vec<(String, DynScannable<'e>)>,
    next_file: u32,
}

impl<'e> Database<'e> {
    /// Creates a sans-I/O database whose tables and queries allocate from `env`.
    pub fn with_env(env: &'e Env) -> Database<'e> {
        Database { env, tables: Vec::new(), next_file: 0 }
    }

    /// Returns the `Env` this database allocates from.
    pub(crate) fn env(&self) -> &'e Env {
        self.env
    }

    /// Registers any `Scannable` table directly (e.g. an in-memory or sync table).
    pub fn add_table(&mut self, name: &str, table: impl Scannable + 'e) -> Result<(), Error> {
        if self.find(name).is_some() {
            return Err(Error::Open(format!("{name}: a table has this name already")));
        }
        let table = DynScannable::new(self.env, table)?;
        self.tables.push((name.into(), table));
        Ok(())
    }

    /// Starts opening a table of `file_sizes.len()` files of `format`.
    ///
    /// File IDs are assigned sequentially starting from
    /// [`OpenTable::first_file`]. Drive the returned [`OpenTable`] with
    /// [`OpenTable::step`] until [`ReadStep::Done`].
    pub fn open_table<'db>(
        &'db mut self,
        name: &str,
        format: Format,
        file_sizes: &[u64],
    ) -> Result<OpenTable<'db, 'e>, Error> {
        if self.find(name).is_some() {
            return Err(Error::Open(format!("{name}: a table has this name already")));
        }
        if file_sizes.is_empty() {
            return Err(Error::Open(format!("{name}: no files")));
        }
        let first_id = self.next_file;
        let count = u32::try_from(file_sizes.len())
            .map_err(|_| Error::Open(format!("{name}: too many files")))?;
        if first_id.checked_add(count).is_none() {
            return Err(Error::Open(format!("{name}: too many files")));
        }
        #[cfg(not(any(feature = "parquet", feature = "csv")))]
        let _ = (first_id, count);
        #[cfg_attr(not(any(feature = "parquet", feature = "csv")), expect(unused_variables))]
        let mode = match format {
            #[cfg(not(feature = "parquet"))]
            Format::Parquet => {
                return Err(Error::Open(format!("{name}: Parquet needs the `parquet` feature")));
            }
            #[cfg(feature = "parquet")]
            Format::Parquet => {
                let codecs = &pipit_parquet::Codecs;
                let specs: Vec<(u32, u64)> = file_sizes
                    .iter()
                    .enumerate()
                    .map(|(i, &len)| {
                        #[expect(clippy::cast_possible_truncation, reason = "checked above")]
                        (first_id + i as u32, len)
                    })
                    .collect();
                let open = pipit_parquet::ParquetTable::open(self.env, codecs, &specs)
                    .map_err(|e| parquet_error(name, e))?;
                OpenMode::Parquet(open)
            }
            #[cfg(not(feature = "csv"))]
            Format::Csv => {
                return Err(Error::Open(format!("{name}: CSV needs the `csv` feature")));
            }
            #[cfg(feature = "csv")]
            Format::Csv => {
                let specs: Vec<pipit_csv::CsvFile> = file_sizes
                    .iter()
                    .enumerate()
                    .map(|(i, &len)| {
                        #[expect(clippy::cast_possible_truncation, reason = "checked above")]
                        pipit_csv::CsvFile { id: first_id + i as u32, len }
                    })
                    .collect();
                let open =
                    pipit_csv::CsvTable::open(self.env, &specs, pipit_csv::Options::default())
                        .map_err(|e| csv_error(name, e))?;
                OpenMode::Csv(open)
            }
        };
        #[cfg(any(feature = "parquet", feature = "csv"))]
        Ok(OpenTable { db: self, name: name.into(), first_id, count, mode, done: false })
    }

    /// Compiles and prepares `pipesql` against this database's tables.
    pub fn prepare(&self, pipesql: &str) -> Result<Statement<'_>, Error> {
        let query = compile(self.env, &REGISTRY, self, pipesql.as_bytes())
            .map_err(|error| Error::from_syntax(pipesql, error))?;
        let session = Session::new(self.env);
        let prepared =
            session.prepare(query).map_err(|error| Error::from_prepare_kernel(pipesql, error))?;
        Ok(Statement { prepared, session })
    }

    /// Compiles and prepares the first statement in `sql`, returning it along
    /// with the unparsed tail after that statement's `;`. Returns `Ok(None)`
    /// if `sql` contains only whitespace, comments, or empty `;` statements.
    pub fn prepare_next<'q>(&self, sql: &'q str) -> Result<Option<Prepared<'_, 'q>>, Error> {
        let Some((statement, next_offset)) = self.prepare_at(sql, 0)? else {
            return Ok(None);
        };
        Ok(Some(Prepared { statement, tail: &sql[next_offset as usize..] }))
    }

    pub(crate) fn prepare_at(
        &self,
        sql: &str,
        offset: u32,
    ) -> Result<Option<(Statement<'_>, u32)>, Error> {
        let Some((query, next_offset)) =
            compile_next(self.env, &REGISTRY, self, sql.as_bytes(), offset)
                .map_err(|error| Error::from_syntax(sql, error))?
        else {
            return Ok(None);
        };
        let session = Session::new(self.env);
        let span = crate::Span { start: offset, len: next_offset.saturating_sub(offset) };
        let prepared =
            session.prepare(query).map_err(|error| Error::from_prepare_kernel_span(span, error))?;
        Ok(Some((Statement { prepared, session }, next_offset)))
    }
}

/// A prepared statement and the unparsed remainder of the SQL string it came
/// from.
pub struct Prepared<'db, 'q> {
    /// The prepared statement.
    pub statement: Statement<'db>,
    /// The unparsed tail after this statement (and its terminating `;`, if
    /// any).
    pub tail: &'q str,
}

impl Catalog for Database<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.tables.iter().find(|(table, _)| table == name).map(|(_, table)| table)
    }
}

#[cfg(feature = "parquet")]
fn parquet_error(name: &str, error: KernelError) -> Error {
    match error {
        KernelError::OutOfMemory => Error::Run(RunError::OutOfMemory),
        error => Error::Open(format!("{name}: {}", describe(error))),
    }
}

#[cfg(feature = "csv")]
fn csv_error(name: &str, error: pipit_csv::Error) -> Error {
    match error {
        pipit_csv::Error::OutOfMemory => Error::Run(RunError::OutOfMemory),
        error => Error::Open(format!("{name}: {}", describe_csv(error))),
    }
}

enum OpenMode<'e> {
    #[cfg(feature = "parquet")]
    Parquet(pipit_parquet::ParquetOpen<'e, 'static>),
    #[cfg(feature = "csv")]
    Csv(pipit_csv::CsvOpen<'e, 'static>),
    #[cfg(not(any(feature = "parquet", feature = "csv")))]
    #[expect(dead_code, reason = "keeps `'e` used when neither format feature is enabled")]
    None(core::marker::PhantomData<&'e ()>),
}

/// State machine for opening a sans-I/O table before querying it.
#[cfg_attr(not(any(feature = "parquet", feature = "csv")), expect(dead_code))]
pub struct OpenTable<'db, 'e> {
    db: &'db mut Database<'e>,
    name: String,
    first_id: u32,
    count: u32,
    mode: OpenMode<'e>,
    done: bool,
}

impl OpenTable<'_, '_> {
    /// First file ID assigned to this table's files.
    pub fn first_file(&self) -> u32 {
        self.first_id
    }

    /// Advances opening the table, returning a byte range to fill or
    /// [`ReadStep::Done`].
    pub fn step(&mut self) -> Result<ReadStep<'_, ()>, Error> {
        if self.done {
            return Ok(ReadStep::Done(()));
        }
        match &mut self.mode {
            #[cfg(feature = "parquet")]
            OpenMode::Parquet(open) => {
                match open.step().map_err(|e| parquet_error(&self.name, e))? {
                    ReadStep::NeedBytes(req) => Ok(ReadStep::NeedBytes(req)),
                    ReadStep::Done(table) => {
                        if let Some((file, codec)) = table.missing_codec() {
                            let codec = pipit_parquet::codec_name(codec);
                            return Err(Error::Open(format!(
                                "{}: file {file} is compressed with {codec}, which this build can't \
                             decompress",
                                self.name
                            )));
                        }
                        self.db.add_table(&self.name, table)?;
                        self.db.next_file += self.count;
                        self.done = true;
                        Ok(ReadStep::Done(()))
                    }
                }
            }
            #[cfg(feature = "csv")]
            OpenMode::Csv(open) => match open.step().map_err(|e| csv_error(&self.name, e))? {
                ReadStep::NeedBytes(req) => Ok(ReadStep::NeedBytes(req)),
                ReadStep::Done(table) => {
                    self.db.add_table(&self.name, table)?;
                    self.db.next_file += self.count;
                    self.done = true;
                    Ok(ReadStep::Done(()))
                }
            },
            #[cfg(not(any(feature = "parquet", feature = "csv")))]
            OpenMode::None(_) => pipit_kernel::failed!(),
        }
    }
}

/// A prepared query, runnable through [`Statement::run`].
pub struct Statement<'db> {
    prepared: KernelPrepared<'db>,
    session: Session<'db>,
}

impl Statement<'_> {
    /// The result's columns, in order: name, type, and nullability.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = Column<'_>> {
        self.prepared.columns().iter().map(|&column| Column {
            name: self.prepared.name(column),
            data_type: column.data_type.into(),
            nullable: column.nullable,
        })
    }

    /// Starts a sans-I/O run driven by [`Run::step`].
    pub fn run(&mut self) -> Result<Run<'_>, Error> {
        let rows = self.prepared.run(&mut self.session)?;
        Ok(Run { rows, columns: self.prepared.columns(), next: 0 })
    }
}

/// A running query, driven by [`Run::step`].
pub struct Run<'s> {
    rows: session::Rows<'s>,
    columns: &'s [OutputColumn],
    next: u32,
}

impl Run<'_> {
    /// Advances the query, returning a byte range to fill, the next row, or
    /// [`Step::Done`].
    pub fn step(&mut self) -> Result<Step<'_>, Error> {
        let need_batch = loop {
            let kept = self.rows.batch().map_or(0, |batch| batch.selection().len());
            if self.next < kept {
                break false;
            }
            match self.rows.step()? {
                session::Step::NeedBytes(_) => break true,
                session::Step::Done => return Ok(Step::Done),
                session::Step::Batch(_) => self.next = 0,
            }
        };
        if need_batch {
            match self.rows.step()? {
                session::Step::NeedBytes(req) => return Ok(Step::NeedBytes(req)),
                _ => pipit_kernel::failed!(),
            }
        }
        let Some(batch) = self.rows.batch() else { return Ok(Step::Done) };
        let at = match batch.selection().kept() {
            Kept::Select(rows) => u32::from(rows[self.next as usize]),
            Kept::Prefix | Kept::None => self.next,
        };
        self.next += 1;
        Ok(Step::Row(Row { batch, columns: self.columns, at }))
    }

    /// Drives the query synchronously, calling `fill` for each `NeedBytes`
    /// request, and returns the next row.
    pub(crate) fn next_with(
        &mut self,
        mut fill: impl FnMut(&mut NeedBytes<'_>) -> Result<(), Error>,
    ) -> Result<Option<Row<'_>>, Error> {
        loop {
            let kept = self.rows.batch().map_or(0, |batch| batch.selection().len());
            if self.next < kept {
                break;
            }
            match self.rows.step()? {
                session::Step::NeedBytes(mut req) => {
                    fill(&mut req)?;
                    req.complete();
                }
                session::Step::Done => return Ok(None),
                session::Step::Batch(_) => self.next = 0,
            }
        }
        let Some(batch) = self.rows.batch() else { return Ok(None) };
        let at = match batch.selection().kept() {
            Kept::Select(rows) => u32::from(rows[self.next as usize]),
            Kept::Prefix | Kept::None => self.next,
        };
        self.next += 1;
        Ok(Some(Row { batch, columns: self.columns, at }))
    }
}

#[cfg(test)]
mod tests {
    use pipit_kernel::allocator::Heap;
    use pipit_kernel::env::Memory;

    use super::*;
    use crate::Value;

    #[test]
    #[cfg(all(feature = "std", feature = "parquet"))]
    fn runs_parquet_queries_through_sansio_with_budget() {
        let data = include_bytes!("../../pipitdb-parquet/tests/data/small.parquet").as_slice();
        let env = Env::new(Memory::new(Heap, 8 << 20)).unwrap();
        let mut db = Database::with_env(&env);

        let mut open = db.open_table("t", Format::Parquet, &[data.len() as u64]).unwrap();
        let mut open_reads = 0;
        while let ReadStep::NeedBytes(mut req) = open.step().unwrap() {
            open_reads += 1;
            let start = usize::try_from(req.offset()).unwrap();
            let dst = req.dst();
            dst.copy_from_slice(&data[start..start + dst.len()]);
            req.complete();
        }
        assert_eq!(open_reads, 2);

        let queries = [
            "FROM t |> AGGREGATE count(*) AS n",
            "FROM t |> WHERE id > 4995 |> ORDER BY id DESC |> SELECT id, name",
            "FROM t |> LIMIT 20 |> JOIN (FROM t |> WHERE id < 10) AS u ON t.id = u.id |> AGGREGATE count(*) AS n",
        ];
        for sql in queries {
            let mut stmt = db.prepare(sql).unwrap();
            let width = stmt.columns().len();
            let mut run = stmt.run().unwrap();
            let mut rows = Vec::new();
            loop {
                match run.step().unwrap() {
                    Step::NeedBytes(mut req) => {
                        let start = usize::try_from(req.offset()).unwrap();
                        let dst = req.dst();
                        dst.copy_from_slice(&data[start..start + dst.len()]);
                        req.complete();
                    }
                    Step::Row(row) => {
                        let vals: Vec<Value> = (0..width).map(|c| row.get(c).unwrap()).collect();
                        rows.push(vals);
                    }
                    Step::Done => break,
                }
            }
            assert!(!rows.is_empty(), "{sql}");
        }

        // Budget smaller than footer fails with OutOfMemory.
        let tiny = Env::new(Memory::new(Heap, 768)).unwrap();
        let mut tiny_db = Database::with_env(&tiny);
        let mut open = tiny_db.open_table("t", Format::Parquet, &[data.len() as u64]).unwrap();
        let ReadStep::NeedBytes(mut req) = open.step().unwrap() else { panic!("expected tail") };
        let start = usize::try_from(req.offset()).unwrap();
        let dst = req.dst();
        dst.copy_from_slice(&data[start..start + dst.len()]);
        req.complete();
        assert_eq!(open.step().err(), Some(Error::Run(RunError::OutOfMemory)));
    }

    #[test]
    #[cfg(all(feature = "std", feature = "csv"))]
    fn runs_csv_queries_through_sansio() {
        let data = b"id,name\n1,alice\n2,bob\n3,carol\n";
        let env = Env::new(Memory::new(Heap, 8 << 20)).unwrap();
        let mut db = Database::with_env(&env);

        let mut open = db.open_table("t", Format::Csv, &[data.len() as u64]).unwrap();
        while let ReadStep::NeedBytes(mut req) = open.step().unwrap() {
            let start = usize::try_from(req.offset()).unwrap();
            let dst = req.dst();
            dst.copy_from_slice(&data[start..start + dst.len()]);
            req.complete();
        }

        let mut stmt = db.prepare("FROM t |> WHERE id >= 2 |> ORDER BY id").unwrap();
        let width = stmt.columns().len();
        let mut run = stmt.run().unwrap();
        let mut rows = Vec::new();
        loop {
            match run.step().unwrap() {
                Step::NeedBytes(mut req) => {
                    let start = usize::try_from(req.offset()).unwrap();
                    let dst = req.dst();
                    dst.copy_from_slice(&data[start..start + dst.len()]);
                    req.complete();
                }
                Step::Row(row) => {
                    rows.push((0..width).map(|c| row.get(c).unwrap()).collect::<Vec<_>>());
                }
                Step::Done => break,
            }
        }
        assert_eq!(
            rows,
            [
                [Value::Int64(2), Value::String(b"bob".to_vec())],
                [Value::Int64(3), Value::String(b"carol".to_vec())],
            ]
        );
    }
}
