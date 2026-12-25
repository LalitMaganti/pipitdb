//! Sans-I/O query execution for Wasm, `no_std`, and custom event loops.
//!
//! Instead of reading files or sockets itself, [`Database`] asks the host for
//! byte ranges via [`OpenStep::NeedBytes`] and [`Step::NeedBytes`], and the
//! host hands them back with `feed`. All fed bytes are allocated from the
//! database's [`Env`] and count against its memory budget.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use pipit_io::fed::FedSource;
use pipit_kernel::bytes::{ByteRange, ByteSource};
use pipit_kernel::env::Env;
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::scannable::{Catalog, DynScannable, Scannable};
use pipit_kernel::selection::Kept;
use pipit_kernel::session::{self, OutputColumn, Prepared, Session};
use pipit_kernel::step::Poll;
use pipit_pipesql::compile::compile;
use pipit_pipesql::diagnostics::render;
use pipit_pipesql::error::ErrorCode;

#[cfg(feature = "csv")]
use crate::describe_csv;
use crate::{Column, Error, REGISTRY, Row, RunError, describe};

/// Identifies a host-fed file registered in a [`Database`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FileId(pub u32);

/// A byte range of a host-fed file the engine needs before it can continue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Request {
    /// Which file to read from.
    pub file: FileId,
    /// Byte offset from the start of the file.
    pub offset: u64,
    /// Number of bytes to read.
    pub len: u64,
}

/// The format of a host-fed table's files.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Parquet,
    Csv,
}

/// What [`OpenTable::step`] needs next.
pub enum OpenStep<'a> {
    /// Fetch these byte ranges, call [`OpenTable::feed`], then call `step()` again.
    NeedBytes(&'a [Request]),
    /// The table is open and registered in the database.
    Done,
}

/// What [`Run::step`] produced or needs next.
pub enum Step<'r> {
    /// Fetch these byte ranges, call [`Run::feed`], then call `step()` again.
    NeedBytes(&'r [Request]),
    /// The next output row, lent until the next `step()` call.
    Row(Row<'r>),
    /// The query has finished.
    Done,
}

/// A sans-I/O database whose tables and queries take memory from `env` and
/// never perform I/O directly.
pub struct Database<'e> {
    env: &'e Env,
    tables: Vec<(String, DynScannable<'e>)>,
    files: Vec<FedSource>,
}

impl<'e> Database<'e> {
    /// A sans-I/O database whose tables, fed bytes, and queries are all
    /// charged to `env`'s memory budget.
    pub fn with_env(env: &'e Env) -> Database<'e> {
        Database { env, tables: Vec::new(), files: Vec::new() }
    }

    /// Starts opening a table of `format` over files of lengths `file_lens`.
    /// Drive the returned [`OpenTable`] with `step()` and `feed()` until
    /// [`OpenStep::Done`].
    pub fn open_table<'db>(
        &'db mut self,
        name: &str,
        format: Format,
        file_lens: &[u64],
    ) -> Result<OpenTable<'db, 'e>, Error> {
        if self.find(name).is_some() {
            return Err(Error::Open(format!("{name}: a table has this name already")));
        }
        if file_lens.is_empty() {
            return Err(Error::Open(format!("{name}: no files")));
        }
        let first_id = u32::try_from(self.files.len())
            .map_err(|_| Error::Open(format!("{name}: too many files")))?;
        let mut sources = Vec::with_capacity(file_lens.len());
        for &len in file_lens {
            sources.push(FedSource::new(len));
        }
        Ok(OpenTable {
            db: self,
            name: String::from(name),
            format,
            first_id,
            sources,
            requests: Vec::new(),
            done: false,
        })
    }

    /// Compiles and plans `pipesql` once to run any number of times.
    pub fn prepare(&self, pipesql: &str) -> Result<Statement<'_>, Error> {
        let env = self.env;
        let query = compile(env, &REGISTRY, self, pipesql.as_bytes());
        let query = query.map_err(|error| match error.code {
            ErrorCode::OutOfMemory => Error::Run(RunError::OutOfMemory),
            _ => Error::Query(render(pipesql, "query", &error)),
        })?;
        let session = Session::new(env);
        let prepared = session.prepare(query)?;
        Ok(Statement { prepared, session, env, files: &self.files })
    }
}

impl Catalog for Database<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.tables.iter().find(|(table, _)| table == name).map(|(_, table)| table)
    }
}

/// In-progress table open, driven by `step()` and `feed()`.
pub struct OpenTable<'db, 'e> {
    db: &'db mut Database<'e>,
    name: String,
    format: Format,
    first_id: u32,
    sources: Vec<FedSource>,
    requests: Vec<Request>,
    done: bool,
}

impl OpenTable<'_, '_> {
    /// Feeds bytes for a requested file range, charged to the database's `Env`.
    pub fn feed(&mut self, file: FileId, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        let index = file
            .0
            .checked_sub(self.first_id)
            .and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| Error::Open(format!("{}: unknown file id {}", self.name, file.0)))?;
        let source = self
            .sources
            .get(index)
            .ok_or_else(|| Error::Open(format!("{}: unknown file id {}", self.name, file.0)))?;
        source.feed(self.db.env, offset, bytes)?;
        Ok(())
    }

    /// Advances opening the table, returning byte ranges needed or [`OpenStep::Done`].
    pub fn step(&mut self) -> Result<OpenStep<'_>, Error> {
        if self.done {
            return Ok(OpenStep::Done);
        }
        self.requests.clear();
        match self.format {
            Format::Parquet => self.step_parquet()?,
            Format::Csv => self.step_csv(),
        }
        if !self.requests.is_empty() {
            return Ok(OpenStep::NeedBytes(&self.requests));
        }
        self.finish()?;
        self.done = true;
        Ok(OpenStep::Done)
    }

    fn step_parquet(&mut self) -> Result<(), Error> {
        for (i, source) in self.sources.iter().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "bounded by files count")]
            let file = FileId(self.first_id + i as u32);
            let len = source.len();
            if len < 12 {
                return Err(Error::Open(format!("{}: Parquet file too small", self.name)));
            }
            let tail = ByteRange { offset: len - 8, len: 8 };
            let mut tail_bytes = [0u8; 8];
            if source.read(tail.offset, &mut tail_bytes).is_err() {
                self.requests.push(Request { file, offset: tail.offset, len: tail.len });
                continue;
            }
            if &tail_bytes[4..8] != b"PAR1" {
                return Err(Error::Open(format!("{}: not a Parquet file", self.name)));
            }
            let footer_len = u64::from(u32::from_le_bytes([
                tail_bytes[0],
                tail_bytes[1],
                tail_bytes[2],
                tail_bytes[3],
            ]));
            let Some(footer_start) = len.checked_sub(8 + footer_len) else {
                return Err(Error::Open(format!("{}: corrupt Parquet footer length", self.name)));
            };
            let need = [ByteRange { offset: footer_start, len: footer_len + 8 }];
            if !source.ready(self.db.env, &need) {
                let mut missing = Vec::new();
                source.extend_needed(&mut missing);
                for r in missing {
                    self.requests.push(Request { file, offset: r.offset, len: r.len });
                }
            }
        }
        Ok(())
    }

    fn step_csv(&mut self) {
        // Sniffing reads up to 1 MiB from the start of each file.
        const SNIFF_BYTES: u64 = 1 << 20;
        for (i, source) in self.sources.iter().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "bounded by files count")]
            let file = FileId(self.first_id + i as u32);
            let need = [ByteRange { offset: 0, len: source.len().min(SNIFF_BYTES) }];
            if !source.ready(self.db.env, &need) {
                let mut missing = Vec::new();
                source.extend_needed(&mut missing);
                for r in missing {
                    self.requests.push(Request { file, offset: r.offset, len: r.len });
                }
            }
        }
    }

    fn finish(&mut self) -> Result<(), Error> {
        let boxed: Vec<Box<dyn ByteSource>> =
            self.sources.iter().map(|s| Box::new(s.clone()) as Box<dyn ByteSource>).collect();
        match self.format {
            #[cfg(not(feature = "parquet"))]
            Format::Parquet => {
                let _ = boxed;
                return Err(Error::Open(format!(
                    "{}: Parquet needs the `parquet` feature",
                    self.name
                )));
            }
            #[cfg(feature = "parquet")]
            Format::Parquet => {
                let fail = |error| match error {
                    KernelError::OutOfMemory => Error::Run(RunError::OutOfMemory),
                    error => Error::Open(format!("{}: {}", self.name, describe(error))),
                };
                #[cfg(feature = "std")]
                let codecs = &pipit_parquet::codecs::Codecs;
                #[cfg(not(feature = "std"))]
                let codecs = &pipit_parquet::Uncompressed;
                let table =
                    pipit_parquet::table::ParquetTable::open_sources(self.db.env, codecs, boxed)
                        .map_err(fail)?;
                if let Some((file, codec)) = table.missing_codec() {
                    let codec = pipit_parquet::footer::codec_name(codec);
                    return Err(Error::Open(format!(
                        "{}: file {file} is compressed with {codec}, which this build \
                         can't decompress",
                        self.name
                    )));
                }
                self.register(table)?;
            }
            #[cfg(not(feature = "csv"))]
            Format::Csv => {
                let _ = boxed;
                return Err(Error::Open(format!("{}: CSV needs the `csv` feature", self.name)));
            }
            #[cfg(feature = "csv")]
            Format::Csv => {
                let fail = |error| match error {
                    pipit_csv::Error::OutOfMemory => Error::Run(RunError::OutOfMemory),
                    error => Error::Open(format!("{}: {}", self.name, describe_csv(error))),
                };
                let table = pipit_csv::CsvTable::open_sources(
                    self.db.env,
                    boxed,
                    &pipit_csv::Options::default(),
                )
                .map_err(fail)?;
                self.register(table)?;
            }
        }
        // Free footer/sniff buffers now that metadata is parsed.
        for source in &self.sources {
            source.clear();
        }
        self.db.files.append(&mut self.sources);
        Ok(())
    }

    fn register(&mut self, table: impl Scannable + 'static) -> Result<(), Error> {
        let table = DynScannable::new(self.db.env, table)?;
        self.db.tables.push((self.name.clone(), table));
        Ok(())
    }
}

/// A prepared sans-I/O query.
pub struct Statement<'db> {
    prepared: Prepared<'db>,
    session: Session<'db>,
    env: &'db Env,
    files: &'db [FedSource],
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

    /// Starts a sans-I/O run driven by [`Run::step`] and [`Run::feed`].
    pub fn run(&mut self) -> Result<Run<'_>, Error> {
        let rows = self.prepared.run(&mut self.session)?;
        Ok(Run {
            rows,
            columns: self.prepared.columns(),
            next: 0,
            env: self.env,
            files: self.files,
            requests: Vec::new(),
        })
    }
}

/// A running sans-I/O query, driven by `step()` and `feed()`.
pub struct Run<'s> {
    rows: session::Rows<'s>,
    columns: &'s [OutputColumn],
    next: u32,
    env: &'s Env,
    files: &'s [FedSource],
    requests: Vec<Request>,
}

impl Run<'_> {
    /// Feeds bytes for a requested file range, charged to the query's `Env`.
    pub fn feed(&mut self, file: FileId, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        let source = self
            .files
            .get(file.0 as usize)
            .ok_or_else(|| Error::Open(format!("unknown file id {}", file.0)))?;
        source.feed(self.env, offset, bytes)?;
        Ok(())
    }

    /// Advances the query, returning byte ranges needed, the next row, or [`Step::Done`].
    pub fn step(&mut self) -> Result<Step<'_>, Error> {
        loop {
            let kept = self.rows.batch().map_or(0, |batch| batch.selection().len());
            if self.next < kept {
                break;
            }
            match self.rows.poll_next()? {
                Poll::Pending => {
                    self.requests.clear();
                    let mut missing = Vec::new();
                    for (i, source) in self.files.iter().enumerate() {
                        missing.clear();
                        source.extend_needed(&mut missing);
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "bounded by files count"
                        )]
                        let file = FileId(i as u32);
                        for r in &missing {
                            self.requests.push(Request { file, offset: r.offset, len: r.len });
                        }
                    }
                    return Ok(Step::NeedBytes(&self.requests));
                }
                Poll::Ready(None) => return Ok(Step::Done),
                Poll::Ready(Some(_)) => self.next = 0,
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
}

#[cfg(test)]
mod tests {
    use pipit_kernel::allocator::Heap;
    use pipit_kernel::env::Memory;

    use super::*;
    use crate::Value;

    fn slice(data: &[u8], r: Request) -> &[u8] {
        let start = usize::try_from(r.offset).unwrap();
        let len = usize::try_from(r.len).unwrap();
        &data[start..start + len]
    }

    #[test]
    #[cfg(all(feature = "std", feature = "parquet"))]
    fn runs_parquet_queries_through_sansio_with_budget() {
        let data = include_bytes!("../../pipitdb-parquet/tests/data/small.parquet").as_slice();
        let env = Env::new(Memory::new(Heap, 8 << 20)).unwrap();
        let mut db = Database::with_env(&env);

        let mut open = db.open_table("t", Format::Parquet, &[data.len() as u64]).unwrap();
        let mut open_waits = 0;
        while let OpenStep::NeedBytes(reqs) = open.step().unwrap() {
            open_waits += 1;
            let reqs: Vec<Request> = reqs.to_vec();
            for r in reqs {
                open.feed(r.file, r.offset, slice(data, r)).unwrap();
            }
        }
        assert!(open_waits >= 2);

        let queries = [
            "FROM t |> AGGREGATE count(*) AS n",
            "FROM t |> WHERE id > 4995 |> ORDER BY id DESC |> SELECT id",
            "FROM t |> LIMIT 20 |> JOIN (FROM t |> WHERE id < 10) AS u ON t.id = u.id |> AGGREGATE count(*) AS n",
        ];
        for sql in queries {
            let mut stmt = db.prepare(sql).unwrap();
            let width = stmt.columns().len();
            let mut run = stmt.run().unwrap();
            let mut rows = Vec::new();
            loop {
                match run.step().unwrap() {
                    Step::NeedBytes(reqs) => {
                        let reqs: Vec<Request> = reqs.to_vec();
                        for r in reqs {
                            run.feed(r.file, r.offset, slice(data, r)).unwrap();
                        }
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

        // Feeding more than the budget fails with OutOfMemory.
        let tiny = Env::new(Memory::new(Heap, 4096)).unwrap();
        let mut tiny_db = Database::with_env(&tiny);
        let mut open = tiny_db.open_table("t", Format::Parquet, &[data.len() as u64]).unwrap();
        let big = alloc::vec![0u8; 8192];
        assert_eq!(open.feed(FileId(0), 0, &big), Err(Error::Run(RunError::OutOfMemory)));
    }

    #[test]
    #[cfg(all(feature = "std", feature = "csv"))]
    fn runs_csv_queries_through_sansio() {
        let data = b"id,name\n1,alice\n2,bob\n3,carol\n";
        let env = Env::new(Memory::new(Heap, 8 << 20)).unwrap();
        let mut db = Database::with_env(&env);

        let mut open = db.open_table("t", Format::Csv, &[data.len() as u64]).unwrap();
        while let OpenStep::NeedBytes(reqs) = open.step().unwrap() {
            let reqs: Vec<Request> = reqs.to_vec();
            for r in reqs {
                open.feed(r.file, r.offset, slice(data, r)).unwrap();
            }
        }

        let mut stmt = db.prepare("FROM t |> WHERE id >= 2 |> ORDER BY id").unwrap();
        let width = stmt.columns().len();
        let mut run = stmt.run().unwrap();
        let mut rows = Vec::new();
        loop {
            match run.step().unwrap() {
                Step::NeedBytes(reqs) => {
                    let reqs: Vec<Request> = reqs.to_vec();
                    for r in reqs {
                        run.feed(r.file, r.offset, slice(data, r)).unwrap();
                    }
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
