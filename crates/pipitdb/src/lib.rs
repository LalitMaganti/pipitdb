//! pipitdb to embed: name tables by where their files are, run PipeSQL over
//! them, and read the rows.
//!
//! **Not audited, and not stable.** Its shape, its errors and what it
//! promises haven't been reviewed or verified, and will change: don't rely
//! on it yet.
//!
//! ```no_run
//! # #[cfg(feature = "std")] {
//! let mut db = pipitdb::Database::new();
//! db.add("hits", "https://host/hits.parquet")?;
//! let mut statement = db.prepare("FROM hits |> AGGREGATE count(*) AS n")?;
//! let mut rows = statement.query()?;
//! while let Some(row) = rows.next()? {
//!     println!("{:?}", row.get_i64(0)?);
//! }
//! # }
//! # Ok::<(), pipitdb::Error>(())
//! ```
//!
//! A table's files are found by its location's scheme: a local path, which
//! may have `*` and `?` in its file name, `file://`, `http://`, `https://`
//! or `s3://`. Their format is found by their extension or their first
//! bytes. Remote files need the `https` feature's client, or a `Transport`
//! given to `Database::builder`.
//!
//! Tables and queries take their memory from an `Env`. `Database::new`
//! uses one per thread, from the heap, without a limit. `Database::with_env`
//! takes the caller's, whose budget then bounds them. Without the `std`
//! feature, which `file`, `http` and `s3` need, this crate is `no_std`, and
//! `with_env` is the way in.
//!
//! A table's files are read through [`ByteSource`]s, whose reads are
//! either ready or pending. Reading a table, as adding it does, and its
//! rows, is done by one of two sets of methods, each behind a feature:
//!
//! - `std`, for hosts that block on reads: [`Database::add`],
//!   [`Rows::next`] and [`Database::query`]. They fail with
//!   [`RunError::Unsupported`] if a read pends, as they can't wait.
//! - `poll`, for hosts that can't block on a read, such as Wasm in a
//!   browser, which fetch files' bytes themselves: [`Database::poll_add`]
//!   and [`Rows::poll_next`], which pend while a read does. Called again
//!   once the host has fetched the bytes, they go on where they stopped.
//!
//! Both can be on. A host that fetches opens its files with a scheme of its
//! own, as a `ByteSource` whose `read` returns `Ok(Ready::Later(Wait))` for
//! bytes not fetched yet, once it has noted that it wants them.
//!
//! ```
//! # #[cfg(all(feature = "std", feature = "poll"))] {
//! use std::cell::RefCell;
//! use std::rc::Rc;
//!
//! use pipitdb::{ByteSource, Database, Ready, ReadError, Wait};
//!
//! /// A file whose bytes the host fetches, and the ranges reads want.
//! #[derive(Clone, Default)]
//! struct Fetched(Rc<RefCell<(Vec<u8>, Vec<bool>, Vec<(usize, usize)>)>>);
//!
//! impl ByteSource for Fetched {
//!     fn len(&self) -> u64 {
//!         self.0.borrow().1.len() as u64
//!     }
//!
//!     fn read(&self, offset: u64, into: &mut [u8]) -> Result<Ready<()>, ReadError> {
//!         let (bytes, fetched, wanted) = &mut *self.0.borrow_mut();
//!         let range = offset as usize..offset as usize + into.len();
//!         if !fetched.get(range.clone()).ok_or(ReadError)?.iter().all(|&f| f) {
//!             wanted.push((range.start, range.end));
//!             return Ok(Ready::Later(Wait));
//!         }
//!         into.copy_from_slice(&bytes[range]);
//!         Ok(Ready::Now(()))
//!     }
//! }
//!
//! # let file = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"),
//! #     "/../pipitdb-parquet/tests/data/small.parquet")).unwrap();
//! let host = Fetched::default();
//! *host.0.borrow_mut() = (vec![0; file.len()], vec![false; file.len()], vec![]);
//! // An async host awaits its fetches here.
//! let fetch = || {
//!     let (bytes, fetched, wanted) = &mut *host.0.borrow_mut();
//!     for (start, end) in wanted.drain(..) {
//!         bytes[start..end].copy_from_slice(&file[start..end]);
//!         fetched[start..end].fill(true);
//!     }
//! };
//! let opened = host.clone();
//! let mut db = Database::builder()
//!     .source("host", move |_| Ok(vec![Box::new(opened.clone()) as Box<dyn ByteSource>]))
//!     .build();
//! while let Ready::Later(_) = db.poll_add("t", "host://t.parquet")? {
//!     fetch();
//! }
//! let mut statement = db.prepare("FROM t |> AGGREGATE count(*) AS n")?;
//! let mut rows = statement.query()?;
//! loop {
//!     match rows.poll_next()? {
//!         Ready::Now(Some(row)) => assert_eq!(row.get_i64(0)?, Some(5000)),
//!         Ready::Now(None) => break,
//!         Ready::Later(_) => fetch(),
//!     }
//! }
//! # }
//! # Ok::<(), pipitdb::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]
// Without `std` or `poll` nothing reads tables, so what does is unused.
#![cfg_attr(not(any(feature = "std", feature = "poll")), allow(dead_code, unused_imports))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "file")]
mod glob;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
#[cfg(feature = "http")]
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "std")]
use pipit_kernel::allocator::Heap;
use pipit_kernel::column::{ColumnView, DataType, Form};
use pipit_kernel::env::Env;
#[cfg(feature = "std")]
use pipit_kernel::env::Memory;
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::now;
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::{Catalog, DynScannable};
use pipit_kernel::selection::Kept;
use pipit_kernel::session::{self, OutputColumn, Prepared, Session};
#[cfg(feature = "parquet")]
use pipit_parquet::table::{Opening, ParquetTable};
use pipit_pipesql::compile::compile;
use pipit_pipesql::diagnostics::render;
use pipit_pipesql::error::ErrorCode;
use pipit_pipesql::registry::Registry;

#[cfg(feature = "http")]
pub use pipit_io::http::Transport;
pub use pipit_kernel::bytes::{ByteSource, ReadError};
pub use pipit_kernel::ready::Ready;
#[cfg(feature = "poll")]
pub use pipit_kernel::ready::Wait;
pub use pipit_kernel::scannable::Scannable;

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

/// Why something failed, which it says in words when displayed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// A table couldn't be added: where its files are, and why.
    Open(String),
    /// The query isn't one PipeSQL takes: why, and where in it.
    Query(String),
    /// Running the query failed.
    Run(RunError),
    /// A row's value was read from a column it doesn't have, or as a type
    /// it isn't.
    Column(String),
}

/// Why running a query failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunError {
    /// Memory ran out.
    OutOfMemory,
    /// A file couldn't be read.
    Io,
    /// A file is damaged, cut short, or not what it claims to be.
    Corrupt,
    /// The query or its data uses something pipitdb doesn't support yet.
    Unsupported,
    /// An integer result didn't fit in 64 bits.
    Overflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Open(why) | Error::Query(why) | Error::Column(why) => f.write_str(why),
            Error::Run(error) => f.write_str(match error {
                RunError::OutOfMemory => "out of memory",
                RunError::Io => "data couldn't be read",
                RunError::Corrupt => "data is damaged, cut short, or not what it claims to be",
                RunError::Unsupported => {
                    "data or a query uses something pipitdb doesn't support yet"
                }
                RunError::Overflow => "an integer result didn't fit in 64 bits",
            }),
        }
    }
}

impl core::error::Error for Error {}

/// Errors that say what's wrong with a query are `Query`'s, as PipeSQL's
/// own are.
impl From<KernelError> for Error {
    fn from(error: KernelError) -> Error {
        Error::Run(match error {
            KernelError::OutOfMemory => RunError::OutOfMemory,
            KernelError::Io => RunError::Io,
            KernelError::Corrupt => RunError::Corrupt,
            KernelError::Unsupported => RunError::Unsupported,
            KernelError::Overflow => RunError::Overflow,
            KernelError::WrongSession
            | KernelError::WrongType(_)
            | KernelError::TooDeep
            | KernelError::TooLarge
            | KernelError::NotInScope => return Error::Query(describe(error).into()),
        })
    }
}

impl From<pipit_kernel::allocator::AllocError> for Error {
    fn from(_: pipit_kernel::allocator::AllocError) -> Error {
        Error::Run(RunError::OutOfMemory)
    }
}

/// What `error` means, in words.
fn describe(error: KernelError) -> &'static str {
    match error {
        KernelError::OutOfMemory => "out of memory",
        KernelError::Io => "data couldn't be read",
        KernelError::Corrupt => "data is damaged, cut short, or not what it claims to be",
        KernelError::Unsupported => "data or a query uses something pipitdb doesn't support yet",
        KernelError::Overflow => "an integer result didn't fit in 64 bits",
        KernelError::WrongSession => "a query ran in a session it wasn't prepared in",
        KernelError::WrongType(_) => "values aren't of the types they're used as",
        KernelError::TooDeep => "the query nests too deeply",
        KernelError::TooLarge => "the query is too large",
        KernelError::NotInScope => "the query reads a column where it isn't",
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

/// As SQL shells show it: `NULL`, a number, or a string's text, with
/// what isn't UTF-8 replaced.
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => f.write_str("NULL"),
            Value::Int64(value) => write!(f, "{value}"),
            Value::Float64(value) => write!(f, "{value}"),
            Value::String(bytes) => f.write_str(&String::from_utf8_lossy(bytes)),
        }
    }
}

/// A query's whole result: its columns' names, and its rows.
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
}

/// Opens a location's files, for a scheme of the builder's.
type Opener = dyn Fn(&str) -> Result<Vec<Box<dyn ByteSource>>, Error>;

/// Tables by name, opened once, which queries read.
pub struct Database<'e> {
    /// What its tables and queries take memory from.
    env: &'e Env,
    /// Each table, by its name.
    tables: Vec<(String, DynScannable<'e>)>,
    /// How files are opened for schemes of the builder's.
    openers: Vec<(String, Box<Opener>)>,
    /// How remote files are fetched, if there's a way.
    #[cfg(feature = "http")]
    transport: Option<Arc<dyn Transport>>,
    /// The table `poll_add` pended adding, if any, to go on with.
    #[cfg(feature = "parquet")]
    adding: Option<Adding>,
}

/// A table being added: its name, where it is, and its files' footers read
/// so far, so a footer isn't read again after a pend.
#[cfg(feature = "parquet")]
struct Adding {
    name: String,
    location: String,
    opening: Opening<'static, Box<dyn ByteSource>>,
}

/// What `Database::new` and `Database::with_env` leave to defaults.
pub struct Builder<'e> {
    /// What the database's tables and queries take memory from.
    env: &'e Env,
    /// How files are opened for schemes of its own.
    openers: Vec<(String, Box<Opener>)>,
    /// How remote files are fetched, if there's a way.
    #[cfg(feature = "http")]
    transport: Option<Arc<dyn Transport>>,
}

impl<'e> Builder<'e> {
    /// A database's defaults, with memory from `env`.
    pub fn with_env(env: &'e Env) -> Builder<'e> {
        Builder {
            env,
            openers: Vec::new(),
            #[cfg(all(feature = "https", not(target_family = "wasm")))]
            transport: Some(Arc::new(pipit_io::http::Ureq::new())),
            #[cfg(all(feature = "http", any(not(feature = "https"), target_family = "wasm")))]
            transport: None,
        }
    }

    /// Opens locations `scheme://...` with `opener`, before pipitdb's own.
    pub fn source(
        mut self,
        scheme: &str,
        opener: impl Fn(&str) -> Result<Vec<Box<dyn ByteSource>>, Error> + 'static,
    ) -> Builder<'e> {
        self.openers.push((scheme.into(), Box::new(opener)));
        self
    }

    /// Fetches `http://`, `https://` and `s3://` files with `transport`,
    /// such as a host's own, where pipitdb's `https` feature is off or
    /// can't be built, as on Wasm.
    #[cfg(feature = "http")]
    pub fn transport(mut self, transport: impl Transport + 'static) -> Builder<'e> {
        self.transport = Some(Arc::new(transport));
        self
    }

    pub fn build(self) -> Database<'e> {
        Database {
            env: self.env,
            tables: Vec::new(),
            openers: self.openers,
            #[cfg(feature = "http")]
            transport: self.transport,
            #[cfg(feature = "parquet")]
            adding: None,
        }
    }
}

#[cfg(feature = "std")]
impl Default for Database<'static> {
    fn default() -> Database<'static> {
        Database::new()
    }
}

#[cfg(feature = "std")]
impl Database<'static> {
    /// A database whose tables and queries take memory from this thread's
    /// heap, without a limit.
    pub fn new() -> Database<'static> {
        Database::builder().build()
    }

    pub fn builder() -> Builder<'static> {
        Builder::with_env(thread_env())
    }
}

/// This thread's `Env` for databases, from the heap, without a limit, made
/// the first time it's asked for and never freed, so it can be lent for the
/// rest of the program. An `Env` can't be shared between threads, so each
/// has its own.
#[cfg(feature = "std")]
fn thread_env() -> &'static Env {
    std::thread_local! {
        static ENV: &'static Env = match Env::new(Memory::new(Heap, usize::MAX)) {
            Ok(env) => &**Box::leak(Box::new(env)),
            Err(_) => pipit_kernel::failed!(),
        };
    }
    ENV.with(|env| *env)
}

impl<'e> Database<'e> {
    /// A database whose tables and queries take memory from `env`, within
    /// its budget.
    pub fn with_env(env: &'e Env) -> Database<'e> {
        Builder::with_env(env).build()
    }

    /// Names the table at `location`: a path, which may have `*` and `?` in
    /// its file name to name many files, or a URL.
    ///
    /// # Errors
    ///
    /// Why it couldn't be added. [`RunError::Unsupported`] if a file's
    /// read pends, which only `poll_add` can wait for.
    #[cfg(feature = "std")]
    pub fn add(&mut self, name: &str, location: &str) -> Result<(), Error> {
        blocking(self.add_or_pend(name, location))
    }

    /// As `add`, but pends, adding nothing, while a file's read does. Once
    /// the host has fetched what was wanted, call again.
    ///
    /// # Errors
    ///
    /// Why it couldn't be added.
    #[cfg(feature = "poll")]
    pub fn poll_add(&mut self, name: &str, location: &str) -> Result<Ready<()>, Error> {
        self.add_or_pend(name, location)
    }

    /// Adds the table at `location` as `name`, or pends while a read does.
    fn add_or_pend(&mut self, name: &str, location: &str) -> Result<Ready<()>, Error> {
        #[cfg(feature = "parquet")]
        if let Some(adding) = self.adding.take()
            && adding.name == name
            && adding.location == location
        {
            return self.go_on_adding(adding);
        }
        let files = self.open(location)?;
        let Some(first) = files.first() else {
            return Err(Error::Open(format!("{location}: no files")));
        };
        match now!(format(location, &**first)) {
            #[cfg(not(feature = "parquet"))]
            Format::Parquet => {
                let _ = name;
                Err(Error::Open(format!("{location}: Parquet needs the `parquet` feature")))
            }
            #[cfg(feature = "parquet")]
            Format::Parquet => {
                // Snappy needs `std`.
                #[cfg(feature = "std")]
                let codecs = &pipit_parquet::codecs::Codecs;
                #[cfg(not(feature = "std"))]
                let codecs = &pipit_parquet::Uncompressed;
                let opening = ParquetTable::opening(self.env, codecs, files);
                let opening = opening.map_err(|error| open_failed(location, error))?;
                let (name, location) = (name.into(), location.into());
                self.go_on_adding(Adding { name, location, opening })
            }
        }
    }

    /// Reads the footers `adding` hasn't yet, then adds its table, or keeps
    /// it to go on with if a read pends.
    #[cfg(feature = "parquet")]
    fn go_on_adding(&mut self, mut adding: Adding) -> Result<Ready<()>, Error> {
        let location = adding.location.as_str();
        match adding.opening.poll(self.env).map_err(|error| open_failed(location, error))? {
            Ready::Now(()) => {}
            Ready::Later(wait) => {
                self.adding = Some(adding);
                return Ok(Ready::Later(wait));
            }
        }
        let Adding { name, location, opening } = adding;
        let table = opening.table().map_err(|error| open_failed(&location, error))?;
        if let Some((file, codec)) = table.missing_codec() {
            let codec = pipit_parquet::footer::codec_name(codec);
            return Err(Error::Open(format!(
                "{location}: file {file} is compressed with {codec}, which this build can't \
                 decompress"
            )));
        }
        self.add_table(&name, table)?;
        Ok(Ready::Now(()))
    }

    /// Names `table`, of any `Scannable`, such as a table in memory.
    pub fn add_table(&mut self, name: &str, table: impl Scannable + 'e) -> Result<(), Error> {
        if self.find(name).is_some() {
            return Err(Error::Open(format!("{name}: a table has this name already")));
        }
        let table = DynScannable::new(self.env, table)?;
        self.tables.push((name.into(), table));
        Ok(())
    }

    /// Compiles `pipesql` and chooses how to run it, once, to run it any
    /// number of times.
    pub fn prepare(&self, pipesql: &str) -> Result<Statement<'_>, Error> {
        let env = self.env;
        let query = compile(env, &REGISTRY, self, pipesql.as_bytes());
        let query = query.map_err(|error| match error.code {
            ErrorCode::OutOfMemory => Error::Run(RunError::OutOfMemory),
            _ => Error::Query(render(pipesql, "query", &error)),
        })?;
        let session = Session::new(env);
        let prepared = session.prepare(query)?;
        Ok(Statement { prepared, session })
    }

    /// Runs `pipesql` and collects its whole result. Fails with
    /// [`RunError::Unsupported`] if a file's read pends: read a
    /// [`Statement`]'s rows with `poll_next` instead.
    #[cfg(feature = "std")]
    pub fn query(&self, pipesql: &str) -> Result<Output, Error> {
        let mut statement = self.prepare(pipesql)?;
        let columns: Vec<String> = statement.column_names().map(String::from).collect();
        let mut output = Output { rows: Vec::new(), columns };
        let mut rows = statement.query()?;
        while let Some(row) = rows.next()? {
            let values = (0..output.columns.len()).map(|column| row.get(column));
            output.rows.push(values.collect::<Result<_, _>>()?);
        }
        Ok(output)
    }

    /// The files at `location`, by its scheme.
    fn open(&self, location: &str) -> Result<Vec<Box<dyn ByteSource>>, Error> {
        let fail = |why: &dyn fmt::Display| Error::Open(format!("{location}: {why}"));
        let scheme = location.split_once("://").map(|(scheme, _)| scheme);
        if let Some((_, opener)) = self.openers.iter().find(|(s, _)| Some(s.as_str()) == scheme) {
            return opener(location);
        }
        match scheme {
            #[cfg(feature = "file")]
            None | Some("file") => {
                let path = location.strip_prefix("file://").unwrap_or(location);
                let paths = glob::paths(path).map_err(|e| fail(&e))?;
                let open = |path: &std::path::PathBuf| match pipit_io::file::FileSource::open(path)
                {
                    Ok(file) => Ok(Box::new(file) as Box<dyn ByteSource>),
                    Err(error) => Err(Error::Open(format!("{}: {error}", path.display()))),
                };
                paths.iter().map(open).collect()
            }
            #[cfg(feature = "http")]
            Some(scheme @ ("http" | "https")) => {
                let file =
                    pipit_io::http::HttpSource::open(self.transport(location, scheme)?, location);
                Ok(alloc::vec![Box::new(file.map_err(|e| fail(&e))?)])
            }
            #[cfg(feature = "s3")]
            Some("s3") => {
                let file = pipit_s3::open(self.transport(location, "s3")?, location);
                Ok(alloc::vec![Box::new(file.map_err(|e| fail(&e))?)])
            }
            _ => Err(fail(&"no source for this scheme")),
        }
    }

    /// How to fetch `location`, whose scheme is `scheme`, a remote one.
    #[cfg(feature = "http")]
    fn transport(&self, location: &str, scheme: &str) -> Result<Arc<dyn Transport>, Error> {
        self.transport.clone().ok_or_else(|| {
            Error::Open(format!(
                "{location}: reading {scheme}:// needs pipitdb's `https` feature, or a \
                 Transport given to Database::builder()"
            ))
        })
    }
}

impl Catalog for Database<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.tables.iter().find(|(table, _)| table == name).map(|(_, table)| table)
    }
}

/// The value of `polled`, from a method that can't wait: if it pends, it
/// fails.
#[cfg(feature = "std")]
fn blocking<T>(polled: Result<Ready<T>, Error>) -> Result<T, Error> {
    match polled? {
        Ready::Now(value) => Ok(value),
        Ready::Later(_) => Err(Error::Run(RunError::Unsupported)),
    }
}

/// How a table's files are laid out.
enum Format {
    Parquet,
}

/// The format of the files at `location`, by its extension or, failing that,
/// by `first`'s first bytes, which may pend.
/// Why the Parquet files at `location` couldn't be opened.
#[cfg(feature = "parquet")]
fn open_failed(location: &str, error: KernelError) -> Error {
    match error {
        KernelError::OutOfMemory => Error::Run(RunError::OutOfMemory),
        error => Error::Open(format!("{location}: {}", describe(error))),
    }
}

fn format(location: &str, first: &dyn ByteSource) -> Result<Ready<Format>, Error> {
    let path = location.split(['?', '#']).next().unwrap_or(location);
    let extension = path.rsplit_once('.').map_or("", |(_, extension)| extension);
    if ["parquet", "parq", "pq"].iter().any(|e| extension.eq_ignore_ascii_case(e)) {
        return Ok(Ready::Now(Format::Parquet));
    }
    let mut first_bytes = [0; 4];
    let read = match first.read(0, &mut first_bytes) {
        Ok(Ready::Later(wait)) => return Ok(Ready::Later(wait)),
        read => read.is_ok(),
    };
    if read && &first_bytes == b"PAR1" {
        return Ok(Ready::Now(Format::Parquet));
    }
    Err(Error::Open(format!("{location}: not a format pipitdb reads")))
}

/// A query, prepared to run any number of times over a database's tables.
pub struct Statement<'db> {
    /// The query, optimized and lowered.
    prepared: Prepared<'db>,
    /// What it runs in.
    session: Session<'db>,
}

impl Statement<'_> {
    /// The names of the result's columns, in order.
    pub fn column_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.prepared.columns().iter().map(|&column| self.prepared.name(column))
    }

    /// Starts a run, whose rows are read one at a time.
    pub fn query(&mut self) -> Result<Rows<'_>, Error> {
        let run = self.prepared.run(&mut self.session)?;
        Ok(Rows { run, columns: self.prepared.columns(), next: 0 })
    }
}

/// A run's rows, read one at a time, from batches as the run makes them.
pub struct Rows<'s> {
    /// The run, which lends its batches.
    run: session::Rows<'s>,
    /// Where the result's columns are in batches.
    columns: &'s [OutputColumn],
    /// Which of the batch's kept rows is next.
    next: u32,
}

impl Rows<'_> {
    /// The next row, lent until the next call, or `None` once there are no
    /// more.
    ///
    /// # Errors
    ///
    /// Why the run failed. [`RunError::Unsupported`] if a file's read
    /// pends, which only `poll_next` can wait for.
    #[cfg(feature = "std")]
    #[expect(clippy::should_implement_trait, reason = "it lends a row, which `Iterator` can't")]
    pub fn next(&mut self) -> Result<Option<Row<'_>>, Error> {
        blocking(self.next_or_pend())
    }

    /// As `next`, but pends while a file's read does. Once the host has
    /// fetched what was wanted, the next call goes on where this one
    /// stopped.
    ///
    /// # Errors
    ///
    /// Why the run failed.
    #[cfg(feature = "poll")]
    pub fn poll_next(&mut self) -> Result<Ready<Option<Row<'_>>>, Error> {
        self.next_or_pend()
    }

    /// The next row, or `None` once there are no more, or pends while a
    /// read does.
    fn next_or_pend(&mut self) -> Result<Ready<Option<Row<'_>>>, Error> {
        loop {
            let kept = self.run.batch().map_or(0, |batch| batch.selection().len());
            if self.next < kept {
                break;
            }
            if now!(self.run.poll_next()).is_none() {
                return Ok(Ready::Now(None));
            }
            self.next = 0;
        }
        let Some(batch) = self.run.batch() else { return Ok(Ready::Now(None)) };
        let at = match batch.selection().kept() {
            Kept::Select(rows) => u32::from(rows[self.next as usize]),
            Kept::Prefix | Kept::None => self.next,
        };
        self.next += 1;
        Ok(Ready::Now(Some(Row { batch, columns: self.columns, at })))
    }
}

/// A row of a result, read where its batch holds it.
pub struct Row<'r> {
    /// Its batch.
    batch: &'r RowBatch<'r>,
    /// Where the result's columns are in the batch.
    columns: &'r [OutputColumn],
    /// Where it is in the batch.
    at: u32,
}

/// A row's value, borrowed from its batch.
enum Cell<'r> {
    Null,
    Int64(i64),
    Float64(f64),
    String(&'r [u8]),
}

impl<'r> Row<'r> {
    /// Its value of column `column`.
    pub fn get(&self, column: usize) -> Result<Value, Error> {
        Ok(match self.cell(column)? {
            Cell::Null => Value::Null,
            Cell::Int64(value) => Value::Int64(value),
            Cell::Float64(value) => Value::Float64(value),
            Cell::String(bytes) => Value::String(bytes.to_vec()),
        })
    }

    /// Its value of column `column`, which must be an integer, or `None`
    /// if it's NULL.
    pub fn get_i64(&self, column: usize) -> Result<Option<i64>, Error> {
        match self.cell(column)? {
            Cell::Null => Ok(None),
            Cell::Int64(value) => Ok(Some(value)),
            cell => Err(wrong(column, &cell, "an integer")),
        }
    }

    /// Its value of column `column`, which must be a double, or `None` if
    /// it's NULL.
    pub fn get_f64(&self, column: usize) -> Result<Option<f64>, Error> {
        match self.cell(column)? {
            Cell::Null => Ok(None),
            Cell::Float64(value) => Ok(Some(value)),
            cell => Err(wrong(column, &cell, "a double")),
        }
    }

    /// Its value of column `column`, which must be a string, of UTF-8, or
    /// `None` if it's NULL.
    pub fn get_str(&self, column: usize) -> Result<Option<&'r str>, Error> {
        match self.cell(column)? {
            Cell::Null => Ok(None),
            Cell::String(bytes) => core::str::from_utf8(bytes)
                .map(Some)
                .map_err(|_| Error::Column(format!("column {column} isn't UTF-8"))),
            cell => Err(wrong(column, &cell, "a string")),
        }
    }

    /// Its value of column `column`, read through the column's form.
    fn cell(&self, column: usize) -> Result<Cell<'r>, Error> {
        let Some(at) = self.columns.get(column) else {
            let count = self.columns.len();
            return Err(Error::Column(format!("no column {column}: the result has {count}")));
        };
        let view: &'r ColumnView = self.batch.column(at.position);
        if view.is_null(self.at) {
            return Ok(Cell::Null);
        }
        let at = match view.form() {
            Form::Sequence(first) => return Ok(Cell::Int64(first + i64::from(self.at))),
            Form::Flat => self.at as usize,
            Form::Constant => 0,
            Form::Dictionary(indices) => indices[self.at as usize] as usize,
        };
        let values = view.values();
        Ok(match view.data_type() {
            DataType::Int64 => Cell::Int64(values.int64s()[at]),
            DataType::Float64 => Cell::Float64(values.float64s()[at]),
            DataType::String => Cell::String(values.strings().get(at)),
        })
    }
}

/// That column `column`'s value, `cell`, isn't `wanted`.
fn wrong(column: usize, cell: &Cell, wanted: &str) -> Error {
    let found = match cell {
        Cell::Null => "NULL",
        Cell::Int64(_) => "an integer",
        Cell::Float64(_) => "a double",
        Cell::String(_) => "a string",
    };
    Error::Column(format!("column {column} is {found}, not {wanted}"))
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use alloc::borrow::ToOwned;
    use alloc::string::ToString;

    use pipit_kernel::allocator::Heap;
    use pipit_kernel::buffer::Buffer;
    use pipit_kernel::context::Context;
    use pipit_kernel::env::Memory;
    use pipit_kernel::table::Table;

    use super::*;

    /// `ids`: `id` 10, 11 and 12, as a sequence, and `v` 1, 2 and 3; and
    /// Parquet files in memory, by name, as `memory://small.parquet`.
    fn database() -> Database<'static> {
        let env = pipit_testing::env();
        let id = ColumnView::sequence(&mut Context::new(env, None), 10, 3).unwrap();
        let mut values = Buffer::allocate(env, 24).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let v =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();
        let schema = [("id", DataType::Int64), ("v", DataType::Int64)];
        let open = |location: &str| {
            let file = |name: &str| -> Box<dyn ByteSource> {
                Box::new(match name {
                    "zstd.parquet" => {
                        include_bytes!("../../pipitdb-parquet/tests/data/zstd.parquet")
                    }
                    _ => {
                        include_bytes!("../../pipitdb-parquet/tests/data/small.parquet").as_slice()
                    }
                })
            };
            let names = location.trim_start_matches("memory://").split(',');
            Ok(names.map(file).collect())
        };
        let mut db = Builder::with_env(env).source("memory", open).build();
        db.add_table("ids", Table::new(env, &schema, &[&[id, v]]).unwrap()).unwrap();
        db
    }

    /// Found by fuzzing: a scan nothing read a column of kept one anyway,
    /// lazy, which a sort above a join met and held.
    #[test]
    #[cfg(feature = "parquet")]
    fn sorts_what_reads_no_column_of_a_table() {
        let mut db = database();
        db.add("small", "memory://small.parquet").unwrap();
        let query = "FROM small |> SELECT 'x' AS c |> CROSS JOIN ids |> ORDER BY id |> LIMIT 2";
        let x = || Value::String(b"x".to_vec());
        assert_eq!(
            db.query(query).unwrap().rows,
            [[x(), Value::Int64(10), Value::Int64(1)], [x(), Value::Int64(10), Value::Int64(1)]]
        );
    }

    /// A file compressed with a codec this build lacks, the second here,
    /// fails as it's added, saying which and with what.
    #[test]
    #[cfg(feature = "parquet")]
    fn names_a_file_of_a_codec_it_lacks() {
        let mut db = database();
        let location = "memory://small.parquet,zstd.parquet";
        let lacks = format!(
            "{location}: file 1 is compressed with ZSTD, which this build can't decompress"
        );
        assert_eq!(db.add("t", location), Err(Error::Open(lacks)));
        assert!(matches!(db.query("FROM t"), Err(Error::Query(_))));
    }

    /// A cross join of tables nothing reads a column of makes batches of no
    /// columns, which `count(*)` read its column of anyway.
    #[test]
    fn counts_a_cross_join_of_no_columns() {
        let output = database().query("FROM ids |> CROSS JOIN ids AS u |> AGGREGATE count(*) AS n");
        assert_eq!(output.unwrap().rows, [[Value::Int64(9)]]);
    }

    /// A table's name, or its alias, can be quoted wherever it's written,
    /// with any bytes but a quote, dots too, as qualified names' halves.
    #[test]
    fn reads_tables_by_quoted_names() {
        let mut db = database();
        let id =
            ColumnView::sequence(&mut Context::new(pipit_testing::env(), None), 10, 3).unwrap();
        let table = Table::new(pipit_testing::env(), &[("id", DataType::Int64)], &[&[id]]).unwrap();
        db.add_table("my-table.v2", table).unwrap();
        for query in [
            r#"FROM "my-table.v2" |> SELECT "my-table.v2".id"#,
            r#"FROM "my-table.v2" AS "my t" |> SELECT "my t"."id""#,
            r#"FROM ids |> JOIN "my-table.v2" AS "b b" ON ids.id = "b b".id |> SELECT "b b".id"#,
        ] {
            let rows = db.query(query).unwrap().rows;
            assert_eq!(
                rows,
                [[Value::Int64(10)], [Value::Int64(11)], [Value::Int64(12)]],
                "{query}"
            );
        }
    }

    /// The string and math functions are there to call.
    #[test]
    #[cfg(feature = "math")]
    fn computes_functions() {
        let query = "FROM ids |> LIMIT 1 |> SELECT upper('é') AS s, floor(2.5) AS f";
        let rows = database().query(query).unwrap().rows;
        assert_eq!(rows, [[Value::String("É".into()), Value::Float64(2.0)]]);
    }

    #[test]
    fn runs_queries() {
        let db = database();
        let output = db.query("FROM ids |> WHERE v > 1 |> SELECT id, v * 2 AS w").unwrap();
        assert_eq!(output.columns, ["id", "w"]);
        assert_eq!(
            output.rows,
            [[Value::Int64(11), Value::Int64(4)], [Value::Int64(12), Value::Int64(6)]]
        );
    }

    /// A statement's rows are read one at a time, through each batch's
    /// selection, each value as its type, and it runs again from the start.
    #[test]
    fn reads_rows_of_a_statement() {
        let db = database();
        let query = "FROM ids |> WHERE v != 2 |> SELECT id, 'a' AS s, v * 0.5 AS h";
        let mut statement = db.prepare(query).unwrap();
        assert!(statement.column_names().eq(["id", "s", "h"]));
        for _ in 0..2 {
            let mut rows = statement.query().unwrap();
            let mut read = Vec::new();
            while let Some(row) = rows.next().unwrap() {
                let s = row.get_str(1).unwrap().unwrap();
                let (id, h) = (row.get_i64(0).unwrap().unwrap(), row.get_f64(2).unwrap().unwrap());
                read.push((id, s.to_owned(), h));
                let wrong = row.get_f64(0).unwrap_err();
                assert_eq!(wrong.to_string(), "column 0 is an integer, not a double");
                assert!(matches!(row.get(3), Err(Error::Column(_))));
            }
            assert_eq!(read, [(10, "a".into(), 0.5), (12, "a".into(), 1.5)]);
            assert!(rows.next().unwrap().is_none());
        }
    }

    #[test]
    fn reads_nulls_as_none() {
        let db = database();
        let mut statement = db.prepare("FROM ids |> LIMIT 1 |> SELECT NULL AS n").unwrap();
        let mut rows = statement.query().unwrap();
        let row = rows.next().unwrap().unwrap();
        assert_eq!(row.get(0), Ok(Value::Null));
        assert_eq!(row.get_i64(0), Ok(None));
        assert_eq!(row.get_f64(0), Ok(None));
        assert_eq!(row.get_str(0), Ok(None));
    }

    #[test]
    fn says_why_a_query_failed() {
        let error = database().query("FROM nowhere").unwrap_err();
        assert!(matches!(error, Error::Query(_)));
        assert!(error.to_string().starts_with("error[E0014]"), "{error}");
        let error = database().query("FROM ids |> SELECT v + 9223372036854775807 AS x");
        let error = error.unwrap_err();
        assert_eq!(error, Error::Run(RunError::Overflow));
        assert_eq!(error.to_string(), "an integer result didn't fit in 64 bits");
    }

    #[test]
    #[cfg(feature = "parquet")]
    fn opens_files_by_scheme_and_first_bytes() {
        let mut db = database();
        db.add("small", "memory://small.parquet").unwrap();
        db.add("unnamed", "memory://small").unwrap();
        assert_eq!(
            db.query("FROM unnamed |> AGGREGATE count(*) AS n").unwrap().rows,
            [[Value::Int64(5000)]]
        );
        let taken = Error::Open("small: a table has this name already".into());
        assert_eq!(db.add("small", "memory://small.parquet"), Err(taken));
        assert!(matches!(db.add("unknown", "elsewhere://small"), Err(Error::Open(_))));
        let mut statement = db.prepare("FROM small |> SELECT 1 AS one").unwrap();
        let (mut rows, mut read) = (statement.query().unwrap(), 0);
        while let Some(row) = rows.next().unwrap() {
            read += row.get_i64(0).unwrap().unwrap();
        }
        assert_eq!(read, 5000);
    }

    #[test]
    #[cfg(all(feature = "s3", not(feature = "https")))]
    fn says_which_feature_reads_a_remote_file() {
        let mut db = Database::with_env(pipit_testing::env());
        for (location, scheme) in [("https://host/t.parquet", "https"), ("s3://b/t.parquet", "s3")]
        {
            let needs = format!(
                "{location}: reading {scheme}:// needs pipitdb's `https` feature, or a Transport \
                 given to Database::builder()"
            );
            assert_eq!(db.add("t", location), Err(Error::Open(needs)));
        }
    }

    /// Tables and queries take memory from the caller's `Env`, within its
    /// budget.
    #[test]
    fn runs_out_of_the_memory_it_is_given() {
        let env = Env::new(Memory::new(Heap, 256 << 10)).unwrap();
        let mut db = Database::with_env(&env);
        let id = [ColumnView::sequence(&mut Context::new(&env, None), 0, 2048).unwrap()];
        let groups = [&id[..]; 128];
        db.add_table("ids", Table::new(&env, &[("id", DataType::Int64)], &groups).unwrap())
            .unwrap();
        let sorted = db.query("FROM ids |> ORDER BY id DESC");
        assert_eq!(sorted.unwrap_err(), Error::Run(RunError::OutOfMemory));
    }

    #[test]
    fn shows_values() {
        let shown =
            [Value::Null, Value::Int64(7), Value::Float64(1.5), Value::String(b"a\xffb".to_vec())]
                .map(|value| value.to_string());
        assert_eq!(shown, ["NULL", "7", "1.5", "a\u{FFFD}b"]);
    }
}
