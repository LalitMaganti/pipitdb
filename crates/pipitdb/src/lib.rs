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
//! may have `*` and `?` in its file name, `file://`, `http://` or
//! `https://`. Their format is found by their extension or their first
//! bytes. Remote files need the `https` feature's client, or a `Transport`
//! given to `Database::builder`.
//!
//! Tables and queries take their memory from an `Env`. `Database::new`
//! uses one per thread, from the heap, without a limit. `Database::with_env`
//! takes the caller's, whose budget then bounds them. Without the `std`
//! feature, which `file` and `http` need, this crate is `no_std`, and
//! `with_env` is the way in.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "file")]
mod glob;
pub mod io;
pub mod sansio;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
#[cfg(feature = "http")]
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use pipit_kernel::Error as KernelError;
use pipit_kernel::batch::RowBatch;
use pipit_kernel::batch::{ColumnView, DataType, Form};
use pipit_kernel::memory::Env;
#[cfg(feature = "std")]
use pipit_kernel::memory::Heap;
#[cfg(feature = "std")]
use pipit_kernel::memory::Memory;
use pipit_kernel::query::OutputColumn;
use pipit_syntax::registry::Registry;

pub use io::Source;
#[cfg(feature = "http")]
pub use io::http::Transport;
pub use pipit_kernel::table::{Scannable, Unreadable};
pub use pipit_syntax::error::{
    BindError, ErrorKind, LexError, LimitError, Span, SyntaxError, TypeError, Unsupported,
    UnsupportedError,
};
pub use pipit_syntax::lexer::TokenKind;

static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
]);

/// Every stage and function PipeSQL has, plain SQL if enabled, and the
/// string, date and math functions.
static REGISTRY: Registry = Registry::new(&[
    &PIPESQL,
    #[cfg(feature = "sql")]
    &pipit_sql::SQL,
])
.with_functions(&[
    pipit_syntax::registry::CHOICES,
    pipit_builtins::STRING_FUNCTIONS,
    #[cfg(feature = "dates")]
    pipit_builtins::DATE_FUNCTIONS,
    #[cfg(feature = "math")]
    pipit_builtins::MATH_FUNCTIONS,
])
.with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
.with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

/// Details of a query error: its typed subtype `K`, where in the query it
/// happened, and the rendered message.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QueryError<K> {
    /// The specific error within its category.
    pub kind: K,
    /// Byte range in the query where the error happened.
    pub span: Span,
    /// Rendered human-readable diagnostic message.
    pub message: String,
}

impl<K> fmt::Display for QueryError<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// Why something failed, which it says in words when displayed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// A table couldn't be added: where its files are, and why.
    Open(String),
    /// Lexing the query failed.
    Lex(QueryError<LexError>),
    /// Parsing the query failed.
    Syntax(QueryError<SyntaxError>),
    /// Binding names in the query failed.
    Bind(QueryError<BindError>),
    /// Type or argument checking in the query failed.
    Type(QueryError<TypeError>),
    /// The query uses a feature or column type pipitdb doesn't support yet.
    Unsupported(QueryError<UnsupportedError>),
    /// The query exceeded a structural limit (size, nesting, or plan depth).
    Limit(QueryError<LimitError>),
    /// Running the query failed.
    Run(RunError),
    /// A row's value was read from a column it doesn't have, or as a type
    /// it isn't.
    Column(String),
}

impl Error {
    /// The byte span in the query where the error occurred, if it is a query
    /// error.
    pub fn span(&self) -> Option<Span> {
        match self {
            Error::Lex(error) => Some(error.span),
            Error::Syntax(error) => Some(error.span),
            Error::Bind(error) => Some(error.span),
            Error::Type(error) => Some(error.span),
            Error::Unsupported(error) => Some(error.span),
            Error::Limit(error) => Some(error.span),
            Error::Open(_) | Error::Run(_) | Error::Column(_) => None,
        }
    }

    pub(crate) fn from_syntax(query: &str, error: pipit_syntax::error::Error) -> Error {
        let kind = error.kind();
        if kind == ErrorKind::OutOfMemory {
            return Error::Run(RunError::OutOfMemory);
        }
        let span = if error.span.start == u32::MAX {
            Span { start: 0, len: u32::try_from(query.len()).unwrap_or(u32::MAX) }
        } else {
            error.span
        };
        let message = pipit_syntax::diagnostics::render(query, "query", &error);
        match kind {
            ErrorKind::Lex(kind) => Error::Lex(QueryError { kind, span, message }),
            ErrorKind::Syntax(kind) => Error::Syntax(QueryError { kind, span, message }),
            ErrorKind::Bind(kind) => Error::Bind(QueryError { kind, span, message }),
            ErrorKind::Type(kind) => Error::Type(QueryError { kind, span, message }),
            ErrorKind::Unsupported(kind) => Error::Unsupported(QueryError { kind, span, message }),
            ErrorKind::Limit(kind) => Error::Limit(QueryError { kind, span, message }),
            ErrorKind::OutOfMemory => Error::Run(RunError::OutOfMemory),
        }
    }

    pub(crate) fn from_prepare_kernel(query: &str, error: KernelError) -> Error {
        let span = Span { start: 0, len: u32::try_from(query.len()).unwrap_or(u32::MAX) };
        from_kernel_with_span(error, span)
    }

    pub(crate) fn from_prepare_kernel_span(span: Span, error: KernelError) -> Error {
        from_kernel_with_span(error, span)
    }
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
    /// A subquery used as a value made more than one row.
    TooManyRows,
    /// A `LIMIT` or `OFFSET` evaluated to a negative number.
    NegativeLimit,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Open(why) | Error::Column(why) => f.write_str(why),
            Error::Lex(error) => fmt::Display::fmt(error, f),
            Error::Syntax(error) => fmt::Display::fmt(error, f),
            Error::Bind(error) => fmt::Display::fmt(error, f),
            Error::Type(error) => fmt::Display::fmt(error, f),
            Error::Unsupported(error) => fmt::Display::fmt(error, f),
            Error::Limit(error) => fmt::Display::fmt(error, f),
            Error::Run(error) => f.write_str(match error {
                RunError::OutOfMemory => "out of memory",
                RunError::Io => "data couldn't be read",
                RunError::Corrupt => "data is damaged, cut short, or not what it claims to be",
                RunError::Unsupported => {
                    "data or a query uses something pipitdb doesn't support yet"
                }
                RunError::Overflow => "an integer result didn't fit in 64 bits",
                RunError::TooManyRows => "a subquery used as a value made more than one row",
                RunError::NegativeLimit => "LIMIT or OFFSET cannot be negative",
            }),
        }
    }
}

impl core::error::Error for Error {}

/// Converts a kernel error to [`Error`], attaching `span` to query-level
/// errors.
fn from_kernel_with_span(error: KernelError, span: Span) -> Error {
    Error::Run(match error {
        KernelError::OutOfMemory => RunError::OutOfMemory,
        KernelError::Io | KernelError::Pending => RunError::Io,
        KernelError::Corrupt => RunError::Corrupt,
        KernelError::Unsupported => RunError::Unsupported,
        KernelError::Overflow => RunError::Overflow,
        KernelError::TooManyRows => RunError::TooManyRows,
        KernelError::NegativeLimit => RunError::NegativeLimit,
        KernelError::TooDeep => {
            return Error::Limit(QueryError {
                kind: LimitError::NestingTooDeep,
                span,
                message: describe(error).into(),
            });
        }
        KernelError::TooLarge => {
            return Error::Limit(QueryError {
                kind: LimitError::QueryTooLarge,
                span,
                message: describe(error).into(),
            });
        }
        KernelError::WrongType(_) | KernelError::ParameterCount => {
            return Error::Type(QueryError {
                kind: TypeError::ArgumentType,
                span,
                message: describe(error).into(),
            });
        }
        KernelError::WrongSession | KernelError::NotInScope => {
            return Error::Bind(QueryError {
                kind: BindError::UnknownColumn,
                span,
                message: describe(error).into(),
            });
        }
    })
}

impl From<KernelError> for Error {
    fn from(error: KernelError) -> Error {
        from_kernel_with_span(error, Span { start: 0, len: 0 })
    }
}

impl From<pipit_kernel::memory::AllocError> for Error {
    fn from(_: pipit_kernel::memory::AllocError) -> Error {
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
        KernelError::TooManyRows => "a subquery used as a value made more than one row",
        KernelError::NegativeLimit => "LIMIT or OFFSET cannot be negative",
        KernelError::ParameterCount => "wrong number of bound parameters",
        KernelError::Pending => "the query is waiting for bytes",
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
type Opener = dyn Fn(&str) -> Result<Vec<Box<dyn Source>>, Error>;

/// Tables by name, opened once, which queries read.
pub struct Database<'e> {
    /// Sans-I/O database holding the registered tables and `Env`.
    inner: sansio::Database<'e>,
    /// Opened backing files, indexed by sans-I/O file id.
    files: Vec<Box<dyn Source>>,
    /// How files are opened for schemes of the builder's.
    openers: Vec<(String, Box<Opener>)>,
    /// How remote files are fetched, if there's a way.
    #[cfg(feature = "http")]
    transport: Option<Arc<dyn Transport>>,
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
            transport: Some(Arc::new(io::http::Ureq::new())),
            #[cfg(all(feature = "http", any(not(feature = "https"), target_family = "wasm")))]
            transport: None,
        }
    }

    /// Opens locations `scheme://...` with `opener`, before pipitdb's own.
    pub fn source(
        mut self,
        scheme: &str,
        opener: impl Fn(&str) -> Result<Vec<Box<dyn Source>>, Error> + 'static,
    ) -> Builder<'e> {
        self.openers.push((scheme.into(), Box::new(opener)));
        self
    }

    /// Fetches `http://` and `https://` files with `transport`,
    /// such as a host's own, where pipitdb's `https` feature is off or
    /// can't be built, as on Wasm.
    #[cfg(feature = "http")]
    pub fn transport(mut self, transport: impl Transport + 'static) -> Builder<'e> {
        self.transport = Some(Arc::new(transport));
        self
    }

    pub fn build(self) -> Database<'e> {
        Database {
            inner: sansio::Database::with_env(self.env),
            files: Vec::new(),
            openers: self.openers,
            #[cfg(feature = "http")]
            transport: self.transport,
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
    pub fn add(&mut self, name: &str, location: &str) -> Result<(), Error> {
        let files = self.open(location)?;
        let Some(first) = files.first() else {
            return Err(Error::Open(format!("{location}: no files")));
        };
        let format = format(location, &**first)?;
        let sizes: Vec<u64> = files.iter().map(|f| f.len()).collect();
        let open = self.inner.open_table(name, format, &sizes)?;
        let base = open.first_file() as usize;
        let opened = sansio::drive(open, sansio::OpenTable::step, |req| {
            let local = req.file() as usize - base;
            files[local]
                .read(req.offset(), req.dst())
                .map_err(|_| Error::Open(format!("{location}: data couldn't be read")))
        });
        if let Err(error) = opened {
            return Err(match error {
                Error::Open(msg) => {
                    let rest = msg.strip_prefix(name).and_then(|s| s.strip_prefix(": "));
                    Error::Open(match rest {
                        Some(rest) => format!("{location}: {rest}"),
                        None => msg,
                    })
                }
                error => error,
            });
        }
        for file in &files {
            file.done();
        }
        self.files.extend(files);
        Ok(())
    }

    /// Names `table`, of any `Scannable`, such as a table in memory.
    pub fn add_table(&mut self, name: &str, table: impl Scannable + 'e) -> Result<(), Error> {
        self.inner.add_table(name, table)
    }

    /// Compiles `pipesql` and chooses how to run it, once, to run it any
    /// number of times.
    pub fn prepare(&self, pipesql: &str) -> Result<Statement<'_>, Error> {
        let inner = self.inner.prepare(pipesql)?;
        Ok(Statement { inner, env: self.inner.env(), files: &self.files })
    }

    /// Compiles and prepares the first statement in `sql`, returning it along
    /// with the unparsed tail after that statement's `;`. Returns `Ok(None)`
    /// if `sql` contains only whitespace, comments, or empty `;` statements.
    pub fn prepare_next<'q>(&self, sql: &'q str) -> Result<Option<Prepared<'_, 'q>>, Error> {
        let Some(next) = self.inner.prepare_next(sql)? else {
            return Ok(None);
        };
        let statement =
            Statement { inner: next.statement, env: self.inner.env(), files: &self.files };
        Ok(Some(Prepared { statement, tail: next.tail }))
    }

    /// Runs every semicolon-delimited statement in `sql` sequentially and
    /// collects the last statement's result (or an empty [`Output`] if `sql`
    /// has no statements).
    pub fn query(&self, sql: &str) -> Result<Output, Error> {
        let mut offset = 0;
        let mut output = Output::default();
        while let Some((inner, next_offset)) = self.inner.prepare_at(sql, offset)? {
            offset = next_offset;
            let mut statement = Statement { inner, env: self.inner.env(), files: &self.files };
            let columns: Vec<String> = statement.columns().map(|c| String::from(c.name)).collect();
            let mut current = Output { rows: Vec::new(), columns };
            let mut rows = statement.query()?;
            while let Some(row) = rows.next()? {
                let values = (0..current.columns.len()).map(|column| row.get(column));
                current.rows.push(values.collect::<Result<_, _>>()?);
            }
            output = current;
        }
        Ok(output)
    }

    /// The files at `location`, by its scheme.
    fn open(&self, location: &str) -> Result<Vec<Box<dyn Source>>, Error> {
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
                let open = |path: &std::path::PathBuf| match io::file::FileSource::open(path) {
                    Ok(file) => Ok(Box::new(file) as Box<dyn Source>),
                    Err(error) => Err(Error::Open(format!("{}: {error}", path.display()))),
                };
                paths.iter().map(open).collect()
            }
            #[cfg(feature = "http")]
            Some(scheme @ ("http" | "https")) => {
                let file = io::http::HttpSource::open(self.transport(location, scheme)?, location);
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

/// What a CSV open error means, in words.
#[cfg(feature = "csv")]
fn describe_csv(error: pipit_csv::Error) -> &'static str {
    match error {
        pipit_csv::Error::OutOfMemory => "out of memory",
        pipit_csv::Error::BudgetTooSmallToSniff => "memory budget is too small to sniff CSV",
        pipit_csv::Error::Io => "data couldn't be read",
        pipit_csv::Error::Empty => "CSV has no rows",
        pipit_csv::Error::Utf16 => "UTF-16 CSV isn't supported yet",
        pipit_csv::Error::NotUtf8 { .. } => "CSV header isn't UTF-8",
        pipit_csv::Error::Unterminated => "CSV has an unterminated quoted field",
        pipit_csv::Error::Unaccounted => "data is damaged, cut short, or not what it claims to be",
        pipit_csv::Error::Pending => "the query is waiting for bytes",
    }
}

/// The format of the files at `location`, by its extension or, failing that,
/// by `first`'s first bytes.
fn format(location: &str, first: &dyn Source) -> Result<sansio::Format, Error> {
    let path = location.split(['?', '#']).next().unwrap_or(location);
    let extension = path.rsplit_once('.').map_or("", |(_, extension)| extension);
    let is = |extensions: &[&str], magic: &[u8; 4]| {
        let mut first_bytes = [0; 4];
        extensions.iter().any(|e| extension.eq_ignore_ascii_case(e))
            || (first.read(0, &mut first_bytes).is_ok() && &first_bytes == magic)
    };
    if is(&["parquet", "parq", "pq"], b"PAR1") {
        return Ok(sansio::Format::Parquet);
    }
    if ["csv", "tsv"].iter().any(|e| extension.eq_ignore_ascii_case(e)) {
        return Ok(sansio::Format::Csv);
    }
    Err(Error::Open(format!("{location}: not a format pipitdb reads")))
}

/// The type of a column's values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Type {
    Int64,
    Float64,
    String,
}

impl From<DataType> for Type {
    fn from(data_type: DataType) -> Type {
        match data_type {
            DataType::Int64 => Type::Int64,
            DataType::Float64 => Type::Float64,
            DataType::String => Type::String,
        }
    }
}

/// A column of a statement's result: its name, type and nullability.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Column<'a> {
    /// Its name.
    pub name: &'a str,
    /// What type its values are.
    pub data_type: Type,
    /// Whether it can hold `NULL`.
    pub nullable: bool,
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

/// A query, prepared to run any number of times over a database's tables.
pub struct Statement<'db> {
    /// Sans-I/O statement.
    inner: sansio::Statement<'db>,
    /// Allocator for prefetching in blocking sources.
    env: &'db Env,
    /// Backing files indexed by sans-I/O file id.
    files: &'db [Box<dyn Source>],
}

impl Statement<'_> {
    /// The result's columns, in order: each column's name, type and
    /// nullability, known before the statement runs.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = Column<'_>> {
        self.inner.columns()
    }

    /// Starts a run, whose rows are read one at a time.
    pub fn query(&mut self) -> Result<Rows<'_>, Error> {
        let run = self.inner.run()?;
        Ok(Rows { run, env: self.env, files: self.files })
    }
}

/// A run's rows, read one at a time, from batches as the run makes them.
pub struct Rows<'s> {
    /// Sans-I/O run driven synchronously.
    run: sansio::Run<'s>,
    /// Allocator for prefetching in blocking sources.
    env: &'s Env,
    /// Backing files indexed by sans-I/O file id.
    files: &'s [Box<dyn Source>],
}

impl Rows<'_> {
    /// The next row, lent until the next call, or `None` once there are no
    /// more.
    #[expect(clippy::should_implement_trait, reason = "it lends a row, which `Iterator` can't")]
    pub fn next(&mut self) -> Result<Option<Row<'_>>, Error> {
        let (env, files) = (self.env, self.files);
        self.run.next_with(|req| {
            let file = files.get(req.file() as usize).ok_or(Error::Run(RunError::Io))?;
            file.fill(env, req).map_err(|_| Error::Run(RunError::Io))
        })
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
mod tests {
    use alloc::borrow::ToOwned;
    use alloc::string::ToString;

    use pipit_kernel::batch::EvalContext;
    use pipit_kernel::memory::Buffer;
    use pipit_kernel::memory::Heap;
    use pipit_kernel::memory::Memory;
    use pipit_kernel::table::Table;

    use super::*;

    /// `ids`: `id` 10, 11 and 12, as a sequence, and `v` 1, 2 and 3; and
    /// Parquet files in memory, by name, as `memory://small.parquet`.
    fn database() -> Database<'static> {
        let env = pipit_testing::env();
        let id = ColumnView::sequence(&mut EvalContext::new(env), 10, 3).unwrap();
        let mut values = Buffer::allocate(env, 24).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[1, 2, 3]);
        let v = ColumnView::new(&mut EvalContext::new(env), DataType::Int64, values, None).unwrap();
        let schema = [("id", DataType::Int64), ("v", DataType::Int64)];
        let open = |location: &str| {
            const GZIP_FILE: [u8; 562] = {
                let mut bytes = *include_bytes!("../../pipitdb-parquet/tests/data/zstd.parquet");
                bytes[294] = 4; // zigzag(2) = GZIP
                bytes
            };
            let file = |name: &str| -> Box<dyn Source> {
                Box::new(match name {
                    "zstd.parquet" => {
                        include_bytes!("../../pipitdb-parquet/tests/data/zstd.parquet").as_slice()
                    }
                    "gzip.parquet" => GZIP_FILE.as_slice(),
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
        let location = "memory://small.parquet,gzip.parquet";
        let lacks = format!(
            "{location}: file 1 is compressed with GZIP, which this build can't decompress"
        );
        assert_eq!(db.add("t", location), Err(Error::Open(lacks)));
        assert!(matches!(db.query("FROM t"), Err(Error::Bind(_))));
    }

    #[test]
    #[cfg(all(feature = "parquet", feature = "zstd"))]
    fn reads_zstd_parquet() {
        let mut db = database();
        db.add("z", "memory://zstd.parquet").unwrap();
        let out = db.query("FROM z |> AGGREGATE sum(id) AS s").unwrap();
        assert_eq!(out.rows, [[Value::Int64(45)]]);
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
        let id = ColumnView::sequence(&mut EvalContext::new(pipit_testing::env()), 10, 3).unwrap();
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

    #[test]
    #[cfg(feature = "cast")]
    fn casts_between_types() {
        let db = database();
        let out = db
            .query(
                "FROM ids |> LIMIT 1 |> SELECT \
                 CAST(1.5 AS BIGINT) AS a, \
                 CAST(-1.5 AS INT64) AS b, \
                 CAST(42 AS DOUBLE) AS c, \
                 CAST(42 AS VARCHAR) AS d, \
                 CAST(3.0 AS STRING) AS e, \
                 CAST(' -7 ' AS INT) AS f, \
                 CAST('3.5' AS FLOAT64) AS g, \
                 CAST(5 AS BOOL) AS h, \
                 CAST(0.0 AS BOOLEAN) AS i, \
                 CAST('true' AS BOOL) AS j, \
                 CAST(NULL AS STRING) AS k",
            )
            .unwrap();
        assert_eq!(
            out.rows,
            [[
                Value::Int64(2),
                Value::Int64(-2),
                Value::Float64(42.0),
                Value::String(b"42".to_vec()),
                Value::String(b"3.0".to_vec()),
                Value::Int64(-7),
                Value::Float64(3.5),
                Value::Int64(1),
                Value::Int64(0),
                Value::Int64(1),
                Value::Null,
            ]]
        );
        assert_eq!(
            db.query("FROM ids |> LIMIT 1 |> SELECT CAST('abc' AS INT64) AS x").unwrap_err(),
            Error::Run(RunError::Overflow)
        );
        assert_eq!(
            db.query("FROM ids |> LIMIT 1 |> SELECT CAST(CAST('1e30' AS DOUBLE) AS BIGINT) AS x")
                .unwrap_err(),
            Error::Run(RunError::Overflow)
        );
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
    #[cfg(feature = "dates")]
    fn computes_date_functions() {
        let query = "FROM ids |> LIMIT 1 |> SELECT date_trunc('day', 90000, 's') AS d, date(0, 'days') AS s";
        let rows = database().query(query).unwrap().rows;
        assert_eq!(rows, [[Value::Int64(86400), Value::String("1970-01-01".into())]]);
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
        assert!(statement.columns().map(|c| c.name).eq(["id", "s", "h"]));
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
    fn describes_columns_before_running() {
        let db = database();
        let query = "FROM ids |> WHERE v > 999 |> SELECT id, v * 0.5 AS h, 'a' AS s, NULL AS n";
        let mut statement = db.prepare(query).unwrap();
        let columns: Vec<_> = statement.columns().collect();
        assert_eq!(
            columns,
            [
                Column { name: "id", data_type: Type::Int64, nullable: false },
                Column { name: "h", data_type: Type::Float64, nullable: false },
                Column { name: "s", data_type: Type::String, nullable: false },
                Column { name: "n", data_type: Type::Int64, nullable: true },
            ]
        );
        let mut rows = statement.query().unwrap();
        assert!(rows.next().unwrap().is_none());
    }

    #[test]
    fn says_why_a_query_failed() {
        let error = database().query("FROM nowhere").unwrap_err();
        let Error::Bind(ref query_error) = error else {
            panic!("expected Bind error, got {error:?}");
        };
        assert_eq!(query_error.kind, BindError::UnknownTable);
        assert_eq!(query_error.span, Span { start: 5, len: 7 });
        assert_eq!(&"FROM nowhere"[query_error.span.range()], "nowhere");
        assert!(error.to_string().starts_with("error[E0014]"), "{error}");

        let error = database().query("FROM ids |> SELECT 'unterminated").unwrap_err();
        assert!(matches!(error, Error::Lex(QueryError { kind: LexError::UnterminatedString, .. })));

        let error = database().query("SELECT FROM").unwrap_err();
        assert!(matches!(error, Error::Syntax(_)));
        assert!(error.span().is_some());

        let error = database().query("FROM ids |> SELECT 'a' + 1 AS x").unwrap_err();
        assert!(matches!(error, Error::Type(QueryError { kind: TypeError::ExpectedNumber, .. })));

        let error = database().query("FROM ids |> SELECT v + 9223372036854775807 AS x");
        let error = error.unwrap_err();
        assert_eq!(error, Error::Run(RunError::Overflow));
        assert_eq!(error.to_string(), "an integer result didn't fit in 64 bits");
    }

    #[test]
    fn prepares_multiple_statements_with_tail_and_query_returns_last() {
        let db = database();
        let sql = ";; -- leading comment\nFROM ids |> WHERE id = 10 |> SELECT v;\n\
                   SELECT v FROM ids WHERE id = 12; ; /* trailing */";

        // `prepare_next` yields each statement and its unparsed tail.
        let mut rest = sql;
        let mut results = Vec::new();
        while let Some(Prepared { mut statement, tail }) = db.prepare_next(rest).unwrap() {
            let mut rows = statement.query().unwrap();
            let mut values = Vec::new();
            while let Some(row) = rows.next().unwrap() {
                values.push(row.get_i64(0).unwrap());
            }
            results.push(values);
            rest = tail;
        }
        assert_eq!(results, [alloc::vec![Some(1)], alloc::vec![Some(3)]]);

        // `query` runs all statements and returns the last statement's output.
        let last = db.query(sql).unwrap();
        assert_eq!(last.rows, [alloc::vec![Value::Int64(3)]]);

        // Empty / comment-only input returns an empty output.
        let empty = db.query(";; -- nothing here").unwrap();
        assert!(empty.columns.is_empty() && empty.rows.is_empty());

        // Statement 1 succeeds even when statement 2 has a lex error right after `;`.
        let mixed = "FROM ids |> SELECT id; 'unterminated";
        let first = db.prepare_next(mixed).unwrap().unwrap();
        let err = db.prepare_next(first.tail).err().unwrap();
        let Error::Lex(ref query_error) = err else {
            panic!("expected Lex error, got {err:?}");
        };
        assert_eq!(query_error.kind, LexError::UnterminatedString);
        assert_eq!(&first.tail[query_error.span.range()], "'unterminated");

        // `query` preserves exact full-input spans and line numbers on later statements.
        let bad_second = "FROM ids |> SELECT id;\nFROM nowhere";
        let err = db.query(bad_second).unwrap_err();
        let Error::Bind(ref query_error) = err else {
            panic!("expected Bind error, got {err:?}");
        };
        assert_eq!(query_error.kind, BindError::UnknownTable);
        assert_eq!(&bad_second[query_error.span.range()], "nowhere");
        assert!(err.to_string().contains("query:2:6"), "{err}");
    }

    #[test]
    #[cfg(feature = "parquet")]
    fn names_unreadable_parquet_columns() {
        let path =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../pipitdb-parquet/tests/data/mixed.parquet");
        let mut db = Database::new();
        db.add("mixed", path).unwrap();

        let err = db.query("FROM mixed |> SELECT tags").unwrap_err().to_string();
        assert!(err.contains("E0037"), "{err}");
        assert!(err.contains("`tags`"), "{err}");
        assert!(err.contains("nested"), "{err}");
        assert!(err.contains("can't read"), "{err}");

        let err = db.query("FROM mixed |> SELECT PAIR").unwrap_err().to_string();
        assert!(err.contains("E0037"), "{err}");
        assert!(err.contains("`PAIR`"), "{err}");
        assert!(err.contains("nested"), "{err}");

        let err = db.query("FROM mixed |> SELECT missing").unwrap_err().to_string();
        assert!(err.contains("E0015"), "{err}");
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
    #[cfg(all(feature = "http", not(feature = "https")))]
    fn says_which_feature_reads_a_remote_file() {
        let mut db = Database::with_env(pipit_testing::env());
        let location = "https://host/t.parquet";
        let needs = format!(
            "{location}: reading https:// needs pipitdb's `https` feature, or a Transport \
             given to Database::builder()"
        );
        assert_eq!(db.add("t", location), Err(Error::Open(needs)));
    }

    /// Tables and queries take memory from the caller's `Env`, within its
    /// budget.
    #[test]
    fn runs_out_of_the_memory_it_is_given() {
        let env = Env::new(Memory::new(Heap, 256 << 10)).unwrap();
        let mut db = Database::with_env(&env);
        let id = [ColumnView::sequence(&mut EvalContext::new(&env), 0, 2048).unwrap()];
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

    #[test]
    #[cfg(all(feature = "file", feature = "csv"))]
    fn reads_csv_files_and_globs() {
        let dir = std::env::temp_dir().join(format!("pipitdb-csv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.csv"), "id,name\n1,alice\n2,bob\n").unwrap();
        std::fs::write(dir.join("b.csv"), "id,name\n3,carol\n").unwrap();

        let mut db = Database::new();
        db.add("one", dir.join("a.csv").to_str().unwrap()).unwrap();
        db.add("all", dir.join("*.csv").to_str().unwrap()).unwrap();
        let one = db.query("FROM one |> ORDER BY id").unwrap();
        let all = db.query("FROM all |> AGGREGATE count(*) AS n, sum(id) AS s").unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(
            one.rows,
            [
                [Value::Int64(1), Value::String(b"alice".to_vec())],
                [Value::Int64(2), Value::String(b"bob".to_vec())],
            ]
        );
        assert_eq!(all.rows, [[Value::Int64(3), Value::Int64(6)]]);
    }

    #[test]
    #[cfg(all(feature = "std", feature = "sql"))]
    fn runs_plain_sql_and_composed_queries() {
        let mut db = Database::new();
        let env = pipit_testing::env();
        let id = ColumnView::sequence(&mut EvalContext::new(env), 1, 4).unwrap();
        let table = Table::new(env, &[("id", DataType::Int64)], &[&[id]]).unwrap();
        db.add_table("nums", table).unwrap();

        let sql = db
            .query("SELECT id, id * 10 AS ten FROM nums WHERE id >= 2 ORDER BY id DESC LIMIT 2")
            .unwrap();
        assert_eq!(
            sql.rows,
            [[Value::Int64(4), Value::Int64(40)], [Value::Int64(3), Value::Int64(30)]]
        );

        let composed = db
            .query(
                "FROM (SELECT id FROM nums WHERE id >= 2) |> EXTEND id + 100 AS big |> ORDER BY big",
            )
            .unwrap();
        assert_eq!(
            composed.rows,
            [
                [Value::Int64(2), Value::Int64(102)],
                [Value::Int64(3), Value::Int64(103)],
                [Value::Int64(4), Value::Int64(104)],
            ]
        );
    }
}
