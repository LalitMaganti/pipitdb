//! Runs the queries of a suite, such as ClickBench or TPC-H, that pipitdb can
//! run over Parquet files, printing each row of each result and, to stderr,
//! how long each took, from opening its tables to its results. `check_queries.py` compares the rows with DuckDB's.
//!
//! Usage: `cargo run --profile speed -p pipitdb-bench --example suite -- [QUERIES] FILE...`
//!
//! `QUERIES` is a file of them, as `clickbench/queries.tsv` is, which is the
//! default. Each file is a table named after it, less a trailing `_N`, so
//! `hits_0.parquet` and `hits_1.parquet` are both `hits`.
//!
//! A file can be an `http://` or `https://` URL, read with `Range` requests
//! by `pipitdb::io`.
//!
//! `QUERY` runs only that query, `REPEAT` runs each that many times and times
//! the last, `QUIET` doesn't print rows, and `BUDGET` limits each timed
//! query's memory, in bytes.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Instant;

use pipit_kernel::batch::Kept;
use pipit_kernel::batch::{ColumnView, DataType, Form};
use pipit_kernel::memory::Heap;
use pipit_kernel::memory::{Env, Memory};
use pipit_kernel::query::{Session, Step};
use pipit_kernel::table::{Catalog, DynScannable};
use pipit_parquet::{Codec, Codecs};
use pipit_syntax::compile::compile;
use pipit_syntax::registry::Registry;
use pipitdb::io::Source;
use pipitdb::io::{FileSource, HttpSource, Transport, Ureq};

static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
]);

static REGISTRY: Registry = Registry::new(&[&PIPESQL, &pipit_sql::SQL])
    .with_functions(&[
        pipit_syntax::registry::CHOICES,
        pipit_builtins::STRING_FUNCTIONS,
        pipit_builtins::REGEX_FUNCTIONS,
        pipit_builtins::DATE_FUNCTIONS,
        pipit_builtins::MATH_FUNCTIONS,
    ])
    .with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
    .with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

/// ClickBench's queries: each one's name, PipeSQL, if pipitdb can run it yet,
/// and SQL, a line each.
const CLICKBENCH: &str = include_str!("../clickbench/queries.tsv");

/// Decompresses as `Codecs` does, counting the pages and the bytes they
/// decompress to, which tells how much a query read.
#[derive(Default)]
struct Counting {
    pages: Cell<u64>,
    bytes: Cell<u64>,
}

impl Codec for Counting {
    fn decompress(
        &self,
        codec: u8,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(), pipit_parquet::Error> {
        self.pages.set(self.pages.get() + 1);
        self.bytes.set(self.bytes.get() + output.len() as u64);
        Codecs.decompress(codec, input, output)
    }

    fn has(&self, codec: u8) -> bool {
        Codecs.has(codec)
    }
}

/// The tables, by name.
struct Tables<'a>(Vec<(String, DynScannable<'a>)>);

impl Catalog for Tables<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.0.iter().find(|(table, _)| table == name).map(|(_, scannable)| scannable)
    }
}

/// The table `path` is part of: its file's name, less its extension and any
/// trailing `_N`.
fn table_name(path: &str) -> String {
    let stem = std::path::Path::new(path).file_stem().map_or(path.into(), |s| s.to_string_lossy());
    let trimmed = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    match trimmed.strip_suffix('_') {
        Some(name) if trimmed.len() < stem.len() => name.into(),
        _ => stem.into(),
    }
}

/// The queries in `args`'s first, if it's a queries file, which it removes,
/// or else ClickBench's.
fn take_queries(args: &mut Vec<String>) -> Result<String, String> {
    let is_queries = args.first().is_some_and(|path| {
        std::path::Path::new(path).extension().is_some_and(|e| e.eq_ignore_ascii_case("tsv"))
    });
    if !is_queries {
        return Ok(CLICKBENCH.into());
    }
    let path = args.remove(0);
    std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))
}

/// A table's files, opened.
type Files = Vec<Box<dyn Source>>;

/// The files at `paths`, opened, by the table each is part of.
fn open_files(paths: &[String]) -> Result<Vec<(String, Files)>, String> {
    let mut files: Vec<(String, Files)> = Vec::new();
    let transport: Arc<dyn Transport> = Arc::new(Ureq::new());
    for path in paths {
        let remote = ["http://", "https://"].iter().any(|scheme| path.starts_with(scheme));
        let file: Box<dyn Source> = if remote {
            Box::new(HttpSource::open(transport.clone(), path).map_err(|e| format!("{path}: {e}"))?)
        } else {
            Box::new(FileSource::open(path).map_err(|e| format!("{path}: {e}"))?)
        };
        let name = table_name(path);
        match files.iter_mut().find(|(table, _)| *table == name) {
            Some((_, table)) => table.push(file),
            None => files.push((name, vec![file])),
        }
    }
    Ok(files)
}

fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let queries = take_queries(&mut args)?;
    let files = open_files(&args)?;
    let mut all_sources: Vec<&dyn Source> = Vec::new();
    let mut table_ids: Vec<(&str, Vec<u32>)> = Vec::new();
    for (name, table) in &files {
        let mut ids = Vec::with_capacity(table.len());
        for file in table {
            ids.push(u32::try_from(all_sources.len()).map_err(|e| e.to_string())?);
            all_sources.push(&**file);
        }
        table_ids.push((name.as_str(), ids));
    }
    let codecs = Counting::default();
    let mut first = true;
    for line in queries.lines() {
        let mut fields = line.split('\t');
        let (Some(number), Some(query)) = (fields.next(), fields.next()) else { continue };
        // A query with no PipeSQL is one pipitdb can't run yet; other engines
        // still run its SQL.
        if query.is_empty() {
            continue;
        }
        if std::env::var("QUERY").is_ok_and(|only| only != number) {
            continue;
        }
        let repeat = std::env::var("REPEAT").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
        // A query that fails is reported as the timed run reports it, and the
        // rest still run.
        let warm = (1..repeat).try_for_each(|_| {
            run(
                &open_tables(&codecs, &table_ids, &all_sources, false)?,
                &all_sources,
                query,
                pipitdb_bench::env(),
            )
            .map(drop)
        });
        if let Err(error) = warm {
            eprintln!("Q{number}: {error}");
            continue;
        }
        // Counts what the query holds at its peak, for the report.
        let budget = std::env::var("BUDGET").ok().and_then(|b| b.parse().ok());
        let env = Env::new(Memory::new(Heap, budget.unwrap_or(usize::MAX)))
            .map_err(|e| format!("{e:?}"))?;
        codecs.pages.set(0);
        codecs.bytes.set(0);
        // Each query opens its tables, reading their footers, as other
        // engines' queries over Parquet files do.
        let start = Instant::now();
        let tables = open_tables(&codecs, &table_ids, &all_sources, first)?;
        first = false;
        match run(&tables, &all_sources, query, &env) {
            Ok(columns) => {
                // Timed up to the results, as other engines' times are; turning
                // them into text isn't.
                let elapsed = start.elapsed();
                // QUIET skips printing, for timing and profiling.
                let rows = if std::env::var("QUIET").is_ok() { 0 } else { columns[0].len() };
                for row in 0..rows {
                    let row: Vec<String> = columns.iter().map(|column| column.text(row)).collect();
                    println!("{number}\t{}", row.join("\t"));
                }
                #[expect(clippy::cast_precision_loss, reason = "a report")]
                let peak = env.peak() as f64 / 1e6;
                #[expect(clippy::cast_precision_loss, reason = "a report")]
                let read = codecs.bytes.get() as f64 / 1e6;
                let pages = codecs.pages.get();
                eprintln!(
                    "Q{number}: {elapsed:?} peak {peak:.1} MB read {read:.1} MB in {pages} pages"
                );
            }
            Err(error) => eprintln!("Q{number}: {error}"),
        }
    }
    Ok(())
}

/// Each table of `table_ids`, opened. A table pipitdb can't read is left out,
/// so only queries reading it fail, and said why if `report`.
fn open_tables<'a>(
    codecs: &'a Counting,
    table_ids: &[(&str, Vec<u32>)],
    sources: &[&dyn Source],
    report: bool,
) -> Result<Tables<'a>, String> {
    let mut tables = Vec::new();
    for (name, ids) in table_ids {
        let pairs: Vec<(u32, &dyn Source)> =
            ids.iter().map(|&id| (id, sources[id as usize])).collect();
        match pipitdb_bench::open_parquet(pipitdb_bench::env(), codecs, &pairs) {
            Ok(table) => {
                let table =
                    DynScannable::new(pipitdb_bench::env(), table).map_err(|e| format!("{e:?}"))?;
                tables.push(((*name).to_string(), table));
            }
            Err(error) if report => eprintln!("{name}: {error:?}"),
            Err(_) => {}
        }
    }
    Ok(Tables(tables))
}

/// A column of a result: its kept rows' values, as other engines' results
/// are, so it takes memory for them alone.
struct Output {
    /// What its rows hold: that of the columns they're from.
    data_type: DataType,
    /// Whether each row is null.
    nulls: Vec<bool>,
    /// Each row's integer, or float's bits.
    words: Vec<i64>,
    /// Each row's string, one after another.
    bytes: Vec<u8>,
    /// Where each row's string ends in `bytes`.
    ends: Vec<usize>,
}

impl Output {
    fn new() -> Output {
        let data_type = DataType::Int64;
        Output {
            data_type,
            nulls: Vec::new(),
            words: Vec::new(),
            bytes: Vec::new(),
            ends: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.nulls.len()
    }

    /// Adds row `row` of `column`, reading its value through its form.
    fn push(&mut self, column: &ColumnView, row: u32) {
        self.data_type = column.data_type();
        let null = column.is_null(row);
        self.nulls.push(null);
        if let Form::Sequence(first) = column.form() {
            self.words.push(first + i64::from(row));
            return;
        }
        let values = column.values();
        let value = match column.form() {
            Form::Flat => row as usize,
            Form::Constant => 0,
            Form::Dictionary(indices) => indices[row as usize] as usize,
            Form::Sequence(_) => unreachable!(),
        };
        match self.data_type {
            DataType::Int64 => self.words.push(if null { 0 } else { values.int64s()[value] }),
            DataType::Float64 => {
                let float = if null { 0.0 } else { values.float64s()[value] };
                self.words.push(float.to_bits().cast_signed());
            }
            DataType::String => {
                if !null {
                    self.bytes.extend_from_slice(values.strings().get(value));
                }
                self.ends.push(self.bytes.len());
            }
        }
    }

    fn text(&self, row: usize) -> String {
        match self.data_type {
            _ if self.nulls[row] => "NULL".into(),
            DataType::Int64 => self.words[row].to_string(),
            DataType::Float64 => f64::from_bits(self.words[row].cast_unsigned()).to_string(),
            DataType::String => {
                let start = if row == 0 { 0 } else { self.ends[row - 1] };
                escape(&String::from_utf8_lossy(&self.bytes[start..self.ends[row]]))
            }
        }
    }
}

/// Escapes backslashes, tabs, and newlines so each row stays one TSV line.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

/// The result of `query`: a column of its kept rows for each it outputs,
/// built as each batch comes, as other engines build theirs.
fn run(
    tables: &Tables,
    sources: &[&dyn Source],
    query: &str,
    env: &Env,
) -> Result<Vec<Output>, String> {
    let mut session = Session::new(env);
    let query = compile(env, &REGISTRY, tables, query.as_bytes()).map_err(|e| format!("{e:?}"))?;
    let prepared = session.prepare(query).map_err(|e| format!("{e:?}"))?;
    let mut rows = prepared.run(&mut session).map_err(|e| format!("{e:?}"))?;
    let mut columns: Vec<Output> = prepared.columns().iter().map(|_| Output::new()).collect();
    loop {
        let batch = match rows.step().map_err(|e| format!("{e:?}"))? {
            Step::NeedBytes(mut req) => {
                sources[req.file() as usize]
                    .fill(env, &mut req)
                    .map_err(|_| "I/O error".to_string())?;
                req.complete();
                continue;
            }
            Step::Batch(batch) => batch,
            Step::Done => break,
        };
        let kept: Vec<u32> = match batch.selection().kept() {
            Kept::Prefix => (0..batch.selection().len()).collect(),
            Kept::None => Vec::new(),
            Kept::Select(rows) => rows.iter().map(|&row| u32::from(row)).collect(),
        };
        for (output, c) in columns.iter_mut().zip(prepared.columns()) {
            let column = batch.column(c.position);
            for &row in &kept {
                output.push(column, row);
            }
        }
    }
    Ok(columns)
}
