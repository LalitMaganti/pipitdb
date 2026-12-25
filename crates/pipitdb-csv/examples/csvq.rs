//! Runs a PipeSQL query over CSV files, as the pipit CLI does over Parquet:
//! `csvq [-b BYTES] [-q] [OVERRIDES] QUERY NAME=FILE...`, with overrides as
//! `common/overrides.rs` takes them, for every file.
//!
//! Prints the result as tab-separated rows, and to stderr, how long it
//! took and the most memory it used.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process::ExitCode;
use std::time::Instant;

use pipit_csv::{CsvFile, CsvTable, OpenStep};
use pipit_kernel::allocator::Heap;
use pipit_kernel::column::{ColumnView, DataType, Forms};
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::scannable::{Catalog, DynScannable};
use pipit_kernel::session::{Session, Step};
use pipit_pipesql::choices::CHOICES;
use pipit_pipesql::compile::compile;
use pipit_pipesql::registry::Registry;
use pipit_pipesql::stages::{AGGREGATION, JOINS, RELATIONAL};

#[path = "common/overrides.rs"]
mod overrides;

static PIPESQL: pipit_pipesql::PipeSql =
    pipit_pipesql::PipeSql::new(&[RELATIONAL, AGGREGATION, JOINS]);
static REGISTRY: Registry = Registry::new(&[&PIPESQL]).with_functions(&[CHOICES]);

struct Tables<'a>(Vec<(String, DynScannable<'a>)>);

impl Catalog for Tables<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }
}

fn main() -> ExitCode {
    let mut budget = 1usize << 30;
    let mut quiet = false;
    let mut overrides = overrides::Overrides::default();
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-b" => budget = args.next().and_then(|b| parse_bytes(&b)).unwrap_or(budget),
            "-q" => quiet = true,
            _ if overrides.parse(&arg, &mut args) => {}
            _ => rest.push(arg),
        }
    }
    let Some((query, specs)) = rest.split_first() else {
        eprintln!("usage: csvq [-b BYTES] [-q] QUERY NAME=FILE...");
        return ExitCode::FAILURE;
    };
    match run(query, specs, budget, quiet, &overrides) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn parse_bytes(text: &str) -> Option<usize> {
    let (digits, scale) = match text.strip_suffix("MB") {
        Some(d) => (d, 1 << 20),
        None => text.strip_suffix("KB").map_or((text, 1), |d| (d, 1 << 10)),
    };
    digits.parse::<usize>().ok().map(|n| n * scale)
}

fn read_at(file: &mut File, offset: u64, dst: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(dst).map_err(|e| e.to_string())
}

fn open_csv<'a>(
    env: &Env,
    id: usize,
    name: &str,
    file: &mut File,
    len: u64,
    options: &pipit_csv::Options<'a>,
) -> Result<CsvTable<'a>, String> {
    let id = u32::try_from(id).map_err(|e| e.to_string())?;
    let mut open = CsvTable::open(env, &[CsvFile { id, len }], *options)
        .map_err(|e| format!("can't read {name}: {}", overrides::explain_open(e)))?;
    loop {
        match open
            .step()
            .map_err(|e| format!("can't read {name}: {}", overrides::explain_open(e)))?
        {
            OpenStep::NeedBytes(mut req) => {
                read_at(file, req.offset(), req.dst())?;
                req.complete();
            }
            OpenStep::Done(table) => return Ok(table),
        }
    }
}

fn run(
    query: &str,
    specs: &[String],
    budget: usize,
    quiet: bool,
    overrides: &overrides::Overrides,
) -> Result<(), String> {
    let start = Instant::now();
    let env = Env::new(Memory::new(Heap, budget)).map_err(|_| "budget too small")?;
    let env: &Env = &env;
    let mut files = Vec::new();
    for spec in specs {
        let (name, path) = spec.split_once('=').ok_or("tables are NAME=FILE")?;
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();
        files.push((name.to_string(), file, len));
    }
    let nullstr = overrides.nullstr();
    let options = overrides.options(&nullstr);
    let mut csvs = Vec::new();
    for (id, (name, file, len)) in files.iter_mut().enumerate() {
        csvs.push((name.clone(), open_csv(env, id, name, file, *len, &options)?));
    }
    let mut tables = Vec::new();
    for (name, table) in &csvs {
        tables.push((name.clone(), DynScannable::new(env, table).map_err(|_| "out of memory")?));
    }
    let catalog = Tables(tables);
    let sniffed = start.elapsed();
    let mut session = Session::new(env);
    let compiled =
        compile(env, &REGISTRY, &catalog, query.as_bytes()).map_err(|e| format!("{e:?}"))?;
    let prepared = session.prepare(compiled).map_err(|e| format!("{e:?}"))?;
    let mut rows = prepared.run(&mut session).map_err(|e| format!("{e:?}"))?;
    let mut context = Context::new(env, None);
    let mut out = String::new();
    let mut count = 0;
    loop {
        let batch = match rows.step() {
            Ok(Step::NeedBytes(mut req)) => {
                read_at(&mut files[req.file() as usize].1, req.offset(), req.dst())?;
                req.complete();
                continue;
            }
            Ok(Step::Batch(batch)) => batch,
            Ok(Step::Done) => break,
            Err(e) => return Err(explain(e, &csvs)),
        };
        let selection = batch.selection();
        for i in 0..selection.len() {
            let row = selection.kept().row(i);
            count += 1;
            if quiet {
                continue;
            }
            for (c, column) in prepared.columns().iter().enumerate() {
                let mut values = batch.column(column.position).clone();
                values.make_in(&mut context, Forms::FLAT).map_err(|_| "out of memory")?;
                if c > 0 {
                    out.push('\t');
                }
                push_value(&mut out, &values, row as usize);
            }
            out.push('\n');
        }
    }
    print!("{out}");
    eprintln!(
        "{count} rows in {:.3} s (sniffing {:.1} ms), peak {} KB of the budget",
        start.elapsed().as_secs_f64(),
        sniffed.as_secs_f64() * 1000.0,
        env.peak() >> 10
    );
    Ok(())
}

/// Appends row `r` of `values` to `out`, as text.
fn push_value(out: &mut String, values: &ColumnView, r: usize) {
    if values.is_null(u32::try_from(r).unwrap_or(0)) {
        out.push_str("NULL");
        return;
    }
    match values.data_type() {
        DataType::Int64 => out.push_str(&values.int64s()[r].to_string()),
        DataType::Float64 => out.push_str(&values.float64s()[r].to_string()),
        DataType::String => out.push_str(&String::from_utf8_lossy(values.string_values().get(r))),
    }
}

/// What `error` says, with where in which table's file it happened, if a
/// row of one failed it.
fn explain(error: pipit_kernel::error::Error, csvs: &[(String, CsvTable)]) -> String {
    for (name, table) in csvs {
        if let Some(row) = table.error() {
            return format!("{name}: {}", overrides::explain(table, &row));
        }
    }
    format!("{error:?}")
}
