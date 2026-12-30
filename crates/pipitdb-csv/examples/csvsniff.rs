//! Sniffs CSV files and reads every row, for the scoreboard and for
//! checking that answers don't depend on the budget or the size of reads:
//! `csvsniff [--json] [--describe] [--budget BYTES] [OPTIONS] FILE_OR_GLOB`,
//! with options as `common/overrides.rs` takes them.
//!
//! Prints what was sniffed and why, and with `--json`, every row's values.

use std::fmt::Write as _;
use std::process::ExitCode;

use pipit_csv::{CsvFile, CsvOpen, CsvTable, HeaderWhy, Kind, KindWhy};
use pipit_kernel::allocator::Heap;
use pipit_kernel::bytes::drive;
use pipit_kernel::column::{DataType, Forms};
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::Scannable;

#[path = "common/overrides.rs"]
mod overrides;

fn main() -> ExitCode {
    let (mut json, mut describe) = (false, false);
    let mut budget = 1usize << 30;
    let mut path = None;
    let mut options = overrides::Overrides::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--describe" => describe = true,
            "--budget" => budget = args.next().and_then(|b| b.parse().ok()).unwrap_or(budget),
            _ if options.parse(&arg, &mut args) => {}
            _ => path = Some(arg),
        }
    }
    let Some(path) = path else {
        eprintln!("usage: csvsniff [--json] [--describe] [--budget BYTES] [OPTIONS] FILE_OR_GLOB");
        return ExitCode::FAILURE;
    };
    match run(&path, json, describe, budget, &options) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(message) if json => {
            println!("{{\"error\": {}}}", quote(message.as_bytes()));
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// The files `pattern` names: itself, or with one `*` in its file name,
/// those in its directory that match, in order.
fn files(pattern: &str) -> Result<Vec<String>, String> {
    if !pattern.contains('*') {
        return Ok(vec![pattern.into()]);
    }
    let (dir, name) = pattern.rsplit_once('/').unwrap_or((".", pattern));
    let (prefix, suffix) = name.split_once('*').ok_or("bad glob")?;
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(prefix) && n.ends_with(suffix))
        .map(|n| format!("{dir}/{n}"))
        .collect();
    out.sort();
    Ok(out)
}

fn open_slices<'a>(
    env: &Env,
    slices: &[&[u8]],
    options: pipit_csv::Options<'a>,
) -> Result<CsvTable<'a>, String> {
    let csv_files: Result<Vec<_>, _> = slices
        .iter()
        .enumerate()
        .map(|(i, s)| {
            u32::try_from(i)
                .map(|id| CsvFile { id, len: s.len() as u64 })
                .map_err(|e| e.to_string())
        })
        .collect();
    let csv_files = csv_files?;
    let open = CsvTable::open(env, &csv_files, options).map_err(overrides::explain_open)?;
    drive(open, CsvOpen::step, |req| {
        if req.copy_from(slices[req.file() as usize]) { Ok(()) } else { Err(pipit_csv::Error::Io) }
    })
    .map_err(overrides::explain_open)
}

fn run(
    path: &str,
    json: bool,
    describe: bool,
    budget: usize,
    overrides: &overrides::Overrides,
) -> Result<String, String> {
    let env = Env::new(Memory::new(Heap, budget)).map_err(|_| "no memory")?;
    let env: &Env = &env;
    let paths = files(path)?;
    // Read whole, as `FileSource` can't read files on Wasm.
    let files: Vec<Vec<u8>> =
        paths.iter().map(std::fs::read).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
    let slices: Vec<&[u8]> = files.iter().map(Vec::as_slice).collect();
    let nullstr = overrides.nullstr();
    let options = overrides.options(&nullstr);
    let table =
        open_slices(env, &slices, options).map_err(|e| format!("can't sniff {path}: {e}"))?;
    let s = table.describe();
    let mut out = String::from("{");
    let byte = |b: Option<u8>| b.map_or("null".into(), |b| quote(&[b]));
    let _ = write!(
        out,
        "\"delim\": {}, \"quote\": {}, \"escape\": {}, \"comment\": {}, \"skip\": {}, \
         \"header\": {}, ",
        byte(Some(s.dialect.delimiter)),
        byte(s.dialect.quote),
        byte(s.dialect.escape),
        byte(s.dialect.comment),
        s.skip_lines,
        s.header,
    );
    let names: Vec<String> = (0..s.columns.len()).map(|i| quote(s.name(i).as_bytes())).collect();
    let kinds: Vec<String> = s.columns.iter().map(|c| format!("\"{}\"", c.kind.name())).collect();
    let _ = write!(out, "\"names\": [{}], \"types\": [{}]", names.join(", "), kinds.join(", "));
    let (rows, count) = scan(env, &table, &slices, json);
    match rows {
        Ok(rows) => {
            let _ = write!(out, ", \"nrows\": {count}");
            if json {
                let _ = write!(out, ", \"rows\": [{}]", rows.join(", "));
            }
        }
        Err(e) => {
            let _ = write!(out, ", \"error\": {}", quote(e.as_bytes()));
        }
    }
    out.push('}');
    eprintln!("peak {} bytes of the budget", env.peak());
    if describe {
        out.push('\n');
        out.push_str(&why(&table));
    }
    Ok(out)
}

/// Why the table's dialect, header and kinds were chosen.
fn why(table: &CsvTable) -> String {
    let s = table.describe();
    let (consistent, rows) = s.consistent;
    let mut out = format!(
        "dialect: {consistent} of the first {rows} rows have {} fields\nheader: {}, as {}\n",
        s.columns.len(),
        s.header,
        match s.header_why {
            HeaderWhy::Override => "set".into(),
            HeaderWhy::NotOfKind { column } =>
                format!("its value in {} isn't of its kind", s.name(column as usize)),
            HeaderWhy::Strings => "every column is strings".into(),
            HeaderWhy::Empty => "it's empty".into(),
            HeaderWhy::Years => "it's years over columns of numbers".into(),
            HeaderWhy::Alone => "it's the only row, and not all numbers".into(),
            HeaderWhy::Fits => "every value in it fits its column's kind".into(),
        }
    );
    for (i, c) in s.columns.iter().enumerate() {
        let because = match c.why {
            KindWhy::Override => "set".to_string(),
            KindWhy::Nulls => "no sampled value isn't null".to_string(),
            KindWhy::Sampled { row, value } if c.kind == Kind::String => {
                format!("row {row} has {:?}, which nothing else reads", s.str(value))
            }
            KindWhy::Sampled { row, value } => {
                format!(
                    "every sampled value fits; row {row} last narrowed it, with {:?}",
                    s.str(value)
                )
            }
        };
        let _ = writeln!(out, "column {} {}: {}, as {because}", i + 1, s.name(i), c.kind.name());
    }
    out
}

/// Reads every row of `table`, as JSON arrays of strings if `keep`, and
/// how many there are.
fn scan(
    env: &Env,
    table: &CsvTable,
    files: &[&[u8]],
    keep: bool,
) -> (Result<Vec<String>, String>, u64) {
    let mut context = Context::new(env, None);
    let columns: Vec<(u32, Forms)> = (0..table.column_count()).map(|c| (c, Forms::FLAT)).collect();
    let columns: &[(u32, Forms)] = if keep { &columns } else { &[] };
    let mut rows = Vec::new();
    let mut count = 0;
    let result = (|| {
        let mut state = table.open(&mut context, columns).map_err(|e| format!("{e:?}"))?;
        let mut batch = RowBatch::new();
        loop {
            match table.next(&mut context, columns, &mut state, &mut batch) {
                Ok(true) => {}
                Ok(false) => break,
                Err(KernelError::Pending) => {
                    let mut req =
                        context.need_bytes().ok_or_else(|| "missing pending read".to_string())?;
                    let data = files[req.file() as usize];
                    let start = usize::try_from(req.offset()).map_err(|e| e.to_string())?;
                    let dst = req.dst();
                    dst.copy_from_slice(&data[start..start + dst.len()]);
                    req.complete();
                    continue;
                }
                Err(e) => return Err(failure(table, e)),
            }
            let selection = batch.selection();
            count += u64::from(selection.len());
            if !keep {
                continue;
            }
            for i in 0..selection.len() {
                let row = selection.kept().row(i);
                let mut cells = Vec::new();
                for c in 0..batch.column_count() {
                    let view = batch.column(c);
                    let r = row as usize;
                    cells.push(match view.data_type() {
                        _ if view.is_null(row) => "null".to_string(),
                        DataType::Int64 => quote(view.int64s()[r].to_string().as_bytes()),
                        DataType::Float64 => quote(format!("{:?}", view.float64s()[r]).as_bytes()),
                        DataType::String => quote(view.string_values().get(r)),
                    });
                }
                rows.push(format!("[{}]", cells.join(", ")));
            }
        }
        Ok(())
    })();
    (result.map(|()| rows), count)
}

fn failure(table: &CsvTable, error: pipit_kernel::error::Error) -> String {
    match table.error() {
        Some(e) => overrides::explain(table, &e),
        None => format!("{error:?}"),
    }
}

fn quote(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
