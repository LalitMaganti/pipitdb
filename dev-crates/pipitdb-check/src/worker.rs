//! Persistent `--worker` subprocess loop.
//!
//! Reads JSON-encoded [`WorkerRequest`] lines on stdin, runs `pipitdb` (in
//! `exec` or `parse` mode), and writes JSON-encoded [`WorkerOutcome`] lines on
//! stdout. Because `pipitdb` compiles with `panic = "abort"`, running inside
//! this isolated child process lets the orchestrator catch any `check!` abort,
//! capture its backtrace from stderr, and respawn cleanly.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

use pipit_kernel::memory::Heap;
use pipit_kernel::memory::{Env, Memory};
use pipit_syntax::error::ErrorKind;
use pipit_syntax::parser::parse_next_query;
use pipit_syntax::registry::Registry;
use pipitdb::{Database, Error, RunError, Span};

use crate::compare::{encode_value, multiset_hash};
use crate::schema::{MAX_STORED_ROWS, Mode, WorkerOutcome, WorkerRequest};

static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
]);

static REGISTRY: Registry = Registry::new(&[&PIPESQL, &pipit_sql::SQL]).with_functions(&[
    pipit_syntax::registry::CHOICES,
    pipit_builtins::STRING_FUNCTIONS,
    pipit_builtins::DATE_FUNCTIONS,
    pipit_builtins::MATH_FUNCTIONS,
]);

/// Runs the persistent stdin/stdout worker loop until EOF.
pub fn run_worker_loop() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    // Cache the open `Database` for default (unbudgeted) runs when consecutive
    // requests share the exact same table set.
    let mut cached_tables: Option<BTreeMap<String, String>> = None;
    let mut cached_db: Option<Database<'static>> = None;

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let outcome = match serde_json::from_str::<WorkerRequest>(&line) {
            Ok(req) => handle_request(&req, &mut cached_tables, &mut cached_db),
            Err(err) => WorkerOutcome::Err {
                category: "runtime".into(),
                subtype: "BadWorkerRequest".into(),
                token: None,
                span_start: None,
                span_len: None,
                message: format!("invalid worker request JSON: {err}"),
            },
        };
        serde_json::to_writer(&mut out, &outcome)
            .map_err(|err| io::Error::other(format!("serialize worker outcome: {err}")))?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}

fn handle_request(
    req: &WorkerRequest,
    cached_tables: &mut Option<BTreeMap<String, String>>,
    cached_db: &mut Option<Database<'static>>,
) -> WorkerOutcome {
    match req.mode {
        Mode::Parse => run_parse(&req.query, req.budget_bytes),
        Mode::Exec => {
            if let Some(budget) = req.budget_bytes {
                run_exec_budgeted(req, budget)
            } else {
                run_exec_cached(req, cached_tables, cached_db)
            }
        }
    }
}

fn run_parse(sql: &str, budget_bytes: Option<usize>) -> WorkerOutcome {
    let memory = Memory::new(Heap, budget_bytes.unwrap_or(usize::MAX));
    let Ok(env) = Env::new(memory) else {
        return WorkerOutcome::Err {
            category: "oom".into(),
            subtype: "OutOfMemory".into(),
            token: None,
            span_start: None,
            span_len: None,
            message: "out of memory".into(),
        };
    };
    let mut offset = 0_u32;
    loop {
        match parse_next_query(&env, &REGISTRY, sql.as_bytes(), offset) {
            Ok(Some((_ast, next_offset))) => offset = next_offset,
            Ok(None) => {
                return WorkerOutcome::Ok {
                    row_count: 0,
                    rows: Some(Vec::new()),
                    hash: multiset_hash(&[]),
                };
            }
            Err(error) => return from_syntax_error(sql, error),
        }
    }
}

fn run_exec_cached(
    req: &WorkerRequest,
    cached_tables: &mut Option<BTreeMap<String, String>>,
    cached_db: &mut Option<Database<'static>>,
) -> WorkerOutcome {
    if cached_tables.as_ref() != Some(&req.tables) {
        let mut db = Database::new();
        for (name, path) in &req.tables {
            if let Err(err) = db.add(name, path) {
                *cached_tables = None;
                *cached_db = None;
                return from_pipitdb_error(&req.query, err);
            }
        }
        *cached_tables = Some(req.tables.clone());
        *cached_db = Some(db);
    }
    let Some(db) = cached_db.as_ref() else {
        return WorkerOutcome::Err {
            category: "runtime".into(),
            subtype: "Internal".into(),
            token: None,
            span_start: None,
            span_len: None,
            message: "missing cached database".into(),
        };
    };
    execute_on_db(db, &req.query)
}

fn run_exec_budgeted(req: &WorkerRequest, budget: usize) -> WorkerOutcome {
    let Ok(env) = Env::new(Memory::new(Heap, budget)) else {
        return WorkerOutcome::Err {
            category: "oom".into(),
            subtype: "OutOfMemory".into(),
            token: None,
            span_start: None,
            span_len: None,
            message: "out of memory".into(),
        };
    };
    let mut db = Database::with_env(&env);
    for (name, path) in &req.tables {
        if let Err(err) = db.add(name, path) {
            return from_pipitdb_error(&req.query, err);
        }
    }
    execute_on_db(&db, &req.query)
}

fn execute_on_db(db: &Database<'_>, sql: &str) -> WorkerOutcome {
    match db.query(sql) {
        Ok(output) => {
            let row_count = output.rows.len();
            let encoded: Vec<Vec<String>> =
                output.rows.iter().map(|row| row.iter().map(encode_value).collect()).collect();
            let hash = multiset_hash(&encoded);
            let rows = (row_count <= MAX_STORED_ROWS).then_some(encoded);
            WorkerOutcome::Ok { row_count, rows, hash }
        }
        Err(err) => from_pipitdb_error(sql, err),
    }
}

fn extract_token(sql: &str, span: Span) -> Option<String> {
    let range = span.range();
    let slice = sql.get(range)?;
    if slice.is_empty() { None } else { Some(slice.to_string()) }
}

fn from_syntax_error(sql: &str, error: pipit_syntax::error::Error) -> WorkerOutcome {
    let kind = error.kind();
    let span = error.span;
    let token = extract_token(sql, span);
    let message = format!("{kind:?}");
    let (category, subtype) = match kind {
        ErrorKind::Lex(k) => ("lex", format!("{k:?}")),
        ErrorKind::Syntax(k) => ("syntax", format!("{k:?}")),
        ErrorKind::Bind(k) => ("bind", format!("{k:?}")),
        ErrorKind::Type(k) => ("type", format!("{k:?}")),
        ErrorKind::Unsupported(k) => ("unsupported", format!("{k:?}")),
        ErrorKind::Limit(k) => ("limit", format!("{k:?}")),
        ErrorKind::OutOfMemory => ("oom", "OutOfMemory".into()),
    };
    WorkerOutcome::Err {
        category: category.into(),
        subtype,
        token,
        span_start: Some(span.start),
        span_len: Some(span.len),
        message,
    }
}

fn query_err<K: std::fmt::Debug>(
    sql: &str,
    category: &str,
    error: pipitdb::QueryError<K>,
) -> WorkerOutcome {
    WorkerOutcome::Err {
        category: category.into(),
        subtype: format!("{:?}", error.kind),
        token: extract_token(sql, error.span),
        span_start: Some(error.span.start),
        span_len: Some(error.span.len),
        message: error.message,
    }
}

fn plain_err(category: &str, subtype: String, message: String) -> WorkerOutcome {
    WorkerOutcome::Err {
        category: category.into(),
        subtype,
        token: None,
        span_start: None,
        span_len: None,
        message,
    }
}

fn from_pipitdb_error(sql: &str, error: Error) -> WorkerOutcome {
    match error {
        Error::Open(message) => plain_err("open", "Open".into(), message),
        Error::Lex(e) => query_err(sql, "lex", e),
        Error::Syntax(e) => query_err(sql, "syntax", e),
        Error::Bind(e) => query_err(sql, "bind", e),
        Error::Type(e) => query_err(sql, "type", e),
        Error::Unsupported(e) => query_err(sql, "unsupported", e),
        Error::Limit(e) => query_err(sql, "limit", e),
        Error::Run(run) => {
            let category = match run {
                RunError::OutOfMemory => "oom",
                RunError::Overflow => "overflow",
                RunError::Unsupported => "run_unsupported",
                RunError::Io
                | RunError::Corrupt
                | RunError::TooManyRows
                | RunError::NegativeLimit => "runtime",
            };
            plain_err(category, format!("{run:?}"), Error::Run(run).to_string())
        }
        Error::Column(message) => plain_err("column", "Column".into(), message),
    }
}
