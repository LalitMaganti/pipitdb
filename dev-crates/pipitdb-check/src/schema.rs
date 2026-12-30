//! Wire and golden-corpus types shared between the Python DuckDB recorder,
//! the isolated `--worker` subprocess, and the parallel replay runner.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Maximum rows stored verbatim in golden files and worker responses. Above
/// this threshold, only `row_count` and an order-independent `hash` are
/// compared.
pub const MAX_STORED_ROWS: usize = 10_000;

/// How a case should be evaluated.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Compile and execute the query against its tables.
    #[default]
    Exec,
    /// Parse-only check (for table-less SQL snippets).
    Parse,
}

/// DuckDB's recorded outcome for a single case.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DuckDbOutcome {
    /// DuckDB succeeded.
    Ok {
        /// Total number of output rows (0 for `parse` mode).
        #[serde(default)]
        row_count: usize,
        /// Encoded rows when `row_count <= MAX_STORED_ROWS` and `mode == Exec`.
        #[serde(default)]
        rows: Option<Vec<Vec<String>>>,
        /// Order-independent 64-bit multiset hash of all rows, in hex.
        #[serde(default)]
        hash: Option<String>,
    },
    /// DuckDB returned an error.
    Err {
        /// Normalized DuckDB error class (`overflow`, `parse`, `bind`, `runtime`).
        kind: String,
        /// DuckDB error message.
        #[serde(default)]
        message: String,
    },
}

/// One test case stored in a golden `.jsonl` shard.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Case {
    /// Stable unique identifier within its corpus (e.g. `tpch/q01`).
    pub id: String,
    /// Corpus name (e.g. `parquet-testing`, `tpch`, `duckdb-web`).
    pub corpus: String,
    /// Table name -> path (relative to corpus directory, or absolute).
    #[serde(default)]
    pub tables: BTreeMap<String, String>,
    /// SQL or PipeSQL query text (may contain multiple `;`-separated statements).
    pub query: String,
    /// Whether to execute or only parse.
    #[serde(default)]
    pub mode: Mode,
    /// Whether row order is significant (true for top-level `ORDER BY`).
    #[serde(default)]
    pub ordered: bool,
    /// Marks a `SELECT *` table-sanity case used for Parquet blame isolation.
    #[serde(default)]
    pub table_check: Option<String>,
    /// Recorded DuckDB golden outcome.
    pub duckdb: DuckDbOutcome,
}

/// Request sent from the orchestrator to a `--worker` subprocess.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct WorkerRequest {
    /// Table name -> resolved absolute file path.
    pub tables: BTreeMap<String, String>,
    /// Query text to run or parse.
    pub query: String,
    /// Execution or parse-only mode.
    pub mode: Mode,
    /// Optional per-query memory budget in bytes (for spill/OOM stress).
    #[serde(default)]
    pub budget_bytes: Option<usize>,
}

/// Structured result returned by a `--worker` subprocess.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkerOutcome {
    /// Query or parse succeeded.
    Ok {
        /// Number of output rows (0 for `parse` mode).
        row_count: usize,
        /// Encoded rows when `row_count <= MAX_STORED_ROWS`.
        rows: Option<Vec<Vec<String>>>,
        /// Order-independent 64-bit multiset hash of all rows, in hex.
        hash: String,
    },
    /// Query or table open returned a structured `pipitdb::Error`.
    Err {
        /// Top-level error bucket (`open`, `lex`, `syntax`, `bind`, `type`,
        /// `unsupported`, `limit`, `oom`, `overflow`, `run_unsupported`,
        /// `runtime`, `column`).
        category: String,
        /// Fine-grained subtype name (e.g. `UnknownFunction`, `UnexpectedToken`).
        subtype: String,
        /// Offending token slice from the query when a span is present.
        token: Option<String>,
        /// Byte offset start in query, if available.
        span_start: Option<u32>,
        /// Byte length in query, if available.
        span_len: Option<u32>,
        /// Human-readable diagnostic message.
        message: String,
    },
}

/// Final classification of a case after comparing `pipitdb` against DuckDB.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bucket {
    /// Matched DuckDB.
    Pass,
    /// Subprocess aborted or panicked (`check!`).
    Panic,
    /// Subprocess exceeded the per-query timeout.
    Timeout,
    /// Both succeeded, but output rows or row count differed.
    WrongResult,
    /// Parquet/CSV table failed to open.
    ParquetErr,
    /// Table `SELECT *` differed from DuckDB (Parquet reader bug).
    ParquetMismatch,
    /// Lexer rejected query that DuckDB accepted.
    LexErr,
    /// Parser rejected query that DuckDB accepted.
    SyntaxErr,
    /// Name binding rejected query that DuckDB accepted.
    BindErr,
    /// Type checking rejected query that DuckDB accepted.
    TypeErr,
    /// Explicitly unsupported feature or column type.
    UnsupportedErr,
    /// Query exceeded structural limit.
    LimitErr,
    /// Out of memory during query execution.
    OomErr,
    /// Other runtime error on a query DuckDB succeeded on.
    RuntimeErr,
    /// DuckDB errored, but `pipitdb` succeeded.
    UnexpectedOk,
    /// Skipped because DuckDB hit integer overflow (lazy eval makes this unspecified).
    SkippedOverflow,
}

impl Bucket {
    /// Short display label for reports.
    pub const fn label(self) -> &'static str {
        match self {
            Bucket::Pass => "pass",
            Bucket::Panic => "panic",
            Bucket::Timeout => "timeout",
            Bucket::WrongResult => "wrong_result",
            Bucket::ParquetErr => "parquet_err",
            Bucket::ParquetMismatch => "parquet_mismatch",
            Bucket::LexErr => "lex_err",
            Bucket::SyntaxErr => "syntax_err",
            Bucket::BindErr => "bind_err",
            Bucket::TypeErr => "type_err",
            Bucket::UnsupportedErr => "unsupported_err",
            Bucket::LimitErr => "limit_err",
            Bucket::OomErr => "oom_err",
            Bucket::RuntimeErr => "runtime_err",
            Bucket::UnexpectedOk => "unexpected_ok",
            Bucket::SkippedOverflow => "skipped_overflow",
        }
    }
}
