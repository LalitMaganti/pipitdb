//! Runs a case on both engines and compares what they give.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use pipit_kernel::bytes::ByteSource;
use pipit_kernel::env::Env;
use pipit_kernel::error::Error;
use pipitdb::Database;

use crate::generate::Case;

/// PipeSQL's semantics, where they aren't DuckDB's: dividing by 0 is NULL,
/// and an integer's remainder by -1 is 0, as it can't overflow.
const MACROS: &[&str] = &[
    "CREATE MACRO idiv(a, b) AS CASE WHEN b = 0 THEN NULL ELSE a // b END",
    "CREATE MACRO imod(a, b) AS CASE WHEN b = 0 THEN NULL WHEN b = -1 THEN a * 0 ELSE a % b END",
    "CREATE MACRO fdiv(a, b) AS CASE WHEN b = 0 THEN NULL ELSE a / b END",
];

/// A value of a result.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Int(i128),
    Double(f64),
    Str(Vec<u8>),
}

impl Value {
    /// What it's compared and sorted by: -0 is 0, and every NaN one NaN.
    fn key(&self) -> (u8, i128, u64, &[u8]) {
        match self {
            Value::Null => (0, 0, 0, &[]),
            Value::Int(v) => (1, *v, 0, &[]),
            Value::Double(v) if v.is_nan() => (2, 0, f64::NAN.to_bits(), &[]),
            Value::Double(v) => (2, 0, (v + 0.0).to_bits(), &[]),
            Value::Str(s) => (3, 0, 0, s),
        }
    }
}

/// DuckDB, run by `oracle.py` in the Python that `PIPIT_FUZZ_PYTHON` names.
pub struct Oracle {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Oracle {
    pub fn start() -> Oracle {
        let python = std::env::var("PIPIT_FUZZ_PYTHON").unwrap_or_else(|_| "python3".into());
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/oracle.py");
        let mut child = Command::new(python)
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("runs oracle.py: set PIPIT_FUZZ_PYTHON to a Python with duckdb");
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut oracle = Oracle { child, input, output };
        for statement in MACROS {
            oracle.run(statement).expect("defines the macros");
        }
        oracle
    }

    fn send(&mut self, command: &str, sql: &str) -> String {
        writeln!(self.input, "{command} {}", sql.replace('\n', "\\n")).unwrap();
        self.line()
    }

    fn line(&mut self) -> String {
        let mut line = String::new();
        self.output.read_line(&mut line).unwrap();
        assert!(!line.is_empty(), "the oracle stopped");
        line.trim_end_matches('\n').to_string()
    }

    pub fn run(&mut self, sql: &str) -> Result<(), String> {
        let answer = self.send("run", sql);
        answer.strip_prefix("error ").map_or(Ok(()), |e| Err(e.to_string()))
    }

    /// The rows of `sql`, or `None` if there are too many to send.
    pub fn rows(&mut self, sql: &str) -> Result<Option<Vec<Vec<Value>>>, String> {
        let mut line = self.send("rows", sql);
        if line == "many" {
            return Ok(None);
        }
        let mut rows = Vec::new();
        while line != "end" {
            if let Some(e) = line.strip_prefix("error ") {
                return Err(e.to_string());
            }
            rows.push(line.split('\t').filter(|v| !v.is_empty()).map(parse).collect());
            line = self.line();
        }
        Ok(Some(rows))
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        let _ = writeln!(self.input, "quit");
        let _ = self.child.wait();
    }
}

fn parse(value: &str) -> Value {
    let (kind, rest) = value.split_at(1);
    let hex = |s: &str| {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    };
    match kind {
        "n" => Value::Null,
        "i" => Value::Int(rest.parse().unwrap()),
        "d" => Value::Double(f64::from_bits(u64::from_str_radix(rest, 16).unwrap())),
        _ => Value::Str(hex(rest)),
    }
}

/// What pipitdb gave: rows, or an error of compiling or of running.
pub enum Outcome {
    Rows(Vec<Vec<Value>>),
    /// It doesn't take the query, as not supported or not well typed.
    Rejected,
    /// Running failed, as a run may.
    Failed(Error),
}

/// Runs `pipesql`, one of the case's queries, over its files within
/// `budget` bytes.
pub fn pipitdb(case: &Case, pipesql: &str, budget: usize) -> Outcome {
    let bytes: Vec<Vec<Vec<u8>>> = case
        .files
        .iter()
        .map(|(_, paths)| paths.iter().map(|p| std::fs::read(p).unwrap()).collect())
        .collect();
    let slices: Vec<Vec<&[u8]>> =
        bytes.iter().map(|files| files.iter().map(Vec::as_slice).collect()).collect();
    let sources: Vec<Vec<&dyn ByteSource>> =
        slices.iter().map(|files| files.iter().map(|f| f as &dyn ByteSource).collect()).collect();
    let mut db = Database::new(Env::current());
    for ((name, _), files) in case.files.iter().zip(&sources) {
        db.add_parquet(name, files).expect("opens what DuckDB wrote");
    }
    match db.query(pipesql, budget) {
        Ok(output) => Outcome::Rows(
            output.rows.into_iter().map(|row| row.into_iter().map(Value::from).collect()).collect(),
        ),
        Err(pipitdb::Error::Query(_)) => Outcome::Rejected,
        Err(pipitdb::Error::Run(e)) => Outcome::Failed(e),
    }
}

impl From<pipitdb::Value> for Value {
    fn from(value: pipitdb::Value) -> Value {
        match value {
            pipitdb::Value::Null => Value::Null,
            pipitdb::Value::Int64(v) => Value::Int(i128::from(v)),
            pipitdb::Value::Float64(v) => Value::Double(v),
            pipitdb::Value::String(v) => Value::Str(v),
        }
    }
}

/// Fails, describing the case, unless pipitdb's rows of `pipesql`, the
/// case's query or its summary, are DuckDB's: in order if the order is
/// defined, and only as many if they're cut anywhere.
pub fn compare(case: &Case, pipesql: &str, ours: &[Vec<Value>], theirs: &[Vec<Value>]) {
    let summarized = pipesql != case.pipesql;
    let sql = if summarized { &case.summary.1 } else { &case.sql };
    let sorted = |rows: &[Vec<Value>]| {
        let mut rows = rows.to_vec();
        if !case.ordered {
            rows.sort_by(|a, b| a.iter().map(Value::key).cmp(b.iter().map(Value::key)));
        }
        rows
    };
    let same = if case.counted && !summarized {
        ours.len() == theirs.len()
    } else {
        let (ours, theirs) = (sorted(ours), sorted(theirs));
        ours.len() == theirs.len()
            && ours.iter().zip(&theirs).all(|(a, b)| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| x.key() == y.key() || close(x, y))
            })
    };
    if !same {
        let show = |rows: &[Vec<Value>]| {
            let shown: Vec<String> = rows.iter().take(10).map(|r| format!("{r:?}")).collect();
            format!("{} rows:\n  {}", rows.len(), shown.join("\n  "))
        };
        panic!(
            "pipitdb and DuckDB differ\n\nPipeSQL: {}\nDuckDB:  {}\n\npipitdb, {}\n\nDuckDB, {}\n\nTables:\n{}",
            pipesql,
            sql,
            show(ours),
            show(theirs),
            case.setup.join(";\n"),
        );
    }
}

/// Whether two doubles are as near as `avg`'s rounding allows.
fn close(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Double(a), Value::Double(b)) => (a - b).abs() <= 1e-12 * a.abs().max(b.abs()),
        _ => false,
    }
}
