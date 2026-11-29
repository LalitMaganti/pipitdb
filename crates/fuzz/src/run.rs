//! Runs a case on both engines and compares what they give.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use pipit_kernel::bytes::ByteSource;
use pipit_kernel::env::Env;
use pipitdb::{Database, Value};

use crate::generate::Case;

/// DuckDB, run by `oracle.py` in the Python that `PIPIT_FUZZ_PYTHON` names.
pub struct Oracle {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Oracle {
    pub fn start() -> Oracle {
        let python = std::env::var("PIPIT_FUZZ_PYTHON").unwrap_or_else(|_| "python3".into());
        let mut child = Command::new(python)
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/oracle.py"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("runs oracle.py: set PIPIT_FUZZ_PYTHON to a Python with duckdb");
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        Oracle { child, input, output }
    }

    fn line(&mut self) -> String {
        let mut line = String::new();
        self.output.read_line(&mut line).unwrap();
        assert!(!line.is_empty(), "the oracle stopped");
        line.trim_end_matches('\n').to_string()
    }

    /// The rows of `sql`, or DuckDB's error.
    pub fn rows(&mut self, sql: &str) -> Result<Vec<Vec<Value>>, String> {
        writeln!(self.input, "{}", sql.replace('\n', " ")).unwrap();
        let mut rows = Vec::new();
        loop {
            let line = self.line();
            if line == "end" {
                return Ok(rows);
            }
            if let Some(e) = line.strip_prefix("error ") {
                return Err(e.to_string());
            }
            rows.push(line.split('\t').filter(|v| !v.is_empty()).map(parse).collect());
        }
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn parse(value: &str) -> Value {
    let (kind, rest) = value.split_at(1);
    match kind {
        "n" => Value::Null,
        "i" => Value::Int64(rest.parse().unwrap()),
        "d" => Value::Float64(f64::from_bits(u64::from_str_radix(rest, 16).unwrap())),
        _ => Value::String(
            (0..rest.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&rest[i..i + 2], 16).unwrap())
                .collect(),
        ),
    }
}

/// Runs the case's PipeSQL over its file.
pub fn pipitdb(case: &Case) -> Result<Vec<Vec<Value>>, pipitdb::Error> {
    let bytes = std::fs::read(&case.file).unwrap();
    let file: &[u8] = &bytes;
    let mut db = Database::new(Env::current());
    db.add_parquet("t", &[&file as &dyn ByteSource]).expect("opens what DuckDB wrote");
    Ok(db.query(&case.pipesql, 1 << 30)?.rows)
}

/// What a value is compared by: -0 is 0, and every NaN one NaN.
fn key(value: &Value) -> (u8, i64, u64, &[u8]) {
    match value {
        Value::Null => (0, 0, 0, &[]),
        Value::Int64(v) => (1, *v, 0, &[]),
        Value::Float64(v) if v.is_nan() => (2, 0, f64::NAN.to_bits(), &[]),
        Value::Float64(v) => (2, 0, (v + 0.0).to_bits(), &[]),
        Value::String(s) => (3, 0, 0, s),
    }
}

/// Fails unless pipitdb's rows are DuckDB's, in any order.
pub fn compare(ours: &[Vec<Value>], theirs: &[Vec<Value>]) {
    let sorted = |rows: &[Vec<Value>]| {
        let mut rows = rows.to_vec();
        rows.sort_by(|a, b| a.iter().map(key).cmp(b.iter().map(key)));
        rows
    };
    let (ours, theirs) = (sorted(ours), sorted(theirs));
    let same = ours.len() == theirs.len()
        && ours
            .iter()
            .zip(&theirs)
            .all(|(a, b)| a.len() == b.len() && a.iter().map(key).eq(b.iter().map(key)));
    if !same {
        let show = |rows: &[Vec<Value>]| {
            let shown: Vec<String> = rows.iter().take(10).map(|r| format!("{r:?}")).collect();
            format!("{} rows:\n  {}", rows.len(), shown.join("\n  "))
        };
        panic!(
            "pipitdb and DuckDB differ\n\npipitdb, {}\n\nDuckDB, {}",
            show(&ours),
            show(&theirs)
        );
    }
}
