//! Runs a case on both engines and compares what they give.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use pipit_kernel::allocator::Heap;
use pipit_kernel::column::{ColumnView, DataType, Form, Forms};
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::{Catalog, DynScannable, Key, Scannable, Summary};
use pipit_kernel::selection::{Kept, Selection};
use pipit_kernel::session::{Session, Step};
use pipit_parquet::codecs::Codecs;
use pipit_parquet::table::{OpenStep, ParquetTable};
use pipit_pipesql::compile::compile;
use pipit_pipesql::registry::Registry;
use pipitdb::io::Source;
use pipitdb::io::file::FileSource;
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
    let mut db = Database::new();
    db.add("t", &case.file).expect("opens what DuckDB wrote");
    Ok(db.query(&case.pipesql)?.rows)
}

/// Wraps a `Scannable` so `poll_ready` returns `Poll::Pending` a seeded
/// number of times before each batch.
struct Waiting<T> {
    inner: T,
    seed: u64,
}

struct WaitingState<S> {
    inner: S,
    state: u64,
    waits: u8,
}

impl<T: Scannable> Scannable for Waiting<T> {
    type State<'s>
        = WaitingState<T::State<'s>>
    where
        Self: 's;
    type Loader<'s>
        = T::Loader<'s>
    where
        Self: 's;

    fn column_count(&self) -> u32 {
        self.inner.column_count()
    }

    fn column_name(&self, column: u32) -> &str {
        self.inner.column_name(column)
    }

    fn column_type(&self, column: u32) -> DataType {
        self.inner.column_type(column)
    }

    fn column_nullable(&self, column: u32) -> bool {
        self.inner.column_nullable(column)
    }

    fn column_key(&self, column: u32) -> Key {
        self.inner.column_key(column)
    }

    fn forms(&self, column: u32) -> Forms {
        self.inner.forms(column)
    }

    fn summary(&self, column: Option<u32>) -> Option<Summary> {
        self.inner.summary(column)
    }

    fn sorted_by(&self) -> &[&[(u32, bool)]] {
        self.inner.sorted_by()
    }

    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
    ) -> Result<Self::State<'s>, KernelError> {
        let mut state = self.seed ^ 0x9e37_79b9_7f4a_7c15;
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let waits = ((state >> 62) as u8) + 1;
        Ok(WaitingState { inner: self.inner.open(context, columns)?, state, waits })
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        state: &mut Self::State<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, KernelError> {
        while state.waits > 0 {
            let _ = context.read_bytes(0, u64::from(state.waits), 1, 0, &[])?;
            state.waits -= 1;
        }
        let more = self.inner.next(context, columns, &mut state.inner, batch)?;
        state.state = state.state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        state.waits = (state.state >> 62) as u8;
        Ok(more)
    }

    fn new_loader<'s>(&'s self, context: &mut Context) -> Result<Self::Loader<'s>, KernelError> {
        self.inner.new_loader(context)
    }

    fn load<'s>(
        &'s self,
        context: &mut Context,
        loader: &mut Self::Loader<'s>,
        column: &ColumnView,
        selection: &Selection,
        forms: Forms,
    ) -> Result<ColumnView, KernelError> {
        self.inner.load(context, loader, column, selection, forms)
    }
}

static FUZZ_PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[
    pipit_pipesql::stages::RELATIONAL,
    pipit_pipesql::stages::AGGREGATION,
    pipit_pipesql::stages::JOINS,
]);

static FUZZ_REGISTRY: Registry =
    Registry::new(&[&FUZZ_PIPESQL, &pipit_sql::SQL]).with_functions(&[
        pipit_pipesql::choices::CHOICES,
        pipit_builtins::STRING_FUNCTIONS,
        pipit_builtins::MATH_FUNCTIONS,
    ]);

struct OneTable<'e>(DynScannable<'e>);

impl Catalog for OneTable<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        (name == "t").then_some(&self.0)
    }
}

/// Runs the case's PipeSQL over its file wrapped in a waiting source,
/// driving the kernel directly through `session::Rows::poll_next`.
pub fn pipitdb_waiting(case: &Case, seed: u64) -> Result<Vec<Vec<Value>>, KernelError> {
    let env = Env::new(Memory::new(Heap, usize::MAX))?;
    let file = FileSource::open(&case.file).expect("opens what DuckDB wrote");
    let mut open = ParquetTable::open(&env, &Codecs, &[(0, file.len())]).expect("starts open");
    let table = loop {
        match open.step().expect("opens Parquet") {
            OpenStep::NeedBytes(mut req) => {
                file.read(req.offset(), req.dst()).expect("reads file");
                req.complete();
            }
            OpenStep::Done(table) => break table,
        }
    };
    let catalog = OneTable(DynScannable::new(&env, Waiting { inner: table, seed })?);
    let query = compile(&env, &FUZZ_REGISTRY, &catalog, case.pipesql.as_bytes())
        .expect("compiles what plain pipitdb compiled");
    let mut session = Session::new(&env);
    let prepared = session.prepare(query)?;
    let columns = prepared.columns();
    let mut rows = prepared.run(&mut session)?;
    let mut out = Vec::new();
    loop {
        match rows.step()? {
            Step::NeedBytes(mut req) => {
                if !req.dst().is_empty() {
                    file.fill(&env, &mut req).map_err(|_| KernelError::Io)?;
                }
                req.complete();
            }
            Step::Done => return Ok(out),
            Step::Batch(batch) => {
                let kept = batch.selection().len();
                for i in 0..kept {
                    let at = match batch.selection().kept() {
                        Kept::Select(rows) => u32::from(rows[i as usize]),
                        Kept::Prefix | Kept::None => i,
                    };
                    let mut row = Vec::with_capacity(columns.len());
                    for column in columns {
                        let view = batch.column(column.position);
                        if view.is_null(at) {
                            row.push(Value::Null);
                            continue;
                        }
                        let idx = match view.form() {
                            Form::Sequence(first) => {
                                row.push(Value::Int64(first + i64::from(at)));
                                continue;
                            }
                            Form::Flat => at as usize,
                            Form::Constant => 0,
                            Form::Dictionary(indices) => indices[at as usize] as usize,
                        };
                        let values = view.values();
                        row.push(match view.data_type() {
                            DataType::Int64 => Value::Int64(values.int64s()[idx]),
                            DataType::Float64 => Value::Float64(values.float64s()[idx]),
                            DataType::String => Value::String(values.strings().get(idx).to_vec()),
                        });
                    }
                    out.push(row);
                }
            }
        }
    }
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
