//! A case: tables, a query and a check of it, made from a seed, and what
//! running it found.

use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use crate::data::{DataWeights, Layout, Table};
use crate::duck::Duck;
use crate::generate::{Generator, Swarm};
use crate::pipit::{self, Failure, Output, Stored};
use crate::query::{self, Agg, AggFn, Arith, Expr, Query, Stage, Ty, scopes, sql};
use crate::rng::{Rng, mix};
use crate::value::{Value, compare, same_rows, show_row};

/// Queries made over each set of tables.
pub const QUERIES_PER_TABLES: u64 = 8;
/// Cases that share a swarm's weights.
pub const CASES_PER_SWARM: u64 = 200;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Check {
    /// Against DuckDB.
    Oracle,
    /// Counting the rows `predicate` keeps, as a filter before stage `at`
    /// and as a sum of `iif(predicate, 1, 0)`.
    Norec { at: usize, predicate: Expr },
    /// The same rows, or running out of memory, within `bytes`.
    Budget { bytes: usize },
    /// The tables' files damaged, as `seed` says: any error, but no panic.
    Corrupt { seed: u64 },
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Case {
    pub seed: u64,
    pub index: u64,
    pub tables: Vec<Table>,
    pub layout: Layout,
    pub query: Query,
    pub check: Check,
    pub swarm: Swarm,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// A panic, abort or failed check.
    Crash,
    /// A case taking more than a minute, or a try of a shrink 30 seconds.
    Timeout,
    /// Rows that differ from DuckDB's, or between pipitdb's forms of one
    /// query.
    WrongResult,
    /// pipitdb failed where it shouldn't, as DuckDB ran the query.
    Error,
    /// DuckDB failed where pipitdb returned rows.
    MissedError,
}

#[derive(Clone, Debug)]
pub enum Outcome {
    /// The check found nothing.
    Pass,
    /// Not run, such as a check the query doesn't fit.
    Skip(String),
    /// pipitdb rejected, cleanly, what it doesn't support.
    Unsupported(String),
    /// A difference already known, or legitimate.
    Known(String),
    /// A bug, its class, what groups failures of one bug, and the details.
    Fail { class: Class, signature: String, detail: String },
}

fn fail(class: Class, signature: impl Into<String>, detail: impl Into<String>) -> Outcome {
    Outcome::Fail { class, signature: signature.into(), detail: detail.into() }
}

/// Case `index` of `seed`. Without an oracle, no case checks against one,
/// or damages files, which only DuckDB writes.
pub fn generate(seed: u64, index: u64, oracle: bool) -> Case {
    let swarm = Swarm::random(&mut Rng::new(mix(mix(seed) ^ (index / CASES_PER_SWARM))));
    let mut rng = Rng::new(mix(seed ^ mix(index / QUERIES_PER_TABLES)));
    let weights = DataWeights::random(&mut rng);
    let types = swarm.data_types();
    let tables: Vec<Table> = (0..rng.range(1, 3))
        .map(|i| {
            crate::data::table(&mut rng, weights, &format!("t{i}"), ['x', 'y', 'z'][i], &types)
        })
        .collect();
    let rows = tables.iter().map(|t| t.rows).max().unwrap_or(0);
    let layout = Layout::random(&mut rng, rows);
    let mut rng = Rng::new(mix(seed.rotate_left(17) ^ mix(index)));
    let query = Generator::new(&mut rng, &swarm, &tables).query();
    let on = if oracle { 1.0 } else { 0.0 };
    let check = match rng.weighted(&[5.0 * on, 1.5, 1.0, 0.7 * on]) {
        1 => {
            let at = rng.range(0, query.stages.len());
            let scope = scopes(&tables, &query).and_then(|s| s.get(at).cloned());
            let mut generator = Generator::new(&mut rng, &swarm, &tables);
            let predicate = generator.condition(&scope.unwrap_or_default(), swarm.depth, false);
            Check::Norec { at, predicate }
        }
        2 => {
            let exponent = rng.range(12, 24);
            Check::Budget { bytes: (1 << exponent) + rng.below(1 << exponent) }
        }
        3 => Check::Corrupt { seed: rng.next_u64() },
        _ => Check::Oracle,
    };
    Case { seed, index, tables, layout, query, check, swarm }
}

type Tables = Vec<(String, Stored)>;

/// What runs cases: DuckDB, if there is one, which writes the tables'
/// Parquet files and checks the rows.
pub struct Runner {
    /// DuckDB, unless built without the oracle or it failed to start.
    pub duck: Option<Duck>,
    /// A wrong oracle, to show mismatches are caught.
    pub canary: bool,
    /// The tables last written, with a hash of what was written: the
    /// queries over a set of tables share them.
    written: Option<(u64, Tables)>,
}

impl Runner {
    pub fn new(dir: PathBuf, oracle: bool) -> Runner {
        let _ = std::fs::create_dir_all(&dir);
        let duck = if oracle { Duck::new(dir).ok() } else { None };
        Runner { duck, canary: false, written: None }
    }

    /// `tables` in `layout`, written by DuckDB as Parquet, which also makes
    /// its views of them, unless the layout's in memory. DuckDB's views are
    /// then of files without dictionaries, which keep -0 and -NaN.
    pub fn stored(&mut self, tables: &[Table], layout: Layout) -> Result<Tables, String> {
        let memory =
            || tables.iter().map(|t| (t.name.clone(), Stored::Memory(t.clone(), layout))).collect();
        let Some(duck) = self.duck.as_mut() else { return Ok(memory()) };
        let written = if layout.memory { Layout::PLAIN } else { layout };
        let mut hasher = std::hash::DefaultHasher::new();
        serde_json::to_vec(&(tables, written)).unwrap_or_default().hash(&mut hasher);
        let hash = hasher.finish();
        if self.written.as_ref().is_none_or(|(h, _)| *h != hash) {
            let stored: Tables = tables
                .iter()
                .map(|t| Ok((t.name.clone(), Stored::Parquet(duck.parquet(t, written)?))))
                .collect::<Result<_, String>>()?;
            self.written = Some((hash, stored));
        }
        Ok(if layout.memory {
            memory()
        } else {
            self.written.as_ref().map(|(_, s)| s.clone()).unwrap_or_default()
        })
    }

    /// Runs `case`. A panic in pipitdb ends the process: the parent finds it.
    pub fn run(&mut self, case: &Case) -> Outcome {
        let outcome = self.check(case);
        if !matches!(outcome, Outcome::Fail { class: Class::WrongResult, .. }) || self.canary {
            return outcome;
        }
        // Differences that go without NaN and -0 are known, until #675 and
        // #712.
        let mut tame = case.clone();
        let mut changed = false;
        for v in tame.tables.iter_mut().flat_map(|t| &mut t.columns).flat_map(|c| &mut c.values) {
            if let Value::Double(d) = v
                && (d.is_nan() || (*d == 0.0 && d.is_sign_negative()))
            {
                *d = if d.is_nan() { 1.5 } else { 0.0 };
                changed = true;
            }
        }
        if changed && matches!(self.check(&tame), Outcome::Pass) {
            return Outcome::Known("goes without NaN and -0 (#675, #712)".into());
        }
        outcome
    }

    fn check(&mut self, case: &Case) -> Outcome {
        // Only files can be damaged.
        let memory = case.layout.memory && !matches!(case.check, Check::Corrupt { .. });
        let stored = match self.stored(&case.tables, Layout { memory, ..case.layout }) {
            Ok(stored) => stored,
            Err(e) => return Outcome::Skip(format!("writing: {e}")),
        };
        match &case.check {
            Check::Oracle => self.oracle(case, &stored),
            Check::Norec { at, predicate } => norec(case, &stored, *at, predicate),
            Check::Budget { bytes } => budget(case, &stored, *bytes),
            Check::Corrupt { seed } => corrupt(case, &stored, *seed),
        }
    }

    fn oracle(&mut self, case: &Case, stored: &Tables) -> Outcome {
        let Some(sql) = sql(&case.tables, &case.query) else {
            return Outcome::Skip("no SQL".into());
        };
        let Some(duck) = &self.duck else { return Outcome::Skip("no DuckDB".into()) };
        let ours = pipit::run(stored, &case.query.pipesql(), usize::MAX);
        match (ours, duck.query(&sql.text)) {
            (Ok(ours), Ok(mut theirs)) => {
                if let Some(e) = wrong_types(&ours, &sql.columns) {
                    return fail(Class::WrongResult, "wrong column type", e);
                }
                if self.canary {
                    theirs.pop();
                }
                if let Err(e) = agrees(&ours.rows, &theirs, &sql) {
                    let quirks = [
                        (true, false, IEEE),
                        (false, true, NEGATIVE_NAN),
                        (true, true, NEGATIVE_NAN),
                    ];
                    for (ieee, negative_nan, known) in quirks {
                        if !self.canary && self.matches_in(case, &ours.rows, ieee, negative_nan) {
                            return Outcome::Known(known.into());
                        }
                    }
                    let unordered =
                        compare(&ours.rows, &theirs, &sql.scales, sql.unordered_limit).is_ok();
                    let signature = if unordered { "out of order" } else { "wrong result" };
                    // Likely the NaN and -0 #675 and #712 fix, as made by
                    // division, but kept apart from other failures.
                    let nan = |rows: &[Vec<Value>]| {
                        rows.iter().flatten().any(|v| matches!(v, Value::Double(d) if d.is_nan() || *d == 0.0 && d.is_sign_negative()))
                    };
                    let signature =
                        if nan(&ours.rows) || nan(&theirs) || divides_doubles(&case.query) {
                            format!("{signature}, with NaN or -0 read or made")
                        } else {
                            signature.to_string()
                        };
                    let detail = format!("{e}\n{}", diff(&ours.rows, &theirs, sql.scales.len()));
                    return fail(Class::WrongResult, signature, detail);
                }
                Outcome::Pass
            }
            (Err(e), Ok(_)) => classify(&e),
            (Ok(ours), Err(e)) => {
                // Without its LIMIT, DuckDB computes rows pipitdb didn't.
                if sql.unordered_limit {
                    return Outcome::Skip(format!("DuckDB fails without the LIMIT: {e}"));
                }
                if e.contains("INTERNAL Error") {
                    return Outcome::Known(format!("DuckDB's own error: {}", first_words(&e)));
                }
                // pipitdb computes only the rows and columns it needs.
                if ["Overflow", "out of range", "HUGEINT"].iter().any(|k| e.contains(k)) {
                    return Outcome::Known(
                        "DuckDB overflows computing what pipitdb doesn't".into(),
                    );
                }
                let detail = format!("DuckDB: {e}\npipitdb: {} rows", ours.rows.len());
                fail(Class::MissedError, format!("DuckDB fails: {}", first_words(&e)), detail)
            }
            (Err(_), Err(_)) => Outcome::Skip("both fail".into()),
        }
    }

    /// Whether pipitdb's rows are DuckDB's when its SQL compares doubles as
    /// IEEE 754 does, or orders -NaN and -0 below other numbers.
    fn matches_in(&self, case: &Case, ours: &[Vec<Value>], ieee: bool, negative_nan: bool) -> bool {
        query::IEEE.set(ieee);
        query::NEGATIVE_NAN.set(negative_nan);
        let sql = sql(&case.tables, &case.query);
        query::IEEE.set(false);
        query::NEGATIVE_NAN.set(false);
        let Some(sql) = sql else { return false };
        let theirs = self.duck.as_ref().and_then(|d| d.query(&sql.text).ok());
        theirs.is_some_and(|t| agrees(ours, &t, &sql).is_ok())
    }
}

/// Whether pipitdb's rows are DuckDB's, with the keys of a final `ORDER BY`
/// in the same order.
fn agrees(ours: &[Vec<Value>], theirs: &[Vec<Value>], sql: &query::Sql) -> Result<(), String> {
    compare(ours, theirs, &sql.scales, sql.unordered_limit)?;
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        if sql.order.iter().flatten().any(|&k| !crate::value::same(&a[k], &b[k], None)) {
            return Err(format!("row {i} is {}, where DuckDB's is {}", show_row(a), show_row(b)));
        }
    }
    Ok(())
}

const IEEE: &str = "NaN compared as IEEE 754 does, in an expression (#675)";
const NEGATIVE_NAN: &str = "-NaN and -0 ordered below other numbers (#712)";

/// How pipitdb's output columns aren't of the types the query makes, if
/// they aren't.
fn wrong_types(out: &Output, columns: &[query::Col]) -> Option<String> {
    if out.mixed {
        return Some("a column's type changes between batches".into());
    }
    let wrong = out.types.iter().zip(columns).position(|(got, c)| Ty::of(*got) != c.ty);
    let i = wrong.filter(|_| !out.rows.is_empty())?;
    Some(format!("column {} is {:?}, expected {:?}", columns[i].name, out.types[i], columns[i].ty))
}

/// Whether `e` compares a double, which pipitdb's expressions do as IEEE
/// 754 does, and its filters as DuckDB does, until #675.
fn compares_doubles(e: &Expr) -> bool {
    let mut found = false;
    e.visit(&mut |e| {
        found |= match e {
            Expr::Cmp(_, a, b) => a.ty() == Ty::Double || b.ty() == Ty::Double,
            Expr::In(a, _) => a.ty() == Ty::Double,
            _ => false,
        };
    });
    found
}

/// Whether `query` divides doubles, which can make NaN and -0.
fn divides_doubles(query: &Query) -> bool {
    let mut found = false;
    for e in query.clone().stages.iter_mut().flat_map(Stage::exprs_mut) {
        e.visit(&mut |e| found |= matches!(e, Expr::Arith(Arith::Div, ..)) && e.ty() == Ty::Double);
    }
    found
}

/// A short form of an error, for its signature.
fn first_words(e: &str) -> String {
    let line = e.lines().next().unwrap_or("");
    let cut = line.split(':').take(2).collect::<Vec<_>>().join(":");
    cut.chars().filter(|c| !c.is_ascii_digit()).take(80).collect()
}

/// Up to a few rows only one side has, for a report.
fn diff(ours: &[Vec<Value>], theirs: &[Vec<Value>], width: usize) -> String {
    let show = |rows: &[Vec<Value>]| -> Vec<String> {
        rows.iter().map(|r| show_row(&r[..width.min(r.len())])).collect()
    };
    let only = |x: &[String], y: &[String]| -> String {
        let mut y: Vec<&String> = y.iter().collect();
        let mut out = x.iter().filter(|r| match y.iter().position(|s| s == r) {
            Some(i) => {
                y.swap_remove(i);
                false
            }
            None => true,
        });
        out.by_ref().take(6).cloned().collect::<Vec<_>>().join(" ")
    };
    let (a, b) = (show(ours), show(theirs));
    format!(
        "only pipitdb ({} rows): {}\nonly DuckDB ({} rows): {}",
        a.len(),
        only(&a, &b),
        b.len(),
        only(&b, &a)
    )
}

/// What pipitdb failing, where DuckDB didn't, is.
pub fn classify(failure: &Failure) -> Outcome {
    let text = &failure.0;
    // What pipitdb rejects, as the generator avoids making it: types it
    // doesn't take together, or integer arithmetic in only some rows.
    let rejected = [
        "Unsupported",
        "ExpectedOneType",
        "ChoicesOfOneType",
        "ExpectedInteger",
        "ArithmeticOnSomeRows",
    ];
    match text.strip_prefix("compile: ") {
        Some(e) if rejected.iter().any(|k| e.starts_with(k)) => Outcome::Unsupported(e.into()),
        _ if text == "run: Overflow" => Outcome::Known("overflow error".into()),
        _ => fail(Class::Error, format!("pipitdb fails: {text}"), text.clone()),
    }
}

/// The query, less a `LIMIT` at its end with no `ORDER BY` before it, whose
/// rows aren't defined.
fn defined(query: &Query) -> Query {
    let mut q = query.clone();
    let n = q.stages.len();
    if n > 0
        && matches!(q.stages[n - 1], Stage::Limit(..))
        && !(n > 1 && matches!(q.stages[n - 2], Stage::OrderBy(_)))
    {
        q.stages.pop();
    }
    q
}

fn approx_columns(case: &Case, query: &Query) -> Vec<bool> {
    let scopes = scopes(&case.tables, query).unwrap_or_default();
    scopes.last().map(|s| s.iter().map(|c| c.approx).collect()).unwrap_or_default()
}

fn norec(case: &Case, stored: &Tables, at: usize, predicate: &Expr) -> Outcome {
    let mut base = defined(&case.query);
    base.stages.truncate(at);
    let count = |function, argument| Agg {
        function,
        distinct: false,
        argument,
        name: Some("norec_n".into()),
    };
    let mut filtered = base.clone();
    filtered.stages.push(Stage::Where(predicate.clone()));
    filtered.stages.push(Stage::Aggregate {
        aggregates: vec![count(AggFn::CountStar, None)],
        keys: Vec::new(),
    });
    let flag =
        Expr::Iif(Box::new(predicate.clone()), Box::new(Expr::Int(1)), Box::new(Expr::Int(0)));
    let mut summed = base;
    summed.stages.push(Stage::Extend(vec![(flag, "norec_flag".into())]));
    let sum = count(AggFn::Sum, Some(Expr::Col("norec_flag".into(), Ty::Int)));
    summed.stages.push(Stage::Aggregate { aggregates: vec![sum], keys: Vec::new() });
    let n = |out: &Output| match out.rows.first().and_then(|r| r.first()) {
        Some(Value::Int(n)) => *n,
        _ => 0,
    };
    match (
        pipit::run(stored, &filtered.pipesql(), usize::MAX),
        pipit::run(stored, &summed.pipesql(), usize::MAX),
    ) {
        (Ok(a), Ok(b)) if n(&a) == n(&b) => Outcome::Pass,
        (Ok(_), Ok(_)) if compares_doubles(predicate) => Outcome::Known(format!("norec: {IEEE}")),
        (Ok(a), Ok(b)) => fail(
            Class::WrongResult,
            "norec: filter and sum differ",
            format!("WHERE counts {}, iif sums {}", n(&a), n(&b)),
        ),
        (Err(_), Err(_)) => Outcome::Skip("norec: both fail".into()),
        (Err(e), Ok(_)) | (Ok(_), Err(e)) if e.0.contains("Overflow") => {
            Outcome::Known("norec: overflow in one form".into())
        }
        (Err(e), Ok(_)) | (Ok(_), Err(e)) => match classify(&e) {
            Outcome::Fail { .. } => {
                fail(Class::Error, format!("norec: one form fails: {}", e.0), "the other runs")
            }
            other => other,
        },
    }
}

fn budget(case: &Case, stored: &Tables, bytes: usize) -> Outcome {
    let query = defined(&case.query);
    let text = query.pipesql();
    let full = pipit::run(stored, &text, usize::MAX);
    match (&full, &pipit::run(stored, &text, bytes)) {
        (Ok(a), Ok(b)) => match same_rows(&a.rows, &b.rows, &approx_columns(case, &query)) {
            Ok(()) => Outcome::Pass,
            Err(e) => {
                fail(Class::WrongResult, "budget: rows differ", format!("{bytes} bytes: {e}"))
            }
        },
        (_, Err(e)) if e.0.contains("OutOfMemory") => Outcome::Pass,
        (Err(a), Err(b)) if a == b => Outcome::Pass,
        (Ok(_), Err(e)) if e.0.contains("Overflow") => {
            Outcome::Known("overflow depends on the order rows are added in".into())
        }
        (Ok(_), Err(e)) => fail(
            Class::Error,
            format!("budget: fails other than out of memory: {}", e.0),
            format!("{bytes} bytes"),
        ),
        (Err(e), _) => Outcome::Skip(format!("budget: fails without one: {}", e.0)),
    }
}

/// A budget for runs over damaged input, which may claim any size.
const DAMAGED_BUDGET: usize = 256 << 20;

/// Damages `file` as `rng` says: bytes changed, cut short, or a run copied
/// over another, mostly near the footer, where the lengths are.
fn damage(rng: &mut Rng, file: &mut Vec<u8>) {
    for _ in 0..rng.range(1, 4) {
        let len = file.len();
        if len == 0 {
            return;
        }
        let at = if rng.chance(0.5) { len - 1 - rng.below(len.min(200)) } else { rng.below(len) };
        match rng.below(5) {
            0 => file.truncate(at),
            1 => file[at] ^= 1 << rng.below(8),
            2 => file[at] = *rng.pick(&[0, 1, 0x7f, 0x80, 0xff]),
            3 => {
                let from = rng.below(len);
                let n = rng.range(1, 16).min(len - from.max(at));
                file.copy_within(from..from + n, at);
            }
            // A varint as long as it can be.
            _ => file[at..len.min(at + rng.range(1, 10))].fill(0xff),
        }
    }
}

fn corrupt(case: &Case, stored: &Tables, seed: u64) -> Outcome {
    let mut rng = Rng::new(seed);
    let mut damaged = Vec::new();
    for (name, stored) in stored {
        let Stored::Parquet(files) = stored else { return Outcome::Skip("no files".into()) };
        let mut files = files.clone();
        for file in &mut files {
            if rng.chance(0.7) {
                damage(&mut rng, file);
            }
        }
        damaged.push((name.clone(), Stored::Parquet(files)));
    }
    let _ = pipit::run(&damaged, &case.query.pipesql(), DAMAGED_BUDGET);
    Outcome::Pass
}
