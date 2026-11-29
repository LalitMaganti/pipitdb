//! Writes a case from the fuzzer's bytes: the DuckDB statements that make
//! its tables, and one query as PipeSQL and as DuckDB's SQL. Each rule of
//! the grammar writes both at once, of one type, so both are typed by
//! construction.

use std::fmt::Write;

/// A column's type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty {
    Int,
    Double,
    Str,
}

/// A query, written for both engines.
pub struct Case {
    /// Which of `DATASETS` its tables are.
    pub dataset: usize,
    /// The DuckDB statements making the tables, as Parquet files.
    pub setup: Vec<String>,
    /// The files of each table, by name.
    pub files: Files,
    /// The query as PipeSQL.
    pub pipesql: String,
    /// The query as DuckDB's SQL.
    pub sql: String,
    /// Whether its rows' order is defined.
    pub ordered: bool,
    /// Whether only its row count is defined, as a `LIMIT` cuts it anywhere.
    pub counted: bool,
    /// Whether it's also run within a small budget.
    pub small: bool,
    /// The query's summary, as PipeSQL and as DuckDB's SQL, compared in
    /// place of its rows when there are many: how many, and each column's
    /// values counted, counted distinct, and least and greatest.
    pub summary: (String, String),
}

/// How many sets of tables there are. Each is made from its number, not
/// from the fuzzer's bytes, so it's made once and the bytes go to queries.
pub const DATASETS: usize = 64;

/// Choices read from the fuzzer's bytes, all 0 once they run out.
pub struct Choices<'a>(&'a [u8]);

impl Choices<'_> {
    pub fn below(&mut self, n: usize) -> usize {
        let Some((&byte, rest)) = self.0.split_first() else { return 0 };
        self.0 = rest;
        usize::from(byte) % n
    }

    fn pick<'t, T>(&mut self, items: &'t [T]) -> &'t T {
        &items[self.below(items.len())]
    }

    fn chance(&mut self, in_four: usize) -> bool {
        self.below(4) < in_four
    }
}

/// The Parquet files of each table, by name.
pub type Files = Vec<(&'static str, Vec<String>)>;

/// A table: its name, row counts to choose from, and columns.
type Table = (&'static str, &'static [usize], &'static [(&'static str, Ty)]);

const TABLES: [Table; 2] = [
    (
        "t",
        &[0, 1, 3, 17, 1000, 5000, 70_000],
        &[
            ("a", Ty::Int),
            ("b", Ty::Int),
            ("c", Ty::Int),
            ("x", Ty::Double),
            ("y", Ty::Double),
            ("s", Ty::Str),
            ("v", Ty::Str),
        ],
    ),
    (
        "u",
        &[0, 1, 5, 100, 2000],
        &[("ua", Ty::Int), ("ub", Ty::Int), ("ux", Ty::Double), ("us", Ty::Str)],
    ),
];

const INTS: &[i64] = &[0, 1, -1, 2, 7, -3, 100, 4_294_967_296, i64::MAX, -i64::MAX];
const DOUBLES: &[&str] = &["0.5", "2.0", "-0.25", "0.0", "1000000.5"];
const STRINGS: &[&str] = &["", "a", "A", "é", "k1", "a%b", "日本", "zz"];
// No `_`: pipitdb's matches any one byte, as Perfetto's globs do, and
// DuckDB's any one character.
const PATTERNS: &[&str] = &["%", "a%", "%b", "k%1", "%é%", "", "a%b%", "%%"];

/// A value of the query, as PipeSQL and as DuckDB's SQL.
struct E {
    pipe: String,
    duck: String,
}

fn e(pipe: impl Into<String>, duck: impl Into<String>) -> E {
    E { pipe: pipe.into(), duck: duck.into() }
}

struct Generator<'a, 'b> {
    choices: &'b mut Choices<'a>,
    /// The columns in scope.
    scope: Vec<(String, Ty)>,
    /// How many columns the query has named, for the next name.
    named: usize,
}

pub fn generate(bytes: &[u8], dir: &str) -> Case {
    let mut query = Choices(bytes);
    let dataset = query.below(DATASETS);
    let small = query.chance(1);
    let (setup, files, rows) = tables(dataset, dir);
    let mut choices = query;
    let columns = |k: usize| TABLES[k].2.iter().map(|&(n, ty)| (n.to_string(), ty)).collect();
    let mut g = Generator { choices: &mut choices, scope: columns(0), named: 0 };
    let (mut pipe, mut duck) = ("FROM t".to_string(), "t".to_string());
    let (mut ordered, mut counted, mut joined) = (false, false, false);
    let mut most = rows[0];
    let stages = 1 + g.choices.below(4);
    for stage in 0..stages {
        let last = stage + 1 == stages;
        (ordered, counted) = (false, false);
        let (p, d) = match g.choices.below(7) {
            0 | 1 => {
                let condition = g.top_condition();
                (
                    format!("WHERE {}", condition.pipe),
                    format!("SELECT * FROM {duck} WHERE {}", condition.duck),
                )
            }
            2 => g.extend(&duck),
            3 => g.select(&duck),
            4 => g.aggregate(&duck),
            5 if !joined && most.saturating_mul(rows[1]) <= 400_000 => {
                joined = true;
                most *= rows[1].max(1);
                let (p, d) = g.join(&duck);
                g.scope.extend(columns(1));
                (p, d)
            }
            _ if last && g.choices.chance(1) => {
                counted = true;
                let n = g.choices.pick(&[0, 1, 5, 3000]);
                (format!("LIMIT {n}"), format!("SELECT * FROM {duck} LIMIT {n}"))
            }
            _ => {
                ordered = true;
                g.order_by(&duck)
            }
        };
        let _ = write!(pipe, " |> {p}");
        duck = format!("({d})");
    }
    // Its tables, by their names in the query.
    let tables = format!("WITH t AS (FROM t_{dataset}), u AS (FROM u_{dataset})");
    let sql = format!("{tables} SELECT * FROM {duck}");
    let mut items = vec!["count(*) AS n".to_string()];
    // A `LIMIT` that cuts anywhere leaves only the count defined.
    for (i, (column, _)) in g.scope.iter().enumerate().filter(|_| !counted) {
        for f in ["count(", "count(DISTINCT ", "min(", "max("] {
            items.push(format!("{f}{column}) AS s{i}_{}", items.len()));
        }
    }
    let items = items.join(", ");
    let summary =
        (format!("{pipe} |> AGGREGATE {items}"), format!("{tables} SELECT {items} FROM {duck}"));
    Case { dataset, setup, files, pipesql: pipe, sql, ordered, counted, small, summary }
}

/// The DuckDB statements making `dataset`'s tables, in DuckDB and as
/// Parquet files in `dir`, the files, and each table's rows. DuckDB answers
/// from its own tables: its Parquet reader takes -0 as other than 0 in
/// comparisons, so only pipitdb reads the files.
fn tables(dataset: usize, dir: &str) -> (Vec<String>, Files, [usize; 2]) {
    let mut state = dataset as u64 + 1;
    let data_bytes: Vec<u8> = (0..128)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
        .collect();
    let mut choices = Choices(&data_bytes);
    let seed = dataset;
    let mut setup = Vec::new();
    let mut files = Vec::new();
    let mut rows = [0; 2];
    for (k, &(name, counts, columns)) in TABLES.iter().enumerate() {
        rows[k] = *choices.pick(counts);
        let mut select = String::new();
        for (c, &(column, ty)) in columns.iter().enumerate() {
            let hash = |salt: usize| format!("hash(i, {seed}, {})", k * 100 + c * 10 + salt);
            let value = data(&mut choices, ty, &hash);
            let nulls = choices.pick(&[0, 0, 0, 10, 50, 100]);
            let _ = write!(
                select,
                "{}CASE WHEN {} % 100 < {nulls} THEN NULL ELSE {value} END AS {column}",
                if c == 0 { "" } else { ", " },
                hash(9),
            );
        }
        setup.push(format!(
            "CREATE OR REPLACE TABLE {name}_{dataset} AS SELECT {select} FROM range({}) r(i)",
            rows[k]
        ));
        let parts = *choices.pick(&[1, 1, 2, 3]);
        let group = choices.pick(&[100, 2048, 100_000]);
        let codec = choices.pick(&["uncompressed", "snappy"]);
        let dictionary = choices.pick(&[1, 10_000, 1_000_000]);
        let mut paths = Vec::new();
        for part in 0..parts {
            let path = format!("{dir}/{dataset}_{name}_{part}.parquet");
            let (start, end) = (rows[k] * part / parts, rows[k] * (part + 1) / parts);
            setup.push(format!(
                "COPY (SELECT * EXCLUDE (i) FROM (SELECT row_number() OVER () - 1 AS i, * FROM {name}_{dataset}) \
                 WHERE i >= {start} AND i < {end}) TO '{path}' (FORMAT parquet, ROW_GROUP_SIZE {group}, \
                 COMPRESSION {codec}, DICTIONARY_SIZE_LIMIT {dictionary})"
            ));
            paths.push(path);
        }
        files.push((name, paths));
    }
    (setup, files, rows)
}

/// A column's values, as a DuckDB expression of row `i` and the hashes it
/// salts.
fn data(choices: &mut Choices, ty: Ty, hash: &dyn Fn(usize) -> String) -> String {
    let small = |m: usize| format!("CAST({} % {m} AS BIGINT) - {}", hash(0), m / 2);
    let pick = |items: &str, n: usize| format!("[{items}][CAST({} % {n} AS BIGINT) + 1]", hash(1));
    match ty {
        Ty::Int => match choices.below(5) {
            0 => "i".into(),
            1 => format!("i // {}", choices.pick(&[3, 1000])),
            2 => small(*choices.pick(&[2, 10, 1000])),
            3 => pick(
                "9223372036854775807, -9223372036854775807 - 1, 0, 1, -1, 4294967296, -2147483648, 100",
                8,
            ),
            _ => format!("CAST({} AS BIGINT)", choices.pick(INTS)),
        },
        Ty::Double => match choices.below(4) {
            0 => "i / 4".into(),
            1 => format!("CAST({} AS DOUBLE) / 2", small(*choices.pick(&[2, 10, 1000]))),
            2 => pick(
                "'nan'::DOUBLE, -('nan'::DOUBLE), 'inf'::DOUBLE, -('inf'::DOUBLE), '-0.0'::DOUBLE, \
                 0.0::DOUBLE, 1e308::DOUBLE, 0.5::DOUBLE, 1.0::DOUBLE",
                9,
            ),
            _ => format!("CAST({} AS DOUBLE)", choices.pick(DOUBLES)),
        },
        Ty::Str => match choices.below(4) {
            0 => format!("'k' || CAST({} % {} AS VARCHAR)", hash(0), choices.pick(&[2, 10, 1000])),
            1 => {
                let items: Vec<String> =
                    STRINGS.iter().chain(&[" ", "a_b"]).map(|s| format!("'{s}'")).collect();
                pick(&items.join(", "), items.len())
            }
            2 => "lpad(CAST(i AS VARCHAR), 6, '0')".into(),
            _ => format!("'{}'", choices.pick(STRINGS)),
        },
    }
}

impl Generator<'_, '_> {
    fn name(&mut self) -> String {
        self.named += 1;
        format!("c{}", self.named)
    }

    fn column(&mut self, ty: Ty) -> Option<E> {
        let of: Vec<&String> =
            self.scope.iter().filter(|(_, t)| *t == ty).map(|(n, _)| n).collect();
        if of.is_empty() {
            return None;
        }
        let name = (*self.choices.pick(&of)).clone();
        Some(e(name.clone(), name))
    }

    fn value(&mut self, ty: Ty, depth: usize) -> E {
        match ty {
            Ty::Int => self.int(depth),
            Ty::Double => self.double(depth),
            Ty::Str => self.string(depth),
        }
    }

    fn int(&mut self, depth: usize) -> E {
        let choice = if depth == 0 { self.choices.below(2) } else { self.choices.below(9) };
        match choice {
            0 if let Some(column) = self.column(Ty::Int) => column,
            0 | 1 => {
                let v = *self.choices.pick(INTS);
                let pipe = if v < 0 { format!("({v})") } else { v.to_string() };
                e(pipe, format!("CAST({v} AS BIGINT)"))
            }
            2..=4 => {
                let (a, b) = (self.int(depth - 1), self.int(depth - 1));
                let op = *self.choices.pick(&["+", "-", "*", "/", "%"]);
                let duck = match op {
                    "/" => format!("idiv({}, {})", a.duck, b.duck),
                    "%" => format!("imod({}, {})", a.duck, b.duck),
                    _ => format!("({} {op} {})", a.duck, b.duck),
                };
                e(format!("({} {op} {})", a.pipe, b.pipe), duck)
            }
            5 => {
                let s = self.string(depth - 1);
                let (f, g) =
                    *self.choices.pick(&[("length", "length"), ("octet_length", "strlen")]);
                e(format!("{f}({})", s.pipe), format!("CAST({g}({}) AS BIGINT)", s.duck))
            }
            6 => {
                let c = self.condition(depth - 1);
                e(format!("({})", c.pipe), format!("CAST({} AS BIGINT)", c.duck))
            }
            7 => self.choose(Ty::Int, depth),
            _ => e("NULL", "CAST(NULL AS BIGINT)"),
        }
    }

    fn double(&mut self, depth: usize) -> E {
        let choice = if depth == 0 { self.choices.below(2) } else { self.choices.below(5) };
        match choice {
            0 if let Some(column) = self.column(Ty::Double) => column,
            0 | 1 => {
                let v = *self.choices.pick(DOUBLES);
                let pipe = if v.starts_with('-') { format!("({v})") } else { v.to_string() };
                e(pipe, format!("CAST({v} AS DOUBLE)"))
            }
            2 | 3 => {
                let a = self.double(depth - 1);
                let b = if self.choices.chance(2) {
                    self.int(depth - 1)
                } else {
                    self.double(depth - 1)
                };
                let (a, b) = if self.choices.chance(2) { (a, b) } else { (b, a) };
                let op = *self.choices.pick(&["+", "-", "*", "/"]);
                let duck = match op {
                    "/" => format!("fdiv({}, {})", a.duck, b.duck),
                    _ => format!("({} {op} {})", a.duck, b.duck),
                };
                e(format!("({} {op} {})", a.pipe, b.pipe), duck)
            }
            _ => self.choose(Ty::Double, depth),
        }
    }

    fn string(&mut self, depth: usize) -> E {
        let choice = if depth == 0 { self.choices.below(2) } else { self.choices.below(3) };
        match choice {
            0 if let Some(column) = self.column(Ty::Str) => column,
            0 | 1 => {
                let s = self.choices.pick(STRINGS);
                e(format!("'{s}'"), format!("'{s}'"))
            }
            _ => self.choose(Ty::Str, depth),
        }
    }

    /// `iif`, `coalesce` or `ifnull`, of values of `ty`.
    fn choose(&mut self, ty: Ty, depth: usize) -> E {
        let (a, b) = (self.value(ty, depth - 1), self.value(ty, depth - 1));
        match self.choices.below(3) {
            0 => {
                let c = self.condition(depth - 1);
                e(
                    format!("iif({}, {}, {})", c.pipe, a.pipe, b.pipe),
                    format!("(CASE WHEN {} THEN {} ELSE {} END)", c.duck, a.duck, b.duck),
                )
            }
            1 => e(
                format!("coalesce({}, {})", a.pipe, b.pipe),
                format!("coalesce({}, {})", a.duck, b.duck),
            ),
            _ => e(
                format!("ifnull({}, {})", a.pipe, b.pipe),
                format!("ifnull({}, {})", a.duck, b.duck),
            ),
        }
    }

    /// A condition `WHERE` takes: one of `condition`'s, or a number, true
    /// unless it's 0.
    fn top_condition(&mut self) -> E {
        match self.choices.below(6) {
            0 => {
                let v = self.int(1);
                e(v.pipe, format!("({} <> 0)", v.duck))
            }
            1 => {
                let v = self.double(1);
                e(v.pipe, format!("({} <> 0)", v.duck))
            }
            _ => self.condition(2),
        }
    }

    fn condition(&mut self, depth: usize) -> E {
        let choice = if depth == 0 { self.choices.below(5) } else { self.choices.below(8) };
        match choice {
            0 | 1 => {
                let ty = *self.choices.pick(&[Ty::Int, Ty::Int, Ty::Double, Ty::Str]);
                let a = self.value(ty, depth.min(1));
                let other = if ty == Ty::Str {
                    Ty::Str
                } else {
                    *self.choices.pick(&[Ty::Int, Ty::Double])
                };
                let b = self.value(other, depth.min(1));
                let op = *self.choices.pick(&["=", "<>", "<", "<=", ">", ">="]);
                e(format!("({} {op} {})", a.pipe, b.pipe), format!("({} {op} {})", a.duck, b.duck))
            }
            2 => {
                let ty = *self.choices.pick(&[Ty::Int, Ty::Double, Ty::Str]);
                let a = self.value(ty, depth.min(1));
                let not = if self.choices.chance(2) { "NOT " } else { "" };
                e(format!("({} IS {not}NULL)", a.pipe), format!("({} IS {not}NULL)", a.duck))
            }
            3 => self.in_list(),
            4 => {
                let a = self.string(depth.min(1));
                let pattern = self.choices.pick(PATTERNS);
                let not = if self.choices.chance(1) { "NOT " } else { "" };
                e(
                    format!("({} {not}LIKE '{pattern}')", a.pipe),
                    format!("({} {not}LIKE '{pattern}')", a.duck),
                )
            }
            5 => {
                let (a, b) = (self.condition(depth - 1), self.condition(depth - 1));
                let op = *self.choices.pick(&["AND", "OR"]);
                e(format!("({} {op} {})", a.pipe, b.pipe), format!("({} {op} {})", a.duck, b.duck))
            }
            6 => {
                let a = self.condition(depth - 1);
                e(format!("(NOT {})", a.pipe), format!("(NOT {})", a.duck))
            }
            _ => {
                let v = *self.choices.pick(&["TRUE", "FALSE"]);
                e(v, v)
            }
        }
    }

    /// `a IN (…)` or `a NOT IN (…)`, of literals, perhaps with `NULL`.
    fn in_list(&mut self) -> E {
        let ty = *self.choices.pick(&[Ty::Int, Ty::Double, Ty::Str]);
        let a = self.value(ty, 0);
        let n = 1 + self.choices.below(4);
        let (mut pipe, mut duck) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let item = match ty {
                Ty::Int => {
                    let v = *self.choices.pick(INTS);
                    e(v.to_string(), format!("CAST({v} AS BIGINT)"))
                }
                Ty::Double => {
                    let v = *self.choices.pick(DOUBLES);
                    e(v, format!("CAST({v} AS DOUBLE)"))
                }
                Ty::Str => {
                    let s = self.choices.pick(STRINGS);
                    e(format!("'{s}'"), format!("'{s}'"))
                }
            };
            pipe.push(item.pipe);
            duck.push(item.duck);
        }
        if self.choices.chance(1) {
            pipe.push("NULL".into());
            duck.push("NULL".into());
        }
        let not = if self.choices.chance(1) { "NOT " } else { "" };
        e(
            format!("({} {not}IN ({}))", a.pipe, pipe.join(", ")),
            format!("({} {not}IN ({}))", a.duck, duck.join(", ")),
        )
    }

    /// A new column computing a value, as `value AS name`.
    fn computed(&mut self) -> (E, String, Ty) {
        let ty = *self.choices.pick(&[Ty::Int, Ty::Int, Ty::Double, Ty::Str]);
        let value = self.value(ty, 2);
        (value, self.name(), ty)
    }

    fn extend(&mut self, duck: &str) -> (String, String) {
        let (mut pipe, mut sql) = (Vec::new(), Vec::new());
        for _ in 0..=self.choices.below(2) {
            let (value, name, ty) = self.computed();
            pipe.push(format!("{} AS {name}", value.pipe));
            sql.push(format!("{} AS {name}", value.duck));
            self.scope.push((name, ty));
        }
        (format!("EXTEND {}", pipe.join(", ")), format!("SELECT *, {} FROM {duck}", sql.join(", ")))
    }

    fn select(&mut self, duck: &str) -> (String, String) {
        let (mut pipe, mut sql, mut scope) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..=self.choices.below(3) {
            if self.choices.chance(2) {
                let (name, ty) = self.choices.pick(&self.scope).clone();
                if scope.iter().any(|(n, _)| *n == name) {
                    continue;
                }
                pipe.push(name.clone());
                sql.push(name.clone());
                scope.push((name, ty));
            } else {
                let (value, name, ty) = self.computed();
                pipe.push(format!("{} AS {name}", value.pipe));
                sql.push(format!("{} AS {name}", value.duck));
                scope.push((name, ty));
            }
        }
        self.scope = scope;
        (format!("SELECT {}", pipe.join(", ")), format!("SELECT {} FROM {duck}", sql.join(", ")))
    }

    fn aggregate(&mut self, duck: &str) -> (String, String) {
        let (mut keys_pipe, mut keys_sql, mut scope) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.choices.below(4) {
            let (value, name, ty) = if self.choices.chance(3) {
                let (name, ty) = self.choices.pick(&self.scope).clone();
                (e(name.clone(), name.clone()), name, ty)
            } else {
                self.computed()
            };
            if scope.iter().any(|(n, _)| *n == name) {
                continue;
            }
            keys_pipe.push(if value.pipe == name {
                name.clone()
            } else {
                format!("{} AS {name}", value.pipe)
            });
            keys_sql.push(format!("{} AS {name}", value.duck));
            scope.push((name, ty));
        }
        let (mut aggregates_pipe, mut aggregates_sql) = (Vec::new(), Vec::new());
        let aggregates = self.choices.below(3) + usize::from(keys_pipe.is_empty());
        for _ in 0..aggregates {
            let name = self.name();
            let ty = *self.choices.pick(&[Ty::Int, Ty::Int, Ty::Double, Ty::Str]);
            let argument = self.value(ty, 1);
            let (function, out) = match self.choices.below(6) {
                0 => ("count(*)".to_string(), Ty::Int),
                1 => ("count({})".to_string(), Ty::Int),
                2 => ("count(DISTINCT {})".to_string(), Ty::Int),
                3 if ty == Ty::Int => ("sum({})".to_string(), Ty::Int),
                4 if ty == Ty::Int => ("avg({})".to_string(), Ty::Double),
                _ => (format!("{}({{}})", self.choices.pick(&["min", "max"])), ty),
            };
            aggregates_pipe.push(format!("{} AS {name}", function.replace("{}", &argument.pipe)));
            aggregates_sql.push(format!("{} AS {name}", function.replace("{}", &argument.duck)));
            scope.push((name, out));
        }
        self.scope = scope;
        let by = if keys_pipe.is_empty() {
            String::new()
        } else {
            format!(" GROUP BY {}", keys_pipe.join(", "))
        };
        let positions: Vec<String> = (1..=keys_sql.len()).map(|i| i.to_string()).collect();
        let group = if positions.is_empty() {
            String::new()
        } else {
            format!(" GROUP BY {}", positions.join(", "))
        };
        let items: Vec<String> = keys_sql.into_iter().chain(aggregates_sql).collect();
        (
            format!("AGGREGATE {}{by}", aggregates_pipe.join(", ")),
            format!("SELECT {} FROM {duck}{group}", items.join(", ")),
        )
    }

    fn join(&mut self, duck: &str) -> (String, String) {
        let kind = self.choices.below(3);
        let (left, right) = match self.choices.below(3) {
            0 => (self.column(Ty::Int), "ua"),
            1 => (self.column(Ty::Double), "ux"),
            _ => (self.column(Ty::Str), "us"),
        };
        let Some(left) = left.filter(|_| kind < 2).map(|c| c.pipe) else {
            return ("CROSS JOIN u".into(), format!("SELECT * FROM {duck} CROSS JOIN u"));
        };
        let word = if kind == 0 { "JOIN" } else { "LEFT JOIN" };
        (
            format!("{word} u ON {left} = {right}"),
            format!("SELECT * FROM {duck} {word} u ON {left} = {right}"),
        )
    }

    /// `ORDER BY` every column, so the order is defined, perhaps cut by
    /// `LIMIT`.
    fn order_by(&mut self, duck: &str) -> (String, String) {
        let mut columns = self.scope.clone();
        for i in (1..columns.len()).rev() {
            columns.swap(i, self.choices.below(i + 1));
        }
        let (mut pipe, mut sql) = (Vec::new(), Vec::new());
        for (name, _) in &columns {
            if self.choices.chance(2) {
                pipe.push(format!("{name} DESC"));
                sql.push(format!("{name} DESC NULLS LAST"));
            } else {
                pipe.push(name.clone());
                sql.push(format!("{name} ASC NULLS FIRST"));
            }
        }
        let limit = if self.choices.chance(2) {
            let (n, offset) = (self.choices.pick(&[0, 1, 5, 3000]), self.choices.pick(&[0, 0, 2]));
            (format!(" |> LIMIT {n} OFFSET {offset}"), format!(" LIMIT {n} OFFSET {offset}"))
        } else {
            (String::new(), String::new())
        };
        (
            format!("ORDER BY {}{}", pipe.join(", "), limit.0),
            format!("SELECT * FROM {duck} ORDER BY {}{}", sql.join(", "), limit.1),
        )
    }
}
