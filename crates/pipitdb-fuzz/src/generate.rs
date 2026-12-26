//! Writes a case from the fuzzer's bytes: a query as PipeSQL and as DuckDB's
//! SQL, over one of `DATASETS` tables. Each rule of the grammar writes both
//! at once, of one type, so both are typed by construction.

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
    /// Which of `DATASETS` its table is.
    pub dataset: usize,
    /// The DuckDB statements making the table and its Parquet file.
    pub setup: Vec<String>,
    /// The table's Parquet file.
    pub file: String,
    /// The query as PipeSQL.
    pub pipesql: String,
    /// The query as DuckDB's SQL.
    pub sql: String,
}

/// How many tables there are. Each is made from its number, not from the
/// fuzzer's bytes, so it's made once and the bytes go to queries.
pub const DATASETS: usize = 64;

/// The table's columns.
const COLUMNS: &[(&str, Ty)] =
    &[("a", Ty::Int), ("b", Ty::Int), ("x", Ty::Double), ("y", Ty::Double), ("s", Ty::Str)];
const TYPES: &[Ty] = &[Ty::Int, Ty::Double, Ty::Str];

const INTS: &[i64] = &[0, 1, -1, 2, 7, 100, 4_294_967_296, i64::MAX, -i64::MAX];
const DOUBLES: &[&str] = &["0.5", "2.0", "-0.25", "0.0"];
const STRINGS: &[&str] = &["", "a", "A", "é", "É", " k1 ", "k1", "日本"];
const PATTERNS: &[&str] = &["%", "", "_", "k%", "%1", "k_", "a", "%a%", "_本", "%é", "__"];

/// Choices read from the fuzzer's bytes, all 0 once they run out.
struct Choices<'a>(&'a [u8]);

impl Choices<'_> {
    fn below(&mut self, n: usize) -> usize {
        let Some((&byte, rest)) = self.0.split_first() else { return 0 };
        self.0 = rest;
        usize::from(byte) % n
    }

    fn pick<'t, T>(&mut self, items: &'t [T]) -> &'t T {
        &items[self.below(items.len())]
    }
}

/// A value of the query, as PipeSQL and as DuckDB's SQL.
struct E {
    pipe: String,
    duck: String,
}

fn e(pipe: impl Into<String>, duck: impl Into<String>) -> E {
    E { pipe: pipe.into(), duck: duck.into() }
}

fn null(ty: Ty) -> E {
    let cast = match ty {
        Ty::Int => "BIGINT",
        Ty::Double => "DOUBLE",
        Ty::Str => "VARCHAR",
    };
    e("NULL", format!("CAST(NULL AS {cast})"))
}

pub fn generate(bytes: &[u8], dir: &str) -> Case {
    let mut choices = Choices(bytes);
    let dataset = choices.below(DATASETS);
    let (setup, file) = table(dataset, dir);
    let scope = COLUMNS.iter().map(|&(name, ty)| (name.to_string(), ty)).collect();
    let mut g = Generator { choices: &mut choices, scope, named: 0 };
    let (mut pipe, mut duck) = ("FROM t".to_string(), "t".to_string());
    for _ in 0..=g.choices.below(3) {
        let (p, d) = match g.choices.below(5) {
            0 => {
                let condition = g.condition(2);
                let sql = format!("SELECT * FROM {duck} WHERE {}", condition.duck);
                (format!("WHERE {}", condition.pipe), sql)
            }
            1 => g.select(&duck),
            2 => g.aggregate(&duck),
            3 => g.window(&duck),
            _ => g.set_op(&duck),
        };
        pipe = format!("{pipe} |> {p}");
        duck = format!("({d})");
    }
    let sql = format!("WITH t AS (FROM t_{dataset}) SELECT * FROM {duck}");
    Case { dataset, setup, file, pipesql: pipe, sql }
}

/// The DuckDB statements making `dataset`'s table, and writing it as a
/// Parquet file in `dir`, and the file. DuckDB answers from its own table,
/// as its Parquet reader takes -0 as other than 0 in comparisons.
fn table(dataset: usize, dir: &str) -> (Vec<String>, String) {
    let mut state = dataset as u64 + 1;
    let bytes: Vec<u8> = (0..64)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 56) as u8
        })
        .collect();
    let mut choices = Choices(&bytes);
    let rows = choices.pick(&[0, 1, 3, 17, 1000]);
    let mut columns = Vec::new();
    for (c, &(name, ty)) in COLUMNS.iter().enumerate() {
        let hash = |salt: usize| format!("hash(i, {dataset}, {})", c * 10 + salt);
        let pick =
            |items: &str, n: usize| format!("[{items}][CAST({} % {n} AS BIGINT) + 1]", hash(1));
        let small = format!("CAST({} % 10 AS BIGINT) - 5", hash(0));
        let value = match (ty, choices.below(3)) {
            (Ty::Int, 0) => "i".to_string(),
            (Ty::Int, 1) => small,
            (Ty::Int, _) => pick("9223372036854775807, -9223372036854775807 - 1, 0, 1, -1", 5),
            (Ty::Double, 0) => format!("CAST({small} AS DOUBLE) / 2"),
            (Ty::Double, _) => pick(
                "'nan'::DOUBLE, -('nan'::DOUBLE), 'inf'::DOUBLE, -('inf'::DOUBLE), \
                 '-0.0'::DOUBLE, 0.0::DOUBLE, 0.5::DOUBLE",
                7,
            ),
            (Ty::Str, 0) => format!("'k' || CAST({} % 10 AS VARCHAR)", hash(0)),
            (Ty::Str, _) => {
                let items: Vec<String> = STRINGS.iter().map(|s| format!("'{s}'")).collect();
                pick(&items.join(", "), items.len())
            }
        };
        let nulls = choices.pick(&[0, 0, 10, 50, 100]);
        columns.push(format!(
            "CASE WHEN {} % 100 < {nulls} THEN NULL ELSE {value} END AS {name}",
            hash(9)
        ));
    }
    let file = format!("{dir}/{dataset}.parquet");
    let group = choices.pick(&[100, 100_000]);
    let codec = choices.pick(&["uncompressed", "snappy"]);
    let setup = vec![
        format!(
            "CREATE OR REPLACE TABLE t_{dataset} AS SELECT {} FROM range({rows}) r(i)",
            columns.join(", ")
        ),
        format!(
            "COPY t_{dataset} TO '{file}' (FORMAT parquet, ROW_GROUP_SIZE {group}, COMPRESSION {codec})"
        ),
    ];
    (setup, file)
}

struct Generator<'a, 'b> {
    choices: &'b mut Choices<'a>,
    /// The columns in scope.
    scope: Vec<(String, Ty)>,
    /// How many columns the query has named, for the next name.
    named: usize,
}

impl Generator<'_, '_> {
    /// A set operation (`UNION ALL`, `UNION DISTINCT`, `INTERSECT DISTINCT`,
    /// `EXCEPT DISTINCT`) against a right-hand query over `t` matching `scope`.
    fn set_op(&mut self, from: &str) -> (String, String) {
        let &(pipe_op, duck_op) = self.choices.pick(&[
            ("UNION ALL", "UNION ALL"),
            ("UNION DISTINCT", "UNION"),
            ("INTERSECT DISTINCT", "INTERSECT"),
            ("EXCEPT DISTINCT", "EXCEPT"),
        ]);
        let base_scope: Vec<(String, Ty)> =
            COLUMNS.iter().map(|&(name, ty)| (name.to_string(), ty)).collect();
        let saved = std::mem::replace(&mut self.scope, base_scope);
        let cond = self.condition(1);
        let mut pipe_cols = Vec::new();
        let mut duck_cols = Vec::new();
        for (i, &(_, ty)) in saved.iter().enumerate() {
            let v = self.value(ty, 1);
            pipe_cols.push(format!("{} AS r{i}", v.pipe));
            duck_cols.push(format!("{} AS r{i}", v.duck));
        }
        self.scope = saved;
        let pipe_rhs = format!("FROM t |> WHERE {} |> SELECT {}", cond.pipe, pipe_cols.join(", "));
        let duck_rhs = format!("SELECT {} FROM t WHERE {}", duck_cols.join(", "), cond.duck);
        (format!("{pipe_op} ({pipe_rhs})"), format!("SELECT * FROM {from} {duck_op} ({duck_rhs})"))
    }

    fn column(&mut self, ty: Ty) -> Option<E> {
        let of: Vec<String> =
            self.scope.iter().filter(|(_, t)| *t == ty).map(|(n, _)| n.clone()).collect();
        if of.is_empty() {
            return None;
        }
        let name = self.choices.pick(&of).clone();
        Some(e(name.clone(), name))
    }

    /// A value of `ty`: a column, a literal, `NULL`, or nested at most
    /// `depth` deep, a `CASE` or, for numbers, `+`, `-` or `*` of two values.
    fn value(&mut self, ty: Ty, depth: usize) -> E {
        match (ty, self.choices.below(if depth == 0 { 5 } else { 9 })) {
            (_, 0 | 1) if let Some(column) = self.column(ty) => column,
            (_, 4) => null(ty),
            (_, 8) => self.scalar(ty),
            (Ty::Int | Ty::Double, 6) => {
                let (a, b) = (self.value(ty, depth - 1), self.value(ty, depth - 1));
                let op = *self.choices.pick(&["+", "-", "*"]);
                e(format!("({} {op} {})", a.pipe, b.pipe), format!("({} {op} {})", a.duck, b.duck))
            }
            (Ty::Int | Ty::Str, 7) => self.call(ty, depth - 1),
            (_, 5..) => self.case(ty, depth - 1),
            _ => {
                let literal = self.literal(ty);
                let negative = literal.pipe.starts_with('-');
                if negative { e(format!("({})", literal.pipe), literal.duck) } else { literal }
            }
        }
    }

    /// A string function's call, of `ty`, of values nested at most `depth`
    /// deep.
    fn call(&mut self, ty: Ty, depth: usize) -> E {
        let s = |g: &mut Self| g.value(Ty::Str, depth);
        let a = s(self);
        let (function, duck, arguments) = match (ty, self.choices.below(6)) {
            (Ty::Int, 0) => ("length", "length", Vec::new()),
            (Ty::Int, 1) => ("octet_length", "strlen", Vec::new()),
            (Ty::Int, _) => ("instr", "instr", Vec::from([s(self)])),
            (_, 0) => {
                let function = *self.choices.pick(&["lower", "upper"]);
                (function, function, Vec::new())
            }
            (_, 1) => {
                // DuckDB fails on, or wraps, a start or length past 32 bits.
                let small = |g: &mut Self| {
                    let v = *g.choices.pick(&[-3, -1, 0, 1, 2, 5]);
                    e(if v < 0 { format!("({v})") } else { v.to_string() }, v.to_string())
                };
                let mut arguments = Vec::from([small(self)]);
                if self.choices.below(2) == 1 {
                    arguments.push(small(self));
                }
                ("substr", "substr", arguments)
            }
            (_, 2) => {
                let arguments =
                    if self.choices.below(2) == 1 { Vec::from([s(self)]) } else { Vec::new() };
                ("trim", "trim", arguments)
            }
            (_, 3) => ("replace", "replace", Vec::from([s(self), s(self)])),
            (_, 4) => {
                let mut arguments = Vec::from([s(self)]);
                if self.choices.below(2) == 1 {
                    arguments.push(s(self));
                }
                ("concat", "concat", arguments)
            }
            _ => {
                let b = s(self);
                return e(
                    format!("({} || {})", a.pipe, b.pipe),
                    format!("({} || {})", a.duck, b.duck),
                );
            }
        };
        let (mut pipe, mut sql) = (Vec::from([a.pipe]), Vec::from([a.duck]));
        for argument in arguments {
            pipe.push(argument.pipe);
            sql.push(argument.duck);
        }
        e(format!("{function}({})", pipe.join(", ")), format!("{duck}({})", sql.join(", ")))
    }

    /// The rows of `t` a condition keeps, as each dialect's query, for a
    /// subquery: of `t`'s own columns, so it names none of the query it's
    /// in.
    fn rows_of_t(&mut self) -> (String, String) {
        let scope = COLUMNS.iter().map(|&(name, ty)| (name.to_string(), ty)).collect();
        let mut inner = Generator { choices: &mut *self.choices, scope, named: 0 };
        let condition = inner.condition(0);
        (
            format!("FROM t |> WHERE {}", condition.pipe),
            format!("SELECT * FROM t WHERE {}", condition.duck),
        )
    }

    /// A column of `t` of `ty`.
    fn column_of_t(&mut self, ty: Ty) -> &'static str {
        let of: Vec<&str> =
            COLUMNS.iter().filter(|&&(_, t)| t == ty).map(|&(name, _)| name).collect();
        self.choices.pick(&of)
    }

    /// A subquery's value, of `ty`: an aggregate of rows of `t`, so one
    /// row, or none once a condition on it drops it, which is null.
    fn scalar(&mut self, ty: Ty) -> E {
        let (pipe, duck) = self.rows_of_t();
        let column = self.column_of_t(ty);
        let call = match (ty, self.choices.below(3)) {
            (Ty::Int, 0) => "count(*)".to_string(),
            _ => format!("{}({column})", self.choices.pick(&["min", "max"])),
        };
        let (pipe, duck) = (
            format!("{pipe} |> AGGREGATE {call} AS v"),
            format!("SELECT {call} AS v FROM ({duck})"),
        );
        if self.choices.below(3) == 0 {
            return e(
                format!("({pipe} |> WHERE v IS NULL)"),
                format!("(SELECT v FROM ({duck}) WHERE v IS NULL)"),
            );
        }
        e(format!("({pipe})"), format!("({duck})"))
    }

    fn literal(&mut self, ty: Ty) -> E {
        match ty {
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
        }
    }

    /// `CASE` with one or two `WHEN`s, perhaps an `ELSE`, of values nested
    /// at most `depth` deep.
    fn case(&mut self, ty: Ty, depth: usize) -> E {
        let (mut pipe, mut duck) = ("CASE".to_string(), "CASE".to_string());
        for _ in 0..=self.choices.below(2) {
            let (when, then) = (self.condition(0), self.value(ty, depth));
            _ = write!(pipe, " WHEN {} THEN {}", when.pipe, then.pipe);
            _ = write!(duck, " WHEN {} THEN {}", when.duck, then.duck);
        }
        if self.choices.below(2) == 1 {
            let otherwise = self.value(ty, depth);
            _ = write!(pipe, " ELSE {}", otherwise.pipe);
            _ = write!(duck, " ELSE {}", otherwise.duck);
        }
        e(format!("({pipe} END)"), format!("({duck} END)"))
    }

    /// A comparison, `IS NULL`, `IN`, `LIKE`, or `NOT`, `AND` or `OR` of
    /// conditions nested at most `depth` deep.
    fn condition(&mut self, depth: usize) -> E {
        match self.choices.below(if depth == 0 { 4 } else { 9 }) {
            0 => {
                let ty = *self.choices.pick(TYPES);
                let (a, b) = (self.value(ty, 1), self.value(ty, 1));
                let op = *self.choices.pick(&["=", "<>", "<", "<=", ">", ">="]);
                e(format!("({} {op} {})", a.pipe, b.pipe), format!("({} {op} {})", a.duck, b.duck))
            }
            1 => {
                let ty = *self.choices.pick(TYPES);
                let a = self.value(ty, 1);
                e(format!("({} IS NULL)", a.pipe), format!("({} IS NULL)", a.duck))
            }
            2 => {
                let ty = *self.choices.pick(TYPES);
                let a = self.value(ty, 1);
                // PipeSQL's lists are of literals, negative ones bare.
                let list: Vec<E> = (0..=self.choices.below(3))
                    .map(|_| if self.choices.below(5) == 0 { null(ty) } else { self.literal(ty) })
                    .collect();
                let join = |f: fn(&E) -> &str| list.iter().map(f).collect::<Vec<_>>().join(", ");
                e(
                    format!("({} IN ({}))", a.pipe, join(|v| &v.pipe)),
                    format!("({} IN ({}))", a.duck, join(|v| &v.duck)),
                )
            }
            3 => {
                let a = self.value(Ty::Str, 1);
                let pattern = self.choices.pick(PATTERNS);
                e(
                    format!("({} LIKE '{pattern}')", a.pipe),
                    format!("({} LIKE '{pattern}')", a.duck),
                )
            }
            4 => {
                let a = self.condition(depth - 1);
                e(format!("(NOT {})", a.pipe), format!("(NOT {})", a.duck))
            }
            7 => {
                let (pipe, duck) = self.rows_of_t();
                e(format!("(EXISTS ({pipe}))"), format!("(EXISTS ({duck}))"))
            }
            8 => {
                let ty = *self.choices.pick(TYPES);
                let a = self.value(ty, 1);
                let (pipe, duck) = self.rows_of_t();
                let column = self.column_of_t(ty);
                e(
                    format!("({} IN ({pipe} |> SELECT {column}))", a.pipe),
                    format!("({} IN (SELECT {column} FROM ({duck})))", a.duck),
                )
            }
            _ => {
                let (a, b) = (self.condition(depth - 1), self.condition(depth - 1));
                let op = *self.choices.pick(&["AND", "OR"]);
                e(format!("({} {op} {})", a.pipe, b.pipe), format!("({} {op} {})", a.duck, b.duck))
            }
        }
    }

    /// A new column: a value of a type, and its name.
    fn item(&mut self, depth: usize) -> (E, String, Ty) {
        let ty = *self.choices.pick(TYPES);
        let value = self.value(ty, depth);
        self.named += 1;
        (value, format!("c{}", self.named), ty)
    }

    fn select(&mut self, duck: &str) -> (String, String) {
        let (mut pipe, mut sql, mut scope) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..=self.choices.below(3) {
            let (value, name, ty) = self.item(2);
            pipe.push(format!("{} AS {name}", value.pipe));
            sql.push(format!("{} AS {name}", value.duck));
            scope.push((name, ty));
        }
        self.scope = scope;
        (format!("SELECT {}", pipe.join(", ")), format!("SELECT {} FROM {duck}", sql.join(", ")))
    }

    /// `count`, `sum`, `min` or `max`, perhaps of `DISTINCT` values, or
    /// `count(*)`, by up to two keys. DuckDB groups by
    /// position, as it leaves constants out of `GROUP BY ALL`.
    fn aggregate(&mut self, duck: &str) -> (String, String) {
        let (mut keys, mut aggregates, mut sql, mut scope) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.choices.below(3) {
            let (value, name, ty) = self.item(1);
            keys.push(format!("{} AS {name}", value.pipe));
            sql.push(format!("{} AS {name}", value.duck));
            scope.push((name, ty));
        }
        for _ in 0..=self.choices.below(2) {
            let (argument, name, ty) = self.item(1);
            let (function, out) = match self.choices.below(5) {
                0 => ("count", Ty::Int),
                1 if ty == Ty::Int => ("sum", Ty::Int),
                4 => ("count(*)", Ty::Int),
                _ => (*self.choices.pick(&["min", "max"]), ty),
            };
            let distinct = if self.choices.below(4) == 0 { "DISTINCT " } else { "" };
            let (pipe, call) = if function == "count(*)" {
                (function.to_string(), function.to_string())
            } else {
                (
                    format!("{function}({distinct}{})", argument.pipe),
                    format!("{function}({distinct}{})", argument.duck),
                )
            };
            aggregates.push(format!("{pipe} AS {name}"));
            // DuckDB's `sum` of integers is 128 bits: as 64, it overflows.
            sql.push(if function == "sum" {
                format!("CAST({call} AS BIGINT) AS {name}")
            } else {
                format!("{call} AS {name}")
            });
            scope.push((name, out));
        }
        let positions: Vec<String> = (1..=keys.len()).map(|i| i.to_string()).collect();
        let (by, group) = if keys.is_empty() {
            (String::new(), String::new())
        } else {
            (
                format!(" GROUP BY {}", keys.join(", ")),
                format!(" GROUP BY {}", positions.join(", ")),
            )
        };
        self.scope = scope;
        (
            format!("AGGREGATE {}{by}", aggregates.join(", ")),
            format!("SELECT {} FROM {duck}{group}", sql.join(", ")),
        )
    }

    /// Window functions (`row_number`, `rank`, `dense_rank`, `lag`, `lead`,
    /// `count`, `count(*)`, `sum`, `min`, `max`, `avg`) in `EXTEND` / `SELECT`.
    fn window(&mut self, duck: &str) -> (String, String) {
        let (mut pipe_items, mut duck_items, mut scope) = (Vec::new(), Vec::new(), Vec::new());
        // Pass through existing columns so both engines keep deterministic rows.
        for (name, ty) in &self.scope {
            pipe_items.push(name.clone());
            duck_items.push(name.clone());
            scope.push((name.clone(), *ty));
        }

        // Build 0..=2 partition keys from current scope columns.
        let mut part_cols = Vec::new();
        for _ in 0..self.choices.below(3) {
            if !self.scope.is_empty() {
                let (col, _) = self.choices.pick(&self.scope).clone();
                part_cols.push(col);
            }
        }
        let partition_clause = if part_cols.is_empty() {
            String::new()
        } else {
            format!("PARTITION BY {}", part_cols.join(", "))
        };

        // Build an ORDER BY clause (explicit NULLS FIRST/LAST so DuckDB and
        // pipitdb match). When `full_order` is true, append all remaining scope
        // columns as tie-breakers so row_number/lag/lead are deterministic.
        let full_order = self.choices.below(2) == 0;
        let mut order_keys = Vec::new();
        let order_count = if full_order { self.scope.len() } else { self.choices.below(3) };
        for i in 0..order_count {
            if self.scope.is_empty() {
                break;
            }
            let col = if full_order {
                self.scope[i].0.clone()
            } else {
                self.choices.pick(&self.scope).0.clone()
            };
            let dir = *self.choices.pick(&["ASC", "DESC"]);
            let nulls = *self.choices.pick(&["NULLS FIRST", "NULLS LAST"]);
            order_keys.push(format!("{col} {dir} {nulls}"));
        }
        let order_clause = if order_keys.is_empty() {
            String::new()
        } else {
            format!("ORDER BY {}", order_keys.join(", "))
        };
        let over = match (partition_clause.is_empty(), order_clause.is_empty()) {
            (true, true) => String::from("OVER ()"),
            (false, true) => format!("OVER ({partition_clause})"),
            (true, false) => format!("OVER ({order_clause})"),
            (false, false) => format!("OVER ({partition_clause} {order_clause})"),
        };

        for _ in 0..=self.choices.below(2) {
            self.named += 1;
            let name = format!("c{}", self.named);
            let (pipe_expr, duck_expr, out_ty) = self.window_call(&over, full_order);
            pipe_items.push(format!("{pipe_expr} AS {name}"));
            duck_items.push(format!("{duck_expr} AS {name}"));
            scope.push((name, out_ty));
        }

        self.scope = scope;
        (
            format!("SELECT {}", pipe_items.join(", ")),
            format!("SELECT {} FROM {duck}", duck_items.join(", ")),
        )
    }

    fn window_call(&mut self, over: &str, full_order: bool) -> (String, String, Ty) {
        let kind = if full_order { self.choices.below(8) } else { self.choices.below(5) };
        match kind {
            0 => (format!("rank() {over}"), format!("rank() {over}"), Ty::Int),
            1 => (format!("dense_rank() {over}"), format!("dense_rank() {over}"), Ty::Int),
            2 => (format!("count(*) {over}"), format!("count(*) {over}"), Ty::Int),
            3 => {
                let (arg, _, ty) = self.item(0);
                let (func, out) = match self.choices.below(4) {
                    0 => ("count", Ty::Int),
                    1 if ty == Ty::Int => ("sum", Ty::Int),
                    _ => (*self.choices.pick(&["min", "max"]), ty),
                };
                let p = format!("{func}({}) {over}", arg.pipe);
                let d = if func == "sum" {
                    format!("CAST({func}({}) {over} AS BIGINT)", arg.duck)
                } else {
                    format!("{func}({}) {over}", arg.duck)
                };
                (p, d, out)
            }
            4 => {
                let arg = self.value(Ty::Double, 0);
                let func = *self.choices.pick(&["min", "max", "avg"]);
                (
                    format!("{func}({}) {over}", arg.pipe),
                    format!("{func}({}) {over}", arg.duck),
                    Ty::Double,
                )
            }
            5 => (format!("row_number() {over}"), format!("row_number() {over}"), Ty::Int),
            _ => {
                let func = if kind == 6 { "lag" } else { "lead" };
                let ty = *self.choices.pick(TYPES);
                let val = self.value(ty, 0);
                let off = *self.choices.pick(&[0, 1, 2, 5]);
                if self.choices.below(2) == 0 {
                    let def = self.value(ty, 0);
                    (
                        format!("{func}({}, {off}, {}) {over}", val.pipe, def.pipe),
                        format!("{func}({}, {off}, {}) {over}", val.duck, def.duck),
                        ty,
                    )
                } else {
                    (
                        format!("{func}({}, {off}) {over}", val.pipe),
                        format!("{func}({}, {off}) {over}", val.duck),
                        ty,
                    )
                }
            }
        }
    }
}
