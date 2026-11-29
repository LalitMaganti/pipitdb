//! A typed query tree, printed twice: as PipeSQL for pipitdb and as SQL for
//! DuckDB, with the same meaning.

use std::cell::Cell;

use crate::data::Table;
use crate::value::Type;

/// An expression's type. Conditions are `Bool`, which pipitdb holds as an
/// integer, 1 or 0, and DuckDB as a boolean.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Ty {
    Int,
    Double,
    Str,
    Bool,
}

impl Ty {
    pub fn of(ty: Type) -> Ty {
        match ty {
            Type::Int => Ty::Int,
            Type::Double => Ty::Double,
            Type::Str => Ty::Str,
        }
    }

    /// The type of a column holding it.
    pub fn stored(self) -> Ty {
        if self == Ty::Bool { Ty::Int } else { self }
    }

    fn duck(self) -> &'static str {
        match self {
            Ty::Int => "BIGINT",
            Ty::Double => "DOUBLE",
            Ty::Str => "VARCHAR",
            Ty::Bool => "BOOLEAN",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// An expression. A NULL has the type DuckDB is told it has, while pipitdb
/// gives it the type of what it meets. `IsNull` is `IS NOT NULL` if its flag
/// is set, and `In` lists integer or string literals.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Expr {
    Col(String, Ty),
    Int(i64),
    Str(Vec<u8>),
    Null(Ty),
    Arith(Arith, Box<Expr>, Box<Expr>),
    Cmp(Cmp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    IsNull(Box<Expr>, bool),
    In(Box<Expr>, Vec<Expr>),
    Like(Box<Expr>, Vec<u8>),
    Coalesce(Vec<Expr>),
    Iif(Box<Expr>, Box<Expr>, Box<Expr>),
    Length(Box<Expr>),
}

impl Expr {
    /// The type it was made as.
    pub fn ty(&self) -> Ty {
        match self {
            Expr::Col(_, ty) | Expr::Null(ty) => *ty,
            Expr::Int(_) | Expr::Length(..) => Ty::Int,
            Expr::Str(_) => Ty::Str,
            Expr::Arith(_, a, b) if a.ty() == Ty::Double || b.ty() == Ty::Double => Ty::Double,
            Expr::Arith(..) => Ty::Int,
            Expr::Coalesce(..) | Expr::Iif(..) => {
                // A NULL takes the type of the others, as pipitdb types it.
                let values = self.choices();
                let typed: Vec<&Expr> =
                    values.iter().copied().filter(|v| v.typed().is_some()).collect();
                let values = if typed.is_empty() { values } else { typed };
                let types: Vec<Ty> = values.iter().map(|v| v.ty().stored()).collect();
                if types.contains(&Ty::Double) { Ty::Double } else { types[0] }
            }
            _ => Ty::Bool,
        }
    }

    /// The type pipitdb gives it: none for NULLs that meet nothing typed.
    pub fn typed(&self) -> Option<Ty> {
        match self {
            Expr::Null(_) => None,
            Expr::Arith(_, a, b) | Expr::Cmp(_, a, b) => a.typed().and(b.typed()),
            Expr::Like(a, _) | Expr::In(a, _) => a.typed(),
            Expr::Coalesce(..) | Expr::Iif(..) => self.choices().iter().find_map(|v| v.typed()),
            _ => Some(self.ty()),
        }
        .map(|_| self.ty().stored())
    }

    /// The values a choice chooses from.
    fn choices(&self) -> Vec<&Expr> {
        match self {
            Expr::Coalesce(args) => args.iter().collect(),
            Expr::Iif(_, a, b) => vec![a, b],
            _ => Vec::new(),
        }
    }

    pub fn children_mut(&mut self) -> Vec<&mut Expr> {
        match self {
            Expr::Col(..) | Expr::Int(_) | Expr::Str(_) | Expr::Null(_) => Vec::new(),
            Expr::Arith(_, a, b) | Expr::Cmp(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) => {
                vec![a, b]
            }
            Expr::Not(a) | Expr::IsNull(a, _) | Expr::Like(a, _) | Expr::Length(a) => vec![a],
            Expr::In(a, _) => vec![a],
            Expr::Coalesce(args) => args.iter_mut().collect(),
            Expr::Iif(c, a, b) => vec![c, a, b],
        }
    }

    /// Calls `f` on it and each expression within it.
    pub fn visit(&self, f: &mut dyn FnMut(&Expr)) {
        f(self);
        for child in self.clone().children_mut() {
            child.visit(f);
        }
    }

    pub fn size(&self) -> usize {
        let mut n = 0;
        self.visit(&mut |_| n += 1);
        n
    }
}

/// The type of a column `e` computes: an integer if it's only NULLs.
pub fn column_type(e: &Expr) -> Ty {
    e.typed().unwrap_or(Ty::Int)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum AggFn {
    CountStar,
    Count,
    Sum,
    Min,
    Max,
    Avg,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Agg {
    /// Which aggregate.
    pub function: AggFn,
    /// Whether it's of distinct values.
    pub distinct: bool,
    /// What it aggregates, unless it's `count(*)`.
    pub argument: Option<Expr>,
    /// Its alias; without one pipitdb names it after its call.
    pub name: Option<String>,
}

impl Agg {
    pub fn ty(&self) -> Ty {
        match self.function {
            AggFn::CountStar | AggFn::Count => Ty::Int,
            AggFn::Avg => Ty::Double,
            _ => self.argument.as_ref().map_or(Ty::Int, column_type),
        }
    }

    /// Whether engines may differ in its last bits, adding in other orders.
    pub fn approx(&self) -> bool {
        self.function == AggFn::Avg || (self.function == AggFn::Sum && self.ty() == Ty::Double)
    }

    /// Its call, of `argument`, in PipeSQL or DuckDB's SQL.
    fn call(&self, argument: &str, duck: bool) -> String {
        let distinct = if self.distinct { "DISTINCT " } else { "" };
        let call = |f: &str| format!("{f}({distinct}{argument})");
        // pipitdb's order until #712: a NaN with its sign bit set below
        // every number.
        let low = format!("(isnan({argument}) AND signbit({argument}))");
        let quirk = duck && NEGATIVE_NAN.get() && self.ty() == Ty::Double;
        match self.function {
            AggFn::CountStar => "count(*)".into(),
            AggFn::Count => call("count"),
            AggFn::Sum if duck && self.ty() == Ty::Int => {
                format!("CAST({} AS BIGINT)", call("sum"))
            }
            AggFn::Sum => call("sum"),
            AggFn::Avg => call("avg"),
            AggFn::Min if quirk => {
                format!("CASE WHEN bool_or({low}) THEN 'NaN'::DOUBLE ELSE {} END", call("min"))
            }
            AggFn::Max if quirk => {
                format!("coalesce(max({argument}) FILTER (WHERE NOT {low}), {})", call("max"))
            }
            AggFn::Min => call("min"),
            AggFn::Max => call("max"),
        }
    }

    /// The name of its output column.
    pub fn output_name(&self) -> String {
        let argument = self.argument.as_ref().map(pipesql).unwrap_or_default();
        self.name.clone().unwrap_or_else(|| self.call(&argument, false))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum JoinKind {
    Inner,
    Left,
    Cross,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Stage {
    /// A filter.
    Where(Expr),
    /// Each item, and its alias.
    Extend(Vec<(Expr, String)>),
    /// Each item, and its alias if it's not a column kept as it's named.
    Select(Vec<(Expr, Option<String>)>),
    /// Aggregates, grouped by keys, each with its alias if it's not a column.
    Aggregate { aggregates: Vec<Agg>, keys: Vec<(Expr, Option<String>)> },
    /// Keys, each a column and whether descending.
    OrderBy(Vec<(String, bool)>),
    /// A count, and an offset.
    Limit(u64, Option<u64>),
    /// A join, `ON` a condition unless it's a cross join.
    Join { kind: JoinKind, table: String, on: Option<Expr> },
}

impl Stage {
    pub fn exprs_mut(&mut self) -> Vec<&mut Expr> {
        match self {
            Stage::Where(e) => vec![e],
            Stage::Extend(items) => items.iter_mut().map(|(e, _)| e).collect(),
            Stage::Select(items) => items.iter_mut().map(|(e, _)| e).collect(),
            Stage::Aggregate { aggregates, keys } => keys
                .iter_mut()
                .map(|(e, _)| e)
                .chain(aggregates.iter_mut().filter_map(|a| a.argument.as_mut()))
                .collect(),
            Stage::Join { on, .. } => on.iter_mut().collect(),
            Stage::OrderBy(_) | Stage::Limit(..) => Vec::new(),
        }
    }
}

/// A column in scope after a stage.
#[derive(Clone, Debug)]
pub struct Col {
    /// What later stages call it.
    pub name: String,
    /// Its type, as pipitdb stores it.
    pub ty: Ty,
    /// Whether it's a sum or average of doubles, whose last bits engines
    /// may differ in, so later stages don't read it.
    pub approx: bool,
    /// For DuckDB only, the column bounding its error, if `approx`.
    pub scale: Option<String>,
}

impl Col {
    pub fn new(name: &str, ty: Ty) -> Col {
        Col { name: name.into(), ty, approx: false, scale: None }
    }

    /// Whether later stages can name it: it's exact, and its name is a word,
    /// not a call's, as an aggregate without an alias is named.
    pub fn referable(&self) -> bool {
        !self.approx && self.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Query {
    pub from: String,
    pub stages: Vec<Stage>,
}

impl Query {
    /// The tables it reads.
    pub fn tables(&self) -> Vec<String> {
        let joined = self.stages.iter().filter_map(|s| match s {
            Stage::Join { table, .. } => Some(table.clone()),
            _ => None,
        });
        std::iter::once(self.from.clone()).chain(joined).collect()
    }

    pub fn pipesql(&self) -> String {
        let mut out = format!("FROM {}", self.from);
        for stage in &self.stages {
            out = format!("{out} |> {}", stage_pipesql(stage));
        }
        out
    }
}

fn table_columns(tables: &[Table], table: &str) -> Option<Vec<Col>> {
    let table = tables.iter().find(|t| t.name == table)?;
    Some(table.columns.iter().map(|c| Col::new(&c.name, Ty::of(c.ty))).collect())
}

/// The scope after each stage of `query`, or `None` if a stage doesn't fit
/// the scope before it, as after shrinking dropped what it reads. The
/// expressions are well typed as made, and not checked.
pub fn scopes(tables: &[Table], query: &Query) -> Option<Vec<Vec<Col>>> {
    let mut scope = table_columns(tables, &query.from)?;
    let mut joined = vec![query.from.clone()];
    let mut out = vec![scope.clone()];
    let mut hidden = 0;
    let find = |scope: &[Col], name: &str| scope.iter().find(|c| c.name == name).cloned();
    for stage in &query.stages {
        // Columns kept, then those the stage adds.
        let mut next = match stage {
            Stage::Select(_) | Stage::Aggregate { .. } => Vec::new(),
            _ => scope.clone(),
        };
        match stage {
            Stage::Where(_) | Stage::Limit(..) => {}
            Stage::Extend(items) => {
                next.extend(items.iter().map(|(e, name)| Col::new(name, column_type(e))));
            }
            Stage::Select(items) => {
                for (e, name) in items {
                    next.push(match (e, name) {
                        (Expr::Col(c, _), alias) => {
                            let found = find(&scope, c)?;
                            Col {
                                name: alias.clone().unwrap_or_else(|| found.name.clone()),
                                ..found
                            }
                        }
                        (e, Some(alias)) => Col::new(alias, column_type(e)),
                        (_, None) => return None,
                    });
                }
            }
            Stage::Aggregate { aggregates, keys } => {
                for (e, name) in keys {
                    let ((_, Some(name)) | (Expr::Col(name, _), None)) = (e, name) else {
                        return None;
                    };
                    next.push(Col::new(name, column_type(e)));
                }
                for agg in aggregates {
                    let computed = !matches!(agg.argument, None | Some(Expr::Col(..)));
                    if computed && agg.name.is_none() {
                        return None;
                    }
                    let approx = agg.approx();
                    let scale = approx.then(|| {
                        hidden += 1;
                        format!("__scale{hidden}")
                    });
                    next.push(Col { name: agg.output_name(), ty: agg.ty(), approx, scale });
                }
                if aggregates.is_empty() {
                    return None;
                }
            }
            Stage::OrderBy(keys) => {
                if keys.is_empty() || !keys.iter().all(|(k, _)| find(&scope, k).is_some()) {
                    return None;
                }
            }
            Stage::Join { kind, table, on } => {
                if joined.contains(table) || (*kind == JoinKind::Cross) != on.is_none() {
                    return None;
                }
                joined.push(table.clone());
                next.extend(table_columns(tables, table)?);
            }
        }
        let repeated = (0..next.len()).any(|i| next[..i].iter().any(|c| c.name == next[i].name));
        if repeated || next.is_empty() {
            return None;
        }
        scope = next;
        out.push(scope.clone());
    }
    Some(out)
}

std::thread_local! {
    /// Whether DuckDB's SQL compares doubles as IEEE 754 does, NaN unequal
    /// and unordered, as pipitdb's expressions do until #675.
    pub static IEEE: Cell<bool> = const { Cell::new(false) };
    /// Whether DuckDB's SQL orders a NaN with its sign bit set below every
    /// number, and -0 below 0, in sorts and `min` and `max`, as pipitdb does
    /// until #712.
    pub static NEGATIVE_NAN: Cell<bool> = const { Cell::new(false) };
}

fn list(items: impl Iterator<Item = String>) -> String {
    items.collect::<Vec<_>>().join(", ")
}

pub fn pipesql(e: &Expr) -> String {
    print(e, false)
}

/// `e` where DuckDB needs a value: a condition as an integer.
fn duck_value(e: &Expr) -> String {
    if e.ty() == Ty::Bool { format!("CAST({} AS BIGINT)", print(e, true)) } else { print(e, true) }
}

/// `e` where DuckDB needs a condition: a number is true unless zero.
fn duck_condition(e: &Expr) -> String {
    if e.ty() == Ty::Bool { print(e, true) } else { format!("({} <> 0)", print(e, true)) }
}

/// `e` as DuckDB's value of `ty`, the type of the choice or column it's in.
fn cast_to(e: &Expr, ty: Ty) -> String {
    if e.ty().stored() == ty || (e.ty() == Ty::Str && e.typed().is_some()) {
        duck_value(e)
    } else {
        format!("CAST({} AS {})", duck_value(e), ty.duck())
    }
}

/// `e` as PipeSQL, or if `duck`, as DuckDB's SQL.
fn print(e: &Expr, duck: bool) -> String {
    let v = |e: &Expr| if duck { duck_value(e) } else { pipesql(e) };
    let c = |e: &Expr| if duck { duck_condition(e) } else { pipesql(e) };
    let choice = |a: &Expr| if duck { cast_to(a, e.ty()) } else { pipesql(a) };
    let string = |s: &[u8]| format!("'{}'", String::from_utf8_lossy(s).replace('\'', "''"));
    match e {
        Expr::Col(name, _) if duck => format!("\"{name}\""),
        Expr::Col(name, _) => name.clone(),
        Expr::Int(i) if duck => format!("CAST({i} AS BIGINT)"),
        Expr::Int(i) if *i < 0 => format!("({i})"),
        Expr::Int(i) => i.to_string(),
        Expr::Str(s) => string(s),
        Expr::Null(ty) if duck => format!("CAST(NULL AS {})", ty.duck()),
        Expr::Null(_) => "NULL".into(),
        Expr::Arith(Arith::Div, a, b) if duck && e.ty() == Ty::Double => {
            format!("fdiv({}, {})", v(a), v(b))
        }
        Expr::Arith(Arith::Div, a, b) if duck => format!("idiv({}, {})", v(a), v(b)),
        Expr::Arith(Arith::Mod, a, b) if duck => format!("imod({}, {})", v(a), v(b)),
        Expr::Arith(op, a, b) => {
            let op = ["+", "-", "*", "/", "%"][*op as usize];
            format!("({} {op} {})", v(a), v(b))
        }
        Expr::Cmp(op, a, b) => {
            let op = ["=", "<>", "<", "<=", ">", ">="][*op as usize];
            if duck && IEEE.get() && (a.ty() == Ty::Double || b.ty() == Ty::Double) {
                let ne = op == "<>";
                let (a, b) = (v(a), v(b));
                format!(
                    "(CASE WHEN {a} IS NULL OR {b} IS NULL THEN NULL \
                     WHEN isnan({a}) OR isnan({b}) THEN {ne} ELSE {a} {op} {b} END)"
                )
            } else {
                format!("({} {op} {})", v(a), v(b))
            }
        }
        Expr::And(a, b) => format!("({} AND {})", c(a), c(b)),
        Expr::Or(a, b) => format!("({} OR {})", c(a), c(b)),
        Expr::Not(a) => format!("(NOT {})", c(a)),
        Expr::IsNull(a, not) => format!("({} IS {}NULL)", v(a), if *not { "NOT " } else { "" }),
        Expr::In(a, items) => {
            let item = |e: &Expr| match e {
                Expr::Int(i) if !duck => i.to_string(),
                e => v(e),
            };
            format!("({} IN ({}))", v(a), list(items.iter().map(item)))
        }
        Expr::Like(a, pattern) => format!("({} LIKE {})", v(a), string(pattern)),
        Expr::Coalesce(args) => format!("coalesce({})", list(args.iter().map(choice))),
        Expr::Iif(w, a, b) if duck => {
            format!("CASE WHEN {} THEN {} ELSE {} END", c(w), choice(a), choice(b))
        }
        Expr::Iif(w, a, b) => format!("iif({}, {}, {})", c(w), choice(a), choice(b)),
        Expr::Length(a) if duck => format!("CAST(length({}) AS BIGINT)", v(a)),
        Expr::Length(a) => format!("length({})", v(a)),
    }
}

fn item(e: &Expr, alias: Option<&String>) -> String {
    match alias {
        Some(a) => format!("{} AS {a}", pipesql(e)),
        None => pipesql(e),
    }
}

fn stage_pipesql(stage: &Stage) -> String {
    match stage {
        Stage::Where(e) => format!("WHERE {}", pipesql(e)),
        Stage::Extend(items) => {
            format!("EXTEND {}", list(items.iter().map(|(e, a)| item(e, Some(a)))))
        }
        Stage::Select(items) => {
            format!("SELECT {}", list(items.iter().map(|(e, a)| item(e, a.as_ref()))))
        }
        Stage::Aggregate { aggregates, keys } => {
            let aggs = aggregates.iter().map(|a| {
                let call = a.call(&a.argument.as_ref().map(pipesql).unwrap_or_default(), false);
                a.name.as_ref().map_or_else(|| call.clone(), |n| format!("{call} AS {n}"))
            });
            let keys = if keys.is_empty() {
                String::new()
            } else {
                format!(" GROUP BY {}", list(keys.iter().map(|(e, a)| item(e, a.as_ref()))))
            };
            format!("AGGREGATE {}{keys}", list(aggs))
        }
        Stage::OrderBy(keys) => {
            let keys =
                keys.iter().map(|(k, desc)| if *desc { format!("{k} DESC") } else { k.clone() });
            format!("ORDER BY {}", list(keys))
        }
        Stage::Limit(n, None) => format!("LIMIT {n}"),
        Stage::Limit(n, Some(o)) => format!("LIMIT {n} OFFSET {o}"),
        Stage::Join { kind, table, on } => match (kind, on) {
            (JoinKind::Inner, Some(on)) => format!("JOIN {table} ON {}", pipesql(on)),
            (JoinKind::Left, Some(on)) => format!("LEFT JOIN {table} ON {}", pipesql(on)),
            _ => format!("CROSS JOIN {table}"),
        },
    }
}

/// DuckDB's SQL for a query, with what comparing its rows needs.
#[derive(Clone, Debug)]
pub struct Sql {
    /// The query.
    pub text: String,
    /// The columns pipitdb outputs.
    pub columns: Vec<Col>,
    /// For each output column, the position of its error bound in DuckDB's
    /// rows, after the output columns, if it's approximate.
    pub scales: Vec<Option<usize>>,
    /// Whether the query ends in a `LIMIT` with no `ORDER BY` before it,
    /// which DuckDB's SQL leaves out.
    pub unordered_limit: bool,
    /// The output position of each key of a final `ORDER BY`.
    pub order: Option<Vec<usize>>,
}

/// The key of an `ORDER BY`, as DuckDB's SQL orders it.
fn order_key(k: &str, desc: bool, double: bool) -> String {
    // pipitdb's order until #712: a NaN with its sign bit set below every
    // number, and -0 below 0.
    let low = format!("(isnan({k}) AND signbit({k}))");
    let zero = format!("({k} = 0 AND signbit({k}))");
    match (desc, double && NEGATIVE_NAN.get()) {
        (true, true) => format!("{k} IS NULL, {low}, {k} DESC NULLS LAST, {zero}"),
        (false, true) => format!("{k} IS NOT NULL, {low} DESC, {k} ASC NULLS FIRST, {zero} DESC"),
        (true, false) => format!("{k} DESC NULLS LAST"),
        (false, false) => format!("{k} ASC NULLS FIRST"),
    }
}

/// DuckDB's SQL for `query`, if its rows are defined.
pub fn sql(tables: &[Table], query: &Query) -> Option<Sql> {
    let scopes = scopes(tables, query)?;
    let mut rel = query.from.clone();
    // The error bounds of approximate columns, carried beside them.
    let mut hidden: Vec<String> = Vec::new();
    let stages = &query.stages;
    for (i, stage) in stages.iter().enumerate() {
        let (before, after) = (&scopes[i], &scopes[i + 1]);
        let next = stages.get(i + 1);
        rel = match stage {
            Stage::Where(e) => format!("SELECT * FROM {rel} WHERE {}", duck_condition(e)),
            Stage::Extend(items) => {
                let items =
                    items.iter().map(|(e, a)| format!("{} AS {a}", cast_to(e, column_type(e))));
                format!("SELECT *, {} FROM {rel}", list(items))
            }
            Stage::Select(items) => {
                hidden.retain(|h| after.iter().any(|c| c.scale.as_ref() == Some(h)));
                let items = items
                    .iter()
                    .zip(after)
                    .map(|((e, _), c)| format!("{} AS \"{}\"", cast_to(e, c.ty), c.name));
                format!("SELECT {} FROM {rel}", list(items.chain(hidden.iter().cloned())))
            }
            Stage::Aggregate { aggregates, keys } => {
                let mut inner = vec!["*".to_string()];
                let mut outer = Vec::new();
                let mut group = Vec::new();
                for ((e, _), c) in keys.iter().zip(after) {
                    inner.push(format!("{} AS __key_{}", cast_to(e, c.ty), c.name));
                    outer.push(format!("__key_{0} AS \"{0}\"", c.name));
                    group.push(format!("__key_{}", c.name));
                }
                hidden.clear();
                for (k, (agg, c)) in aggregates.iter().zip(&after[keys.len()..]).enumerate() {
                    if let Some(a) = &agg.argument {
                        inner.push(format!("{} AS __arg{k}", cast_to(a, column_type(a))));
                    }
                    let argument = format!("__arg{k}");
                    outer.push(format!("{} AS \"{}\"", agg.call(&argument, true), c.name));
                    if let Some(scale) = &c.scale {
                        let f = if agg.function == AggFn::Avg { "avg" } else { "sum" };
                        outer.push(format!("{f}(abs(CAST({argument} AS DOUBLE))) AS {scale}"));
                        hidden.push(scale.clone());
                    }
                }
                let group = if group.is_empty() {
                    String::new()
                } else {
                    format!(" GROUP BY {}", list(group.into_iter()))
                };
                format!(
                    "SELECT {} FROM (SELECT {} FROM {rel}){group}",
                    list(outer.into_iter()),
                    list(inner.into_iter())
                )
            }
            Stage::OrderBy(keys) => {
                // Ties at a cut would make which rows are kept undefined.
                let total = before.iter().all(|c| keys.iter().any(|(k, _)| *k == c.name));
                if matches!(next, Some(Stage::Limit(..))) && !total {
                    return None;
                }
                let double = |k: &str| before.iter().any(|c| c.name == k && c.ty == Ty::Double);
                let keys = keys.iter().map(|(k, desc)| order_key(k, *desc, double(k)));
                let limit = match next {
                    Some(Stage::Limit(n, o)) => format!(" LIMIT {n} OFFSET {}", o.unwrap_or(0)),
                    _ => String::new(),
                };
                format!("SELECT * FROM {rel} ORDER BY {}{limit}", list(keys))
            }
            Stage::Limit(..) if i > 0 && matches!(stages[i - 1], Stage::OrderBy(_)) => rel,
            Stage::Limit(..) if next.is_none() => rel,
            // Which rows it keeps isn't defined, so a query can't go on.
            Stage::Limit(..) => return None,
            Stage::Join { kind, table, on } => match (kind, on) {
                (JoinKind::Inner, Some(on)) => {
                    format!("SELECT * FROM {rel} JOIN {table} ON {}", duck_condition(on))
                }
                (JoinKind::Left, Some(on)) => {
                    format!("SELECT * FROM {rel} LEFT JOIN {table} ON {}", duck_condition(on))
                }
                _ => format!("SELECT * FROM {rel} CROSS JOIN {table}"),
            },
        };
        if rel.starts_with("SELECT") {
            rel = format!("({rel})");
        }
    }
    let last = scopes.last()?;
    let mut columns: Vec<String> = last.iter().map(|c| format!("\"{}\"", c.name)).collect();
    let mut scales = Vec::new();
    for c in last {
        scales.push(c.scale.as_ref().filter(|s| hidden.contains(s)).map(|s| {
            columns.push(s.clone());
            columns.len() - 1
        }));
    }
    let (ordered, unordered_limit) = match stages.as_slice() {
        [.., Stage::OrderBy(keys), Stage::Limit(..)] | [.., Stage::OrderBy(keys)] => {
            (Some(keys), false)
        }
        [.., Stage::Limit(..)] => (None, true),
        _ => (None, false),
    };
    let at = |k: &String| last.iter().position(|c| &c.name == k);
    let order = ordered.map(|keys| keys.iter().filter_map(|(k, _)| at(k)).collect());
    let text = format!("SELECT {} FROM {rel}", list(columns.into_iter()));
    Some(Sql { text, columns: last.clone(), scales, unordered_limit, order })
}
