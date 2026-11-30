//! Math functions in expressions, under each name `DuckDB`, Postgres,
//! `BigQuery` and SQLite give them, and as they do, or as most do where they
//! differ. An embedder registers them as the set `MATH_FUNCTIONS`.
//!
//! Doubles' functions are IEEE 754's, as `DuckDB`'s: `ln(0)` is -inf and
//! `sqrt(-1)` NaN, where Postgres and `BigQuery` fail and SQLite gives null.
//!
//! Those of doubles take integers as doubles. `abs`, `sign`, `greatest` and
//! `least` are built of `CASE`, so they keep their arguments' type.

#![no_std]

mod float;

use pipit_kernel::column::{ColumnView, DataType};
use pipit_kernel::context::Context;
use pipit_kernel::error::Error;
use pipit_kernel::function::validity_of;
use pipit_kernel::function::{DynFunction, Function};
use pipit_kernel::query::{Binary, Unary, Value};
use pipit_pipesql::ast::Node;
use pipit_pipesql::compile::Compiler;
use pipit_pipesql::error::Error as CompileError;
use pipit_pipesql::expression::{Bind, call_bound, compile_arguments};
use pipit_pipesql::registry::FunctionRule;

/// A function of one double, `$f`, called `$name`.
macro_rules! unary {
    ($name:literal, $f:path) => {
        FunctionRule {
            name: $name,
            compile: |compiler, node, depth| {
                let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Map($f))?);
                call_bound(compiler, (node, depth), DOUBLE, bind)
            },
        }
    };
}

/// A function of two doubles, `$f`, called `$name`.
macro_rules! binary {
    ($name:literal, $f:path) => {
        FunctionRule {
            name: $name,
            compile: |compiler, node, depth| {
                let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Zip($f))?);
                call_bound(compiler, (node, depth), DOUBLES, bind)
            },
        }
    };
}

pub const MATH_FUNCTIONS: &[FunctionRule] = &[
    FunctionRule { name: "abs", compile: abs },
    FunctionRule { name: "sign", compile: sign },
    unary!("floor", float::floor),
    unary!("ceil", float::ceil),
    unary!("ceiling", float::ceil),
    // `round(x)` or `round(x, digits)`, and `trunc` likewise.
    FunctionRule {
        name: "round",
        compile: |compiler, node, depth| {
            if node.child_count() == 2 {
                let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Map(float::round))?);
                return call_bound(compiler, (node, depth), DOUBLE, bind);
            }
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Zip(float::round_to))?);
            call_bound(compiler, (node, depth), DOUBLES, bind)
        },
    },
    FunctionRule {
        name: "trunc",
        compile: |compiler, node, depth| {
            if node.child_count() == 2 {
                let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Map(float::trunc))?);
                return call_bound(compiler, (node, depth), DOUBLE, bind);
            }
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Zip(float::trunc_to))?);
            call_bound(compiler, (node, depth), DOUBLES, bind)
        },
    },
    unary!("sqrt", float::sqrt),
    unary!("exp", float::exp),
    unary!("ln", float::ln),
    unary!("log10", float::log10),
    unary!("log2", float::log2),
    // `log(x)` is `log10(x)`, and `log(b, x)` x's log to base b, as all but
    // `BigQuery`'s, whose base comes second and default is e.
    FunctionRule {
        name: "log",
        compile: |compiler, node, depth| {
            if node.child_count() == 2 {
                let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Map(float::log10))?);
                return call_bound(compiler, (node, depth), DOUBLE, bind);
            }
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Zip(log))?);
            call_bound(compiler, (node, depth), DOUBLES, bind)
        },
    },
    binary!("pow", float::pow),
    binary!("power", float::pow),
    FunctionRule { name: "greatest", compile: |c, node, depth| extreme(c, (node, depth), true) },
    FunctionRule { name: "least", compile: |c, node, depth| extreme(c, (node, depth), false) },
];

/// A double, and a double result.
const DOUBLE: (&[DataType], DataType) = (&[DataType::Float64], DataType::Float64);

/// Two doubles, and a double result.
const DOUBLES: (&[DataType], DataType) = (&[DataType::Float64; 2], DataType::Float64);

fn log(base: f64, x: f64) -> f64 {
    float::ln(x) / float::ln(base)
}

/// A function of a double, at each row: called through a pointer, so that
/// each function doesn't have a loop of its own.
struct Map(fn(f64) -> f64);

impl Function for Map {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let &[x] = arguments else { pipit_kernel::failed!() };
        let validity = validity_of(context, arguments)?;
        let mut values = context.values_buffer(x.row_count() as usize * 8)?;
        for (o, &x) in values.as_mut_slice::<f64>().iter_mut().zip(x.float64s()) {
            *o = (self.0)(x);
        }
        Ok(ColumnView::new(context, DataType::Float64, values, validity)?)
    }
}

/// A function of two doubles, at each row, as `Map`'s.
struct Zip(fn(f64, f64) -> f64);

impl Function for Zip {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let &[x, y] = arguments else { pipit_kernel::failed!() };
        let validity = validity_of(context, arguments)?;
        let mut values = context.values_buffer(x.row_count() as usize * 8)?;
        let xy = x.float64s().iter().zip(y.float64s());
        for (o, (&x, &y)) in values.as_mut_slice::<f64>().iter_mut().zip(xy) {
            *o = (self.0)(x, y);
        }
        Ok(ColumnView::new(context, DataType::Float64, values, validity)?)
    }
}

/// `abs(x)`: `CASE WHEN x < 0 THEN x * -1 ELSE x END`, which, as the
/// others', overflows at the smallest integer.
fn abs(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, CompileError> {
    let x = only_argument(compiler, node, depth)?;
    let builder = &mut compiler.builder;
    let zero = builder.int(0)?;
    let negative = builder.binary(Binary::Less, x, zero)?;
    let minus_one = builder.int(-1)?;
    let negated = builder.binary(Binary::Multiply, x, minus_one)?;
    Ok(builder.case(&[(Some(negative), negated)], x)?)
}

/// `sign(x)`: -1, 0 or 1, or null where `x` is null or NaN.
fn sign(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, CompileError> {
    let x = only_argument(compiler, node, depth)?;
    let builder = &mut compiler.builder;
    let (zero, one, minus_one) = (builder.int(0)?, builder.int(1)?, builder.int(-1)?);
    let positive = builder.binary(Binary::Greater, x, zero)?;
    let negative = builder.binary(Binary::Less, x, zero)?;
    let equal = builder.binary(Binary::Equal, x, zero)?;
    let null = builder.null()?;
    let branches = [(Some(positive), one), (Some(negative), minus_one), (Some(equal), zero)];
    Ok(builder.case(&branches, null)?)
}

/// The one argument of the call `node`, `depth` deep.
fn only_argument(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let values = compile_arguments(compiler, (node, depth), 1, 1)?;
    Ok(*pipit_kernel::at!(values, 0))
}

/// `greatest(a, …)`, or `least` if not `greatest`: its arguments' greatest,
/// or least, ignoring nulls, as Postgres's.
fn extreme(
    compiler: &mut Compiler<'_, '_>,
    (node, depth): (Node, usize),
    greatest: bool,
) -> Result<Value, CompileError> {
    let values = compile_arguments(compiler, (node, depth), 1, u32::MAX)?;
    let Some((&first, rest)) = values.split_first() else { pipit_kernel::failed!() };
    let beats = if greatest { Binary::Greater } else { Binary::Less };
    let mut extreme = first;
    for &x in rest {
        let builder = &mut compiler.builder;
        let missing = builder.unary(Unary::IsNull, extreme)?;
        let better = builder.binary(beats, x, extreme)?;
        extreme = builder.case(&[(Some(missing), x), (Some(better), x)], extreme)?;
    }
    Ok(extreme)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::String;
    use std::vec::Vec;

    use pipit_kernel::scannable::{Catalog, DynScannable};
    use pipit_kernel::session::Session;
    use pipit_kernel::table::Table;
    use pipit_pipesql::compile::compile;
    use pipit_pipesql::registry::Registry;
    use pipit_pipesql::stages::RELATIONAL;

    use super::*;
    use pipit_testing::ExpectReady;

    static REGISTRY: Registry = Registry::new(&[RELATIONAL]).with_functions(&[MATH_FUNCTIONS]);

    /// Table `t`, whose `i` is integers, `x` doubles, and `n` nulls.
    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    fn catalog() -> Tables {
        let context = &mut Context::new(pipit_testing::env(), None);
        let i = ColumnView::from_int64s(context, [-7, 0, 1000].map(Some).into_iter()).unwrap();
        let mut doubles = context.values_buffer(3 * 8).unwrap();
        doubles.as_mut_slice::<f64>().copy_from_slice(&[-2.5, 0.5, 1000.0]);
        let x = ColumnView::new(context, DataType::Float64, doubles, None).unwrap();
        let n = ColumnView::from_int64s(context, [None; 3].into_iter()).unwrap();
        let columns = &[("i", DataType::Int64), ("x", DataType::Float64), ("n", DataType::Int64)];
        let table = Table::new(pipit_testing::env(), columns, &[&[i, x, n]]).unwrap();
        Tables(DynScannable::new(pipit_testing::env(), table).unwrap())
    }

    /// The values of `query`'s one column, as text, a null as "null".
    fn values(query: &str) -> Vec<String> {
        let catalog = catalog();
        let mut session = Session::new(pipit_testing::env());
        let query = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(query).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = rows.poll_next().expect_ready().unwrap() {
            let column = batch.column(prepared.columns()[0].position);
            for i in 0..batch.selection().len() {
                let row = batch.selection().kept().row(i);
                out.push(match column.data_type() {
                    _ if column.is_null(row) => String::from("null"),
                    DataType::Int64 => std::format!("{}", column.int64s()[row as usize]),
                    DataType::Float64 => std::format!("{:?}", column.float64s()[row as usize]),
                    DataType::String => String::from("string"),
                });
            }
        }
        out
    }

    fn select(expression: &str) -> Vec<String> {
        values(&std::format!("FROM t |> SELECT {expression} AS y"))
    }

    #[test]
    fn computes_doubles() {
        assert_eq!(select("floor(x)"), ["-3.0", "0.0", "1000.0"]);
        assert_eq!(select("ceil(x)"), ["-2.0", "1.0", "1000.0"]);
        assert_eq!(select("round(x)"), ["-3.0", "1.0", "1000.0"]);
        assert_eq!(select("round(x / 3, 2)"), ["-0.83", "0.17", "333.33"]);
        assert_eq!(select("round(i + 1234.5, -2)"), ["1200.0", "1200.0", "2200.0"]);
        assert_eq!(select("trunc(x / 3, 1)"), ["-0.8", "0.1", "333.3"]);
        assert_eq!(select("trunc(i * 11.0, -1)"), ["-70.0", "0.0", "11000.0"]);
        assert_eq!(select("log10(x)")[2], "3.0");
        assert_eq!(select("log(2, i)")[2], select("ln(i) / ln(2)")[2]);
        assert_eq!(select("pow(i, 2)"), ["49.0", "0.0", "1000000.0"]);
        assert_eq!(select("sqrt(i)")[2], "31.622776601683793");
        assert_eq!(select("floor(n)"), ["null"; 3]);
    }

    #[test]
    fn keeps_types() {
        assert_eq!(select("abs(i)"), ["7", "0", "1000"]);
        assert_eq!(select("abs(x)"), ["2.5", "0.5", "1000.0"]);
        assert_eq!(select("sign(x)"), ["-1", "1", "1"]);
        assert_eq!(select("sign(n)"), ["null"; 3]);
        assert_eq!(select("greatest(i, 1)"), ["1", "1", "1000"]);
        assert_eq!(select("least(i, x, n)"), ["-7.0", "0.0", "1000.0"]);
        assert_eq!(select("greatest(n, n)"), ["null"; 3]);
    }
}
