//! Built-in window functions: `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`, and
//! `LEAD`.

use pipit_kernel::batch::{ColumnView, DataType, EvalContext};
use pipit_kernel::function::{
    DynWindowFunction, GatheredRow, WindowArgs, WindowFunction, WindowInfo, WindowPartitions,
};
use pipit_kernel::memory::{AllocError, Env};
use pipit_kernel::query::Extension;
use pipit_kernel::{Error, at, failed};
use pipit_syntax::ast::Node;
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::{Error as CompileError, ErrorCode};
use pipit_syntax::expression::is_null;
use pipit_syntax::registry::{CompiledWindow, WindowRule};

/// The built-in window functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`,
/// `LEAD`).
pub const WINDOW_FUNCTIONS: &[WindowRule] = &[
    WindowRule { name: "row_number", compile: |c, n, _| compile_rank(c, n, RowNumber::new()) },
    WindowRule { name: "rank", compile: |c, n, _| compile_rank(c, n, Rank::new()) },
    WindowRule { name: "dense_rank", compile: |c, n, _| compile_rank(c, n, DenseRank::new()) },
    WindowRule { name: "lag", compile: |c, n, ext| compile_shift(c, n, ext, false) },
    WindowRule { name: "lead", compile: |c, n, ext| compile_shift(c, n, ext, true) },
];

fn compile_rank(
    compiler: &mut Compiler<'_, '_>,
    call: Node,
    func: BuiltinWindow,
) -> Result<CompiledWindow, CompileError> {
    if call.child_count() != 1 {
        return Err(CompileError::new(ErrorCode::ArgumentCount, compiler.span(call)));
    }
    Ok((DynWindowFunction::new(compiler.env(), func)?, [None; 2], None))
}

fn compile_shift(
    compiler: &mut Compiler<'_, '_>,
    call: Node,
    pre_ext: &mut Extension,
    lead: bool,
) -> Result<CompiledWindow, CompileError> {
    let argc = call.child_count() - 1;
    if !(1..=3).contains(&argc) {
        return Err(CompileError::new(ErrorCode::ArgumentCount, compiler.span(call)));
    }
    let val_col = compiler.compile_column(compiler.child(call, 1), pre_ext)?;
    let val_type = compiler.builder.column_type(val_col);
    let offset_expr =
        if argc >= 2 { Some(compiler.compile_count_expr(compiler.child(call, 2))?) } else { None };
    let mut default_col = None;
    if argc == 3 {
        let def_node = compiler.child(call, 3);
        if !is_null(compiler, def_node) {
            let def_col = compiler.compile_column(def_node, pre_ext)?;
            if compiler.builder.column_type(def_col) != val_type {
                return Err(CompileError::new(ErrorCode::ArgumentType, compiler.span(def_node)));
            }
            default_col = Some(def_col);
        }
    }
    let shift = if lead { Lead::new(val_type) } else { Lag::new(val_type) };
    Ok((DynWindowFunction::new(compiler.env(), shift)?, [Some(val_col), default_col], offset_expr))
}

#[derive(Clone, Copy)]
enum WindowKind {
    RowNumber,
    Rank,
    DenseRank,
    Shift { data_type: DataType, lead: bool },
}

/// Shared implementation of `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`, and `LEAD`.
#[derive(Clone, Copy)]
pub struct BuiltinWindow(WindowKind);

pub struct RowNumber;
impl RowNumber {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "built-in windows share `BuiltinWindow`")]
    pub const fn new() -> BuiltinWindow {
        BuiltinWindow(WindowKind::RowNumber)
    }
}

pub struct Rank;
impl Rank {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "built-in windows share `BuiltinWindow`")]
    pub const fn new() -> BuiltinWindow {
        BuiltinWindow(WindowKind::Rank)
    }
}

pub struct DenseRank;
impl DenseRank {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "built-in windows share `BuiltinWindow`")]
    pub const fn new() -> BuiltinWindow {
        BuiltinWindow(WindowKind::DenseRank)
    }
}

pub struct Lag;
impl Lag {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "built-in windows share `BuiltinWindow`")]
    pub fn new(data_type: DataType) -> BuiltinWindow {
        BuiltinWindow(WindowKind::Shift { data_type, lead: false })
    }
}

pub struct Lead;
impl Lead {
    #[must_use]
    #[expect(clippy::new_ret_no_self, reason = "built-in windows share `BuiltinWindow`")]
    pub fn new(data_type: DataType) -> BuiltinWindow {
        BuiltinWindow(WindowKind::Shift { data_type, lead: true })
    }
}

impl WindowFunction for BuiltinWindow {
    type State = ();

    fn info(&self) -> WindowInfo {
        match self.0 {
            WindowKind::RowNumber => {
                WindowInfo { output: DataType::Int64, nullable: false, needs_ties: false }
            }
            WindowKind::Rank | WindowKind::DenseRank => {
                WindowInfo { output: DataType::Int64, nullable: false, needs_ties: true }
            }
            WindowKind::Shift { data_type, .. } => {
                WindowInfo { output: data_type, nullable: true, needs_ties: false }
            }
        }
    }

    fn open(&self, _: &Env) -> Result<(), AllocError> {
        Ok(())
    }

    fn emit(
        &self,
        context: &mut EvalContext,
        (): &mut (),
        partitions: &mut WindowPartitions<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error> {
        if let WindowKind::Shift { lead, .. } = self.0 {
            let Some(input) = args.input(0) else { failed!() };
            let default = args.input(1);
            let step = args.offset().unwrap_or(1);
            let (first, bounds) = (partitions.first(), partitions.bounds());
            let fallback = (step != u64::MAX).then_some(default).flatten();
            return partitions.gather_column(context, input, fallback, &|i| {
                let row = first + i;
                let &(start, end) = at!(bounds, i as usize);
                let target = if lead {
                    u64::from(row).checked_add(step).filter(|&t| t < u64::from(end))
                } else {
                    u64::from(row).checked_sub(step).filter(|&t| t >= u64::from(start))
                };
                if let Some(t) = target {
                    #[expect(clippy::cast_possible_truncation, reason = "below `total: u32`")]
                    GatheredRow::Primary(t as u32)
                } else if fallback.is_some() {
                    GatheredRow::Fallback(row)
                } else {
                    GatheredRow::Null
                }
            });
        }
        let (first, bounds, ties) = (partitions.first(), partitions.bounds(), partitions.ties());
        let mut out = context.values::<i64>(bounds.len())?;
        let tie = |row: u32| *at!(ties, row as usize);
        match self.0 {
            WindowKind::RowNumber => {
                out.extend(
                    (first..).zip(bounds).map(|(row, &(start, _))| i64::from(row - start) + 1),
                );
            }
            WindowKind::Rank => {
                // The first row of the peer group so far.
                #[expect(clippy::cast_possible_truncation, reason = "rows are `u32`s")]
                let mut peers = ties.partition_point(|&other| other < tie(first)) as u32;
                out.extend((first..).zip(bounds).map(|(row, &(start, _))| {
                    if tie(row) != tie(peers) {
                        peers = row;
                    }
                    i64::from(peers - start) + 1
                }));
            }
            WindowKind::DenseRank => {
                let rank =
                    |(row, &(start, _)): (u32, &(u32, u32))| i64::from(tie(row) - tie(start)) + 1;
                out.extend((first..).zip(bounds).map(rank));
            }
            WindowKind::Shift { .. } => failed!(),
        }
        Ok(ColumnView::new(context, DataType::Int64, out.finish(), None)?)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::string::String;
    use std::vec::Vec;

    use pipit_kernel::batch::{ColumnView, DataType, EvalContext};
    use pipit_kernel::query::Session;
    use pipit_kernel::table::{Catalog, DynScannable, Table};
    use pipit_pipesql::stages::RELATIONAL;
    use pipit_syntax::compile::compile;
    use pipit_syntax::registry::Registry;

    use crate::{AGGREGATE_FUNCTIONS, WINDOW_FUNCTIONS};

    static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[RELATIONAL]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL])
        .with_aggregates(&[AGGREGATE_FUNCTIONS])
        .with_windows(&[WINDOW_FUNCTIONS]);

    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    #[test]
    fn ranks_shifts_and_running_aggregates() {
        let env = pipit_testing::env();
        let ctx = &mut EvalContext::new(env);
        let o = ColumnView::from_int64s(ctx, [Some(10), Some(10), Some(20)].into_iter()).unwrap();
        let v = ColumnView::from_int64s(ctx, [Some(1), Some(2), Some(3)].into_iter()).unwrap();
        let table =
            Table::new(env, &[("o", DataType::Int64), ("v", DataType::Int64)], &[&[o, v]]).unwrap();
        let catalog = Tables(DynScannable::new(env, table).unwrap());
        let mut session = Session::new(env);
        let query = "FROM t |> EXTEND \
            ROW_NUMBER() OVER (ORDER BY o) AS rn, \
            RANK() OVER (ORDER BY o) AS r, \
            DENSE_RANK() OVER (ORDER BY o) AS dr, \
            LAG(v, 1, 0) OVER (ORDER BY o, v) AS prev, \
            LEAD(v) OVER (ORDER BY o, v) AS nxt, \
            SUM(v) OVER (ORDER BY o) AS rsum \
            |> ORDER BY o, v |> SELECT rn, r, dr, prev, nxt, rsum";
        let plan = compile(env, &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(plan).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = rows.next().unwrap() {
            for i in 0..batch.selection().len() {
                let row = batch.selection().kept().row(i);
                let mut r = Vec::new();
                for col_info in prepared.columns() {
                    let col = batch.column(col_info.position);
                    r.push(if col.is_null(row) {
                        String::from("null")
                    } else {
                        std::format!("{}", col.int64s()[row as usize])
                    });
                }
                out.push(r);
            }
        }
        assert_eq!(
            out,
            [
                ["1", "1", "1", "0", "2", "3"],
                ["2", "1", "1", "1", "3", "3"],
                ["3", "3", "2", "2", "null", "6"],
            ]
        );
    }
}
