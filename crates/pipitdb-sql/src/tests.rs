extern crate std;

use std::vec::Vec;

use pipit_kernel::batch::EvalContext;
use pipit_kernel::batch::Kept;
use pipit_kernel::batch::{ColumnView, DataType};
use pipit_kernel::memory::Buffer;
use pipit_kernel::query::Session;
use pipit_kernel::table::Table;
use pipit_kernel::table::{Catalog, DynScannable};
use pipit_pipesql::PipeSql;
use pipit_pipesql::stages::{AGGREGATION, JOINS, RELATIONAL};
use pipit_syntax::compile::compile;
use pipit_syntax::error::ErrorCode;
use pipit_syntax::registry::CHOICES;
use pipit_syntax::registry::Registry;

use crate::SQL;

static PIPESQL: PipeSql = PipeSql::new(&[RELATIONAL, AGGREGATION, JOINS]);

/// Registry with both PipeSQL and SQL frontends, testing standalone SQL and
/// query-boundary SQL <-> PipeSQL composability.
static REGISTRY: Registry = Registry::new(&[&PIPESQL, &SQL])
    .with_functions(&[CHOICES])
    .with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
    .with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

/// SQL-only registry (no PipeSQL frontend at all).
static SQL_ONLY: Registry = Registry::new(&[&SQL])
    .with_functions(&[CHOICES])
    .with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
    .with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

struct Tables {
    t: DynScannable<'static>,
    u: DynScannable<'static>,
    n: DynScannable<'static>,
}

impl Catalog for Tables {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        match name {
            "t" => Some(&self.t),
            "u" => Some(&self.u),
            "n" => Some(&self.n),
            _ => None,
        }
    }
}

fn int_col(values: &[i64]) -> ColumnView {
    let mut buf = Buffer::allocate(pipit_testing::env(), values.len() * 8).unwrap();
    buf.as_mut_slice::<i64>().copy_from_slice(values);
    ColumnView::new(&mut EvalContext::new(pipit_testing::env()), DataType::Int64, buf, None)
        .unwrap()
}

fn nullable_int_col(values: &[Option<i64>]) -> ColumnView {
    let mut buf = Buffer::allocate(pipit_testing::env(), values.len() * 8).unwrap();
    let mut valid =
        Buffer::allocate(pipit_testing::env(), values.len().div_ceil(8).max(8)).unwrap();
    valid.as_mut_slice::<u8>().fill(0);
    for (i, v) in values.iter().enumerate() {
        if let Some(x) = v {
            buf.as_mut_slice::<i64>()[i] = *x;
            valid.as_mut_slice::<u8>()[i / 8] |= 1 << (i % 8);
        } else {
            buf.as_mut_slice::<i64>()[i] = 0;
        }
    }
    ColumnView::new(&mut EvalContext::new(pipit_testing::env()), DataType::Int64, buf, Some(valid))
        .unwrap()
}

fn str_col(values: &[&[u8]]) -> ColumnView {
    ColumnView::from_strings(&mut EvalContext::new(pipit_testing::env()), values.len(), |i| {
        Some(values[i])
    })
    .unwrap()
}

fn catalog() -> Tables {
    let env = pipit_testing::env();
    // `t`: (k, v, s) = (1, 10, "a"), (1, 20, "b"), (2, 30, "a"), (3, 40, "c")
    let t_cols =
        [int_col(&[1, 1, 2, 3]), int_col(&[10, 20, 30, 40]), str_col(&[b"a", b"b", b"a", b"c"])];
    let t_schema = [("k", DataType::Int64), ("v", DataType::Int64), ("s", DataType::String)];
    let t = Table::new(env, &t_schema, &[&t_cols]).unwrap();

    // `u`: (k, w) = (1, 100), (2, 200), (4, 400)
    let u_cols = [int_col(&[1, 2, 4]), int_col(&[100, 200, 400])];
    let u_schema = [("k", DataType::Int64), ("w", DataType::Int64)];
    let u = Table::new(env, &u_schema, &[&u_cols]).unwrap();

    // `n`: (k, x) = (1, Some(5)), (2, None), (3, Some(15))
    let n_cols = [int_col(&[1, 2, 3]), nullable_int_col(&[Some(5), None, Some(15)])];
    let n_schema = [("k", DataType::Int64), ("x", DataType::Int64)];
    let n = Table::new(env, &n_schema, &[&n_cols]).unwrap();

    Tables {
        t: DynScannable::new(env, t).unwrap(),
        u: DynScannable::new(env, u).unwrap(),
        n: DynScannable::new(env, n).unwrap(),
    }
}

fn run_with(registry: &Registry, sql: &str) -> Vec<(Vec<u8>, Vec<Option<f64>>)> {
    let env = pipit_testing::env();
    let cat = catalog();
    let query = compile(env, registry, &cat, sql.as_bytes()).expect(sql);
    let mut session = Session::new(env);
    let prepared = session.prepare(query).unwrap();
    let mut result: Vec<(Vec<u8>, Vec<Option<f64>>)> = prepared
        .columns()
        .iter()
        .map(|&c| (prepared.name(c).as_bytes().to_vec(), Vec::new()))
        .collect();
    let mut rows = prepared.run(&mut session).unwrap();
    while let Some(batch) = rows.next().unwrap() {
        let kept_rows: Vec<usize> = match batch.selection().kept() {
            Kept::Prefix => (0..batch.selection().len() as usize).collect(),
            Kept::None => Vec::new(),
            Kept::Select(indices) => indices.iter().map(|&r| usize::from(r)).collect(),
        };
        for (&c, (_, values)) in prepared.columns().iter().zip(&mut result) {
            let col = batch.column(c.position);
            for &row in &kept_rows {
                values.push(read_num(col, row));
            }
        }
    }
    result
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small test values"
)]
fn read_num(col: &ColumnView, row: usize) -> Option<f64> {
    if col.is_null(row as u32) {
        return None;
    }
    match col.data_type() {
        DataType::Int64 => Some(col.int64s()[row] as f64),
        DataType::Float64 => Some(col.float64s()[row]),
        DataType::String => Some(col.string_values().get(row).len() as f64),
    }
}

fn col0(sql: &str) -> Vec<Option<f64>> {
    run_with(&REGISTRY, sql)[0].1.clone()
}

#[expect(clippy::cast_precision_loss, reason = "small test values")]
fn nums(values: &[i64]) -> Vec<Option<f64>> {
    values.iter().map(|&v| Some(v as f64)).collect()
}

fn err(sql: &str) -> ErrorCode {
    let cat = catalog();
    compile(pipit_testing::env(), &REGISTRY, &cat, sql.as_bytes()).err().unwrap().code
}

#[test]
fn select_where_order_limit_and_aliases() {
    assert_eq!(col0("SELECT v FROM t WHERE k = 1 ORDER BY v DESC"), nums(&[20, 10]));
    // SQL-only registry (no PipeSQL stages) works standalone.
    assert_eq!(run_with(&SQL_ONLY, "SELECT v FROM t WHERE k > 1 ORDER BY v")[0].1, nums(&[30, 40]));
    // Implicit aliases without AS (both table and column).
    assert_eq!(col0("SELECT a.v + 1 x FROM t a ORDER BY x DESC LIMIT 2 OFFSET 1"), nums(&[31, 21]));
    // ORDER BY pre-projection column not in SELECT list.
    assert_eq!(col0("SELECT k FROM t ORDER BY v DESC LIMIT 2"), nums(&[3, 2]));
    // ORDER BY 1-based ordinal and NULLS FIRST/LAST.
    assert_eq!(col0("SELECT k, x FROM n ORDER BY 2 ASC NULLS LAST"), nums(&[1, 3, 2]));
    assert_eq!(col0("SELECT k, x FROM n ORDER BY x ASC NULLS FIRST"), nums(&[2, 1, 3]));
    // Trailing semicolon and block comments.
    assert_eq!(col0("/* comment */ SELECT k FROM t LIMIT 2;"), nums(&[1, 1]));
}

#[test]
fn select_star_qualified_star_and_distinct() {
    let cols = run_with(&REGISTRY, "SELECT * FROM u ORDER BY k");
    let names: Vec<&[u8]> = cols.iter().map(|(n, _)| n.as_slice()).collect();
    assert_eq!(names, [&b"k"[..], b"w"]);
    assert_eq!(cols[1].1, nums(&[100, 200, 400]));

    let qstar = run_with(&REGISTRY, "SELECT u.* FROM t JOIN u ON t.k = u.k ORDER BY t.v");
    let qnames: Vec<&[u8]> = qstar.iter().map(|(n, _)| n.as_slice()).collect();
    assert_eq!(qnames, [&b"k"[..], b"w"]);
    assert_eq!(qstar[1].1, nums(&[100, 100, 200]));

    assert_eq!(col0("SELECT DISTINCT k FROM t ORDER BY k"), nums(&[1, 2, 3]));
}

#[test]
fn joins_inner_left_right_cross_using() {
    // INNER JOIN ON
    assert_eq!(
        col0("SELECT t.v + u.w FROM t INNER JOIN u ON t.k = u.k ORDER BY t.v"),
        nums(&[110, 120, 230])
    );
    // LEFT OUTER JOIN ON
    let left =
        run_with(&REGISTRY, "SELECT t.k, u.w FROM t LEFT OUTER JOIN u ON t.k = u.k ORDER BY t.v");
    assert_eq!(left[1].1, [Some(100.0), Some(100.0), Some(200.0), None]);
    // RIGHT OUTER JOIN ON preserves right-side unmatched rows and column order
    let right = run_with(
        &REGISTRY,
        "SELECT t.v, u.w FROM t RIGHT OUTER JOIN u ON t.k = u.k ORDER BY u.w, t.v",
    );
    assert_eq!(right[0].1, [Some(10.0), Some(20.0), Some(30.0), None]);
    assert_eq!(right[1].1, [Some(100.0), Some(100.0), Some(200.0), Some(400.0)]);
    // RIGHT JOIN USING takes the preserved right key column
    let rusing = run_with(&REGISTRY, "SELECT k, v, w FROM t RIGHT JOIN u USING (k) ORDER BY k, v");
    assert_eq!(rusing[0].1, nums(&[1, 1, 2, 4]));
    assert_eq!(rusing[1].1, [Some(10.0), Some(20.0), Some(30.0), None]);
    // Comma join + CROSS JOIN
    assert_eq!(col0("SELECT count(*) FROM t, u"), nums(&[12]));
    assert_eq!(col0("SELECT count(*) FROM t CROSS JOIN u"), nums(&[12]));
}

#[test]
fn joins_semi_and_anti() {
    // SEMI / LEFT SEMI: only left columns, no row duplication when build has duplicates.
    let semi = run_with(&REGISTRY, "SELECT * FROM u SEMI JOIN t ON u.k = t.k ORDER BY k");
    assert_eq!(semi.len(), 2);
    assert_eq!(semi[0].0, b"k");
    assert_eq!(semi[1].0, b"w");
    assert_eq!(semi[0].1, nums(&[1, 2]));
    assert_eq!(semi[1].1, nums(&[100, 200]));
    assert_eq!(col0("SELECT v FROM t LEFT SEMI JOIN u USING (k) ORDER BY v"), nums(&[10, 20, 30]));

    // ANTI / LEFT ANTI: unmatched left rows only.
    assert_eq!(col0("SELECT k FROM u ANTI JOIN t ON u.k = t.k"), nums(&[4]));
    assert_eq!(col0("SELECT v FROM t LEFT ANTI JOIN u USING (k)"), nums(&[40]));

    // Compound and non-equi ON predicates.
    assert_eq!(
        col0("SELECT v FROM t SEMI JOIN u ON t.k = u.k AND t.v * 10 > u.w ORDER BY v"),
        nums(&[20, 30])
    );
    assert_eq!(
        col0("SELECT v FROM t ANTI JOIN u ON t.k = u.k AND t.v * 10 > u.w ORDER BY v"),
        nums(&[10, 40])
    );
    assert_eq!(col0("SELECT k FROM u SEMI JOIN t ON u.w < t.v * 10 ORDER BY k"), nums(&[1, 2]));
    assert_eq!(col0("SELECT k FROM u ANTI JOIN t ON u.w < t.v * 10 ORDER BY k"), nums(&[4]));

    // RIGHT SEMI / RIGHT ANTI: only right columns in scope and output.
    let rsemi = run_with(&REGISTRY, "SELECT * FROM t RIGHT SEMI JOIN u ON t.k = u.k ORDER BY k");
    assert_eq!(rsemi.len(), 2);
    assert_eq!(rsemi[0].0, b"k");
    assert_eq!(rsemi[1].0, b"w");
    assert_eq!(rsemi[0].1, nums(&[1, 2]));
    assert_eq!(col0("SELECT w FROM t RIGHT ANTI JOIN u USING (k) ORDER BY w"), nums(&[400]));

    // NULL keys never match: dropped by SEMI, kept by ANTI.
    assert_eq!(
        col0("SELECT k FROM n SEMI JOIN (SELECT x FROM n WHERE k <= 2) r ON n.x = r.x"),
        nums(&[1])
    );
    assert_eq!(
        col0("SELECT k FROM n ANTI JOIN (SELECT x FROM n WHERE k <= 2) r ON n.x = r.x ORDER BY k"),
        nums(&[2, 3])
    );

    // Empty build side: SEMI emits 0 rows, ANTI emits all probe rows.
    assert_eq!(col0("SELECT v FROM t SEMI JOIN (SELECT k FROM u WHERE k < 0) e USING (k)"), &[]);
    assert_eq!(
        col0("SELECT v FROM t ANTI JOIN (SELECT k FROM u WHERE k < 0) e USING (k) ORDER BY v"),
        nums(&[10, 20, 30, 40])
    );

    // Dropped side is not in scope; explicit AS semi / AS anti aliases still work.
    assert_eq!(err("SELECT u.w FROM t SEMI JOIN u ON t.k = u.k"), ErrorCode::UnknownColumn);
    assert_eq!(err("SELECT t.v FROM t RIGHT SEMI JOIN u ON t.k = u.k"), ErrorCode::UnknownColumn);
    assert_eq!(
        col0("SELECT semi.v FROM t AS semi JOIN u AS anti ON semi.k = anti.k ORDER BY semi.v"),
        nums(&[10, 20, 30])
    );
}

#[test]
fn joins_full_outer() {
    // FULL OUTER JOIN ON: matched rows plus unmatched from both sides.
    let full = run_with(
        &REGISTRY,
        "SELECT t.k, t.v, u.k, u.w FROM t FULL OUTER JOIN u ON t.k = u.k ORDER BY t.v, u.w",
    );
    assert_eq!(full[0].1, [None, Some(1.0), Some(1.0), Some(2.0), Some(3.0)]);
    assert_eq!(full[1].1, [None, Some(10.0), Some(20.0), Some(30.0), Some(40.0)]);
    assert_eq!(full[2].1, [Some(4.0), Some(1.0), Some(1.0), Some(2.0), None]);
    assert_eq!(full[3].1, [Some(400.0), Some(100.0), Some(100.0), Some(200.0), None]);

    // FULL JOIN USING coalesces the unqualified key while keeping qualified keys nullable.
    let using = run_with(
        &REGISTRY,
        "SELECT k, t.k AS tk, u.k AS uk, v, w FROM t FULL JOIN u USING (k) ORDER BY k, v",
    );
    assert_eq!(using[0].1, nums(&[1, 1, 2, 3, 4]));
    assert_eq!(using[1].1, [Some(1.0), Some(1.0), Some(2.0), Some(3.0), None]);
    assert_eq!(using[2].1, [Some(1.0), Some(1.0), Some(2.0), None, Some(4.0)]);
    assert_eq!(using[3].1, [Some(10.0), Some(20.0), Some(30.0), Some(40.0), None]);
    assert_eq!(using[4].1, [Some(100.0), Some(100.0), Some(200.0), None, Some(400.0)]);

    // Compound and non-equi ON predicates.
    let compound = run_with(
        &REGISTRY,
        "SELECT t.v, u.w FROM t FULL JOIN u ON t.k = u.k AND t.v >= 20 ORDER BY t.v, u.w",
    );
    assert_eq!(compound[0].1, [None, Some(10.0), Some(20.0), Some(30.0), Some(40.0)]);
    assert_eq!(compound[1].1, [Some(400.0), None, Some(100.0), Some(200.0), None]);

    let nonequi = run_with(
        &REGISTRY,
        "SELECT t.v, u.w FROM t FULL JOIN u ON t.v * 10 = u.w ORDER BY t.v, u.w",
    );
    assert_eq!(nonequi[0].1, [Some(10.0), Some(20.0), Some(30.0), Some(40.0)]);
    assert_eq!(nonequi[1].1, [Some(100.0), Some(200.0), None, Some(400.0)]);

    // Post-join filters on either side must not be pushed below the join.
    assert_eq!(col0("SELECT u.w FROM t FULL JOIN u ON t.k = u.k WHERE t.v IS NULL"), nums(&[400]));
    assert_eq!(col0("SELECT t.v FROM t FULL JOIN u ON t.k = u.k WHERE u.w IS NULL"), nums(&[40]));

    // Empty left side and empty right side.
    assert_eq!(
        col0(
            "SELECT u.w FROM (SELECT k FROM t WHERE k < 0) e FULL JOIN u ON e.k = u.k ORDER BY u.w"
        ),
        nums(&[100, 200, 400])
    );
    assert_eq!(
        col0(
            "SELECT t.v FROM t FULL JOIN (SELECT k FROM u WHERE k < 0) e ON t.k = e.k ORDER BY t.v"
        ),
        nums(&[10, 20, 30, 40])
    );

    // NULL keys never match each other: each side's NULL row is emitted unmatched.
    let nulls = run_with(
        &REGISTRY,
        "SELECT a.k, b.k FROM n a FULL JOIN (SELECT k, x FROM n WHERE k <= 2) b ON a.x = b.x ORDER BY a.k, b.k",
    );
    assert_eq!(nulls[0].1, [None, Some(1.0), Some(2.0), Some(3.0)]);
    assert_eq!(nulls[1].1, [Some(2.0), Some(1.0), None, None]);
}

#[test]
fn joins_using_column_order() {
    // Chained single-key USING preserves left column order (a, b, c, d).
    let chain = run_with(
        &REGISTRY,
        "SELECT * FROM (SELECT 1 AS a, 2 AS b FROM t LIMIT 1) AS t1 \
         JOIN (SELECT 2 AS b, 3 AS c FROM t LIMIT 1) AS t2 USING (b) \
         JOIN (SELECT 3 AS c, 4 AS d FROM t LIMIT 1) AS t3 USING (c) \
         ORDER BY 1, 2, 3, 4",
    );
    let names: Vec<&[u8]> = chain.iter().map(|(n, _)| n.as_slice()).collect();
    let vals: Vec<_> = chain.iter().map(|(_, v)| v.clone()).collect();
    assert_eq!(names, [&b"a"[..], b"b", b"c", b"d"]);
    assert_eq!(vals, [nums(&[1]), nums(&[2]), nums(&[3]), nums(&[4])]);

    // Chained multi-key USING preserves left column order (a, b, c, d, e).
    let multi = run_with(
        &REGISTRY,
        "SELECT * FROM (SELECT 1 AS a, 2 AS b, 2 AS c FROM t LIMIT 1) AS t1 \
         JOIN (SELECT 2 AS b, 2 AS c, 3 AS d, 4 AS e FROM t LIMIT 1) AS t2 USING (b, c) \
         JOIN (SELECT 3 AS d, 4 AS e FROM t LIMIT 1) AS t3 USING (d, e)",
    );
    let mnames: Vec<&[u8]> = multi.iter().map(|(n, _)| n.as_slice()).collect();
    let mvals: Vec<_> = multi.iter().map(|(_, v)| v.clone()).collect();
    assert_eq!(mnames, [&b"a"[..], b"b", b"c", b"d", b"e"]);
    assert_eq!(mvals, [nums(&[1]), nums(&[2]), nums(&[2]), nums(&[3]), nums(&[4])]);

    // RIGHT JOIN USING preserves left column order while taking the right key value in-place.
    let right = run_with(
        &REGISTRY,
        "SELECT * FROM (SELECT v AS a, k AS b FROM t) AS t1 \
         RIGHT JOIN (SELECT k AS b, w AS c FROM u) AS t2 USING (b) \
         ORDER BY b, a",
    );
    let rnames: Vec<&[u8]> = right.iter().map(|(n, _)| n.as_slice()).collect();
    assert_eq!(rnames, [&b"a"[..], b"b", b"c"]);
    assert_eq!(right[0].1, [Some(10.0), Some(20.0), Some(30.0), None]);
    assert_eq!(right[1].1, nums(&[1, 1, 2, 4]));
    assert_eq!(right[2].1, nums(&[100, 100, 200, 400]));

    // FULL JOIN USING preserves left column order and coalesces the key in-place.
    let full = run_with(
        &REGISTRY,
        "SELECT * FROM (SELECT v AS a, k AS b FROM t) AS t1 \
         FULL JOIN (SELECT k AS b, w AS c FROM u) AS t2 USING (b) \
         ORDER BY b, a",
    );
    let fnames: Vec<&[u8]> = full.iter().map(|(n, _)| n.as_slice()).collect();
    assert_eq!(fnames, [&b"a"[..], b"b", b"c"]);
    assert_eq!(full[0].1, [Some(10.0), Some(20.0), Some(30.0), Some(40.0), None]);
    assert_eq!(full[1].1, nums(&[1, 1, 2, 3, 4]));
    assert_eq!(full[2].1, [Some(100.0), Some(100.0), Some(200.0), None, Some(400.0)]);
}

#[test]
fn group_by_having_and_nested_aggregates() {
    // Global aggregates without GROUP BY
    assert_eq!(col0("SELECT sum(v) + count(*) FROM t"), nums(&[104]));
    // GROUP BY column + HAVING + expression over multiple aggregates
    let grouped = run_with(
        &REGISTRY,
        "SELECT k, sum(v) / count(*) AS avg_v FROM t GROUP BY k HAVING sum(v) >= 30 ORDER BY k",
    );
    assert_eq!(grouped[0].1, nums(&[1, 2, 3]));
    assert_eq!(grouped[1].1, nums(&[15, 30, 40]));
    // GROUP BY 1-based ordinal and SELECT alias
    assert_eq!(
        col0("SELECT k + 10 AS k10, sum(v) FROM t GROUP BY 1 ORDER BY 1"),
        nums(&[11, 12, 13])
    );
    assert_eq!(
        col0("SELECT k + 10 AS k10, sum(v) FROM t GROUP BY k10 ORDER BY sum(v) DESC"),
        nums(&[13, 11, 12])
    );
    // CASE with aggregate inside
    assert_eq!(
        col0("SELECT CASE WHEN count(*) > 1 THEN sum(v) ELSE 0 END FROM t GROUP BY k ORDER BY k"),
        nums(&[30, 0, 0])
    );
    // COUNT(DISTINCT ...)
    assert_eq!(col0("SELECT count(DISTINCT k) FROM t"), nums(&[3]));

    // GROUP BY ordinal + alias and index-named quoted alias.
    let ord_alias =
        run_with(&REGISTRY, "SELECT k % 2 AS x, count(*) AS c FROM t GROUP BY 1, x ORDER BY -x");
    assert_eq!(ord_alias[0].1, nums(&[1, 0]));
    assert_eq!(ord_alias[1].1, nums(&[3, 1]));

    let idx_alias = run_with(
        &REGISTRY,
        r#"SELECT k % 2 AS x, k % 3 AS "0", count(*) AS c FROM t GROUP BY 1, "0" ORDER BY "0" DESC, x DESC"#,
    );
    assert_eq!(idx_alias[0].1, nums(&[0, 1, 1]));
    assert_eq!(idx_alias[1].1, nums(&[2, 1, 0]));
    assert_eq!(idx_alias[2].1, nums(&[1, 2, 1]));

    // GROUP BY refers to base column while ORDER BY resolves to SELECT alias
    // (including when an unaliased column shares the name).
    let shadowed =
        run_with(&REGISTRY, "SELECT k, k % 2 AS k, sum(v) FROM t GROUP BY k ORDER BY k, 3");
    assert_eq!(shadowed[0].1, nums(&[2, 1, 3]));
    assert_eq!(shadowed[1].1, nums(&[0, 1, 1]));
    assert_eq!(shadowed[2].1, nums(&[30, 30, 40]));

    let aliased_only =
        run_with(&REGISTRY, "SELECT k % 2 AS k, sum(v) FROM t GROUP BY k ORDER BY k, 2");
    assert_eq!(aliased_only[0].1, nums(&[0, 1, 1]));
    assert_eq!(aliased_only[1].1, nums(&[30, 30, 40]));

    // Non-grouped ORDER BY prefers explicit alias over shadowed unaliased column
    // and rejects truly ambiguous output names.
    assert_eq!(col0("SELECT k, k % 2 AS k FROM u ORDER BY k, 1"), nums(&[2, 4, 1]));
    assert_eq!(err("SELECT k, k FROM u ORDER BY k"), ErrorCode::AmbiguousColumn);
    assert_eq!(err("SELECT k + 1 AS x, k + 2 AS x FROM u ORDER BY x"), ErrorCode::AmbiguousColumn);

    // GROUP BY ALL: groups by all non-aggregate, non-window SELECT expressions.
    let gba = run_with(&REGISTRY, "SELECT k, k + 10 AS k10, sum(v) FROM t GROUP BY ALL ORDER BY k");
    assert_eq!(gba[0].1, nums(&[1, 2, 3]));
    assert_eq!(gba[1].1, nums(&[11, 12, 13]));
    assert_eq!(gba[2].1, nums(&[30, 30, 40]));
    // GROUP BY ALL with only aggregates acts as a global aggregate.
    assert_eq!(col0("SELECT sum(v) FROM t GROUP BY ALL"), nums(&[100]));
    // GROUP BY ALL with no aggregates deduplicates the selected columns.
    assert_eq!(col0("SELECT k FROM t GROUP BY ALL ORDER BY k"), nums(&[1, 2, 3]));
    // GROUP BY ALL excludes window expressions from group keys.
    let gba_win = run_with(
        &REGISTRY,
        "SELECT k, sum(v) AS sv, row_number() OVER (ORDER BY k) AS rn FROM t GROUP BY ALL ORDER BY k",
    );
    assert_eq!(gba_win[0].1, nums(&[1, 2, 3]));
    assert_eq!(gba_win[1].1, nums(&[30, 30, 40]));
    assert_eq!(gba_win[2].1, nums(&[1, 2, 3]));
}

#[test]
fn set_operations_and_precedence() {
    // Bare UNION is DISTINCT
    assert_eq!(col0("SELECT k FROM t UNION SELECT k FROM u ORDER BY k"), nums(&[1, 2, 3, 4]));
    // UNION ALL keeps duplicates
    assert_eq!(
        col0("SELECT k FROM t UNION ALL SELECT k FROM u ORDER BY k"),
        nums(&[1, 1, 1, 2, 2, 3, 4])
    );
    // INTERSECT and EXCEPT
    assert_eq!(col0("SELECT k FROM t INTERSECT SELECT k FROM u ORDER BY k"), nums(&[1, 2]));
    assert_eq!(col0("SELECT k FROM t EXCEPT SELECT k FROM u ORDER BY k"), nums(&[3]));
    // Parenthesized branches with their own LIMIT
    assert_eq!(
        col0(
            "(SELECT v FROM t ORDER BY v LIMIT 1) UNION ALL (SELECT w FROM u ORDER BY w DESC LIMIT 1) ORDER BY 1"
        ),
        nums(&[10, 400])
    );
}

#[test]
fn subqueries_and_ctes() {
    assert_eq!(col0("SELECT v FROM t WHERE k IN (SELECT k FROM u WHERE w = 200)"), nums(&[30]));
    assert_eq!(
        col0("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u WHERE w > 300)"),
        nums(&[4])
    );
    assert_eq!(
        col0("SELECT v FROM t WHERE v > (SELECT avg(v) FROM t) ORDER BY v"),
        nums(&[30, 40])
    );
    assert_eq!(
        col0(
            "WITH big AS (SELECT k, sum(v) AS sv FROM t GROUP BY k) SELECT sv FROM big WHERE k = 1"
        ),
        nums(&[30])
    );
    assert_eq!(
        col0("SELECT sub.sv FROM (SELECT k, sum(v) AS sv FROM t GROUP BY k) sub WHERE sub.k = 2"),
        nums(&[30])
    );
    assert_eq!(
        col0(
            "SELECT sub.sv FROM (WITH big AS (SELECT k, sum(v) AS sv FROM t GROUP BY k) SELECT sv FROM big WHERE k = 1) sub"
        ),
        nums(&[30])
    );
    assert_eq!(
        col0(
            "SELECT v FROM t WHERE k IN (WITH s AS (SELECT k FROM u WHERE w = 200) SELECT k FROM s)"
        ),
        nums(&[30])
    );
    // Explicit MATERIALIZED and NOT MATERIALIZED CTE hints (single and multi-ref).
    assert_eq!(
        col0(
            "WITH big AS MATERIALIZED (SELECT k, sum(v) AS sv FROM t GROUP BY k) \
             SELECT sv FROM big WHERE k = 1"
        ),
        nums(&[30])
    );
    assert_eq!(
        col0(
            "WITH big AS MATERIALIZED (SELECT k, sum(v) AS sv FROM t GROUP BY k) \
             SELECT a.sv + b.sv FROM big a JOIN big b ON a.k = b.k WHERE a.k = 1"
        ),
        nums(&[60])
    );
    assert_eq!(
        col0(
            "WITH big AS NOT MATERIALIZED (SELECT k, sum(v) AS sv FROM t GROUP BY k) \
             SELECT a.sv + b.sv FROM big a JOIN big b ON a.k = b.k WHERE a.k = 2"
        ),
        nums(&[60])
    );
    assert_eq!(err("WITH c AS NOT (SELECT 1 FROM t) SELECT * FROM c"), ErrorCode::ExpectedWord);
}

#[test]
fn composes_sql_and_pipesql_at_query_boundaries() {
    // Piping a SQL query requires an explicit query boundary: `FROM (SELECT ...) |> ...`.
    assert_eq!(err("SELECT k, v FROM t WHERE v >= 20 |> LIMIT 2"), ErrorCode::UnexpectedToken);
    assert_eq!(
        col0(
            "FROM (SELECT k, v FROM t WHERE v >= 20) |> EXTEND v * 2 AS v2 |> ORDER BY v2 DESC |> SELECT v2 |> LIMIT 2"
        ),
        nums(&[80, 60])
    );
    // SQL subquery inside PipeSQL FROM
    assert_eq!(
        col0(
            "FROM (SELECT k, sum(v) AS sv FROM t GROUP BY k) AS s |> WHERE s.sv > 25 |> ORDER BY s.k |> SELECT s.sv"
        ),
        nums(&[30, 30, 40])
    );
    // PipeSQL subquery inside SQL FROM
    assert_eq!(
        col0("SELECT s.v FROM (FROM t |> WHERE k = 1 |> SELECT v) AS s ORDER BY s.v DESC"),
        nums(&[20, 10])
    );
    // PipeSQL CTE consumed by SQL
    assert_eq!(
        col0("WITH filtered AS (FROM t |> WHERE k <= 2) SELECT sum(v) FROM filtered"),
        nums(&[60])
    );
    // SQL CTE consumed by PipeSQL
    assert_eq!(
        col0(
            "WITH filtered AS (SELECT k, v FROM t WHERE k >= 2) FROM filtered |> ORDER BY v |> SELECT v"
        ),
        nums(&[30, 40])
    );
    // SQL CTE read twice via self-join
    assert_eq!(
        col0(
            "WITH s AS (SELECT k, sum(v) AS sv FROM t GROUP BY k) \
             SELECT a.sv + b.sv FROM s a JOIN s b ON a.k = b.k ORDER BY a.k"
        ),
        nums(&[60, 60, 80])
    );
    // Cross-syntax IN subqueries
    assert_eq!(
        col0("FROM t |> WHERE k IN (SELECT k FROM u WHERE w = 100) |> ORDER BY v |> SELECT v"),
        nums(&[10, 20])
    );
    assert_eq!(
        col0("SELECT v FROM t WHERE k IN (FROM u |> WHERE w = 200 |> SELECT k)"),
        nums(&[30])
    );
}

#[test]
fn values_source() {
    // Standalone VALUES with default col0, col1 names and ORDER BY.
    let vals = run_with(&REGISTRY, "VALUES (1, 10), (2, 20) ORDER BY col0 DESC");
    assert_eq!(vals[0].0, b"col0");
    assert_eq!(vals[1].0, b"col1");
    assert_eq!(vals[0].1, nums(&[2, 1]));
    assert_eq!(vals[1].1, nums(&[20, 10]));

    // Mixed int/float widening and NULLs (numeric and string).
    let mixed = run_with(&REGISTRY, "VALUES (1, 1.5), (NULL, 2) ORDER BY col1");
    assert_eq!(mixed[0].1, [Some(1.0), None]);
    assert_eq!(mixed[1].1, [Some(1.5), Some(2.0)]);
    assert_eq!(col0("SELECT count(*) FROM (VALUES (NULL, 'a'), ('b', NULL)) AS s"), nums(&[2]));

    // Subquery and JOIN against a real table, plus CTE defined with VALUES.
    assert_eq!(
        col0(
            "SELECT t.v + v.col1 FROM t JOIN (VALUES (1, 100), (2, 200)) AS v ON t.k = v.col0 ORDER BY 1"
        ),
        nums(&[110, 120, 230])
    );
    assert_eq!(
        col0("WITH v AS (VALUES (1, 10), (2, 20)) SELECT col0 + col1 FROM v ORDER BY 1"),
        nums(&[11, 22])
    );
}

#[test]
fn select_without_from_and_column_alias_lists() {
    // SELECT without FROM (expressions, WHERE, UNION ALL).
    let no_from = run_with(&REGISTRY, "SELECT 1 + 2 AS a, 10 * 3 AS b");
    assert_eq!(no_from[0].1, nums(&[3]));
    assert_eq!(no_from[1].1, nums(&[30]));
    assert_eq!(col0("SELECT 1 WHERE 1 = 0"), &[]);
    assert_eq!(col0("SELECT 1 UNION ALL SELECT 2 ORDER BY 1"), nums(&[1, 2]));

    // FROM (VALUES ...) AS alias(cols...) and JOIN USING against a real table.
    let aliased =
        run_with(&REGISTRY, "SELECT x, y FROM (VALUES (1, 10), (2, 20)) AS v(x, y) ORDER BY x");
    assert_eq!(aliased[0].0, b"x");
    assert_eq!(aliased[1].0, b"y");
    assert_eq!(aliased[0].1, nums(&[1, 2]));
    assert_eq!(aliased[1].1, nums(&[10, 20]));
    assert_eq!(
        col0(
            "SELECT t.v + v.y FROM t JOIN (VALUES (1, 100), (2, 200)) AS v(k, y) USING (k) ORDER BY 1"
        ),
        nums(&[110, 120, 230])
    );
}

#[test]
fn reports_sql_errors() {
    assert_eq!(err("VALUES (1), (2, 3)"), ErrorCode::ColumnCount);
    assert_eq!(err("SELECT * FROM (VALUES (1)) AS v(a, b)"), ErrorCode::ColumnCount);
    assert_eq!(err("SELECT sum(count(*)) FROM t"), ErrorCode::Unsupported);
    assert_eq!(err("SELECT k FROM t UNION ALL SELECT k, w FROM u"), ErrorCode::ColumnCount);
    assert_eq!(err("SELECT missing FROM t"), ErrorCode::UnknownColumn);
    assert_eq!(err("SELECT k FROM t WHERE t.* = 1"), ErrorCode::UnknownColumn);
    assert_eq!(
        err(
            "SELECT sum(v) OVER (ORDER BY v ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s FROM t"
        ),
        ErrorCode::Unsupported
    );
    assert_eq!(err("SELECT k FROM t WHERE row_number() OVER () = 1"), ErrorCode::Unsupported);
    assert_eq!(err("SELECT sum(row_number() OVER ()) OVER () AS s FROM t"), ErrorCode::Unsupported);
}

#[test]
fn window_functions_sql_and_pipesql() {
    // Ranking + running and whole-partition aggregates over partitioned rows.
    let res = run_with(
        &REGISTRY,
        "SELECT k, v,
                row_number() OVER (PARTITION BY k ORDER BY v) AS rn,
                rank() OVER (ORDER BY k) AS rk,
                dense_rank() OVER (ORDER BY k) AS drk,
                sum(v) OVER (PARTITION BY k ORDER BY v) AS run_sum,
                sum(v) OVER (PARTITION BY k) AS part_sum,
                count(*) OVER (PARTITION BY k) AS part_cnt
         FROM t ORDER BY k, v",
    );
    assert_eq!(res[0].1, nums(&[1, 1, 2, 3]));
    assert_eq!(res[2].1, nums(&[1, 2, 1, 1]));
    assert_eq!(res[3].1, nums(&[1, 1, 3, 4]));
    assert_eq!(res[4].1, nums(&[1, 1, 2, 3]));
    assert_eq!(res[5].1, nums(&[10, 30, 30, 40]));
    assert_eq!(res[6].1, nums(&[30, 30, 30, 40]));
    assert_eq!(res[7].1, nums(&[2, 2, 1, 1]));

    // LAG / LEAD with constant-expression offset and default, plus expression over window.
    let shifted = run_with(
        &REGISTRY,
        "SELECT lag(v, 1 + 0, -1) OVER (ORDER BY v) AS prev_v,
                lead(v, 2, 0) OVER (ORDER BY v) AS next2_v,
                v - min(v) OVER (PARTITION BY k) AS diff_min
         FROM t ORDER BY v",
    );
    assert_eq!(shifted[0].1, nums(&[-1, 10, 20, 30]));
    assert_eq!(shifted[1].1, nums(&[30, 40, 0, 0]));
    assert_eq!(shifted[2].1, nums(&[0, 10, 0, 0]));

    // Window function over GROUP BY aggregates.
    let grouped = run_with(
        &REGISTRY,
        "SELECT k, sum(v) AS sv, sum(sum(v)) OVER (ORDER BY k) AS running
         FROM t GROUP BY k ORDER BY k",
    );
    assert_eq!(grouped[0].1, nums(&[1, 2, 3]));
    assert_eq!(grouped[1].1, nums(&[30, 30, 40]));
    assert_eq!(grouped[2].1, nums(&[30, 60, 100]));

    // PipeSQL EXTEND + SELECT with window functions.
    assert_eq!(
        col0(
            "FROM t |> EXTEND sum(v) OVER (PARTITION BY k ORDER BY v) AS rs |> ORDER BY k, v |> SELECT rs"
        ),
        nums(&[10, 30, 30, 40])
    );
}
