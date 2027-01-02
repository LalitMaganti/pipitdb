//! Joins compiled from PipeSQL and run over in-memory tables, checked
//! against each pair of rows tested by hand.

extern crate std;

use core::fmt::Write;
use std::format;
use std::string::String;
use std::vec::Vec;

use pipit_kernel::batch::BATCH_ROWS_MAX;
use pipit_kernel::batch::EvalContext;
use pipit_kernel::batch::{ColumnView, DataType};
use pipit_kernel::containers::BitSlice;
use pipit_kernel::memory::Buffer;
use pipit_kernel::query::Session;
use pipit_kernel::table::Table;
use pipit_kernel::table::{Catalog, DynScannable};

use crate::stages::{AGGREGATION, JOINS, RELATIONAL};
use pipit_syntax::compile::compile;
use pipit_syntax::registry::Registry;

static PIPESQL: crate::PipeSql = crate::PipeSql::new(&[RELATIONAL, JOINS, AGGREGATION]);
static REGISTRY: Registry = Registry::new(&[&PIPESQL])
    .with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
    .with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

fn int64s(values: &[Option<i64>]) -> ColumnView {
    let mut buffer = Buffer::allocate(pipit_testing::env(), values.len() * 8).unwrap();
    for (slot, value) in buffer.as_mut_slice::<i64>().iter_mut().zip(values) {
        *slot = value.unwrap_or(0);
    }
    // A bit a row, set where it isn't null.
    let validity = values.iter().any(Option::is_none).then(|| {
        let mut bits =
            Buffer::allocate(pipit_testing::env(), BitSlice::<u8>::words_for(values.len()))
                .unwrap();
        let bytes = bits.as_mut_slice::<u8>();
        bytes.fill(0);
        for (row, value) in values.iter().enumerate() {
            BitSlice::of_mut(&mut *bytes).set_if(row, value.is_some());
        }
        bits
    });
    ColumnView::new(&mut EvalContext::new(pipit_testing::env()), DataType::Int64, buffer, validity)
        .unwrap()
}

/// A table of its key column, as given, then its row number column, named
/// `key` and `row`, in batches.
pub(crate) fn table(names: [&str; 2], keys: &[Option<i64>]) -> DynScannable<'static> {
    let groups: Vec<[ColumnView; 2]> = keys
        .chunks(BATCH_ROWS_MAX as usize)
        .zip((0..).step_by(BATCH_ROWS_MAX as usize))
        .map(|(keys, first)| {
            let rows: Vec<Option<i64>> = (first..).take(keys.len()).map(Some).collect();
            [int64s(keys), int64s(&rows)]
        })
        .collect();
    tabled(names, &groups)
}

/// A table of its key column, stored as a sequence from each group's first
/// for its rows, then its row number column; and its keys.
fn sequences(names: [&str; 2], groups: &[(i64, u32)]) -> (DynScannable<'static>, Vec<Option<i64>>) {
    let mut keys = Vec::new();
    let mut row = 0;
    let groups: Vec<[ColumnView; 2]> = groups
        .iter()
        .map(|&(first, rows)| {
            keys.extend((first..).take(rows as usize).map(Some));
            let numbers: Vec<Option<i64>> = (row..).take(rows as usize).map(Some).collect();
            row += i64::from(rows);
            let context = &mut EvalContext::new(pipit_testing::env());
            [ColumnView::sequence(context, first, rows).unwrap(), int64s(&numbers)]
        })
        .collect();
    (tabled(names, &groups), keys)
}

fn tabled(names: [&str; 2], groups: &[[ColumnView; 2]]) -> DynScannable<'static> {
    let groups: Vec<&[ColumnView]> = groups.iter().map(|group| &group[..]).collect();
    let schema = [(names[0], DataType::Int64), (names[1], DataType::Int64)];
    DynScannable::new(
        pipit_testing::env(),
        Table::new(pipit_testing::env(), &schema, &groups).unwrap(),
    )
    .unwrap()
}

/// Tables by name.
pub(crate) struct Tables<'t>(pub(crate) Vec<(String, &'t DynScannable<'static>)>);

impl Catalog for Tables<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.0.iter().find(|(table, _)| table == name).map(|&(_, table)| table)
    }
}

/// Each row of `query` over `tables`, as its columns' values, a null as
/// `None`, sorted.
pub(crate) fn run(tables: &Tables<'_>, query: &str) -> Vec<Vec<Option<i64>>> {
    let mut session = Session::new(pipit_testing::env());
    let query = compile(pipit_testing::env(), &REGISTRY, tables, query.as_bytes()).unwrap();
    let prepared = session.prepare(query).unwrap();
    let positions: Vec<u32> = prepared.columns().iter().map(|column| column.position).collect();
    let mut rows = Vec::new();
    let mut out = prepared.run(&mut session).unwrap();
    while let Some(batch) = out.next().unwrap() {
        let selection = batch.selection();
        for row in (0..selection.len()).map(|i| selection.kept().row(i)) {
            let value = |&position: &u32| {
                let column = batch.column(position);
                (!column.is_null(row)).then(|| column.int64s()[row as usize])
            };
            rows.push(positions.iter().map(value).collect());
        }
    }
    rows.sort_unstable();
    rows
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Inner,
    Left,
}

/// A join's condition, of the probe side's `pk` and `pv` and the build
/// side's `bk` and `bv`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum On {
    /// `pk = bk`, which the join hashes by.
    Equal,
    /// `pk < bk`, which it can't.
    Less,
    /// `pk = bk AND pv < bv`, which it hashes by `pk`, then tests.
    EqualAndLess,
    /// `pk + 1 = bk + 1`, of expressions, which it hashes by once computed.
    Computed,
    /// `pk = bk * 1.0`, of an integer and a double.
    Double,
    /// None: a cross join.
    Always,
}

/// A filter above a join, on the build side's `bv`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Above {
    Nothing,
    IsNull,
    Positive,
}

const KINDS: [Kind; 2] = [Kind::Inner, Kind::Left];

/// Each output row's `pv` and `bv` of `p <kind> JOIN b ON <on>`, under
/// filter `above`, sorted.
fn join(
    probe: &[Option<i64>],
    build: &DynScannable<'static>,
    kind: Kind,
    on: On,
    above: Above,
) -> Vec<(i64, Option<i64>)> {
    let p = table(["pk", "pv"], probe);
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), build)]));
    let condition = match on {
        On::Equal => "ON pk = bk",
        On::Less => "ON pk < bk",
        On::EqualAndLess => "ON pk = bk AND pv < bv",
        On::Computed => "ON bk + 1 = pk + 1",
        On::Double => "ON pk = bk * 1.0",
        On::Always => "ON 1 = 1",
    };
    let joined = match (kind, on) {
        (Kind::Inner, On::Always) => String::from("CROSS JOIN b"),
        (Kind::Inner, _) => format!("JOIN b {condition}"),
        (Kind::Left, _) => format!("LEFT JOIN b {condition}"),
    };
    let filter = match above {
        Above::Nothing => "",
        Above::IsNull => " |> WHERE bv IS NULL",
        Above::Positive => " |> WHERE bv > 0",
    };
    let query = format!("FROM p |> {joined}{filter} |> SELECT pv, bv");
    run(&tables, &query).into_iter().map(|row| (row[0].unwrap(), row[1])).collect()
}

/// What `join` should give, by testing every pair.
fn expected(
    probe: &[Option<i64>],
    build: &[Option<i64>],
    kind: Kind,
    on: On,
    above: Above,
) -> Vec<(i64, Option<i64>)> {
    // A probe row's `pv` is its number, as is a build row's `bv`.
    let holds = |(p, a): (i64, Option<i64>), (b, k): (i64, Option<i64>)| match (on, a, k) {
        (On::Always, _, _) => true,
        (_, None, _) | (_, _, None) => false,
        (On::Equal | On::Computed | On::Double, Some(a), Some(k)) => a == k,
        (On::Less, Some(a), Some(k)) => a < k,
        (On::EqualAndLess, Some(a), Some(k)) => a == k && p < b,
    };
    let mut rows = Vec::new();
    for (p, &a) in (0..).zip(probe) {
        let matches: Vec<i64> =
            (0..).zip(build).filter(|&(b, &k)| holds((p, a), (b, k))).map(|(b, _)| b).collect();
        rows.extend(matches.iter().map(|&b| (p, Some(b))));
        if matches.is_empty() && kind == Kind::Left {
            rows.push((p, None));
        }
    }
    match above {
        Above::Nothing => {}
        Above::IsNull => rows.retain(|&(_, b)| b.is_none()),
        Above::Positive => rows.retain(|&(_, b)| b.is_some_and(|b| b > 0)),
    }
    rows.sort_unstable();
    rows
}

#[test]
fn joins_every_kind_on_any_condition() {
    // Probe rows over two batches, so a batch's matches come a build row at
    // a time, and nulls, which match nothing.
    let probe: Vec<Option<i64>> = (0..2100).map(|i| (i % 7 != 3).then_some(i % 5)).collect();
    let build_keys = [Some(1), Some(3), None, Some(3), Some(9)];
    let build = table(["bk", "bv"], &build_keys);
    for kind in KINDS {
        for on in [On::Equal, On::Less, On::EqualAndLess, On::Computed, On::Double, On::Always] {
            assert_eq!(
                join(&probe, &build, kind, on, Above::Nothing),
                expected(&probe, &build_keys, kind, on, Above::Nothing),
                "{kind:?} {on:?}"
            );
        }
    }
}

#[test]
fn hashes_a_build_side_of_many_batches() {
    // Keys repeat within and across the build side's batches, so a probe
    // row's build rows of its keys come over several rounds.
    let probe: Vec<Option<i64>> = (0..2100).map(|i| (i % 11 != 0).then_some(i % 900)).collect();
    let build_keys: Vec<Option<i64>> =
        (0..3000).map(|i| (i % 13 != 0).then_some(i % 700)).collect();
    let build = table(["bk", "bv"], &build_keys);
    for kind in KINDS {
        for on in [On::Equal, On::EqualAndLess, On::Computed, On::Double] {
            assert_eq!(
                join(&probe, &build, kind, on, Above::Nothing),
                expected(&probe, &build_keys, kind, on, Above::Nothing),
                "{kind:?} {on:?}"
            );
        }
    }
}

#[test]
fn joins_to_an_empty_build_side() {
    let probe = [Some(1), None];
    let build = table(["bk", "bv"], &[]);
    for kind in KINDS {
        assert_eq!(
            join(&probe, &build, kind, On::Equal, Above::Nothing),
            expected(&probe, &[], kind, On::Equal, Above::Nothing)
        );
    }
}

#[test]
fn stops_below_an_empty_join_and_finishes_above_it() {
    let keys: Vec<Option<i64>> = (0..3 * i64::from(BATCH_ROWS_MAX)).map(Some).collect();
    let (p, b, e) =
        (table(["pk", "pv"], &keys), table(["bk", "bv"], &keys), table(["ek", "ev"], &[]));
    let tables = Tables(std::vec![("p".into(), &p), ("b".into(), &b), ("e".into(), &e)]);
    // An aggregate above still outputs its one row.
    let counted = "FROM p |> JOIN e ON pk = ek |> AGGREGATE count(*) AS n";
    assert_eq!(run(&tables, counted), [[Some(0)]]);
    // A left join keeps its probe rows: it doesn't stop.
    let kept = "FROM p |> LEFT JOIN e ON pk = ek |> JOIN b ON pk = bk |> AGGREGATE count(*) AS n";
    assert_eq!(run(&tables, kept), [[Some(3 * i64::from(BATCH_ROWS_MAX))]]);
    // Above a join that outputs rows, or below one.
    for query in [
        "FROM p |> JOIN b ON pk = bk |> JOIN e ON pk = ek |> AGGREGATE count(*) AS n",
        "FROM p |> JOIN e ON pk = ek |> JOIN b ON pk = bk |> AGGREGATE count(*) AS n",
    ] {
        assert_eq!(run(&tables, query), [[Some(0)]], "{query}");
    }
    // Over an empty subquery, a mark or scalar join keeps every probe row.
    let all = Some(3 * i64::from(BATCH_ROWS_MAX));
    for query in [
        "FROM p |> WHERE NOT EXISTS (FROM e) |> AGGREGATE count(*) AS n",
        "FROM p |> WHERE pk NOT IN (FROM e |> SELECT ek) |> AGGREGATE count(*) AS n",
        "FROM p |> SELECT (FROM e |> SELECT ek) AS s |> AGGREGATE count(*) AS n",
    ] {
        assert_eq!(run(&tables, query), [[all]], "{query}");
    }
    let found = "FROM p |> WHERE pk IN (FROM e |> SELECT ek) |> AGGREGATE count(*) AS n";
    assert_eq!(run(&tables, found), [[Some(0)]]);
}

#[test]
fn keeps_a_null_test_on_the_build_side_above_a_left_join() {
    // `bv IS NULL` keeps only the probe rows nothing matched: moved to the
    // build side, it would drop every build row first.
    let probe = [Some(1), Some(2), Some(3)];
    let build_keys = [Some(1), Some(3)];
    let build = table(["bk", "bv"], &build_keys);
    let rows = join(&probe, &build, Kind::Left, On::Equal, Above::IsNull);
    assert_eq!(rows, [(1, None)]);
    assert_eq!(rows, expected(&probe, &build_keys, Kind::Left, On::Equal, Above::IsNull));
}

#[test]
fn finds_build_rows_by_their_keys() {
    let probe: Vec<Option<i64>> =
        [Some(5), Some(-1), Some(2999), None, Some(3000), Some(2048), Some(5), Some(2), Some(9)]
            .into_iter()
            .chain((0..3000).map(|i| Some(i * 7 % 3100)))
            .collect();
    // Ids across batches, each following the last, as a table's are, found
    // with no bitmap; in another order, without gaps, found by their number;
    // with a gap, and in another order, found by a bitmap; and repeated,
    // hashed.
    let groups: [&[(i64, u32)]; 5] = [
        &[(0, 2048), (2048, 952)],
        &[(4, 4), (0, 4)],
        &[(0, 4), (5, 4)],
        &[(10, 4), (0, 4)],
        &[(0, 4), (2, 4)],
    ];
    for groups in groups {
        let (build, build_keys) = sequences(["bk", "bv"], groups);
        for kind in KINDS {
            for on in [On::Equal, On::EqualAndLess] {
                assert_eq!(
                    join(&probe, &build, kind, on, Above::Nothing),
                    expected(&probe, &build_keys, kind, on, Above::Nothing),
                    "{groups:?} {kind:?} {on:?}"
                );
            }
        }
    }
}

#[test]
fn filters_above_a_left_join() {
    // A filter on the build side's `bv` can't move below a left join: it
    // would leave probe rows with no build rows, which get nulls.
    let probe = [Some(1), Some(2), Some(3)];
    let build_keys = [Some(1), Some(3), Some(3)];
    let build = table(["bk", "bv"], &build_keys);
    for above in [Above::Positive, Above::IsNull] {
        assert_eq!(
            join(&probe, &build, Kind::Left, On::Equal, above),
            expected(&probe, &build_keys, Kind::Left, On::Equal, above)
        );
    }
}

#[test]
fn finds_no_build_row_for_a_null_among_ids() {
    // The build side's keys are its rows' numbers but for a null, so a key
    // finds its row by its value, but the null row is no key's.
    let ids: Vec<Option<i64>> = (0..40).map(|i| (i != 5).then_some(i)).collect();
    let probe: Vec<Option<i64>> = (0..50).map(Some).collect();
    let build = table(["bk", "bv"], &ids);
    for kind in KINDS {
        assert_eq!(
            join(&probe, &build, kind, On::Equal, Above::Nothing),
            expected(&probe, &ids, kind, On::Equal, Above::Nothing),
            "{kind:?}"
        );
    }
}

#[test]
fn builds_the_smaller_side_of_a_left_join() {
    // The first side is much smaller, so is built, and its rows nothing
    // matched come out at the end. Its keys are its rows' numbers but for a
    // null, which no probe row's number may find.
    let small: Vec<Option<i64>> = (0..40).map(|i| (i != 5).then_some(i)).collect();
    let large: Vec<Option<i64>> = (0..2100).map(|i| (i % 7 != 3).then_some(i % 45)).collect();
    let right = table(["bk", "bv"], &large);
    for kind in KINDS {
        for on in [On::Equal, On::Less, On::EqualAndLess, On::Always] {
            for above in [Above::Nothing, Above::IsNull, Above::Positive] {
                assert_eq!(
                    join(&small, &right, kind, on, above),
                    expected(&small, &large, kind, on, above),
                    "{kind:?} {on:?}"
                );
            }
        }
    }
    // Nothing on the second side, or on the first.
    for (first, second) in [(&small[..], &[][..]), (&[][..], &large[..])] {
        assert_eq!(
            join(first, &table(["bk", "bv"], second), Kind::Left, On::Equal, Above::Nothing),
            expected(first, second, Kind::Left, On::Equal, Above::Nothing)
        );
    }
}

#[test]
fn joins_several_tables_in_any_order() {
    // Four tables of very different sizes, each `vN` its row number, joined
    // along a chain: v0 = k1, v1 = k2, v2 = k3. Any order it's written in
    // gives the same rows.
    let sizes = [3000, 40, 900, 2000];
    let keys: Vec<Vec<Option<i64>>> = (0..4_u8)
        .map(|t| {
            (0..sizes[usize::from(t)])
                .map(|i| (i % 13 != 4).then_some((i * 7 + i64::from(t)) % 50))
                .collect()
        })
        .collect();
    let owned: Vec<DynScannable<'static>> = (0..4)
        .map(|t| table([format!("k{t}").as_str(), format!("v{t}").as_str()], &keys[t]))
        .collect();
    let tables = Tables((0..).zip(&owned).map(|(t, table)| (format!("t{t}"), table)).collect());
    let edges = [(0, 1), (1, 2), (2, 3)];
    let expected = joined_expected(&keys, &edges);
    // [0, 2, 1, 3] and [3, 0, 1, 2] begin with a cross join, which is planned too.
    for order in
        [[0, 1, 2, 3], [3, 2, 1, 0], [1, 2, 0, 3], [2, 1, 3, 0], [0, 2, 1, 3], [3, 0, 1, 2]]
    {
        // Each table after the first joins those before it on each edge
        // between them, one condition each.
        let mut query = format!("FROM t{}", order[0]);
        for (i, &table) in order.iter().enumerate().skip(1) {
            let before = &order[..i];
            let conditions: Vec<String> = edges
                .iter()
                .filter(|&&(a, b)| {
                    (a == table && before.contains(&b)) || (b == table && before.contains(&a))
                })
                .map(|&(a, b)| format!("v{a} = k{b}"))
                .collect();
            if conditions.is_empty() {
                _ = write!(query, " |> CROSS JOIN t{table}");
            } else {
                _ = write!(query, " |> JOIN t{table} ON {}", conditions.join(" AND "));
            }
        }
        query += " |> SELECT v0, v1, v2, v3";
        let rows: Vec<Vec<i64>> = run(&tables, &query)
            .into_iter()
            .map(|row| row.into_iter().map(Option::unwrap).collect())
            .collect();
        assert_eq!(rows, expected, "{order:?}");
    }
}

/// What `joins_several_tables_in_any_order` should give: every combination
/// of rows each edge holds for, by brute force.
fn joined_expected(keys: &[Vec<Option<i64>>], edges: &[(usize, usize)]) -> Vec<Vec<i64>> {
    // A table's `v` is its row number, and its `k` is given.
    let mut rows: Vec<Vec<i64>> = Vec::from([Vec::new()]);
    for (table, table_keys) in keys.iter().enumerate() {
        let mut next = Vec::new();
        for row in &rows {
            for (v, &k) in (0..).zip(table_keys) {
                let holds = edges.iter().all(|&(a, b)| match (a == table, b == table) {
                    // `a.v = b.k`, once both are in.
                    (false, true) if a < table => k == Some(row[a]),
                    (true, false) if b < table => {
                        Some(v) == keys[b][usize::try_from(row[b]).unwrap()]
                    }
                    _ => true,
                });
                if holds {
                    let mut row = row.clone();
                    row.push(v);
                    next.push(row);
                }
            }
        }
        rows = next;
    }
    rows.sort_unstable();
    rows
}

/// A string column of `values`, flat, an empty string null.
fn strings(values: &[&str]) -> ColumnView {
    let context = &mut EvalContext::new(pipit_testing::env());
    let value = |row: usize| Some(values[row].as_bytes()).filter(|value| !value.is_empty());
    ColumnView::from_strings(context, values.len(), value).unwrap()
}

#[test]
fn joins_on_strings_as_dictionaries_and_constants() {
    // The probe side's string key comes as a dictionary, then a constant;
    // the build side's as flat strings, one null. A row's `pk` is its
    // number mod 4, and its `pv` or `bv` its number.
    let context = &mut EvalContext::new(pipit_testing::env());
    let rows = BATCH_ROWS_MAX;
    let mut indices = Buffer::allocate(pipit_testing::env(), rows as usize * 4).unwrap();
    for (row, index) in (0..).zip(indices.as_mut_slice::<u32>()) {
        *index = row % 3;
    }
    let numbers = |rows: core::ops::Range<i64>| -> Vec<Option<i64>> { rows.map(Some).collect() };
    let keys = |rows: core::ops::Range<i64>| -> Vec<Option<i64>> {
        rows.map(|row| Some(row % 4)).collect()
    };
    let all = 0..i64::from(rows);
    let probe = [
        [
            int64s(&keys(all.clone())),
            ColumnView::dictionary(context, &strings(&["a", "b", "c"]), indices).unwrap(),
            int64s(&numbers(all)),
        ],
        [
            int64s(&keys(0..10)),
            ColumnView::constant(context, &strings(&["b"]), 10).unwrap(),
            int64s(&numbers(i64::from(rows)..i64::from(rows) + 10)),
        ],
    ];
    let build_strings = ["a", "b", "", "d", "c", "b"];
    let build = [[int64s(&keys(0..6)), strings(&build_strings), int64s(&numbers(0..6))]];
    let table = |names: [&str; 3], groups: &[[ColumnView; 3]]| {
        let groups: Vec<&[ColumnView]> = groups.iter().map(|group| &group[..]).collect();
        let schema = [
            (names[0], DataType::Int64),
            (names[1], DataType::String),
            (names[2], DataType::Int64),
        ];
        DynScannable::new(
            pipit_testing::env(),
            Table::new(pipit_testing::env(), &schema, &groups).unwrap(),
        )
        .unwrap()
    };
    let (p, b) = (table(["pk", "ps", "pv"], &probe), table(["bk", "bs", "bv"], &build));
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
    let probe_string = |p: i64| {
        if p < i64::from(rows) { ["a", "b", "c"][usize::try_from(p % 3).unwrap()] } else { "b" }
    };
    let build_string = |b: i64| build_strings[usize::try_from(b).unwrap()];
    let pairs = (0..i64::from(rows) + 10).flat_map(|p| (0..6).map(move |b| (p, b)));
    let pairs = pairs.filter(|&(p, b)| p % 4 == b % 4);
    let got = run(&tables, "FROM p |> JOIN b ON pk = bk AND ps = bs |> SELECT pv, bv");
    let mut expected: Vec<Vec<Option<i64>>> = pairs
        .clone()
        .filter(|&(p, b)| probe_string(p) == build_string(b) && !build_string(b).is_empty())
        .map(|(p, b)| Vec::from([Some(p), Some(b)]))
        .collect();
    expected.sort_unstable();
    assert_eq!(got, expected);
    // The build side's strings, grouped by: they come out as a dictionary.
    let query = "FROM p |> JOIN b ON pk = bk |> AGGREGATE count(*) AS n, sum(pv) AS s GROUP BY bs \
                 |> SELECT n, s";
    let mut expected: Vec<Vec<Option<i64>>> = ["a", "b", "c", "d", ""]
        .iter()
        .map(|&string| {
            let matched = pairs.clone().filter(|&(_, b)| build_string(b) == string);
            let (n, s) = matched.fold((0, 0), |(n, s), (p, _)| (n + 1, s + p));
            Vec::from([Some(n), Some(s)])
        })
        .collect();
    expected.sort_unstable();
    assert_eq!(run(&tables, query), expected);
}

#[test]
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "small numbers")]
fn groups_by_small_dictionaries_of_more_build_rows_than_a_batch() {
    // Over more build rows than a batch, `bt` is flat strings, one a row,
    // and `bs` a dictionary of three entries, one null. Build keys are every
    // other number, so some probe rows have no build row.
    let batch = BATCH_ROWS_MAX as usize;
    let rows = 2 * batch + 5;
    let context = &mut EvalContext::new(pipit_testing::env());
    let entries = strings(&["x", "", "y"]);
    let s_of = |row: usize| Some(["x", "", "y"][row % 3]).filter(|s| !s.is_empty());
    let names: Vec<String> = (0..rows).map(|row| format!("t{row}")).collect();
    let b: Vec<[ColumnView; 3]> = (0..rows)
        .step_by(batch)
        .map(|first| {
            let range = first..(first + batch).min(rows);
            let keys: Vec<Option<i64>> = range.clone().map(|row| Some(2 * row as i64)).collect();
            let names: Vec<&str> = names[range.clone()].iter().map(String::as_str).collect();
            let mut indices = Buffer::allocate(pipit_testing::env(), range.len() * 4).unwrap();
            for (index, row) in indices.as_mut_slice::<u32>().iter_mut().zip(range) {
                *index = (row % 3) as u32;
            }
            let bs = ColumnView::dictionary(context, &entries, indices).unwrap();
            [int64s(&keys), strings(&names), bs]
        })
        .collect();
    let b: Vec<&[ColumnView]> = b.iter().map(|group| &group[..]).collect();
    let schema = [("bk", DataType::Int64), ("bt", DataType::String), ("bs", DataType::String)];
    let b = DynScannable::new(
        pipit_testing::env(),
        Table::new(pipit_testing::env(), &schema, &b).unwrap(),
    )
    .unwrap();
    let probe = 2 * rows + 10;
    let p = table(["pk", "pv"], &(0..probe as i64).map(Some).collect::<Vec<_>>());
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
    // Grouped by `bs` alone, its dictionary is what the join holds; by both,
    // `bt`, the first, of an entry a build row.
    for (keys, both) in [("bs", false), ("bs, bt", true)] {
        for join in ["JOIN", "LEFT JOIN"] {
            let query = format!(
                "FROM p |> {join} b ON pk = bk |> AGGREGATE count(*) AS n, sum(pk) AS s GROUP BY \
                 {keys} |> SELECT n, s"
            );
            let mut groups = std::collections::BTreeMap::new();
            for key in 0..probe {
                let row = (key % 2 == 0 && key / 2 < rows).then_some(key / 2);
                let group = (row.and_then(s_of), row.filter(|_| both));
                if join == "LEFT JOIN" || row.is_some() {
                    let (n, s) = groups.entry(group).or_insert((0, 0));
                    (*n, *s) = (*n + 1, *s + key as i64);
                }
            }
            let mut expected: Vec<Vec<Option<i64>>> =
                groups.values().map(|&(n, s)| Vec::from([Some(n), Some(s)])).collect();
            expected.sort_unstable();
            assert_eq!(run(&tables, &query), expected, "{query}");
        }
    }
}

/// The error running `query` over `tables` fails with.
fn run_error(tables: &Tables<'_>, query: &str) -> pipit_kernel::Error {
    let mut session = Session::new(pipit_testing::env());
    let query = compile(pipit_testing::env(), &REGISTRY, tables, query.as_bytes()).unwrap();
    let prepared = session.prepare(query).unwrap();
    let mut out = prepared.run(&mut session).unwrap();
    loop {
        if let Err(error) = out.next() {
            return error;
        }
    }
}

#[test]
fn takes_the_value_of_a_subquery() {
    // `pv` is each probe row's number, `bv` each build row's.
    let probe: Vec<Option<i64>> = (0..2100).map(|i| (i % 7 != 3).then_some(i % 20)).collect();
    let build: Vec<Option<i64>> = (0..3000).map(|i| Some(i % 15)).collect();
    let p = table(["pk", "pv"], &probe);
    let b = table(["bk", "bv"], &build);
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
    let rows = |query: &str| run(&tables, query);
    let some = |values: &[i64]| -> Vec<Vec<Option<i64>>> {
        values.iter().map(|&v| alloc::vec![Some(v)]).collect()
    };
    // One row, or none: null.
    let one = "FROM p |> WHERE pv = (FROM b |> WHERE bv = 7 |> SELECT bv) |> SELECT pv";
    assert_eq!(rows(one), some(&[7]));
    let none = "FROM p |> WHERE pv < 2 |> SELECT pv, (FROM b |> WHERE bv < 0 |> SELECT bv) AS v";
    assert_eq!(rows(none), [[Some(0), None], [Some(1), None]]);
    // Its value, as a sort key's, is no column of the query's or of a
    // subquery's.
    let kept = "FROM p |> WHERE pv = (FROM b |> WHERE bv = (FROM b |> AGGREGATE min(bv)) + 14 \
                |> LIMIT 1 |> SELECT bv) |> ORDER BY pv * 2 |> LIMIT 1";
    assert_eq!(rows(kept), [[Some(14), Some(14)]]);
    // More than one fails, matching DuckDB even when the outer relation is empty.
    let many = "FROM p |> SELECT (FROM b |> SELECT bv) AS v";
    assert_eq!(run_error(&tables, many), pipit_kernel::Error::TooManyRows);
    let empty_outer = "FROM p |> WHERE pv < 0 |> SELECT (FROM b |> SELECT bv) AS v";
    assert_eq!(run_error(&tables, empty_outer), pipit_kernel::Error::TooManyRows);
    // In other stages, in `CASE`, and within another subquery.
    let total: i64 = (0..2100).sum();
    let sum = "FROM p |> AGGREGATE sum(pv * (FROM b |> AGGREGATE count(*) AS n)) AS s";
    assert_eq!(rows(sum), some(&[total * 3000]));
    let nested = "FROM p |> WHERE pv < 2 |> SET pv = CASE WHEN pv = 0 THEN (FROM b |> WHERE bv = \
                  (FROM b |> AGGREGATE min(bv) AS m) + 5 |> SELECT bv |> LIMIT 1) ELSE pv END \
                  |> SELECT pv";
    assert_eq!(rows(nested), some(&[1, 5]));
    let ordered = "FROM p |> WHERE pv < 3 |> ORDER BY pv * (FROM b |> AGGREGATE max(bv)) DESC \
                   |> SELECT pv";
    assert_eq!(rows(ordered), some(&[0, 1, 2]));
    // Not one that names the query it's in, which is unsupported, unlike a
    // name of nothing.
    let code = |query: &str| {
        compile(pipit_testing::env(), &REGISTRY, &tables, query.as_bytes()).err().unwrap().code
    };
    let unsupported = pipit_syntax::error::ErrorCode::Unsupported;
    for query in [
        "FROM p |> WHERE pv = (FROM b |> WHERE bk = pk |> AGGREGATE max(bv))",
        "FROM p AS x |> WHERE pv = (FROM b |> WHERE bk = x.pk |> AGGREGATE max(bv))",
    ] {
        assert_eq!(code(query), unsupported, "{query}");
    }
    let typo = "FROM p |> WHERE pv = (FROM b |> WHERE bk = pz |> AGGREGATE max(bv))";
    assert_eq!(code(typo), pipit_syntax::error::ErrorCode::UnknownColumn);
    // Nor of two columns.
    for query in [
        "FROM p |> WHERE pv = (FROM b |> WHERE bk = pk |> AGGREGATE max(bv))",
        "FROM p |> WHERE pv = (FROM b |> SELECT bk, bv |> LIMIT 1)",
        "FROM p |> JOIN b ON bk = (FROM b |> AGGREGATE max(bk))",
    ] {
        let compiled = compile(pipit_testing::env(), &REGISTRY, &tables, query.as_bytes());
        assert!(compiled.is_err(), "{query}");
    }
}

#[test]
fn tests_whether_a_subquery_has_a_row_or_a_value() {
    // Keys repeat on both sides, some null, over several batches.
    let probe: Vec<Option<i64>> = (0..2100).map(|i| (i % 7 != 3).then_some(i % 40)).collect();
    let build: Vec<Option<i64>> = (0..3000).map(|i| (i % 11 != 0).then_some(i % 25)).collect();
    let p = table(["pk", "pv"], &probe);
    let b = table(["bk", "bv"], &build);
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
    let rows = |keep: &dyn Fn(i64, Option<i64>) -> Option<Option<i64>>| -> Vec<Vec<Option<i64>>> {
        let mut rows: Vec<_> = (0..)
            .zip(&probe)
            .filter_map(|(p, &k)| keep(p, k).map(|v| alloc::vec![Some(p), v]))
            .collect();
        rows.sort_unstable();
        rows
    };
    // `x IN (q)` by SQL: of `q`'s values, with nulls, without, and none.
    let truth = |b: bool| Some(i64::from(b));
    let found = |x: Option<i64>, values: &[Option<i64>]| match x {
        _ if values.is_empty() => truth(false),
        Some(x) if values.contains(&Some(x)) => truth(true),
        None => None,
        _ if values.contains(&None) => None,
        _ => truth(false),
    };
    let not = |v: Option<i64>| v.map(|v| 1 - v);
    let present: Vec<Option<i64>> = build.iter().flatten().map(|&k| Some(k)).collect();
    for (q, values) in [
        ("FROM b |> SELECT bk", &build[..]),
        ("FROM b |> WHERE bk IS NOT NULL |> SELECT bk", &present[..]),
        ("FROM b |> WHERE bv < 0 |> SELECT bk", &[][..]),
    ] {
        let query = format!("FROM p |> SELECT pv, pk IN ({q}) AS f");
        assert_eq!(run(&tables, &query), rows(&|_, k| Some(found(k, values))), "{query}");
        let query = format!("FROM p |> SELECT pv, pk + 1 NOT IN ({q}) AS f");
        let want = rows(&|_, k| Some(not(found(k.map(|k| k + 1), values))));
        assert_eq!(run(&tables, &query), want, "{query}");
        let query = format!("FROM p |> WHERE pv < 100 OR pk IN ({q}) |> SELECT pv, pk");
        let want = rows(&|p, k| (p < 100 || found(k, values) == truth(true)).then_some(k));
        assert_eq!(run(&tables, &query), want, "{query}");
    }
    // `EXISTS (q)`, of rows or none, anywhere.
    for (q, any) in [("FROM b |> WHERE bk = 3", true), ("FROM b |> WHERE bv < 0", false)] {
        let query = format!("FROM p |> SELECT pv, EXISTS ({q}) AS e");
        assert_eq!(run(&tables, &query), rows(&|_, _| Some(truth(any))), "{query}");
        let query = format!("FROM p |> WHERE pv < 100 OR NOT EXISTS ({q}) |> SELECT pv, pk");
        assert_eq!(run(&tables, &query), rows(&|p, k| (p < 100 || !any).then_some(k)), "{query}");
    }
    // Not `IN` of values of two types, whose nulls the join couldn't find.
    let mixed = "FROM p |> WHERE pk * 1.5 IN (FROM b |> SELECT bk)";
    let compiled = compile(pipit_testing::env(), &REGISTRY, &tables, mixed.as_bytes());
    assert_eq!(compiled.err().unwrap().code, pipit_syntax::error::ErrorCode::Unsupported);
}

/// Whether rows of `pk`, `pv`, `bk` and `bv` join, both keys not being null.
type Holds = fn(i64, i64, i64, i64) -> bool;

#[test]
fn joins_on_ranges() {
    // Nulls on both sides, ties, and ranges that are empty or hold the whole
    // build side. `bk` isn't in order, and `bk` and `bv` bound different ends.
    let mixed = |rows: i64, by: i64, span: i64| -> Vec<Option<i64>> {
        (0..rows).map(|i| (i % 17 != 5).then_some(i * by % span)).collect()
    };
    let (probe_keys, build_keys) = (mixed(2100, 37, 400), mixed(300, 53, 401));
    let (p, b) = (table(["pk", "pv"], &probe_keys), table(["bk", "bv"], &build_keys));
    let e = table(["ek", "ev"], &[]);
    let tables = Tables(std::vec![("p".into(), &p), ("b".into(), &b), ("e".into(), &e)]);
    let conditions: [(&str, Holds); 10] = [
        ("pk < bk", |pk, _, bk, _| pk < bk),
        ("bk <= pk", |pk, _, bk, _| bk <= pk),
        ("bk > pk AND bk <= pk + 9", |pk, _, bk, _| bk > pk && bk <= pk + 9),
        ("pk BETWEEN bk AND bk + 6", |pk, _, bk, _| (bk..=bk + 6).contains(&pk)),
        ("pk >= bk AND pk < bv", |pk, _, bk, bv| pk >= bk && pk < bv),
        ("pk > bv AND pk < bk + 1.5", |pk, _, bk, bv| pk > bv && pk <= bk + 1),
        ("bk >= pk AND bk < pk", |_, _, _, _| false),
        ("pk * 2 = bk + 8 AND pv < bk", |pk, pv, bk, _| pk * 2 == bk + 8 && pv < bk),
        ("pk % 7 = bk % 7 AND pv > bv", |pk, pv, bk, bv| pk % 7 == bk % 7 && pv > bv),
        ("pk < bk AND pv > bv AND pv <> bk", |pk, pv, bk, bv| pk < bk && pv > bv && pv != bk),
    ];
    for (condition, holds) in conditions {
        let pair = |p: usize, b: usize| {
            let (pv, bv) = (i64::try_from(p).unwrap(), i64::try_from(b).unwrap());
            let (Some(pk), Some(bk)) = (probe_keys[p], build_keys[b]) else { return None };
            holds(pk, pv, bk, bv).then_some([Some(pv), Some(bv)])
        };
        let (probes, builds) = (0..probe_keys.len(), 0..build_keys.len());
        let pairs: Vec<[Option<i64>; 2]> =
            probes.clone().flat_map(|p| builds.clone().filter_map(move |b| pair(p, b))).collect();
        let mut left = pairs.clone();
        for (row, pv) in probes.zip(0..) {
            if builds.clone().all(|b| pair(row, b).is_none()) {
                left.push([Some(pv), None]);
            }
        }
        for (join, rows) in [
            (format!("JOIN b ON {condition}"), &pairs),
            (format!("CROSS JOIN b |> WHERE {condition}"), &pairs),
            (format!("LEFT JOIN b ON {condition}"), &left),
        ] {
            let mut rows: Vec<Vec<_>> = rows.iter().map(|row| row.to_vec()).collect();
            rows.sort_unstable();
            let query = format!("FROM p |> {join} |> SELECT pv, bv");
            assert_eq!(run(&tables, &query), rows, "{query}");
        }
    }
    let none = "FROM p |> LEFT JOIN e ON pk < ek AND pk > ev |> WHERE ev IS NULL |> SELECT pv";
    assert_eq!(run(&tables, none).len(), probe_keys.len());
}

#[test]
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "small numbers")]
fn computes_what_a_string_gives_by_dictionary_entry() {
    // `s` is a dictionary of more entries than a batch, the first null, for
    // enough rows that each entry's results are worth finding once; then a
    // smaller one; then flat.
    let context = &mut EvalContext::new(pipit_testing::env());
    let batch = BATCH_ROWS_MAX as usize;
    let names: Vec<String> = (0..batch + 100)
        .map(|entry| if entry == 0 { String::new() } else { format!("e{entry}") })
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (many, few) = (strings(&names), strings(&names[..7]));
    let mut entry_of = Vec::new();
    let mut groups: Vec<[ColumnView; 2]> = Vec::new();
    for group in 0..8 {
        let entries = if group < 6 { names.len() } else { 7 };
        let of: Vec<usize> = (0..batch).map(|row| (row * 31 + group) % entries).collect();
        let first = (group * batch) as i64;
        let numbers: Vec<Option<i64>> = (first..).take(batch).map(Some).collect();
        let s = if group == 7 {
            strings(&of.iter().map(|&entry| names[entry]).collect::<Vec<_>>())
        } else {
            let mut indices = Buffer::allocate(pipit_testing::env(), batch * 4).unwrap();
            for (index, &entry) in indices.as_mut_slice::<u32>().iter_mut().zip(&of) {
                *index = entry as u32;
            }
            ColumnView::dictionary(context, if group < 6 { &many } else { &few }, indices).unwrap()
        };
        groups.push([int64s(&numbers), s]);
        entry_of.extend(of);
    }
    let groups: Vec<&[ColumnView]> = groups.iter().map(|group| &group[..]).collect();
    let schema = [("v", DataType::Int64), ("s", DataType::String)];
    let t = Table::new(pipit_testing::env(), &schema, &groups).unwrap();
    let t = DynScannable::new(pipit_testing::env(), t).unwrap();
    let tables = Tables(Vec::from([(String::from("t"), &t)]));
    let rows = |of: &dyn Fn(i64, &str) -> Option<Option<i64>>| -> Vec<Vec<Option<i64>>> {
        let rows = (0..).zip(&entry_of);
        rows.filter_map(|(v, &entry)| Some(Vec::from([Some(v), of(v, names[entry])?]))).collect()
    };
    let kind = |s: &str| if s.is_empty() { 3 } else { 2 - i64::from(s.ends_with('1')) };
    // Of `s` alone, and of it and another column.
    let query = "FROM t |> SELECT v, (CASE WHEN s LIKE '%1' THEN 1 WHEN s >= 'e' THEN 2 ELSE 3 \
                 END) * 10 + v AS k";
    assert_eq!(run(&tables, query), rows(&|v, s| Some(Some(kind(s) * 10 + v))));
    let query =
        "FROM t |> WHERE (CASE WHEN s LIKE '%1' THEN 1 ELSE 2 END) + 1 = 2 |> SELECT v, v AS k";
    assert_eq!(run(&tables, query), rows(&|v, s| (kind(s) == 1).then_some(Some(v))));
    // An entry fails, which no row kept has.
    let over =
        "(CASE WHEN s = 'e5' THEN 9223372036854775807 WHEN s = 'e6' THEN NULL ELSE 0 END) + 1";
    let query = format!("FROM t |> WHERE s != 'e5' |> SELECT v, {over} AS k");
    let value = |s: &str| if s == "e6" { None } else { Some(1) };
    let kept = |s: &str| !s.is_empty() && s != "e5";
    assert_eq!(run(&tables, &query), rows(&|_, s| kept(s).then(|| value(s))));
    let query = format!("FROM t |> SELECT v, {over} AS k");
    assert_eq!(run_error(&tables, &query), pipit_kernel::Error::Overflow);
}

#[test]
fn keeps_rows_in_a_subquery() {
    // Keys that repeat, next to one another and not, and nulls: few and close,
    // so found directly, then too far apart to be.
    let probe: Vec<Option<i64>> = (0..5000).map(|i| (i % 7 != 3).then_some(i % 900)).collect();
    for spread in [1, 1 << 40] {
        let wide = |key: Option<i64>| key.map(|key| key * spread);
        let probe: Vec<Option<i64>> = probe.iter().copied().map(wide).collect();
        for nulls in [false, true] {
            let build: Vec<Option<i64>> =
                (0..3000).map(|i| wide((!nulls || i % 5 != 0).then_some(i / 2 % 70 * 3))).collect();
            let (p, b) = (table(["pk", "pv"], &probe), table(["bk", "bv"], &build));
            let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
            let found = |key: Option<i64>| key.is_some() && build.contains(&key);
            let kept = |keep: &dyn Fn(i64, Option<i64>) -> bool| -> Vec<Vec<Option<i64>>> {
                let rows = (0..).zip(&probe).filter(|&(v, &key)| keep(v, key));
                rows.map(|(v, _)| Vec::from([Some(v)])).collect()
            };
            let run = |query: &str| run(&tables, query);
            let subquery = "pk IN (FROM b |> SELECT bk)";
            assert_eq!(
                run(&format!("FROM p |> WHERE {subquery} |> SELECT pv")),
                kept(&|_, key| found(key))
            );
            // With another condition, and where its result is read too.
            assert_eq!(
                run(&format!("FROM p |> WHERE {subquery} AND pv > 2500 |> SELECT pv")),
                kept(&|v, key| found(key) && v > 2500)
            );
            assert_eq!(
                run(&format!("FROM p |> WHERE {subquery} OR pv < 10 |> SELECT pv")),
                kept(&|v, key| found(key) || v < 10)
            );
            // Above joins, which it's moved below: of each side of an inner one,
            // and of the first of a left one.
            let paired = "FROM p |> JOIN b ON pv = bv";
            let in_both = |v: i64| usize::try_from(v).unwrap() < build.len();
            assert_eq!(
                run(&format!("{paired} |> WHERE {subquery} |> SELECT pv")),
                kept(&|v, key| found(key) && in_both(v))
            );
            assert_eq!(
                run(&format!("{paired} |> WHERE bk IN (FROM p |> SELECT pk) |> SELECT pv")),
                kept(&|v, _| {
                    let key = build.get(usize::try_from(v).unwrap()).copied().flatten();
                    key.is_some() && probe.contains(&key)
                })
            );
            assert_eq!(
                run(&format!("FROM p |> LEFT JOIN b ON pv = bv |> WHERE {subquery} |> SELECT pv")),
                kept(&|_, key| found(key))
            );
        }
    }
}

#[test]
fn bounds_a_scan_by_one_of_a_joins_keys() {
    // Both keys have to match, though each alone matches more rows.
    let probe: Vec<Option<i64>> = (0..5000).map(|i| (i % 11 != 0).then_some(i % 50)).collect();
    let build: Vec<Option<i64>> = (0..300).map(|i| (i % 13 != 0).then_some(i % 45)).collect();
    let (p, b) = (table(["pk", "pv"], &probe), table(["bk", "bv"], &build));
    let tables = Tables(Vec::from([(String::from("p"), &p), (String::from("b"), &b)]));
    let got = run(&tables, "FROM p |> JOIN b ON pk = bk AND pv = bv |> WHERE bv > 20 |> SELECT pv");
    let same =
        (0..).zip(probe.iter().zip(&build)).filter(|(v, (p, b))| *v > 20 && p.is_some() && p == b);
    assert_eq!(got, same.map(|(v, _)| Vec::from([Some(v)])).collect::<Vec<_>>());
}
