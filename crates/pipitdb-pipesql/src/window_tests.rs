//! Window functions compiled from PipeSQL and run over partitions smaller and
//! larger than a batch, checked against each partition worked out by hand.

#![expect(clippy::cast_possible_wrap, reason = "few rows")]

extern crate std;

use std::format;
use std::string::String;
use std::vec::Vec;

use crate::join_tests::{Tables, run, table};

/// Partition keys in order: some partitions of a row or a few, some of nulls,
/// one that ends with a batch, and one over several.
fn partitions() -> Vec<Option<i64>> {
    let sizes = [1, 3, 2044, 1, 1, 5000, 2, 700, 700, 700, 1];
    let mut keys = Vec::new();
    for (key, size) in (0..).zip(sizes) {
        keys.extend((0..size).map(|_| (key != 3).then_some(key)));
    }
    keys
}

/// `function` over each partition, ordered by `order`, as `v`'s row and it.
fn window(function: &str, order: &str) -> Vec<Vec<Option<i64>>> {
    let t = table(["k", "v"], &partitions());
    let tables = Tables(Vec::from([(String::from("t"), &t)]));
    run(
        &tables,
        &format!("FROM t |> SELECT v, {function} OVER (PARTITION BY k ORDER BY {order}) AS w"),
    )
}

/// What `window` should give, by `of` each row and its partition's rows.
fn expected(of: impl Fn(i64, &[i64]) -> Option<i64>) -> Vec<Vec<Option<i64>>> {
    let keys = partitions();
    let mut rows = Vec::new();
    let mut first = 0;
    for part in keys.chunk_by(|a, b| a == b) {
        let part: Vec<i64> = (first..).take(part.len()).collect();
        first += part.len() as i64;
        rows.extend(part.iter().map(|&v| Vec::from([Some(v), of(v, &part)])));
    }
    rows
}

#[test]
fn numbers_and_shifts_rows_within_partitions() {
    assert_eq!(window("row_number()", "v"), expected(|v, part| Some(v - part[0] + 1)));
    let at = |v: i64, part: &[i64]| part.contains(&v).then_some(v);
    assert_eq!(window("lag(v, 2)", "v"), expected(|v, part| at(v - 2, part)));
    assert_eq!(window("lead(v, 3)", "v"), expected(|v, part| at(v + 3, part)));
}

#[test]
fn ranks_and_aggregates_peer_groups() {
    // Three peer groups a partition, by `v`'s remainder.
    let upto = |v: i64, part: &[i64]| -> Vec<i64> {
        part.iter().copied().filter(|other| other % 3 <= v % 3).collect()
    };
    let before = |v: i64, part: &[i64]| part.iter().filter(|&other| other % 3 < v % 3).count();
    let order = "v % 3";
    assert_eq!(window("rank()", order), expected(|v, part| Some(before(v, part) as i64 + 1)));
    assert_eq!(
        window("dense_rank()", order),
        expected(|v, part| {
            Some(1 + (0..v % 3).filter(|r| part.iter().any(|other| other % 3 == *r)).count() as i64)
        })
    );
    assert_eq!(window("count(*)", order), expected(|v, part| Some(upto(v, part).len() as i64)));
    assert_eq!(window("sum(v)", order), expected(|v, part| Some(upto(v, part).iter().sum())));
    assert_eq!(window("min(v)", order), expected(|v, part| upto(v, part).into_iter().min()));
    assert_eq!(window("max(v)", order), expected(|v, part| upto(v, part).into_iter().max()));
}
