//! Runs a few hundred cases, to show the harness's queries are mostly ones
//! both engines take. Skipped without a Python that has DuckDB.

#![cfg(not(target_family = "wasm"))]

#[test]
fn compares_most_cases() {
    let python = std::env::var("PIPIT_FUZZ_PYTHON").unwrap_or_else(|_| "python3".into());
    let has_duckdb = std::process::Command::new(&python).args(["-c", "import duckdb"]).status();
    if !has_duckdb.is_ok_and(|s| s.success()) {
        eprintln!("no Python with duckdb: skipped");
        return;
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let cases = 400;
    let compared = (0..cases)
        .filter(|_| {
            let bytes: Vec<u8> = (0..64)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (state >> 56) as u8
                })
                .collect();
            pipitdb_fuzz::check(&bytes)
        })
        .count();
    eprintln!("compared {compared} of {cases}");
    assert!(compared * 2 > cases, "only {compared} of {cases} cases were compared");
}

#[test]
fn waiting_runs_match_plain_runs() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../pipitdb-parquet/tests/data/small.parquet");
    let queries = [
        "FROM t |> WHERE id > 100 |> ORDER BY id DESC |> LIMIT 20",
        "FROM t |> AGGREGATE count(*) AS n, sum(id) AS s GROUP BY id % 7 AS k |> ORDER BY k",
        "FROM t |> LIMIT 50 |> JOIN (FROM t |> WHERE id < 25) AS u ON t.id = u.id |> SELECT t.id",
        "FROM t |> WHERE id IN (FROM t |> LIMIT 10 |> SELECT id) |> AGGREGATE count(*) AS n",
        "FROM t |> ORDER BY id |> LIMIT (FROM t |> WHERE id < 5 |> AGGREGATE count(*)) OFFSET 1 + 1",
        "FROM t |> WHERE id < 20 |> SELECT id |> UNION ALL (FROM t |> WHERE id > 180 |> SELECT id) |> ORDER BY id",
        "FROM t |> WHERE id < 30 |> SELECT id |> INTERSECT DISTINCT (FROM t |> WHERE id >= 15 AND id < 45 |> SELECT id) |> ORDER BY id",
        "FROM t |> WHERE id < 30 |> SELECT id |> EXCEPT DISTINCT (FROM t |> WHERE id >= 15 |> SELECT id) |> ORDER BY id",
        "FROM t |> WHERE id < 50 |> EXTEND row_number() OVER (PARTITION BY id % 5 ORDER BY id) AS rn, sum(id) OVER (PARTITION BY id % 5 ORDER BY id) AS rs, lag(id, 1, -1) OVER (PARTITION BY id % 5 ORDER BY id) AS prev |> SELECT id, rn, rs, prev |> ORDER BY id",
    ];
    for (seed, pipesql) in queries.iter().enumerate() {
        let case = pipitdb_fuzz::generate::Case {
            dataset: 0,
            file: file.into(),
            setup: Vec::new(),
            pipesql: (*pipesql).into(),
            sql: String::new(),
        };
        let plain = pipitdb_fuzz::run::pipitdb(&case).unwrap();
        let waited = pipitdb_fuzz::run::pipitdb_waiting(&case, seed as u64 + 1).unwrap();
        pipitdb_fuzz::run::compare(&waited, &plain);
    }
}
