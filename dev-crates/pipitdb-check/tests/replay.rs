//! End-to-end smoke test for `pipitdb-check`'s isolated `--worker` replay,
//! comparator, scorecard, and report generation.

#![cfg(not(target_family = "wasm"))]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use pipitdb::Value;
use pipitdb_check::compare::{encode_value, multiset_hash};
use pipitdb_check::report::write_outputs;
use pipitdb_check::runner::{RunConfig, run_all};
use pipitdb_check::schema::{Bucket, Case, DuckDbOutcome, Mode};

fn sample_cases() -> Vec<Case> {
    let ok_rows = vec![
        vec![encode_value(&Value::Int64(1)), encode_value(&Value::Int64(10))],
        vec![encode_value(&Value::Int64(2)), encode_value(&Value::Int64(20))],
    ];
    let wrong_rows = vec![vec![encode_value(&Value::Int64(999))]];

    let mut tables = BTreeMap::new();
    tables.insert("t".into(), "t.csv".into());

    vec![
        Case {
            id: "pass_select".into(),
            corpus: "smoke".into(),
            tables: tables.clone(),
            query: "SELECT a, b FROM t ORDER BY a".into(),
            mode: Mode::Exec,
            ordered: true,
            table_check: None,
            duckdb: DuckDbOutcome::Ok {
                row_count: 2,
                hash: Some(multiset_hash(&ok_rows)),
                rows: Some(ok_rows),
            },
        },
        Case {
            id: "wrong_sum".into(),
            corpus: "smoke".into(),
            tables: tables.clone(),
            query: "SELECT SUM(a) FROM t".into(),
            mode: Mode::Exec,
            ordered: false,
            table_check: None,
            duckdb: DuckDbOutcome::Ok {
                row_count: 1,
                hash: Some(multiset_hash(&wrong_rows)),
                rows: Some(wrong_rows),
            },
        },
        Case {
            id: "bind_missing_fn".into(),
            corpus: "smoke".into(),
            tables,
            query: "SELECT nonexistent_fn(a) FROM t".into(),
            mode: Mode::Exec,
            ordered: false,
            table_check: None,
            duckdb: DuckDbOutcome::Ok { row_count: 2, rows: None, hash: None },
        },
        Case {
            id: "parse_only_ok".into(),
            corpus: "docs".into(),
            tables: BTreeMap::new(),
            query: "SELECT x, COUNT(*) FROM events WHERE y > 1 GROUP BY x".into(),
            mode: Mode::Parse,
            ordered: false,
            table_check: None,
            duckdb: DuckDbOutcome::Ok { row_count: 0, rows: None, hash: None },
        },
        Case {
            id: "parse_only_err".into(),
            corpus: "docs".into(),
            tables: BTreeMap::new(),
            query: "SELECT * FROM".into(),
            mode: Mode::Parse,
            ordered: false,
            table_check: None,
            duckdb: DuckDbOutcome::Ok { row_count: 0, rows: None, hash: None },
        },
    ]
}

#[test]
fn replays_golden_shard_and_classifies_outcomes() {
    let dir = std::env::temp_dir().join(format!("pipitdb-check-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let shards = dir.join("shards");
    fs::create_dir_all(&shards).ok();

    let csv_path = dir.join("t.csv");
    fs::write(&csv_path, "a,b\n1,10\n2,20\n").ok();

    let mut shard_text = String::new();
    for case in &sample_cases() {
        if let Ok(line) = serde_json::to_string(case) {
            shard_text.push_str(&line);
            shard_text.push('\n');
        }
    }
    fs::write(shards.join("000.jsonl"), shard_text).ok();

    let worker_exe = PathBuf::from(env!("CARGO_BIN_EXE_pipitdb-check"));
    let config = RunConfig {
        inputs: vec![dir.clone()],
        jobs: 2,
        timeout: Duration::from_secs(5),
        budget_bytes: None,
        worker_exe,
    };

    let results = match run_all(&config) {
        Ok(r) => r,
        Err(err) => panic!("run_all failed: {err}"),
    };
    let by_id: BTreeMap<&str, Bucket> =
        results.iter().map(|r| (r.case.id.as_str(), r.bucket)).collect();
    assert_eq!(by_id.get("pass_select"), Some(&Bucket::Pass));
    assert_eq!(by_id.get("wrong_sum"), Some(&Bucket::WrongResult));
    assert_eq!(by_id.get("bind_missing_fn"), Some(&Bucket::BindErr));
    assert_eq!(by_id.get("parse_only_ok"), Some(&Bucket::Pass));
    assert_eq!(by_id.get("parse_only_err"), Some(&Bucket::SyntaxErr));

    let out_dir = dir.join("out");
    let scorecard = match write_outputs(&out_dir, &results) {
        Ok(s) => s,
        Err(err) => panic!("write_outputs failed: {err}"),
    };
    assert_eq!(scorecard.total, 5);
    assert!(out_dir.join("scorecard.json").is_file());
    assert!(out_dir.join("report.md").is_file());

    let _ = fs::remove_dir_all(&dir);
}
