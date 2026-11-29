//! The corpus in `tests/corpus`, small files from DuckDB's tests and made
//! by hand: each reads as `expected.txt` says, and the same at every size
//! of read, and in every budget that can read it.
//!
//! `PIPIT_CSV_BLESS=1 cargo test` rewrites `expected.txt` from what's read.

mod common;

use std::path::Path;

use pipit_csv::{Error, Options};

/// The corpus's files, by name, in order.
#[expect(clippy::expect_used, reason = "a test, which a missing corpus fails")]
fn files() -> Vec<(String, Vec<u8>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let mut out = Vec::new();
    for dir in ["duckdb", "hand"] {
        for entry in std::fs::read_dir(root.join(dir)).expect("the corpus") {
            let path = entry.expect("a file").path();
            let name =
                path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if name != "LICENSE" {
                out.push((format!("{dir}/{name}"), std::fs::read(&path).expect("a file")));
            }
        }
    }
    // Made rather than kept: a 3 MB line, and 1,000 columns.
    let long = format!("id,text\n1,{}\n2,short\n", "x".repeat(3 << 20));
    out.push(("made/long_line.csv".into(), long.into_bytes()));
    let header: Vec<String> = (0..1000).map(|i| format!("c{i}")).collect();
    let row: Vec<String> = (0..1000).map(|i| i.to_string()).collect();
    let wide = format!("{}\n{}\n{}\n", header.join(","), row.join(","), row.join(","));
    out.push(("made/wide_1000.csv".into(), wide.into_bytes()));
    out.sort();
    out
}

#[test]
fn reads_each_file_as_expected() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus/expected.txt");
    let mut got = String::new();
    for (name, bytes) in files() {
        let line = match common::read(&bytes, &Options::default(), 1 << 30) {
            Ok((_, summary)) => summary,
            Err(e) => format!("error={e:?}"),
        };
        got.extend([name.as_str(), ": ", &line, "\n"]);
    }
    if std::env::var_os("PIPIT_CSV_BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    for (g, w) in got.lines().zip(want.lines()) {
        assert_eq!(g, w);
    }
    assert_eq!(got.lines().count(), want.lines().count());
}

#[test]
fn reads_the_same_at_every_size_of_read_and_budget() {
    for (name, bytes) in files() {
        let first = common::read(&bytes, &Options::default(), 1 << 30);
        let long = bytes.len() > 1 << 20;
        for buffer_size in [1, 2, 3, 7, 64, 4 << 10, 1 << 20] {
            if long && buffer_size < 64 {
                continue;
            }
            for budget in [256 << 10, 4 << 20, 64 << 20] {
                let options = Options { buffer_size, ..Options::default() };
                // A budget too small fails cleanly, but never reads differently.
                match common::read(&bytes, &options, budget) {
                    Err(Error::BudgetTooSmallToSniff) => {}
                    Ok((_, end)) if end.ends_with("error=OutOfMemory None") => {}
                    got => {
                        assert_eq!(got, first, "{name}: reads of {buffer_size} bytes in {budget}");
                    }
                }
            }
        }
    }
}
