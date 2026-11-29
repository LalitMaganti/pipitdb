//! Fuzzes pipitdb against DuckDB: each input of the fuzzer's becomes a query
//! both run over one table, and their rows must agree. See README.md.

#![cfg(not(target_family = "wasm"))]
// A panic is how a harness reports what it finds.
#![allow(clippy::unwrap_used, clippy::expect_used)]

pub mod generate;
pub mod run;

use std::sync::{Mutex, Once, PoisonError};

use pipit_kernel::error::Error;

use crate::run::Oracle;

/// DuckDB, and which datasets it has made.
static ORACLE: Mutex<Option<(Oracle, Vec<bool>)>> = Mutex::new(None);

/// The case being checked, which a panic prints, as one in pipitdb doesn't.
static CASE: Mutex<String> = Mutex::new(String::new());

static HOOK: Once = Once::new();

/// Checks the case `bytes` make, panicking with it if pipitdb is wrong.
/// Returns whether it was compared, rather than skipped.
pub fn check(bytes: &[u8]) -> bool {
    let dir = std::env::temp_dir().join(format!("pipitdb-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let case = generate::generate(bytes, dir.to_str().unwrap());
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        // Before the hook it wraps, as libFuzzer's aborts.
        std::panic::set_hook(Box::new(move |info| {
            eprintln!("While checking:\n{}\n", CASE.lock().map(|c| c.clone()).unwrap_or_default());
            default(info);
        }));
    });
    *CASE.lock().unwrap_or_else(PoisonError::into_inner) = format!(
        "PipeSQL: {}\nDuckDB:  {}\n\nTable:\n{}",
        case.pipesql,
        case.sql,
        case.setup.join(";\n")
    );
    let mut oracle = ORACLE.lock().unwrap_or_else(PoisonError::into_inner);
    let (oracle, made) =
        oracle.get_or_insert_with(|| (Oracle::start(), vec![false; generate::DATASETS]));
    if !made[case.dataset] {
        for statement in &case.setup {
            if let Err(e) = oracle.rows(statement) {
                panic!("the harness wrote a table DuckDB rejects: {e}");
            }
        }
        made[case.dataset] = true;
    }
    let theirs = oracle.rows(&case.sql);
    let ours = match run::pipitdb(&case) {
        Ok(rows) => rows,
        // Not taken, or allowed to fail: with laziness unspecified, whether
        // an overflow fails a query depends on what's still being read.
        Err(pipitdb::Error::Query(_)) => return false,
        Err(pipitdb::Error::Run(e)) if rejected(e) || e == Error::Overflow => return false,
        Err(pipitdb::Error::Run(e)) => panic!("pipitdb failed with {e:?}"),
    };
    let theirs = match theirs {
        Ok(rows) => rows,
        // As an overflow, or a `sum` too big to cast to 64 bits.
        Err(e) if e.to_lowercase().contains("out of range") || e.contains("overflow") => {
            return false;
        }
        Err(e) => panic!("the harness wrote SQL DuckDB rejects: {e}"),
    };
    run::compare(&ours, &theirs);
    true
}

/// Whether `e` is preparing's way of not taking a query.
fn rejected(e: Error) -> bool {
    matches!(
        e,
        Error::Unsupported
            | Error::WrongType(_)
            | Error::TooDeep
            | Error::TooLarge
            | Error::NotInScope
    )
}
