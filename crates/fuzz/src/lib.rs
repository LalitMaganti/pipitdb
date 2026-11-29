//! Fuzzes pipitdb against DuckDB: each input of the fuzzer's becomes tables
//! DuckDB writes as Parquet and a query both run, and their rows must agree.
//! See README.md.

#![cfg(not(target_family = "wasm"))]
// A panic is how a harness reports what it finds.
#![allow(clippy::unwrap_used, clippy::expect_used)]

pub mod generate;
pub mod run;

use std::sync::{Mutex, Once};

use pipit_kernel::error::Error;

use crate::run::{Oracle, Outcome};

/// DuckDB, and which datasets it has made.
static ORACLE: Mutex<Option<(Oracle, Vec<bool>)>> = Mutex::new(None);

/// The case being checked, which a panic prints, as one inside pipitdb
/// doesn't say.
static CASE: Mutex<String> = Mutex::new(String::new());

static HOOK: Once = Once::new();

/// A smaller budget each case is also run within: it must give the same
/// rows, or fail for want of memory.
const SMALL_BUDGET: usize = 4 << 20;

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
    *CASE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = format!(
        "PipeSQL: {}\nDuckDB:  {}\n\nTables:\n{}",
        case.pipesql,
        case.sql,
        case.setup.join(";\n")
    );
    let mut oracle = ORACLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (oracle, made) =
        oracle.get_or_insert_with(|| (Oracle::start(), vec![false; generate::DATASETS]));
    if !made[case.dataset] {
        for statement in &case.setup {
            if let Err(e) = oracle.run(statement) {
                panic!("the harness wrote tables DuckDB rejects: {e}\n{statement}");
            }
        }
        made[case.dataset] = true;
    }
    let (pipesql, theirs) = match oracle.rows(&case.sql) {
        Ok(None) => {
            (case.summary.0.as_str(), oracle.rows(&case.summary.1).map(Option::unwrap_or_default))
        }
        theirs => (case.pipesql.as_str(), theirs.map(Option::unwrap_or_default)),
    };
    let ours = match run::pipitdb(&case, pipesql, 1 << 30) {
        Outcome::Rows(rows) => rows,
        Outcome::Rejected => return false,
        // Not taken, or allowed to fail: with laziness unspecified, whether
        // an overflow fails a query depends on what's still being read.
        Outcome::Failed(e) if rejected(e) || e == Error::Overflow => return false,
        Outcome::Failed(e) => panic!("pipitdb failed with {e:?}\n{pipesql}"),
    };
    let theirs = match theirs {
        Ok(rows) => rows,
        Err(e) if e.contains("Out of Range") || e.contains("overflow") => return false,
        Err(e) => {
            panic!("the harness wrote SQL DuckDB rejects: {e}\n{}\n{}", case.pipesql, case.sql)
        }
    };
    run::compare(&case, pipesql, &ours, &theirs);
    if !case.small {
        return true;
    }
    match run::pipitdb(&case, pipesql, SMALL_BUDGET) {
        Outcome::Rows(rows) => run::compare(&case, pipesql, &rows, &theirs),
        Outcome::Failed(Error::OutOfMemory) => {}
        Outcome::Failed(e) => panic!("pipitdb failed with {e:?} in a small budget\n{pipesql}"),
        Outcome::Rejected => panic!("pipitdb rejected in a small budget what it took in a big one"),
    }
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
