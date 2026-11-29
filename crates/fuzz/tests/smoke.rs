//! Runs a few cases of a fixed seed, to show the harness works: pipitdb's
//! bugs, which it's for finding, don't fail it, but the harness's do.

#![cfg(not(target_family = "wasm"))]

use std::panic::{AssertUnwindSafe, catch_unwind};

use pipitdb_fuzz::case::{self, Check, Class, Outcome, Runner};

fn runner(name: &str) -> Runner {
    let dir = std::env::temp_dir().join(format!("pipitdb-fuzz-test-{name}-{}", std::process::id()));
    Runner::new(dir, true)
}

#[test]
fn runs_cases() {
    let mut runner = runner("cases");
    let oracle = runner.duck.is_some();
    let passed = (0..40)
        .filter(|&index| {
            let case = case::generate(7, index, oracle);
            // A panic is pipitdb's bug, which a run reports, not the harness's.
            matches!(catch_unwind(AssertUnwindSafe(|| runner.run(&case))), Ok(Outcome::Pass))
        })
        .count();
    assert!(passed > 10, "only {passed} of 40 cases passed");
}

/// A deliberately wrong oracle is caught, so a run that finds nothing has
/// shown it would have.
#[test]
fn catches_a_wrong_oracle() {
    let mut runner = runner("canary");
    if runner.duck.is_none() {
        eprintln!("no oracle: skipped");
        return;
    }
    runner.canary = true;
    let caught = (0..200).any(|index| {
        let mut case = case::generate(11, index, true);
        case.check = Check::Oracle;
        let outcome = catch_unwind(AssertUnwindSafe(|| runner.run(&case)));
        matches!(outcome, Ok(Outcome::Fail { class: Class::WrongResult, .. }))
    });
    assert!(caught);
}
