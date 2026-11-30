//! Runs cases through a file whose reads pend, once per range or at random,
//! and compares each with a run through one that doesn't. Skipped without a
//! Python that has DuckDB, which writes the files. `PIPIT_PENDING_CASES`
//! says how many, 200 by default.

#![cfg(not(target_family = "wasm"))]

#[test]
fn pending_runs_give_the_rows_plain_ones_do() {
    let python = std::env::var("PIPIT_FUZZ_PYTHON").unwrap_or_else(|_| "python3".into());
    let has_duckdb = std::process::Command::new(&python).args(["-c", "import duckdb"]).status();
    if !has_duckdb.is_ok_and(|s| s.success()) {
        eprintln!("no Python with duckdb: skipped");
        return;
    }
    let cases: u32 = std::env::var("PIPIT_PENDING_CASES").map_or(200, |n| n.parse().unwrap());
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let compared = (0..cases)
        .filter(|case| {
            let bytes: Vec<u8> = (0..64)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (state >> 56) as u8
                })
                .collect();
            pipitdb_fuzz::check_pending(&bytes, [0, 100, 220][*case as usize % 3])
        })
        .count();
    eprintln!("compared {compared} of {cases}");
    assert!(compared * 2 > cases as usize, "only {compared} of {cases} cases were compared");
}
