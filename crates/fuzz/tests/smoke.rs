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
