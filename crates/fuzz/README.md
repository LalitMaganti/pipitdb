# pipitdb-fuzz

Checks pipitdb against DuckDB. Each input of the fuzzer's becomes a query, as
PipeSQL and as DuckDB's SQL, over one of 64 sets of tables. pipitdb reads the
tables as Parquet files DuckDB writes, and the rows both give must agree. A
panic in pipitdb, or a wrong row, is a failure.

The grammar writes both dialects at once, one rule per type, so every query
is typed by construction. Where PipeSQL and DuckDB differ, DuckDB's side is
written to mean PipeSQL's: macros for division by 0, casts for literals,
`<> 0` for a number as a condition.

## Running

DuckDB runs in Python, as `oracle.py`, pinned to the version CI's TPC data
uses:

```sh
python3 -m venv ~/.cache/pipitdb-fuzz-venv
~/.cache/pipitdb-fuzz-venv/bin/pip install duckdb==1.5.6
export PIPIT_FUZZ_PYTHON=~/.cache/pipitdb-fuzz-venv/bin/python
```

Fuzzing needs a nightly toolchain and `cargo install cargo-fuzz`. The
release profile's fat LTO breaks libFuzzer's coverage, so turn it off:

```sh
CARGO_PROFILE_RELEASE_LTO=false cargo +nightly fuzz run --fuzz-dir crates/fuzz \
  --features libfuzzer differential corpus -- -max_len=128 -len_control=0 -jobs=12 -workers=12
```

A failure prints its query, its tables' DuckDB statements, and both
engines' rows. Run the saved input again with
`... fuzz run ... differential crash-HASH`, or shrink it with `cargo fuzz tmin`.

`cargo test -p pipitdb-fuzz` runs 400 cases, if a Python with DuckDB is
found, to check the harness's queries are ones both engines take.

## What it leaves out

- `_` in `LIKE`: pipitdb's matches one byte, as Perfetto's globs do, and
  DuckDB's one character.
- `sum` and `avg` of doubles, whose rounding depends on the order rows are
  added in.
- Where a `LIMIT` without an `ORDER BY` of every column cuts, only the row
  count is compared.
- More than 1,000 rows: their count, and each column's count, distinct
  count, least and greatest, are compared instead.
- An overflow: whether a query fails on one is unspecified, as evaluation
  is lazy.
