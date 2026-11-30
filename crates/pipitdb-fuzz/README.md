# pipitdb-fuzz

Checks pipitdb against DuckDB. Each input of the fuzzer's becomes a query, as
PipeSQL and as DuckDB's SQL, over one of 64 tables of integers, doubles and
strings, with nulls, NaNs, -0 and extremes. pipitdb reads each table as a
Parquet file DuckDB writes. A panic in pipitdb, or rows other than DuckDB's,
is a failure.

It starts small, and grows as each part earns its place:
- `WHERE`, `SELECT` and `AGGREGATE` with `count(*)`, and `count`, `sum`,
  `min` and `max`, of all values or `DISTINCT` ones;
- columns, literals, `NULL`, `+`, `-`, `*`, `CASE`, comparisons, `IS NULL`,
  `IN`, `LIKE`, `NOT`, `AND` and `OR`;
- `length`, `octet_length`, `instr`, `lower`, `upper`, `substr`, `trim`
  and `replace`;
- rows compared in any order.

The grammar writes both dialects at once, one rule per type, so each query
is typed by construction.

## Running

DuckDB runs in Python, as `oracle.py`, at the version CI pins:

```sh
python3 -m venv ~/.cache/pipitdb-fuzz-venv
~/.cache/pipitdb-fuzz-venv/bin/pip install duckdb==1.5.6
export PIPIT_FUZZ_PYTHON=~/.cache/pipitdb-fuzz-venv/bin/python
```

Fuzzing needs a nightly toolchain and `cargo install cargo-fuzz`. The
release profile's fat LTO breaks libFuzzer's coverage, so turn it off:

```sh
CARGO_PROFILE_RELEASE_LTO=false cargo +nightly fuzz run --fuzz-dir crates/pipitdb-fuzz \
  --features libfuzzer differential corpus -- -max_len=64 -len_control=0 -jobs=12 -workers=12
```

A failure prints its query and its table's DuckDB statements. Run its saved
input again with `... fuzz run ... differential crash-HASH`, or shrink it
with `cargo fuzz tmin`.

`cargo test -p pipitdb-fuzz` runs 400 cases, if a Python with DuckDB is
found.

The `pending` target, and its test of 200 cases, checks pipitdb against
itself: each case runs through a file whose reads pend, once per range and
at random, and its rows must be a plain run's, in the same order. The
target's first byte is the chance, out of 256, that any read pends.
`PIPIT_PENDING_CASES` sets how many cases the test runs.

An overflow is skipped: whether a query fails on one is unspecified, as
evaluation is lazy.
