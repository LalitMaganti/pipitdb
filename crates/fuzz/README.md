# pipitdb-fuzz

Random tables and queries, run through pipitdb and checked against DuckDB,
which also writes the tables' Parquet files. It never ships, so it may use
DuckDB, which the `oracle` feature builds in: that takes about five minutes
the first time. Without it, tables are only in memory and only the checks
that need no oracle run.

```sh
cargo run --profile fuzz -p pipitdb-fuzz --features oracle -- run --minutes 60 --seed 1
```

The `fuzz` profile is `profiling` with overflow checks and debug assertions.
`run` takes `--seed`, `--jobs`, `--minutes` or `--cases`, `--out` and
`--no-oracle`. Case `i` of seed `s` is the same on every machine, for the
same commit. Workers are processes, so a panic ends only a batch; each new
failure is shrunk in processes of its own, and its case and report written
to `failures/` in `--out`, with the commands that reproduce it. The outcomes
are in `summary.txt`.

```sh
cargo run --profile fuzz -p pipitdb-fuzz --features oracle -- repro --seed 1 --case 2642
cargo run --profile fuzz -p pipitdb-fuzz --features oracle -- repro --file failures/1-2642.json
```

Tables have up to 100,000 rows of integers, doubles and strings, leaning on
edge values such as NULL, extreme integers, NaN, -NaN and -0. They're written
as Parquet with random row groups, files, Snappy, dictionaries and INT32
storage, or made kernel `Table`s in memory, as constants, sequences and
dictionaries where they fit. DuckDB's dictionaries fold -0 into 0 and -NaN
into NaN, so files keep them only without dictionaries.

Queries are a typed tree printed as PipeSQL and as DuckDB's SQL, steered by
swarm weights that turn about half the features off. Each case checks one
of: DuckDB's rows, and order after a final `ORDER BY`; NoREC, a filter's
count against a sum of `iif`; the same rows within a small memory budget,
or running out of memory; or damaged files, which may fail but not panic.

pipitdb rejecting what it doesn't support is `unsupported`, and differences
already known or legitimate are `known`, such as the NaN and -0 semantics
#675 and #712 fix: see `classify` and `Runner::run` in `case.rs`.
