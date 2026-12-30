# pipitdb

- Follow [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md). The kernel and pipesql crates are `no_std` + `alloc`. No new dependencies without asking.
- Where pipitdb and Perfetto's trace processor differ measurably, on size or speed, file it in [pipitdb-perfetto](https://github.com/LalitMaganti/pipitdb-perfetto), labelled with the side that should change.
- Don't implement something poorly: leave it out until it can be done well. When a change shows the code should be shaped differently, reshape it now.
- Design for laziness: skip what statistics and dictionaries rule out, and don't read, decode or copy values until something needs them.
- One hard memory budget per query: every allocation counts against it. Over budget, operators spill, partitioned, to a log that can be local or remote; with nothing left to spill, the query fails with an error.
- Steps get column buffers from `Context` by kind (`values`, `indices`, `small`, `bytes`), never from the allocator. Write every byte before it's read.
- The engine works in batches. Integrations, such as Parquet's row groups, convert to and from batches themselves.
- Threads are the executor's job: it runs copies of the work between breakers, so operators aren't written for threads.
- In the kernel and pipesql, use `check!` and `at!`/`at_mut!`, not `assert!` and `[]`. A `check!` is only for bugs in the engine: bad queries, bad data and running out of memory return errors.
- Comment only what isn't obvious, briefly. Comment every field or variant of a type, or none.
- Order parameters from longest-lived to shortest, such as `context, state, batch`.
- Prefer lookup tables to branches, built as a `static` with a `const fn` so they're computed at compile time.
- Prefer a few smoke tests over every combination.
- Develop with `--profile profiling`. `release` measures size.
- Judge speed by whole queries end to end. CI checks their instruction counts against `dev-crates/pipitdb-bench/instructions/ci.json`, and binary size against a budget, through `dev-crates/pipitdb-bench/examples/size.rs`: use new APIs there.
- Commit titles start with the area, such as `kernel:`. Keep PRs small, and stack them on each other with `gh stack`.

Before sending a PR:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release --target wasm32-unknown-unknown --workspace
```

The PR's description gives the numbers `dev-crates/pipitdb-bench/numbers.py BASE HEAD` prints, again after every rebase; CI checks them.
