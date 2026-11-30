# pipitdb

- Follow [TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md).
- The kernel and pipesql crates are `no_std` + `alloc`. No new dependencies without asking.
- Keep code simple and easy to read.
- pipitdb and Perfetto's trace processor should each be the best of both, on size and on speed. Port Perfetto literally, with its structure, interfaces and names, unless pipitdb's way is measurably smaller or faster; then Perfetto should take it too. Each divergence is listed in the PR's description with its measured reason, and has an issue labelled `perfetto-divergence` saying which side should change: `improve-pipitdb` or `improve-perfetto`. `keep` is only for what one side's constraints force, such as pipitdb's memory budget or Perfetto's SQLite host, listed in #175.
- Don't implement something poorly: leave it out until it can be done well.
- Refactor early and often. When a change shows the code should be shaped differently, such as two types that are really one, reshape it now rather than leaving it: later means migrating more code.
- Only add a comment when the code isn't obvious. Keep it as short as it can be, but no shorter, and plain.
- Comment every field of a struct, or variant of an enum, or none of them: never some but not others.
- Group fields and functions by what they do.
- Order parameters from longest-lived to shortest, e.g. `context, state, batch`.
- One small PR at a time.
- Avoid work: design for laziness first. Skip what statistics and dictionaries rule out, and don't read, decode or copy values until something needs them.
- One hard memory budget per query: every allocation counts against it. Over budget, operators spill; with nothing left to spill, the query fails with an error. Parallelism is sized from the budget, never the other way round.
- Design for spilling to remote storage from the start: state that grows with the data is partitioned and appended in blocks to a spill log, which can be local disk or object storage (staged locally, uploaded in large parts, sealed before it's read).
- Steps get every buffer they fill for a batch's column from `Context`, by kind (`values_buffer`, `indices_buffer`, `small_buffer`, `bytes_buffer`), never from the allocator directly, so how column memory is found can change in one place. Its contents are unspecified: write every byte that's read, and don't rely on zeroing.
- The engine works only in batches. An integration that works in bigger units, such as Parquet's row groups or S3's parts, converts to and from batches itself, as cheaply as it can, without the rest knowing.
- Threads are the executor's job, a bonus on a single thread that's already competitive: it runs copies of the work between pipeline breakers, so operators aren't written for threads. A step that holds rows back is a `Breaker`, such as a sort or an aggregation. Breakers will build small local results in each copy and merge them, but merging comes with that executor.
- In the kernel and pipesql, use `check!` instead of `assert!`, and `at!`/`at_mut!` instead of indexing with `[]`: they cost a few bytes in release builds.
- A `check!` is only for bugs in the engine. A query, its data or running out of memory must never reach one: each returns an error.
- Prefer lookup tables to branches. Build them as a `static` with a `const fn`, so they are computed at compile time.
- Prefer a few smoke tests over testing every combination.
- Develop, debug and profile with `--profile profiling`, which is built as `speed` is but with thin LTO, so it rebuilds quickly. `release`, `speed` and `bench` use fat LTO: keep them for size, which `release` measures, and for benchmark numbers.
- Judge speed by whole queries, small and big, run end to end: that's what users wait for. CI checks gungraun's instruction counts of such queries, in `crates/pipitdb-bench/benches/instructions.rs`, against `crates/pipitdb-bench/instructions/ci.json`. Counts differ between machines, so each has its own file there; `ci.json` takes the counts CI prints. A benchmark of one part, such as one operator over a few batches, is for investigating, with criterion in `wall_clock.rs`: don't add one to CI, or shape a design to avoid regressing one.
- Use new APIs from `crates/pipitdb-bench/examples/size.rs`, which CI checks against a size budget per architecture.
- Commit titles are prefixed with the area, e.g. `kernel:`.

Before sending a PR:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release --target wasm32-unknown-unknown --workspace
```

A PR's description gives its numbers as `crates/pipitdb-bench/numbers.py BASE HEAD` prints them, from its own numbers files, and CI checks they match. Write them again after every rebase.
