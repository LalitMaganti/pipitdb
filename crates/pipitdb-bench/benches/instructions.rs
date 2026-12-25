//! Instruction-count benchmarks, run under Valgrind by gungraun. CI fails a PR
//! that makes any of them slower than its base by more than the set limit.
//!
//! Each runs whole queries, small and big, as a user would: what users wait
//! for. Parts measured alone, such as one operator over a few batches, belong
//! in `wall_clock.rs`, to investigate with, not here.

use std::hint::black_box;

use gungraun::prelude::*;
use pipit_kernel::scannable::{Catalog, DynScannable};
use pipit_parquet::codecs::Codecs;
use pipitdb::io::Source;
use pipitdb::io::file::FileSource;
use pipitdb_bench::Ready;

#[library_benchmark]
#[bench::typical(pipitdb_bench::queries(100))]
fn query(source: String) -> u32 {
    black_box(pipitdb_bench::count_query_nodes(black_box(&source)))
}

library_benchmark_group!(name = parser_group, benchmarks = [query]);

/// Finds one row of a small table by its id, from the query's text.
const POINT: &str = "FROM t |> WHERE id = 42 |> SELECT a, b";

/// Joins a small table to itself: what a join costs besides its rows.
const JOIN: &str = "FROM t |> JOIN (FROM t |> SELECT id AS k, c AS d) ON b = k |> SELECT a, d";

/// Finds one row by its id, then joins it.
const POINT_JOIN: &str = "FROM t |> WHERE id = 42 \
    |> JOIN (FROM t |> SELECT id AS k, c AS d) ON b = k |> SELECT a, d";

/// As `JOIN`, with a build side of no rows.
const JOIN_EMPTY: &str =
    "FROM t |> JOIN (FROM t |> WHERE id < 0 |> SELECT id AS k, c AS d) ON b = k |> SELECT a, d";

// `empty` reads every column of a table of no rows: what any query costs
// before it reads a row.
#[library_benchmark]
#[bench::empty(pipitdb_bench::small_table(0), "FROM t")]
#[bench::point(pipitdb_bench::small_table(100), POINT)]
#[bench::join(pipitdb_bench::small_table(100), JOIN)]
#[bench::point_join(pipitdb_bench::small_table(100), POINT_JOIN)]
#[bench::join_empty(pipitdb_bench::small_table(100), JOIN_EMPTY)]
fn small(catalog: &'static dyn Catalog, query: &str) -> u64 {
    black_box(pipitdb_bench::plan_and_run(black_box(catalog), black_box(query)))
}

library_benchmark_group!(name = small_group, benchmarks = [small]);

// Perfetto's `filter_benchmark.cc`, on the same 2^20 rows, planned first.
#[library_benchmark]
#[bench::eq_uint32(pipitdb_bench::perfetto_filter_plan(0))]
#[bench::lt_int64(pipitdb_bench::perfetto_filter_plan(1))]
#[bench::eq_nullable(pipitdb_bench::perfetto_filter_plan(2))]
#[bench::eq_string(pipitdb_bench::perfetto_filter_plan(3))]
fn perfetto_filter(mut ready: Ready) -> u64 {
    black_box(black_box(&mut ready).run())
}

library_benchmark_group!(name = perfetto_filter_group, benchmarks = [perfetto_filter]);

// 64K slices joined to 4K threads by id: stored as a sequence, shuffled, or
// spread far apart.
#[library_benchmark]
#[bench::slice_thread(pipitdb_bench::join_plan(1 << 16, 1 << 12, pipitdb_bench::Joined::Ids))]
#[bench::shuffled(pipitdb_bench::join_plan(1 << 16, 1 << 12, pipitdb_bench::Joined::Shuffled))]
#[bench::spread(pipitdb_bench::join_plan(1 << 16, 1 << 12, pipitdb_bench::Joined::Spread))]
fn join(mut ready: Ready) -> u64 {
    black_box(black_box(&mut ready).run())
}

library_benchmark_group!(name = join_group, benchmarks = [join]);

/// The table `hits`, over ClickBench's first file.
struct Hits(DynScannable<'static>);

impl Catalog for Hits {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        (name == "hits").then_some(&self.0)
    }
}

/// The query called `name` in `clickbench/queries.tsv`, over ClickBench's
/// first file as `hits`, compiled and lowered. The file is `hits_0.parquet`
/// in `$PIPIT_CLICKBENCH`, by default `target/clickbench`, where
/// `clickbench/fetch.sh` downloads and checks it. `None` without it, unless
/// `$PIPIT_CLICKBENCH` says where it should be, as in CI: anything else
/// failing is a broken benchmark, not one to skip.
#[expect(clippy::expect_used, reason = "a benchmark can't run without its input")]
fn hits_query(name: &str) -> Option<Ready> {
    let set = std::env::var("PIPIT_CLICKBENCH").ok();
    let dir = set.clone().unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/clickbench").to_string()
    });
    let path = format!("{dir}/hits_0.parquet");
    if set.is_none() && !std::path::Path::new(&path).exists() {
        return None;
    }
    let file: &'static FileSource =
        Box::leak(Box::new(FileSource::open(&path).expect("clickbench/fetch.sh fetched it")));
    let env = pipitdb_bench::env();
    let table = pipitdb_bench::open_parquet(env, &Codecs, &[(0, file)]).expect("a Parquet file");
    let hits = Hits(DynScannable::new(env, table).expect("allocates"));
    let query = pipitdb_bench::real::clickbench_query(name).expect("a query pipitdb runs");
    Some(
        pipitdb_bench::plan_with_files(
            Box::leak(Box::new(hits)),
            vec![file as &'static dyn Source],
            query,
        )
        .expect("compiles"),
    )
}

// ClickBench's filters and aggregations over its first file, a million rows. 0 without the
// file, which CI fetches. The file is sorted by `CounterID`, so `fCounter`'s
// 78,186 rows and `fCounterFew`'s 10 are each one run. (gungraun allows no
// doc comment here.)
#[library_benchmark]
#[bench::f1(hits_query("f1"))]
#[bench::f_adv(hits_query("fAdv"))]
#[bench::f40(hits_query("f40"))]
#[bench::f41(hits_query("f41"))]
#[bench::f_phone(hits_query("fPhone"))]
#[bench::f_ipad(hits_query("fIpad"))]
#[bench::f_search(hits_query("fSearch"))]
#[bench::f_google(hits_query("fGoogle"))]
#[bench::f_counter(hits_query("fCounter"))]
#[bench::f_counter_few(hits_query("fCounterFew"))]
#[bench::g_adv(hits_query("gAdv"))]
#[bench::g_region(hits_query("gRegion"))]
#[bench::g_window(hits_query("gWindow"))]
#[bench::g_user(hits_query("gUser"))]
#[bench::q8(hits_query("8"))]
#[bench::q10(hits_query("10"))]
#[bench::q12(hits_query("12"))]
#[bench::q14(hits_query("14"))]
#[bench::q15(hits_query("15"))]
#[bench::q24t(hits_query("24t"))]
#[bench::q25(hits_query("25"))]
fn clickbench(ready: Option<Ready>) -> u64 {
    ready.map_or(0, |mut ready| black_box(black_box(&mut ready).run()))
}

library_benchmark_group!(name = clickbench_group, benchmarks = [clickbench]);
/// Tables by name, each the Parquet files named after it.
struct Tables(Vec<(String, DynScannable<'static>)>);

impl Catalog for Tables {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        self.0.iter().find(|(table, _)| table == name).map(|(_, table)| table)
    }
}

/// The tables of TPC suite `suite`, `tpch` or `tpcds`, and the PipeSQL of its
/// query `number`. The tables are `tpc/generate.py`'s Parquet files at scale
/// 0.01, in `$PIPIT_TPC/SUITE`, by default `target/tpc`. `None` without them,
/// unless `$PIPIT_TPC` says where they should be, as in CI.
#[expect(clippy::expect_used, reason = "a benchmark can't run without its input")]
fn tpc(
    suite: &str,
    number: &str,
) -> Option<(&'static dyn Catalog, Vec<&'static dyn Source>, &'static str)> {
    let set = std::env::var("PIPIT_TPC").ok();
    let dir = set
        .clone()
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/tpc").to_string());
    let dir = std::path::Path::new(&dir).join(suite);
    if set.is_none() && !dir.exists() {
        return None;
    }
    let env = pipitdb_bench::env();
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("tpc/generate.py wrote the suite")
        .map(|entry| entry.expect("a file").path())
        .collect();
    paths.sort();
    let mut tables = Vec::new();
    let mut files: Vec<&'static dyn Source> = Vec::new();
    for path in paths {
        let name = path.file_stem().expect("a file").to_string_lossy().into_owned();
        let file: &'static FileSource =
            Box::leak(Box::new(FileSource::open(&path).expect("readable")));
        let id = u32::try_from(files.len()).expect("few files");
        files.push(file);
        let table =
            pipitdb_bench::open_parquet(env, &Codecs, &[(id, file)]).expect("a Parquet file");
        tables.push((name, DynScannable::new(env, table).expect("allocates")));
    }
    let query = pipitdb_bench::real::tpc_query(suite, number).expect("a query pipitdb runs");
    Some((Box::leak(Box::new(Tables(tables))), files, query))
}

/// Compiles, plans and runs `query` over `catalog`, as a user would.
#[expect(clippy::expect_used, reason = "a benchmark of a query that fails is broken")]
fn run_query(catalog: &'static dyn Catalog, files: Vec<&'static dyn Source>, query: &str) -> u64 {
    let mut ready = pipitdb_bench::plan_with_files(black_box(catalog), files, black_box(query))
        .expect("compiles");
    ready.run()
}

// TPC-H's and TPC-DS's queries that pipitdb runs, at scale 0.01: realistic
// small queries, end to end. 0 without the data, which CI generates. (gungraun
// allows no doc comment here.)
type TpcInput = (&'static dyn Catalog, Vec<&'static dyn Source>, &'static str);

#[library_benchmark]
#[bench::q1(tpc("tpch", "1"))]
#[bench::q3(tpc("tpch", "3"))]
#[bench::q5(tpc("tpch", "5"))]
#[bench::q7(tpc("tpch", "7"))]
#[bench::q8(tpc("tpch", "8"))]
#[bench::q10(tpc("tpch", "10"))]
#[bench::q12(tpc("tpch", "12"))]
#[bench::q13(tpc("tpch", "13"))]
#[bench::q14(tpc("tpch", "14"))]
fn tpch(query: Option<TpcInput>) -> u64 {
    query.map_or(0, |(catalog, files, query)| black_box(run_query(catalog, files, query)))
}

#[library_benchmark]
#[bench::q3(tpc("tpcds", "3"))]
#[bench::q7(tpc("tpcds", "7"))]
#[bench::q25(tpc("tpcds", "25"))]
#[bench::q26(tpc("tpcds", "26"))]
#[bench::q42(tpc("tpcds", "42"))]
#[bench::q43(tpc("tpcds", "43"))]
#[bench::q50(tpc("tpcds", "50"))]
#[bench::q52(tpc("tpcds", "52"))]
#[bench::q55(tpc("tpcds", "55"))]
#[bench::q72(tpc("tpcds", "72"))]
#[bench::q91(tpc("tpcds", "91"))]
#[bench::q96(tpc("tpcds", "96"))]
fn tpcds(query: Option<TpcInput>) -> u64 {
    query.map_or(0, |(catalog, files, query)| black_box(run_query(catalog, files, query)))
}

library_benchmark_group!(name = tpc_group, benchmarks = [tpch, tpcds]);
// gungraun clears benchmarks' environment: `PIPIT_CLICKBENCH` and `PIPIT_TPC`
// say where the ClickBench file and the TPC data are, and that they must be
// there.
main!(
    config = LibraryBenchmarkConfig::default()
        .pass_through_env("PIPIT_CLICKBENCH")
        .pass_through_env("PIPIT_TPC");
    library_benchmark_groups = parser_group,
    small_group,
    perfetto_filter_group,
    join_group,
    clickbench_group,
    tpc_group
);
