//! Queries over files whose reads pend give the rows, in order, that queries
//! over files that don't pend give.

use pipit_io::pending::PendingSource;
use pipitdb::{Builder, ByteSource, Database, Error, Ready, RunError, Value};

/// Tables of Parquet files, by name, each of its files.
const TABLES: [(&str, &[&[u8]]); 6] = [
    ("s", &[include_bytes!("../../pipitdb-parquet/tests/data/small.parquet")]),
    ("n", &[include_bytes!("../../pipitdb-parquet/tests/data/nulls.parquet")]),
    ("d", &[include_bytes!("../../pipitdb-parquet/tests/data/dict.parquet")]),
    ("t", &[include_bytes!("../../pipitdb-parquet/tests/data/types.parquet")]),
    ("m", &[include_bytes!("../../pipitdb-parquet/tests/data/mixed.parquet")]),
    (
        "nd",
        &[
            include_bytes!("../../pipitdb-parquet/tests/data/nulls.parquet"),
            include_bytes!("../../pipitdb-parquet/tests/data/dict.parquet"),
        ],
    ),
];

/// Filters whose columns are loaded lazily, aggregations, sorts, `TopK`s,
/// joins of each kind, and aggregations over aggregations.
const QUERIES: &[&str] = &[
    "FROM s |> WHERE id % 7 = 3 |> SELECT id, name",
    "FROM n |> WHERE quarter > 2 |> SELECT name, id",
    "FROM t |> WHERE a > 0 |> SELECT u, b",
    "FROM m |> SELECT id, name, n",
    "FROM nd |> WHERE id < 100 OR id > 4990 |> SELECT name, quarter",
    "FROM s |> WHERE name LIKE '%9' |> SELECT id, half",
    "FROM d |> AGGREGATE count(*) AS c, min(id) AS lo GROUP BY name |> ORDER BY name",
    "FROM nd |> AGGREGATE count(*) AS c, sum(id) AS s GROUP BY quarter |> ORDER BY quarter",
    "FROM s |> AGGREGATE count(DISTINCT name) AS c, count(DISTINCT half) AS h",
    "FROM d |> AGGREGATE count(*) AS c GROUP BY quarter |> AGGREGATE sum(c) AS t, max(c) AS m",
    "FROM s |> ORDER BY id DESC |> LIMIT 10",
    "FROM n |> ORDER BY name, id |> LIMIT 50 |> SELECT id",
    "FROM nd |> ORDER BY id |> LIMIT 7 |> SELECT name",
    "FROM t |> ORDER BY b DESC |> LIMIT 3",
    "FROM s |> ORDER BY name DESC, id |> SELECT id",
    "FROM s |> JOIN n ON s.id = n.id |> WHERE n.quarter = 1 |> SELECT s.name, n.name",
    "FROM s |> LEFT JOIN m ON s.id = m.id |> AGGREGATE count(*) AS c, count(m.name) AS k",
    "FROM n |> CROSS JOIN m |> WHERE m.id < 3 AND n.id < 5 |> SELECT n.id, m.name",
    "FROM m |> JOIN d ON m.id = d.id |> ORDER BY d.name DESC |> SELECT m.name, d.name",
    "FROM t |> JOIN d ON t.b = d.id |> AGGREGATE count(*) AS c, sum(t.a) AS a GROUP BY d.quarter",
];

/// A database of `TABLES`, opened by `open`, given each table's index.
fn database(open: impl Fn(usize) -> Vec<Box<dyn ByteSource>> + 'static) -> Builder<'static> {
    let open = move |location: &str| {
        let name = location.trim_start_matches("files://").trim_end_matches(".parquet");
        let Some(table) = TABLES.iter().position(|&(table, _)| table == name) else {
            return Err(Error::Open(name.into()));
        };
        Ok(open(table))
    };
    Builder::with_env(pipit_testing::env()).source("files", open)
}

/// `f`'s result once it doesn't pend, calling `feed` each time it does,
/// which must have fed something.
fn fed<T>(
    feed: &dyn Fn() -> bool,
    mut f: impl FnMut() -> Result<Ready<T>, Error>,
) -> Result<T, Error> {
    loop {
        match f()? {
            Ready::Now(done) => return Ok(done),
            Ready::Later(_) => assert!(feed(), "pended with nothing to feed"),
        }
    }
}

/// `db` with `TABLES` added.
fn added(mut db: Database<'static>, feed: &dyn Fn() -> bool) -> Database<'static> {
    for (name, _) in TABLES {
        let added = fed(feed, || db.poll_add(name, &format!("files://{name}.parquet")));
        assert!(added.is_ok(), "{name}: {added:?}");
    }
    db
}

/// The rows of `query`, read one at a time, feeding each time they pend.
fn rows(db: &Database, query: &str, feed: &dyn Fn() -> bool) -> Result<Vec<Vec<Value>>, Error> {
    let mut statement = db.prepare(query)?;
    let width = statement.column_names().len();
    let mut rows = statement.query()?;
    let mut out = Vec::new();
    loop {
        match rows.poll_next()? {
            Ready::Now(Some(row)) => {
                out.push((0..width).map(|c| row.get(c)).collect::<Result<_, _>>()?);
            }
            Ready::Now(None) => return Ok(out),
            Ready::Later(_) => assert!(feed(), "pended with nothing to feed"),
        }
    }
}

fn plain() -> Database<'static> {
    let open = |table: usize| {
        let files = TABLES[table].1.iter();
        files.map(|&bytes| Box::new(bytes) as Box<dyn ByteSource>).collect()
    };
    added(database(open).build(), &|| false)
}

/// A table whose files share one source, which frees what's fed when a
/// footer is read, is added: a footer read once isn't read again.
#[test]
fn adds_files_that_share_a_source_that_frees() {
    for (seed, chance) in [(0, 0), (1, 64), (2, 200)] {
        let source = PendingSource::random(TABLES[0].1[0], seed, chance);
        let opened = source.clone();
        let open = move |_| {
            let file = || Box::new(opened.clone()) as Box<dyn ByteSource>;
            vec![file(), file(), file()]
        };
        let mut db = database(open).build();
        fed(&|| source.feed(), || db.poll_add("s", "files://s.parquet")).unwrap();
        let count = rows(&db, "FROM s |> AGGREGATE count(*) AS n", &|| source.feed()).unwrap();
        let one = rows(&plain(), "FROM s |> AGGREGATE count(*) AS n", &|| false).unwrap();
        let Value::Int64(one) = one[0][0] else { panic!() };
        assert_eq!(count, vec![vec![Value::Int64(3 * one)]]);
    }
}

/// A source that pends can't be read without polling: `add` and `next`
/// fail, and their poll forms go on where they stopped.
#[test]
fn only_polling_waits_for_sources_that_pend() {
    let source = PendingSource::once(TABLES[0].1[0]);
    let opened = source.clone();
    let open = move |_| vec![Box::new(opened.clone()) as Box<dyn ByteSource>];
    let mut db = database(open).build();
    let unsupported = Err(Error::Run(RunError::Unsupported));
    assert_eq!(db.add("s", "files://s.parquet"), unsupported);
    assert!(db.prepare("FROM s").is_err());
    fed(&|| source.feed(), || db.poll_add("s", "files://s.parquet")).unwrap();
    let query = "FROM s |> WHERE id % 7 = 3 |> AGGREGATE count(*) AS n";
    assert!(matches!(db.query(query), Err(Error::Run(RunError::Unsupported))));
    let mut statement = db.prepare(query).unwrap();
    let mut rows = statement.query().unwrap();
    assert!(matches!(rows.next(), Err(Error::Run(RunError::Unsupported))));
    let first = fed(&|| source.feed(), || {
        Ok(match rows.poll_next()? {
            Ready::Now(row) => Ready::Now(row.is_some()),
            Ready::Later(wait) => Ready::Later(wait),
        })
    });
    assert_eq!(first, Ok(true));
}

/// Through sources that pend each range once, or at random, every query
/// gives the rows it does through sources that don't.
#[test]
fn queries_over_sources_that_pend_give_the_same_rows() {
    let plain = plain();
    for (seed, chance) in [(0, 0), (1, 64), (2, 200)] {
        let sources: Vec<Vec<PendingSource>> = TABLES
            .iter()
            .map(|(_, files)| {
                files.iter().map(|b| PendingSource::random(b, seed, chance)).collect()
            })
            .collect();
        let opened = sources.clone();
        let open = move |table: usize| {
            let files = opened[table].iter();
            files.map(|source| Box::new(source.clone()) as Box<dyn ByteSource>).collect()
        };
        let feed = || sources.iter().flatten().filter(|source| source.feed()).count() > 0;
        let db = added(database(open).build(), &feed);
        for query in QUERIES {
            let expected = rows(&plain, query, &|| false).unwrap();
            assert_eq!(rows(&db, query, &feed).unwrap(), expected, "{query}, chance {chance}");
        }
        let pends: u64 = sources.iter().flatten().map(PendingSource::pends).sum();
        eprintln!("chance {chance}: {} queries, {pends} pends", QUERIES.len());
    }
}

/// A database of `files`, opened by `open`, given each file's index.
fn of(
    files: &[(String, &'static [u8])],
    names: &[String],
    open: impl Fn(usize) -> Box<dyn ByteSource> + 'static,
    feed: &dyn Fn() -> bool,
) -> Database<'static> {
    let tables: Vec<String> = files.iter().map(|(name, _)| name.clone()).collect();
    let open = move |location: &str| {
        let name = location.trim_start_matches("files://");
        let files = tables.iter().enumerate().filter(|(_, table)| *table == name);
        Ok(files.map(|(i, _)| open(i)).collect())
    };
    let mut db = Builder::with_env(pipit_testing::env()).source("files", open).build();
    for name in names {
        let added = fed(feed, || db.poll_add(name, &format!("files://{name}")));
        assert!(added.is_ok(), "{name}: {added:?}");
    }
    db
}

/// As above, for a suite's queries over files on disk, if given:
/// `PIPIT_PENDING_QUERIES`, a file of them as `clickbench/queries.tsv` is;
/// `PIPIT_PENDING_FILES`, each a table named after it, less a trailing `_N`;
/// and `PIPIT_PENDING_CHANCES`, how likely reads are to pend at random, out
/// of 256, as `0,64`. Queries pipitdb doesn't take are skipped.
#[test]
#[cfg_attr(miri, ignore = "Miri can't read real files")]
fn suite_queries_over_sources_that_pend_give_the_same_rows() {
    let (Ok(queries), Ok(paths)) =
        (std::env::var("PIPIT_PENDING_QUERIES"), std::env::var("PIPIT_PENDING_FILES"))
    else {
        return;
    };
    let chances = std::env::var("PIPIT_PENDING_CHANCES").unwrap_or_else(|_| "0".into());
    let queries = std::fs::read_to_string(queries).unwrap();
    let files: Vec<(String, &'static [u8])> = paths
        .split_whitespace()
        .map(|path| {
            let stem = std::path::Path::new(path).file_stem().unwrap().to_string_lossy();
            let trimmed = stem.trim_end_matches(|c: char| c.is_ascii_digit());
            let name = trimmed.strip_suffix('_').unwrap_or(&stem).to_string();
            (name, &*std::fs::read(path).unwrap().leak())
        })
        .collect();
    let mut names: Vec<String> = files.iter().map(|(name, _)| name.clone()).collect();
    names.dedup();
    let bytes: Vec<&'static [u8]> = files.iter().map(|&(_, bytes)| bytes).collect();
    let plain = of(&files, &names, move |i| Box::new(bytes[i]), &|| false);
    for chance in chances.split(',').map(|c| c.parse::<u32>().unwrap()) {
        let sources: Vec<PendingSource> =
            files.iter().map(|(_, bytes)| PendingSource::random(bytes, 7, chance)).collect();
        let feed = || sources.iter().filter(|source| source.feed()).count() > 0;
        let opened = sources.clone();
        let pending = of(&files, &names, move |i| Box::new(opened[i].clone()), &feed);
        let (mut compared, before) = (0, sources.iter().map(PendingSource::pends).sum::<u64>());
        for line in queries.lines() {
            let mut fields = line.split('\t');
            let (Some(id), Some(query)) = (fields.next(), fields.next()) else { continue };
            let Ok(expected) = rows(&plain, query, &|| false) else { continue };
            let got = rows(&pending, query, &feed).unwrap();
            assert!(got == expected, "query {id}, chance {chance}");
            compared += 1;
        }
        let pends = sources.iter().map(PendingSource::pends).sum::<u64>() - before;
        eprintln!("chance {chance}: {compared} queries compared, {pends} pends");
    }
}
