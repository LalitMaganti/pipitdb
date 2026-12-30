//! The easy path, end to end: a table of a local file, of files a pattern
//! names, and of a file served over HTTP, fetched with ureq.

use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};

use pipitdb::{Database, Value};

const SMALL: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../pipitdb-parquet/tests/data/small.parquet");
const NULLS: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../pipitdb-parquet/tests/data/nulls.parquet");

#[test]
fn unions_and_excepts_parquet_files() {
    let mut db = Database::builder().build();
    db.add("a", SMALL).unwrap();
    db.add("b", NULLS).unwrap();
    db.add("c", SMALL).unwrap();

    // Filtered UNION ALL with a lazy string column on the right branch:
    // the right stream suspends in `Load` while `Union::finish` polls it.
    let left = db.query("SELECT id, name FROM a WHERE id < 100").unwrap();
    let right = db.query("SELECT id, name FROM b WHERE id IS NOT NULL AND id < 50").unwrap();
    let union_filtered = db
        .query(
            "SELECT id, name FROM a WHERE id < 100 \
             UNION ALL \
             SELECT id, name FROM b WHERE id IS NOT NULL AND id < 50",
        )
        .unwrap();
    assert_eq!(union_filtered.rows.len(), left.rows.len() + right.rows.len());

    // Unfiltered multi-column UNION ALL: right stream suspends mid-batch
    // between column reads while `Union::finish` polls it.
    let union_all = db.query("SELECT id, name FROM a UNION ALL SELECT id, name FROM b").unwrap();
    assert_eq!(union_all.rows.len(), 10_000);

    // Nested EXCEPT over three Parquet tables.
    let except = db
        .query(
            "SELECT id FROM a WHERE id < 20 \
             EXCEPT SELECT id FROM b WHERE id < 10 \
             EXCEPT SELECT id FROM c WHERE id >= 15",
        )
        .unwrap();
    // `b` has nulls at id % 7 == 3 (i.e. 3 is null in `b`), so ids in 0..20
    // not in `b`'s non-null 0..10 and not >= 15 are: 3, 10, 11, 12, 13, 14.
    let mut got: Vec<i64> = except
        .rows
        .iter()
        .map(|row| match row[0] {
            Value::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect();
    got.sort_unstable();
    assert_eq!(got, [3, 10, 11, 12, 13, 14]);

    // UNION ALL inside a hash-join build side.
    let joined = db
        .query(
            "SELECT COUNT(*) AS n \
             FROM a JOIN ( \
                 SELECT id, name FROM b WHERE id < 10 \
                 UNION ALL \
                 SELECT id, name FROM c WHERE id < 10 \
             ) u ON a.id = u.id",
        )
        .unwrap();
    // `b` has 9 non-null rows with id < 10 (id=3 is null); `c` has 10.
    assert_eq!(joined.rows, [[Value::Int64(19)]]);
}

#[test]
fn queries_local_and_remote_files() {
    let mut db = Database::builder().transport(pipitdb::io::Ureq::new()).build();
    db.add("local", SMALL).unwrap();
    db.add("pattern", &SMALL.replace("small", "sm?ll*")).unwrap();
    db.add("remote", &format!("{}/small.parquet", serve(std::fs::read(SMALL).unwrap()).unwrap()))
        .unwrap();
    for table in ["local", "pattern", "remote"] {
        let output = db.query(&format!("FROM {table} |> AGGREGATE count(*) AS n")).unwrap();
        assert_eq!(output.columns, ["n"]);
        assert_eq!(output.rows, [[Value::Int64(5000)]], "{table}");
    }
    {
        let mut statement = db.prepare("FROM remote |> AGGREGATE count(*) AS n").unwrap();
        let mut rows = statement.query().unwrap();
        assert_eq!(rows.next().unwrap().map(|row| row.get_i64(0)), Some(Ok(Some(5000))));
    }
    assert!(db.add("missing", "nowhere/*.parquet").is_err());
    assert!(db.add("unknown", "gs://bucket/key.parquet").is_err());
}

/// Serves `bytes` over HTTP/1.1, whole or by range, on connections kept
/// open, and returns where.
fn serve(bytes: Vec<u8>) -> io::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}", listener.local_addr()?);
    let bytes: &'static [u8] = bytes.leak();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || answer(bytes, stream));
        }
    });
    Ok(url)
}

/// Answers each request on `stream` with `bytes`, or the range of them asked
/// for, until it closes.
fn answer(bytes: &[u8], stream: TcpStream) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    let mut request = String::new();
    while reader.read_line(&mut request)? > 0 {
        let mut body = bytes;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 2 {
            if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                let (first, last) =
                    range.trim().split_once('-').ok_or(io::ErrorKind::InvalidData)?;
                let parse = |n: &str| n.parse::<usize>().map_err(io::Error::other);
                body = bytes.get(parse(first)?..=parse(last)?).ok_or(io::ErrorKind::InvalidData)?;
            }
            line.clear();
        }
        let status = if body.len() < bytes.len() { "206 Partial Content" } else { "200 OK" };
        let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n", body.len());
        writer.write_all(head.as_bytes())?;
        if request.starts_with("GET") {
            writer.write_all(body)?;
        }
        request.clear();
    }
    Ok(())
}
