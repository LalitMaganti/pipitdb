//! The easy path, end to end: a table of a local file, of files a pattern
//! names, and of a file served over HTTP, fetched with ureq.

use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};

use pipitdb::{Database, Value};

const SMALL: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../pipitdb-parquet/tests/data/small.parquet");

#[test]
fn queries_local_and_remote_files() {
    let mut db = Database::builder().transport(pipit_io::http::Ureq::new()).build();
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

#[test]
fn plans_a_string_filtered_outside_its_bounds_as_empty() {
    let mut db = Database::builder().build();
    db.add("a", SMALL).unwrap();
    db.add("b", SMALL).unwrap();
    let none = "FROM b |> WHERE name IN ('a', 'zz') |> SELECT id AS k";
    let count = |query: String| db.query(&query).unwrap().rows;
    let n = |n| vec![vec![Value::Int64(n)]];
    assert_eq!(
        count(format!("FROM a |> JOIN ({none}) AS x ON a.id = x.k |> AGGREGATE count(*)")),
        n(0)
    );
    assert_eq!(
        count(format!("FROM a |> LEFT JOIN ({none}) AS x ON a.id = x.k |> AGGREGATE count(*)")),
        n(5000)
    );
    assert_eq!(count(format!("FROM a |> WHERE id NOT IN ({none}) |> AGGREGATE count(*)")), n(5000));
    let joined = "FROM a |> JOIN b ON a.id = b.id |> WHERE b.name = 'zz' |> AGGREGATE count(*)";
    assert_eq!(count(joined.into()), n(0));
    // Within the bounds: `row5` is one of the names.
    let some = "FROM b |> WHERE name = 'row5' |> SELECT id AS k";
    assert_eq!(
        count(format!("FROM a |> JOIN ({some}) AS x ON a.id = x.k |> AGGREGATE count(*)")),
        n(1)
    );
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
