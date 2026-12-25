//! Runs a PipeSQL query over a table `t` of the files at a location, and
//! prints its rows.
//!
//! Usage: `cargo run -p pipitdb --example query -- LOCATION QUERY`, such as
//! `data/hits_*.parquet 'FROM t |> AGGREGATE count(*)'`.
//! A remote location needs `--features https`.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [location, query] = &args[..] else {
        eprintln!("usage: query LOCATION QUERY");
        return ExitCode::FAILURE;
    };
    match run(location, query) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(location: &str, query: &str) -> Result<(), pipitdb::Error> {
    let mut db = pipitdb::Database::new();
    db.add("t", location)?;
    let mut statement = db.prepare(query)?;
    let columns: Vec<&str> = statement.columns().map(|column| column.name).collect();
    println!("{}", columns.join("\t"));
    let count = columns.len();
    let mut rows = statement.query()?;
    while let Some(row) = rows.next()? {
        let values = (0..count).map(|column| Ok(row.get(column)?.to_string()));
        println!("{}", values.collect::<Result<Vec<_>, pipitdb::Error>>()?.join("\t"));
    }
    Ok(())
}
