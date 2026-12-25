//! Scans Parquet files as one table, a column at a time, and prints each
//! column's non-null count and checksum: the sum of its integers, or of its
//! strings' lengths. For checking the reader against other engines.
//!
//! Usage: `cargo run --release -p pipitdb-parquet --features snappy --example scan -- FILE...`

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use pipit_kernel::column::{DataType, Forms};
use pipit_kernel::context::Context;
use pipit_kernel::error::Error;
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::Scannable;
use pipit_parquet::codecs::Codecs;
use pipit_parquet::table::{OpenStep, ParquetTable};

fn read_at(file: &mut File, offset: u64, dst: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(dst).map_err(|e| e.to_string())
}

#[expect(clippy::cast_possible_truncation, reason = "floats are summed roughly")]
fn main() -> Result<(), String> {
    let env = pipit_testing::env();
    let mut files = Vec::new();
    let mut specs = Vec::new();
    for (id, path) in std::env::args().skip(1).enumerate() {
        let file = File::open(&path).map_err(|e| format!("{path}: {e}"))?;
        let len = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();
        let id = u32::try_from(id).map_err(|e| e.to_string())?;
        specs.push((id, len));
        files.push(file);
    }
    let mut open = ParquetTable::open(env, &Codecs, &specs).map_err(|e| format!("{e:?}"))?;
    let table = loop {
        match open.step().map_err(|e| format!("{e:?}"))? {
            OpenStep::NeedBytes(mut req) => {
                read_at(&mut files[req.file() as usize], req.offset(), req.dst())?;
                req.complete();
            }
            OpenStep::Done(table) => break table,
        }
    };
    let start = Instant::now();
    for column in 0..table.column_count() {
        let mut context = Context::new(env, None);
        let read = [(column, Forms::FLAT)];
        let mut state = table.open(&mut context, &read).map_err(|e| format!("{e:?}"))?;
        let mut batch = RowBatch::new();
        let (mut count, mut sum) = (0_u64, 0_i128);
        loop {
            match table.next(&mut context, &read, &mut state, &mut batch) {
                Ok(true) => {}
                Ok(false) => break,
                Err(Error::Pending) => {
                    let mut req = context.need_bytes().ok_or("missing pending read")?;
                    read_at(&mut files[req.file() as usize], req.offset(), req.dst())?;
                    req.complete();
                    continue;
                }
                Err(e) => return Err(format!("{}: {e:?}", table.column_name(column))),
            }
            let mut values = batch.column(0).clone();
            values.make_in(&mut context, Forms::FLAT).map_err(|e| format!("{e:?}"))?;
            for row in (0..values.row_count()).filter(|&row| !values.is_null(row)) {
                count += 1;
                let r = row as usize;
                sum += match table.column_type(column) {
                    DataType::Int64 => i128::from(values.int64s()[r]),
                    DataType::Float64 => values.float64s()[r] as i128,
                    DataType::String => values.string_values().get(r).len() as i128,
                };
            }
        }
        println!("{}\t{count}\t{sum}", table.column_name(column));
    }
    eprintln!("scanned in {:?}", start.elapsed());
    Ok(())
}
