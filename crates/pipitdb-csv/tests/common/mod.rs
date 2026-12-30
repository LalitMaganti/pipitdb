//! Reading a CSV file to text that says everything a scan found, so two
//! reads can be compared byte for byte.

use std::fmt::Write as _;

use pipit_csv::{CsvFile, CsvOpen, CsvTable, Error, Options};
use pipit_kernel::allocator::Heap;
use pipit_kernel::bytes::drive;
use pipit_kernel::column::{DataType, Forms};
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::Scannable;

/// What sniffing found: dialect, preamble, header, names and kinds.
pub fn summary(table: &CsvTable) -> String {
    let s = table.describe();
    let d = s.dialect;
    let byte = |b: Option<u8>| b.map_or("-".to_string(), |b| format!("{:?}", char::from(b)));
    let kinds: Vec<&str> = s.columns.iter().map(|c| c.kind.name()).collect();
    format!(
        "delim={} quote={} escape={} comment={} skip={} header={} kinds={}",
        byte(Some(d.delimiter)),
        byte(d.quote),
        byte(d.escape),
        byte(d.comment),
        s.skip_rows,
        s.header,
        kinds.join(",")
    )
}

/// Everything reading `bytes` with `options` in `budget` bytes finds, or
/// the error it fails with; and the summary and row count alone.
pub fn read(bytes: &[u8], options: &Options, budget: usize) -> Result<(String, String), Error> {
    let env = Env::new(Memory::new(Heap, budget)).map_err(|_| Error::OutOfMemory)?;
    let open = CsvTable::open(&env, &[CsvFile { id: 0, len: bytes.len() as u64 }], *options)?;
    let table =
        drive(
            open,
            CsvOpen::step,
            |req| {
                if req.copy_from(bytes) { Ok(()) } else { Err(Error::Io) }
            },
        )?;
    let mut out = summary(&table);
    let names: Vec<&str> = (0..table.column_count()).map(|c| table.column_name(c)).collect();
    let _ = writeln!(out, "\nnames={}", names.join("|"));
    let mut context = Context::new(&env, None);
    let columns: Vec<(u32, Forms)> = (0..table.column_count()).map(|c| (c, Forms::FLAT)).collect();
    let mut rows = 0;
    let scanned = (|| {
        let mut state = table.open(&mut context, &columns)?;
        let mut batch = RowBatch::new();
        loop {
            match table.next(&mut context, &columns, &mut state, &mut batch) {
                Ok(true) => {}
                Ok(false) => break,
                Err(KernelError::Pending) => {
                    let mut req = context.need_bytes().ok_or(KernelError::Io)?;
                    let start = usize::try_from(req.offset()).map_err(|_| KernelError::Io)?;
                    let dst = req.dst();
                    dst.copy_from_slice(&bytes[start..start + dst.len()]);
                    req.complete();
                    continue;
                }
                Err(e) => return Err(e),
            }
            let selection = batch.selection();
            for i in 0..selection.len() {
                let row = selection.kept().row(i);
                rows += 1;
                for c in 0..batch.column_count() {
                    let v = batch.column(c);
                    let r = row as usize;
                    let _ = match v.data_type() {
                        _ if v.is_null(row) => write!(out, "\u{1}"),
                        DataType::Int64 => write!(out, "{}", v.int64s()[r]),
                        DataType::Float64 => write!(out, "{:?}", v.float64s()[r]),
                        DataType::String => {
                            write!(out, "{}", String::from_utf8_lossy(v.string_values().get(r)))
                        }
                    };
                    out.push('\u{2}');
                }
                out.push('\n');
            }
        }
        Ok::<_, pipit_kernel::error::Error>(())
    })();
    // A scan that fails has no answer but its error: the rows before it
    // came in batches whose size depends on the size of reads.
    let end = match scanned {
        Ok(()) => format!("rows={rows}"),
        Err(e) => {
            out.truncate(out.find("\nnames=").map_or(out.len(), |at| at + 1));
            format!("error={e:?} {:?}", table.error().map(|r| (r.line, r.row, r.column, r.kind)))
        }
    };
    let _ = write!(out, "{end}");
    Ok((out, format!("{} {end}", summary(&table))))
}
