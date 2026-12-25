//! Codecs the small reader leaves out, plugged into it as its `Codec`.

#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
use pipit_kernel::buffer::Unwritten;

use crate::{Codec, Error};

/// Parquet's codec numbers.
const SNAPPY: u8 = 1;

/// The codecs this crate has: Snappy, the one most Parquet files use.
pub struct Codecs;

impl Codec for Codecs {
    fn decompress(&self, codec: u8, input: &[u8], output: &mut [u8]) -> Result<(), Error> {
        match codec {
            SNAPPY if snappy(input, output) => Ok(()),
            SNAPPY => Err(Error::Corrupt),
            _ => Err(Error::Unsupported),
        }
    }

    /// With Google's library, writes into the room directly, rather than
    /// zeroing it first.
    #[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
    fn decompress_into(
        &self,
        codec: u8,
        input: &[u8],
        len: usize,
        into: &mut Unwritten<u8>,
    ) -> Result<(), Error> {
        match codec {
            SNAPPY if snappy_into(input, len, into) => Ok(()),
            SNAPPY => Err(Error::Corrupt),
            _ => Err(Error::Unsupported),
        }
    }

    fn has(&self, codec: u8) -> bool {
        codec == SNAPPY
    }
}

/// Decompresses Snappy's `input` into all of `output`, or says it couldn't.
#[cfg(not(all(feature = "snappy-cpp", not(target_family = "wasm"))))]
fn snappy(input: &[u8], output: &mut [u8]) -> bool {
    snap::raw::Decoder::new().decompress(input, output).is_ok_and(|len| len == output.len())
}

#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
use crate::ffi::{snappy, snappy_into};

#[cfg(test)]
mod tests {
    extern crate std;

    use std::format;

    use pipit_kernel::column::Forms;
    use pipit_kernel::context::Context;

    use pipit_kernel::row_batch::RowBatch;
    use pipit_kernel::scannable::Scannable;

    use super::*;
    use crate::Uncompressed;
    use crate::table::ParquetTable;

    /// 5000 rows: `id` is the row, null every 7th from the 3rd, and `name`
    /// "name" and the row mod 13, null every 11th from the 2nd, compressed
    /// with Snappy, plain and dictionary-encoded as DuckDB writes them.
    const SNAPPY_FILE: &[u8] = include_bytes!("../tests/data/snappy.parquet");

    #[test]
    fn reads_snappy_pages() {
        let env = pipit_testing::env();
        let footer = crate::footer::ParquetFile::from_slice(env, SNAPPY_FILE).unwrap();
        let table = ParquetTable::from_footers(env, &Codecs, [(0, footer)]).unwrap();
        let mut context = Context::new(env, None);
        let columns = [(0, Forms::FLAT), (1, Forms::FLAT)];
        let mut state = table.open(&mut context, &columns).unwrap();
        let mut batch = RowBatch::new();
        let mut row = 0;
        loop {
            match table.next(&mut context, &columns, &mut state, &mut batch) {
                Ok(true) => {}
                Ok(false) => break,
                Err(Error::Pending) => {
                    let mut req = context.need_bytes().unwrap();
                    let start = usize::try_from(req.offset()).unwrap();
                    let dst = req.dst();
                    dst.copy_from_slice(&SNAPPY_FILE[start..start + dst.len()]);
                    req.complete();
                    continue;
                }
                Err(e) => panic!("{e:?}"),
            }
            let (mut ids, mut names) = (batch.column(0).clone(), batch.column(1).clone());
            ids.make_in(&mut context, Forms::FLAT).unwrap();
            names.make_in(&mut context, Forms::FLAT).unwrap();
            for r in 0..batch.row_count() {
                assert_eq!(ids.is_null(r), row % 7 == 3);
                if !ids.is_null(r) {
                    assert_eq!(ids.int64s()[r as usize], row);
                }
                assert_eq!(names.is_null(r), row % 11 == 2);
                if !names.is_null(r) {
                    let name = format!("name{}", row % 13);
                    assert_eq!(names.string_values().get(r as usize), name.as_bytes());
                }
                row += 1;
            }
        }
        assert_eq!(row, 5000);
    }

    #[test]
    fn needs_codecs_for_compressed_pages() {
        let env = pipit_testing::env();
        let footer = crate::footer::ParquetFile::from_slice(env, SNAPPY_FILE).unwrap();
        let table = ParquetTable::from_footers(env, &Uncompressed, [(0, footer)]).unwrap();
        let mut context = Context::new(env, None);
        let columns = [(0, Forms::FLAT)];
        let mut state = table.open(&mut context, &columns).unwrap();
        let mut batch = RowBatch::new();
        let read = loop {
            match table.next(&mut context, &columns, &mut state, &mut batch) {
                Err(Error::Pending) => {
                    let mut req = context.need_bytes().unwrap();
                    let start = usize::try_from(req.offset()).unwrap();
                    let dst = req.dst();
                    dst.copy_from_slice(&SNAPPY_FILE[start..start + dst.len()]);
                    req.complete();
                }
                other => break other,
            }
        };
        assert_eq!(read, Err(Error::Unsupported));
    }
}
