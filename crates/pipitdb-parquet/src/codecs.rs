//! Codecs the small reader leaves out, plugged into it as its `Codec`.

#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
use pipit_kernel::containers::Unwritten;

use crate::{Codec, Error};

/// Parquet's codec numbers.
#[cfg(feature = "snappy")]
const SNAPPY: u8 = 1;
#[cfg(feature = "zstd")]
const ZSTD: u8 = 6;

/// The codecs enabled by this crate's features.
pub struct Codecs;

impl Codec for Codecs {
    #[cfg_attr(not(any(feature = "snappy", feature = "zstd")), expect(unused_variables))]
    fn decompress(&self, codec: u8, input: &[u8], output: &mut [u8]) -> Result<(), Error> {
        #[cfg(feature = "snappy")]
        if codec == SNAPPY {
            return if snappy(input, output) { Ok(()) } else { Err(Error::Corrupt) };
        }
        #[cfg(feature = "zstd")]
        if codec == ZSTD {
            return if zstd(input, output) { Ok(()) } else { Err(Error::Corrupt) };
        }
        Err(Error::Unsupported)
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
            #[cfg(feature = "zstd")]
            ZSTD => {
                let at = into.written().len();
                into.extend(core::iter::repeat_n(0, len));
                self.decompress(codec, input, at_mut!(into.written_mut(), at..))
            }
            _ => Err(Error::Unsupported),
        }
    }

    #[cfg_attr(not(any(feature = "snappy", feature = "zstd")), expect(unused_variables))]
    fn has(&self, codec: u8) -> bool {
        #[cfg(feature = "snappy")]
        if codec == SNAPPY {
            return true;
        }
        #[cfg(feature = "zstd")]
        if codec == ZSTD {
            return true;
        }
        false
    }
}

/// Decompresses Snappy's `input` into all of `output`, or says it couldn't.
#[cfg(all(feature = "snappy", not(all(feature = "snappy-cpp", not(target_family = "wasm")))))]
fn snappy(input: &[u8], output: &mut [u8]) -> bool {
    snap::raw::Decoder::new().decompress(input, output).is_ok_and(|len| len == output.len())
}

#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
use crate::ffi::{snappy, snappy_into};

/// Decompresses ZSTD's `input` into all of `output`, or says it couldn't.
#[cfg(feature = "zstd")]
fn zstd(input: &[u8], output: &mut [u8]) -> bool {
    zstd_safe::decompress(output, input).is_ok_and(|len| len == output.len())
}

#[cfg(test)]
mod tests {
    extern crate std;

    #[cfg(feature = "snappy")]
    use std::format;

    use pipit_kernel::column::Forms;
    use pipit_kernel::context::Context;

    use pipit_kernel::row_batch::RowBatch;
    use pipit_kernel::scannable::Scannable;

    use super::*;
    use crate::Uncompressed;
    use crate::table::{ParquetOpen, ParquetTable};

    fn open_slice<'a>(
        env: &pipit_kernel::env::Env,
        codecs: &'a dyn Codec,
        bytes: &[u8],
    ) -> ParquetTable<'a> {
        let open = ParquetTable::open(env, codecs, &[(0, bytes.len() as u64)]).unwrap();
        pipit_kernel::bytes::drive(open, ParquetOpen::step, |req| {
            if req.copy_from(bytes) { Ok(()) } else { Err(Error::Io) }
        })
        .unwrap()
    }

    /// 5000 rows: `id` is the row, null every 7th from the 3rd, and `name`
    /// "name" and the row mod 13, null every 11th from the 2nd, compressed
    /// with Snappy, plain and dictionary-encoded as DuckDB writes them.
    const SNAPPY_FILE: &[u8] = include_bytes!("../tests/data/snappy.parquet");

    #[test]
    #[cfg(feature = "snappy")]
    fn reads_snappy_pages() {
        let env = pipit_testing::env();
        let table = open_slice(env, &Codecs, SNAPPY_FILE);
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
        let table = open_slice(env, &Uncompressed, SNAPPY_FILE);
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

    #[test]
    #[cfg(feature = "zstd")]
    fn reads_zstd_pages() {
        const ZSTD_FILE: &[u8] = include_bytes!("../tests/data/zstd.parquet");
        let env = pipit_testing::env();
        assert!(Codecs.has(ZSTD));
        let table = open_slice(env, &Codecs, ZSTD_FILE);
        let mut context = Context::new(env, None);
        let columns = [(0, Forms::FLAT)];
        let mut state = table.open(&mut context, &columns).unwrap();
        let mut batch = RowBatch::new();
        let mut rows = 0;
        loop {
            match table.next(&mut context, &columns, &mut state, &mut batch) {
                Ok(true) => rows += batch.row_count(),
                Ok(false) => break,
                Err(Error::Pending) => {
                    let mut req = context.need_bytes().unwrap();
                    let start = usize::try_from(req.offset()).unwrap();
                    let dst = req.dst();
                    dst.copy_from_slice(&ZSTD_FILE[start..start + dst.len()]);
                    req.complete();
                }
                Err(e) => panic!("{e:?}"),
            }
        }
        assert_eq!(rows, 10);
    }
}
