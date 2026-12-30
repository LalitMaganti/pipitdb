//! A small sans-I/O Parquet reader yielding
//! [`NeedBytes`](pipit_kernel::bytes::NeedBytes) requests, so files can be in
//! memory, on local disk or in object storage. Flat schemas only.

#![no_std]

#[macro_use]
extern crate pipit_kernel;

use pipit_kernel::buffer::Unwritten;

mod bits;
mod bounds;
mod chunk;
mod codecs;
#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
mod ffi;
mod footer;
mod hybrid;
mod page;
mod plain;
mod table;
mod thrift;

pub use codecs::Codecs;
pub use footer::codec_name;
pub use pipit_kernel::error::Error;
pub use table::{ParquetOpen, ParquetTable};

/// Decompresses pages. The codecs are behind features, so the reader stays
/// small without them: `snappy` has `codecs::Codecs`.
pub trait Codec {
    /// Decompresses `input`, compressed with Parquet's codec `codec`, into all
    /// of `output`.
    fn decompress(&self, codec: u8, input: &[u8], output: &mut [u8]) -> Result<(), Error>;

    /// As `decompress`, writing `len` bytes next in `into`. By default the
    /// room is zeroed and then `decompress` fills it; a codec that can write
    /// into memory not yet written does so directly.
    fn decompress_into(
        &self,
        codec: u8,
        input: &[u8],
        len: usize,
        into: &mut Unwritten<u8>,
    ) -> Result<(), Error> {
        let at = into.written().len();
        into.extend(core::iter::repeat_n(0, len));
        self.decompress(codec, input, at_mut!(into.written_mut(), at..))
    }

    /// Whether it decompresses Parquet's codec `codec`.
    fn has(&self, codec: u8) -> bool;
}

/// No codecs, so only uncompressed files can be read.
pub struct Uncompressed;

impl Codec for Uncompressed {
    fn decompress(&self, _: u8, _: &[u8], _: &mut [u8]) -> Result<(), Error> {
        Err(Error::Unsupported)
    }

    fn decompress_into(
        &self,
        _: u8,
        _: &[u8],
        _: usize,
        _: &mut Unwritten<u8>,
    ) -> Result<(), Error> {
        Err(Error::Unsupported)
    }

    fn has(&self, _: u8) -> bool {
        false
    }
}
