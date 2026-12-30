//! TODO(#1087)

#![no_std]

#[macro_use]
extern crate pipit_kernel;

use pipit_kernel::buffer::Unwritten;

mod bits;
mod bounds;
pub mod chunk;
pub mod codecs;
#[cfg(all(feature = "snappy-cpp", not(target_family = "wasm")))]
mod ffi;
pub mod footer;
mod hybrid;
mod page;
mod plain;
pub mod table;
mod thrift;

pub use pipit_kernel::error::Error;

/// TODO(#1087)
pub trait Codec {
    /// TODO(#1087)
    fn decompress(&self, codec: u8, input: &[u8], output: &mut [u8]) -> Result<(), Error>;

    /// TODO(#1087)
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

    /// TODO(#1087)
    fn has(&self, codec: u8) -> bool;
}

/// TODO(#1087)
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
