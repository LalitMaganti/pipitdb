//! TODO(#1087)

#![no_std]

#[macro_use]
extern crate pipit_kernel;

pub mod dialect;
mod reader;
pub mod sniff;
pub mod table;
pub mod types;

use pipit_kernel::allocator::AllocError;

pub use dialect::Dialect;
pub use sniff::Sniffed;
pub use table::{CsvFile, CsvOpen, CsvTable, OpenStep, RowError, RowErrorKind};
pub use types::Kind;

/// TODO(#1087)
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub delim: Option<u8>,
    /// TODO(#1087)
    pub quote: Option<Option<u8>>,
    /// TODO(#1087)
    pub escape: Option<Option<u8>>,
    /// TODO(#1087)
    pub header: Option<bool>,
    /// TODO(#1087)
    pub skip: Option<u32>,
    /// TODO(#1087)
    pub types: &'a [Option<Kind>],
    /// TODO(#1087)
    pub nullstr: &'a [&'a [u8]],
    pub decimal_separator: u8,
    /// TODO(#1087)
    pub null_padding: bool,
    /// TODO(#1087)
    pub ignore_errors: bool,
    /// TODO(#1087)
    pub buffer_size: usize,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            delim: None,
            quote: None,
            escape: None,
            header: None,
            skip: None,
            types: &[],
            nullstr: &[],
            decimal_separator: b'.',
            null_padding: false,
            ignore_errors: false,
            buffer_size: 1 << 20,
        }
    }
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    OutOfMemory,
    /// TODO(#1087)
    BudgetTooSmallToSniff,
    Io,
    /// TODO(#1087)
    Empty,
    /// TODO(#1087)
    Utf16,
    /// TODO(#1087)
    NotUtf8 {
        column: u32,
    },
    /// TODO(#1087)
    Unterminated,
    /// TODO(#1087)
    Unaccounted,
    /// TODO(#1087)
    Pending,
}

impl From<AllocError> for Error {
    fn from(_: AllocError) -> Error {
        Error::OutOfMemory
    }
}
