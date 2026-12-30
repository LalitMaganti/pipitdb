//! A sans-I/O CSV reader for pipitdb: it sniffs a file's dialect, preamble,
//! header and column types from a fixed sample, then reads it a batch at a
//! time by yielding [`NeedBytes`](pipit_kernel::bytes::NeedBytes) requests, in
//! memory charged to the query's budget.
//!
//! It fails rather than guess: a value that isn't of its column's type or
//! isn't UTF-8, or a file that ends inside a quoted field, is an error that
//! says where, unless `ignore_errors` is set. What it sniffs doesn't
//! depend on the budget or on how much it reads at a time.

#![no_std]

#[macro_use]
extern crate pipit_kernel;

mod dialect;
mod reader;
mod sniff;
mod table;
mod types;

use pipit_kernel::allocator::AllocError;

pub use dialect::Dialect;
pub use sniff::{Column, HeaderWhy, KindWhy, Sniffed};
pub use table::{CsvFile, CsvOpen, CsvTable, RowError, RowErrorKind};
pub use types::{Kind, Order};

/// How to sniff and read files, as DuckDB's `read_csv` names its options.
/// Each `Some` overrides what's sniffed.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub delim: Option<u8>,
    /// The quote, or `Some(None)` for none.
    pub quote: Option<Option<u8>>,
    /// The escape: the quote itself if it's doubled, or `Some(None)` for
    /// none.
    pub escape: Option<Option<u8>>,
    /// Whether the first row after `skip` is a header.
    pub header: Option<bool>,
    /// How many rows come before the header, or the data.
    pub skip: Option<u32>,
    /// The kinds of the columns, by position: a `None`, or a column past
    /// the end, is sniffed.
    pub types: &'a [Option<Kind>],
    /// Values that are null, as well as empty ones.
    pub nullstr: &'a [&'a [u8]],
    pub decimal_separator: u8,
    /// Whether a row with too few fields is padded with nulls, rather than
    /// failing.
    pub null_padding: bool,
    /// Whether to leave out the rows that can't be read, rather than fail.
    pub ignore_errors: bool,
    /// How many bytes are read from a file at once, at least. It changes
    /// how fast a file is read, never what's read.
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

/// Why CSV files couldn't be opened.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    OutOfMemory,
    /// The budget can't hold the sample that sniffing reads, which is the
    /// same for every budget.
    BudgetTooSmallToSniff,
    Io,
    /// No file had any rows.
    Empty,
    /// The file is UTF-16, which isn't read yet.
    Utf16,
    /// Column `column`'s name isn't UTF-8.
    NotUtf8 {
        column: u32,
    },
    /// The sample ends inside a quoted field that never closes.
    Unterminated,
    /// A read didn't account for every byte of a file: a bug, not bad data.
    Unaccounted,
    /// A sans-I/O scan needs bytes filled before continuing.
    Pending,
}

impl From<AllocError> for Error {
    fn from(_: AllocError) -> Error {
        Error::OutOfMemory
    }
}
