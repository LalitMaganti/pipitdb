//! `CsvTable`: CSV files with the same columns, scanned as one table.
//!
//! A scan finds a batch's rows in a buffer of the file, then reads the
//! values of only the columns asked for, a column at a time. Every row's
//! fields are found, but no other column's values are read.

use core::cell::Cell;
use core::ops::Deref;

use pipit_kernel::buffer::Buffer;
#[cfg(feature = "wait")]
use pipit_kernel::bytes::ByteRange;
use pipit_kernel::bytes::ByteSource;
use pipit_kernel::column::{ColumnView, DataType, Forms, StringsBuilder};
use pipit_kernel::containers::{BitSlice, SMALL_VEC_MAX, SmallVec};
use pipit_kernel::context::Context;
use pipit_kernel::env::Env;
use pipit_kernel::error::Error as KernelError;
use pipit_kernel::row_batch::{BATCH_ROWS_MAX, RowBatch};
use pipit_kernel::scannable::Scannable;
#[cfg(feature = "wait")]
use pipit_kernel::step::Poll;

use crate::dialect::{ESCAPED, Field};
use crate::reader::{Rows, Step, count_lines};
use crate::sniff::{self, Sniffed};
use crate::types::{self, Kind};
use crate::{Error, Options};

const BATCH_ROWS: usize = BATCH_ROWS_MAX as usize;
/// How much of a value that failed a row is kept, to show.
const VALUE_BYTES: usize = 40;

pub struct CsvTable<'a, S = &'a dyn ByteSource> {
    files: SmallVec<S>,
    sniffed: Sniffed,
    nullstr: &'a [&'a [u8]],
    decimal_separator: u8,
    null_padding: bool,
    ignore_errors: bool,
    buffer_size: usize,
    /// The first row that couldn't be read, if one failed the scan.
    error: Cell<Option<RowError>>,
    /// How many rows were left out, if `ignore_errors` says to.
    skipped: Cell<u64>,
}

/// Where a row couldn't be read, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowError {
    /// Which file, from 0.
    pub file: u32,
    /// The line the row starts on, and which row of the file it is, both
    /// from 1, counting a preamble and header.
    pub line: u64,
    pub row: u64,
    /// Which column, from 0, if it's one column's fault.
    pub column: Option<u32>,
    pub kind: RowErrorKind,
    /// The value at fault, cut short, if it's one column's.
    value: [u8; VALUE_BYTES],
    value_len: u8,
}

impl RowError {
    pub fn value(&self) -> &[u8] {
        at!(self.value, ..usize::from(self.value_len))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RowErrorKind {
    /// Fewer fields than there are columns, unless `null_padding` is set.
    TooFewFields { expected: u32, found: u32 },
    /// More fields than there are columns, and not empty ones.
    TooManyFields { expected: u32, found: u32 },
    /// A value that isn't of its column's kind.
    NotOfType,
    /// A value that isn't UTF-8.
    NotUtf8,
    /// A quoted field the file ends in.
    Unterminated,
}

impl<'a> CsvTable<'a> {
    /// The files in `sources`, which must share a dialect and columns,
    /// sniffed with `options`.
    pub fn open(
        env: &Env,
        sources: &[&'a dyn ByteSource],
        options: &Options<'a>,
    ) -> Result<CsvTable<'a>, Error> {
        let sniffed = sniff::sniff(env, sources, options)?;
        Ok(CsvTable {
            files: SmallVec::fixed_from(env, sources.iter().copied())?,
            sniffed,
            nullstr: options.nullstr,
            decimal_separator: options.decimal_separator,
            null_padding: options.null_padding,
            ignore_errors: options.ignore_errors,
            buffer_size: options.buffer_size,
            error: Cell::new(None),
            skipped: Cell::new(0),
        })
    }
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> CsvTable<'a, S> {
    /// As `open`, with each source held as `S`, such as a `Box` to own it.
    pub fn open_sources(
        env: &Env,
        sources: impl IntoIterator<Item = S>,
        options: &Options<'a>,
    ) -> Result<CsvTable<'a, S>, Error> {
        let mut files = SmallVec::new(env, SMALL_VEC_MAX)?;
        for source in sources {
            files.push(source)?;
        }
        let sniffed = {
            let mut refs: SmallVec<&dyn ByteSource> = SmallVec::fixed(env, files.len())?;
            for file in files.iter() {
                refs.push(&**file)?;
            }
            sniff::sniff(env, &refs, options)?
        };
        Ok(CsvTable {
            files,
            sniffed,
            nullstr: options.nullstr,
            decimal_separator: options.decimal_separator,
            null_padding: options.null_padding,
            ignore_errors: options.ignore_errors,
            buffer_size: options.buffer_size,
            error: Cell::new(None),
            skipped: Cell::new(0),
        })
    }

    /// What was sniffed, and why.
    pub fn describe(&self) -> &Sniffed {
        &self.sniffed
    }

    /// Where the row that failed the last scan is, if one did.
    pub fn error(&self) -> Option<RowError> {
        self.error.get()
    }

    /// How many rows scans left out, as `ignore_errors` says to.
    pub fn skipped(&self) -> u64 {
        self.skipped.get()
    }

    /// Fails a scan for the row from `offset` of file `file`, row `row` of
    /// it, saying where it is.
    fn fail(
        &self,
        env: &Env,
        (file, offset, row): (usize, u64, u64),
        column: Option<u32>,
        kind: RowErrorKind,
        value: &[u8],
    ) -> KernelError {
        let line = count_lines(env, &**at!(self.files, file), offset).unwrap_or(0) + 1;
        let mut error = RowError {
            file: u32::try_from(file).unwrap_or(u32::MAX),
            line,
            row,
            column,
            kind,
            value: [0; VALUE_BYTES],
            value_len: 0,
        };
        let len = value.len().min(VALUE_BYTES);
        at_mut!(error.value, ..len).copy_from_slice(at!(value, ..len));
        error.value_len = u8::try_from(len).unwrap_or(0);
        self.error.set(Some(error));
        KernelError::Corrupt
    }
}

/// What a column is read as.
fn data_type(kind: Kind) -> DataType {
    match kind {
        Kind::Bool | Kind::Int => DataType::Int64,
        Kind::Float => DataType::Float64,
        _ => DataType::String,
    }
}

/// Where a scan is: the file, its rows, and the batch's.
pub struct ScanState<'s> {
    /// How many columns are read.
    slots: usize,
    /// For each of the table's columns, one more than where it is in the
    /// columns read, or 0 if it isn't read.
    slot_of: SmallVec<u32>,
    file: usize,
    rows: Option<Rows<'s>>,
    /// The fields of the columns read, a batch's rows of `slots`.
    fields: SmallVec<Field>,
    /// For each row of the batch, how many fields it has, where it starts
    /// in the buffer, and which row of the file it is.
    starts: SmallVec<(u32, u32, u64)>,
}

impl ScanState<'_> {
    /// Where row `r` of the batch is: its file, offset and row number.
    fn place(&self, r: usize) -> (usize, u64, u64) {
        let (_, start, row) = *at!(self.starts, r);
        let offset = self.rows.as_ref().map_or(0, |rows| rows.offset(start as usize));
        (self.file, offset, row)
    }
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> Scannable for CsvTable<'a, S> {
    type State<'s>
        = ScanState<'s>
    where
        Self: 's;
    type Loader<'s>
        = ()
    where
        Self: 's;

    fn column_count(&self) -> u32 {
        u32::try_from(self.sniffed.columns.len()).unwrap_or(0)
    }

    fn column_name(&self, column: u32) -> &str {
        self.sniffed.name(column as usize)
    }

    fn column_type(&self, column: u32) -> DataType {
        data_type(at!(self.sniffed.columns, column as usize).kind)
    }

    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
    ) -> Result<ScanState<'s>, KernelError> {
        let env = context.env();
        let width = self.sniffed.columns.len();
        let mut slot_of = SmallVec::fixed(env, width)?;
        slot_of.extend_within(core::iter::repeat_n(0, width));
        for (slot, &(column, _)) in columns.iter().enumerate() {
            *at_mut!(slot_of, column as usize) = u32::try_from(slot + 1).unwrap_or(0);
        }
        let mut fields = SmallVec::fixed(env, BATCH_ROWS * columns.len().max(1))?;
        fields.extend_within(core::iter::repeat_n(Field::default(), fields.capacity()));
        let mut starts = SmallVec::fixed(env, BATCH_ROWS)?;
        starts.extend_within(core::iter::repeat_n((0, 0, 0), BATCH_ROWS));
        Ok(ScanState { slots: columns.len(), slot_of, file: 0, rows: None, fields, starts })
    }

    #[cfg(feature = "wait")]
    fn poll_ready<'s>(
        &'s self,
        context: &mut Context,
        _: &[(u32, Forms)],
        state: &mut ScanState<'s>,
    ) -> Result<Poll<()>, KernelError> {
        let Some(source) = self.files.get(state.file) else {
            return Ok(Poll::Ready(()));
        };
        let total = source.len();
        let offset = match &state.rows {
            None => 0,
            Some(rows) => match rows.next_read_offset() {
                Some(offset) => offset,
                None => return Ok(Poll::Ready(())),
            },
        };
        let len = total.saturating_sub(offset).min(self.buffer_size as u64);
        let ready = source.ready(context.env(), &[ByteRange { offset, len }]);
        Ok(if ready { Poll::Ready(()) } else { Poll::Pending })
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        state: &mut ScanState<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, KernelError> {
        let env = context.env();
        let (width, slots) = (self.sniffed.columns.len(), state.slots);
        let mut rejected = [0u64; BATCH_ROWS / 64];
        let mut count = 0;
        while count == 0 {
            if state.rows.is_none() {
                let Some(source) = self.files.get(state.file) else { return Ok(false) };
                state.rows = Some(self.start(env, state.file, &**source)?);
            }
            let Some(rows) = &mut state.rows else { return Ok(false) };
            rows.compact(env).map_err(kernel)?;
            let mut end = false;
            while count < BATCH_ROWS {
                let (fields, slot_of) = (&mut state.fields, &state.slot_of);
                let mut extra = false;
                let step = rows.next(env, count > 0, |i, field| {
                    let i = i as usize;
                    match slot_of.get(i) {
                        Some(&slot) if slot > 0 => {
                            *at_mut!(fields, count * slots + slot as usize - 1) = field;
                        }
                        Some(_) => {}
                        None => extra |= field.end > field.start,
                    }
                });
                match step.map_err(kernel)? {
                    Step::Row { start, fields } => {
                        #[expect(clippy::cast_possible_truncation, reason = "within the buffer")]
                        let start = start as u32;
                        *at_mut!(state.starts, count) = (fields, start, rows.row);
                        if let Some(kind) = self.misfit(width, fields, extra) {
                            let place = (state.file, rows.offset(start as usize), rows.row);
                            self.reject(env, place, count, (None, kind, &[]), &mut rejected)?;
                        }
                        count += 1;
                    }
                    Step::Full => break,
                    Step::End => {
                        end = true;
                        break;
                    }
                    Step::Unterminated { offset } => {
                        let place = (state.file, offset, rows.row + 1);
                        return Err(self.fail(env, place, None, RowErrorKind::Unterminated, &[]));
                    }
                }
            }
            if count == 0 && end {
                state.rows = None;
                state.file += 1;
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch")]
        batch.reset(count as u32);
        for (slot, &(column, _)) in columns.iter().enumerate() {
            let view = self.read_column(context, state, (slot, column), count, &mut rejected)?;
            batch.push_column(env, view)?;
        }
        if rejected.iter().any(|&w| w != 0) {
            let skipped = rejected.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
            self.skipped.set(self.skipped.get() + skipped);
            batch.selection_mut().keep_marked(rejected.map(|w| (!w).to_le_bytes()).as_flattened());
        }
        Ok(true)
    }
}

/// A table scanned by reference, so its caller can still ask where a scan
/// failed.
impl<'a, S: Deref<Target = dyn ByteSource + 'a>> Scannable for &CsvTable<'a, S> {
    type State<'s>
        = ScanState<'s>
    where
        Self: 's;
    type Loader<'s>
        = ()
    where
        Self: 's;

    fn column_count(&self) -> u32 {
        (**self).column_count()
    }

    fn column_name(&self, column: u32) -> &str {
        (**self).column_name(column)
    }

    fn column_type(&self, column: u32) -> DataType {
        (**self).column_type(column)
    }

    fn open<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
    ) -> Result<ScanState<'s>, KernelError> {
        (**self).open(context, columns)
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        columns: &[(u32, Forms)],
        state: &mut ScanState<'s>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, KernelError> {
        (**self).next(context, columns, state, batch)
    }
}

fn kernel(error: Error) -> KernelError {
    match error {
        Error::OutOfMemory => KernelError::OutOfMemory,
        Error::Io => KernelError::Io,
        _ => KernelError::Corrupt,
    }
}

impl<'a, S: Deref<Target = dyn ByteSource + 'a>> CsvTable<'a, S> {
    /// The rows of `source`, file `file`, after its preamble and header.
    fn start<'s>(
        &self,
        env: &Env,
        file: usize,
        source: &'s dyn ByteSource,
    ) -> Result<Rows<'s>, KernelError> {
        let mut rows =
            Rows::new(env, source, self.sniffed.dialect, self.buffer_size).map_err(kernel)?;
        for _ in 0..self.sniffed.skip_rows as usize + usize::from(self.sniffed.header) {
            match rows.next(env, false, |_, _| {}).map_err(kernel)? {
                Step::Unterminated { offset } => {
                    let place = (file, offset, rows.row + 1);
                    return Err(self.fail(env, place, None, RowErrorKind::Unterminated, &[]));
                }
                Step::End => break,
                _ => {}
            }
        }
        // Blank lines before the header are skipped, as DuckDB skips them.
        rows.blank_is_null_row = self.sniffed.columns.len() == 1;
        Ok(rows)
    }

    /// Why a row of `fields` fields, `extra` of them past `width` and not
    /// empty, doesn't fit the table, if it doesn't.
    fn misfit(&self, width: usize, fields: u32, extra: bool) -> Option<RowErrorKind> {
        #[expect(clippy::cast_possible_truncation, reason = "below 2^24 columns")]
        let (expected, found) = (width as u32, fields);
        // A blank line, a row of no fields, is a null in one column.
        let short = fields > 0 && found < expected && !self.null_padding;
        match () {
            () if extra => Some(RowErrorKind::TooManyFields { expected, found }),
            () if short => Some(RowErrorKind::TooFewFields { expected, found }),
            () => None,
        }
    }

    /// Fails a scan for row `r` of a batch, at `place`, or marks it in
    /// `rejected` to be left out, as `ignore_errors` says.
    fn reject(
        &self,
        env: &Env,
        place: (usize, u64, u64),
        r: usize,
        (column, kind, value): (Option<u32>, RowErrorKind, &[u8]),
        rejected: &mut [u64],
    ) -> Result<(), KernelError> {
        if self.ignore_errors {
            BitSlice::of_mut(rejected).set(r);
            return Ok(());
        }
        Err(self.fail(env, place, column, kind, value))
    }

    /// The values of column `column`, the `slot`th read, for the `count`
    /// rows of the batch. A row whose value can't be read fails the scan,
    /// or is marked in `rejected`.
    fn read_column(
        &self,
        context: &mut Context,
        state: &ScanState<'_>,
        (slot, column): (usize, u32),
        count: usize,
        rejected: &mut [u64; BATCH_ROWS / 64],
    ) -> Result<ColumnView, KernelError> {
        let kind = at!(self.sniffed.columns, column as usize).kind;
        let data_type = data_type(kind);
        let mut validity = context.small::<u8>(BitSlice::<u8>::words_for(count))?;
        validity.fill(0xFF);
        let mut validity = validity.finish();
        if data_type == DataType::String {
            return self.read_strings(context, state, (slot, column), count, rejected, validity);
        }
        let env = context.env();
        let bytes = state.rows.as_ref().map_or(&[][..], Rows::bytes);
        let mut nulls = false;
        let mut values = context.values::<u64>(count)?;
        for r in 0..count {
            let v = field(state, slot, column, r).map_or(&[][..], |f| text(bytes, f)).trim_ascii();
            let word = parse(kind, v, self.decimal_separator);
            values.push(word.unwrap_or(0));
            if word.is_none() {
                nulls = true;
                BitSlice::of_mut(validity.as_mut_slice::<u8>()).clear(r);
                if !types::is_null(v, self.nullstr) {
                    let why = (Some(column), RowErrorKind::NotOfType, v);
                    self.reject(env, state.place(r), r, why, rejected)?;
                }
            }
        }
        let validity = nulls.then_some(validity);
        Ok(ColumnView::new(context, data_type, values.finish(), validity)?)
    }

    /// As `read_column`, for a column read as strings, with `validity` all
    /// set. Each value is its length and bytes, after an empty string at 0
    /// that nulls point to.
    fn read_strings(
        &self,
        context: &mut Context,
        state: &ScanState<'_>,
        (slot, column): (usize, u32),
        count: usize,
        rejected: &mut [u64; BATCH_ROWS / 64],
        mut validity: Buffer,
    ) -> Result<ColumnView, KernelError> {
        let kind = at!(self.sniffed.columns, column as usize).kind;
        let rows = state.rows.as_ref();
        let bytes = rows.map_or(&[][..], Rows::bytes);
        let mut total = 4;
        for r in 0..count {
            total += 4 + field(state, slot, column, r).map_or(0, |f| text(bytes, f).len().max(10));
        }
        let env = context.env();
        let mut strings = StringsBuilder::new(context, count, total)?;
        let mut nulls = false;
        for r in 0..count {
            let f = field(state, slot, column, r).unwrap_or_default();
            let v = text(bytes, f);
            let value = match kind {
                _ if v.is_empty() || self.nullstr.contains(&v) => false,
                Kind::Date(order) => match types::date(v.trim_ascii(), order) {
                    Some(date) => {
                        strings.push(&types::iso_date(date));
                        true
                    }
                    None if types::is_null(v, self.nullstr) => false,
                    None => {
                        let why = (Some(column), RowErrorKind::NotOfType, v);
                        self.reject(env, state.place(r), r, why, rejected)?;
                        false
                    }
                },
                // Unescaping removes only ASCII bytes, so leaves UTF-8 as it
                // was: the field is checked as read.
                _ if core::str::from_utf8(v).is_err() => {
                    let why = (Some(column), RowErrorKind::NotUtf8, v);
                    self.reject(env, state.place(r), r, why, rejected)?;
                    false
                }
                _ => {
                    match rows {
                        Some(rows) if f.flags & ESCAPED != 0 => {
                            strings.push_iter(rows.machine().unescaped(bytes, f));
                        }
                        _ => strings.push(v),
                    }
                    true
                }
            };
            if !value {
                strings.push_empty();
                nulls = true;
                BitSlice::of_mut(validity.as_mut_slice::<u8>()).clear(r);
            }
        }
        let validity = nulls.then_some(validity);
        Ok(strings.finish(context, validity)?)
    }
}

/// The 64-bit word `v`, a number or boolean of `kind`, is read as, with
/// `mark` as the decimal mark.
fn parse(kind: Kind, v: &[u8], mark: u8) -> Option<u64> {
    let is = |a: &[u8], b: &[u8]| v.eq_ignore_ascii_case(a) || v.eq_ignore_ascii_case(b);
    match kind {
        Kind::Int => types::parse_int(v).map(i64::cast_unsigned),
        Kind::Bool if is(b"true", b"t") => Some(1),
        Kind::Bool if is(b"false", b"f") => Some(0),
        Kind::Float => types::parse_float(v, mark).map(f64::to_bits),
        _ => None,
    }
}

/// The field of row `r` of the batch read `slot`th, column `column`, if
/// the row has it.
fn field(state: &ScanState<'_>, slot: usize, column: u32, r: usize) -> Option<Field> {
    let (fields, _, _) = *at!(state.starts, r);
    (column < fields).then(|| *at!(state.fields, r * state.slots + slot))
}

fn text(bytes: &[u8], f: Field) -> &[u8] {
    at!(bytes, f.start as usize..f.end as usize)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec::Vec;

    use super::*;

    /// Every row of `table`'s columns, as text, or the error a scan fails with.
    fn scan(table: &CsvTable) -> Result<Vec<Vec<Option<Vec<u8>>>>, KernelError> {
        let env = pipit_testing::env();
        let mut context = Context::new(env, None);
        let columns: Vec<(u32, Forms)> =
            (0..table.column_count()).map(|c| (c, Forms::FLAT)).collect();
        let mut state = table.open(&mut context, &columns)?;
        let mut batch = RowBatch::new();
        let mut rows = Vec::new();
        while table.next(&mut context, &columns, &mut state, &mut batch)? {
            let selection = batch.selection();
            for i in 0..selection.len() {
                let row = selection.kept().row(i);
                let r = row as usize;
                rows.push(
                    (0..batch.column_count())
                        .map(|c| {
                            let v = batch.column(c);
                            (!v.is_null(row)).then(|| match v.data_type() {
                                DataType::Int64 => std::format!("{}", v.int64s()[r]).into_bytes(),
                                DataType::Float64 => {
                                    std::format!("{}", v.float64s()[r]).into_bytes()
                                }
                                DataType::String => v.string_values().get(r).to_vec(),
                            })
                        })
                        .collect(),
                );
            }
        }
        Ok(rows)
    }

    fn text(rows: &[Vec<Option<Vec<u8>>>]) -> Vec<Vec<&str>> {
        rows.iter()
            .map(|r| {
                r.iter()
                    .map(|v| v.as_deref().map_or("NULL", |v| core::str::from_utf8(v).unwrap()))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn sniffs_and_reads_a_messy_file() {
        let bytes: &[u8] = b"\xEF\xBB\xBFReport\nGenerated today\n\nname;price;day;n\n\
            \"Smith; J\";1,25;31/01/2024;NA\nDoe;2,5;01/02/2024;3\nRoe;;29/02/2024\n";
        let nullstr: &[&[u8]] = &[b"NA"];
        let options =
            Options { decimal_separator: b',', nullstr, null_padding: true, ..Options::default() };
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &options).unwrap();
        let s = table.describe();
        assert_eq!((s.dialect.delimiter, s.skip_rows, s.header), (b';', 2, true));
        let kinds: Vec<&str> = s.columns.iter().map(|c| c.kind.name()).collect();
        assert_eq!(kinds, ["string", "float", "date", "int"]);
        assert_eq!(table.column_name(1), "price");
        assert_eq!(
            text(&scan(&table).unwrap()),
            [
                ["Smith; J", "1.25", "2024-01-31", "NULL"],
                ["Doe", "2.5", "2024-02-01", "3"],
                ["Roe", "NULL", "2024-02-29", "NULL"],
            ]
        );
    }

    #[test]
    fn fails_with_the_line_of_a_bad_row_or_skips_it() {
        let mut bytes = std::string::String::from("id,v\n");
        for i in 0..30_000 {
            let v = if i == 25_000 { "x" } else { "7" };
            core::fmt::Write::write_fmt(&mut bytes, format_args!("{i},{v}\n")).unwrap();
        }
        let bytes: &[u8] = bytes.as_bytes();
        let options = Options::default();
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &options).unwrap();
        assert_eq!(scan(&table).err(), Some(KernelError::Corrupt));
        let error = table.error().unwrap();
        assert_eq!(
            (error.line, error.column, error.kind),
            (25_002, Some(1), RowErrorKind::NotOfType)
        );
        let options = Options { ignore_errors: true, ..options };
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &options).unwrap();
        assert_eq!(scan(&table).unwrap().len(), 29_999);
        assert_eq!(table.skipped(), 1);
    }

    #[test]
    fn fails_on_bytes_that_are_not_utf8() {
        let mut bytes = std::vec::Vec::from(&b"name\r\n"[..]);
        for _ in 0..40_000 {
            bytes.extend_from_slice("plain\u{e9}\r\n".as_bytes());
        }
        bytes.extend_from_slice(b"caf\xE9 \x80\r\n");
        let bytes: &[u8] = &bytes;
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &Options::default()).unwrap();
        assert_eq!(scan(&table).err(), Some(KernelError::Corrupt));
        let error = table.error().unwrap();
        let place = (error.line, error.row, error.column, error.kind, error.value());
        assert_eq!(place, (40_002, 40_002, Some(0), RowErrorKind::NotUtf8, &b"caf\xE9 \x80"[..]));
    }

    #[test]
    fn fails_on_a_short_row_unless_padding_or_skipping_as_duckdb_does() {
        let bytes: &[u8] = b"a,b,c\n1,2,3\n4,5\n6,7,8,\n9,10,11,12\n0,0,0\n0,0,0\n";
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &Options::default()).unwrap();
        assert_eq!(scan(&table).err(), Some(KernelError::Corrupt));
        let error = table.error().unwrap();
        let few = RowErrorKind::TooFewFields { expected: 3, found: 2 };
        assert_eq!((error.line, error.kind), (3, few));
        let padded = Options { null_padding: true, ..Options::default() };
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &padded).unwrap();
        assert_eq!(scan(&table).err(), Some(KernelError::Corrupt));
        let many = RowErrorKind::TooManyFields { expected: 3, found: 4 };
        assert_eq!(table.error().map(|e| (e.line, e.kind)), Some((5, many)));
        let both = Options { ignore_errors: true, ..padded };
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &both).unwrap();
        let rows = [
            ["1", "2", "3"],
            ["4", "5", "NULL"],
            ["6", "7", "8"],
            ["0", "0", "0"],
            ["0", "0", "0"],
        ];
        assert_eq!(text(&scan(&table).unwrap()), rows);
        let skip = Options { ignore_errors: true, ..Options::default() };
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &skip).unwrap();
        let rows = [["1", "2", "3"], ["6", "7", "8"], ["0", "0", "0"], ["0", "0", "0"]];
        assert_eq!(text(&scan(&table).unwrap()), rows);
    }

    #[test]
    fn reads_blank_lines_in_one_column_as_nulls_as_duckdb_does() {
        let (one, two): (&[u8], &[u8]) = (b"\na\n1\n\n2\n\n", b"a,b\n1,2\n\n3,4\n");
        let table = CsvTable::open(pipit_testing::env(), &[&one], &Options::default()).unwrap();
        assert_eq!(text(&scan(&table).unwrap()), [["1"], ["NULL"], ["2"], ["NULL"]]);
        let table = CsvTable::open(pipit_testing::env(), &[&two], &Options::default()).unwrap();
        assert_eq!(text(&scan(&table).unwrap()), [["1", "2"], ["3", "4"]]);
    }

    #[test]
    fn fails_on_a_file_that_ends_in_a_quoted_field() {
        let bytes: &[u8] = b"a,b\n1,x\n2,\"never closed\n3,y\n";
        let table = CsvTable::open(pipit_testing::env(), &[&bytes], &Options::default()).unwrap();
        assert_eq!(scan(&table).err(), Some(KernelError::Corrupt));
        let error = table.error().unwrap();
        assert_eq!((error.line, error.row, error.kind), (3, 3, RowErrorKind::Unterminated));
    }

    #[test]
    fn reads_a_glob_whose_first_file_has_only_a_header() {
        let (first, second): (&[u8], &[u8]) = (b"a,b\n", b"a,b\n1,x\n2,y\n");
        let table =
            CsvTable::open(pipit_testing::env(), &[&first, &second], &Options::default()).unwrap();
        assert!(table.column_type(0) == DataType::Int64);
        assert_eq!(text(&scan(&table).unwrap()), [["1", "x"], ["2", "y"]]);
    }
}
