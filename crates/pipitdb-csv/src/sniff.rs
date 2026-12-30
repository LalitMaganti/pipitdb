//! Sniffing a file's dialect, preamble, header, column names and types from
//! a fixed sample of it, as DuckDB does: each candidate dialect parses the
//! first 64 KB, and the one with the largest share of rows of the same
//! width wins, then the one with more columns. A dialect that's in the
//! sample, such as a backslash escape, wins a tie. The sample is the same
//! whatever the budget or the size of reads, so the answer is too.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::memory::Env;

use crate::dialect::{Dialect, Field, Machine, Row};
use crate::reader::count_lines_in;
use crate::types::{self, ANY, Kind};
use crate::{Error, Options};

/// How much of a file its dialect is sniffed from.
pub const DIALECT_BYTES: usize = 64 << 10;
const DIALECT_ROWS: usize = 1000;
/// How many rows of data types are sniffed from.
pub const SAMPLE_ROWS: u64 = 20 << 10;
/// Rows before the table that a preamble can have.
const PREAMBLE_ROWS_MAX: usize = 20;
/// How much of a value that decided a type is kept, to show.
const EVIDENCE_BYTES: usize = 40;

const DELIMITERS: [u8; 4] = *b",;\t|";
const QUOTES: [Option<u8>; 3] = [Some(b'"'), None, Some(b'\'')];

/// What sniffing found, and why.
pub struct Sniffed {
    pub dialect: Dialect,
    /// Of the rows the dialect was chosen from, how many had the commonest
    /// width, and how many there were.
    pub consistent: (u32, u32),
    /// How many rows come before the header, or the data if there's none,
    /// and how many lines they take.
    pub skip_rows: u32,
    pub skip_lines: u64,
    pub header: bool,
    pub header_why: HeaderWhy,
    pub columns: SmallVec<Column>,
    /// Every column's name, and the values that decided their kinds.
    pub text: SmallVec<u8>,
}

pub struct Column {
    pub kind: Kind,
    /// Its name, in `Sniffed::text`.
    pub name: (u32, u32),
    pub why: KindWhy,
}

/// Why a column has its kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KindWhy {
    Override,
    /// Every sampled value fits it. The last to rule out a kind was in row
    /// `row` of the file, from 1, and is in `Sniffed::text`, cut short.
    Sampled {
        row: u64,
        value: (u32, u32),
    },
    /// No sampled value wasn't null.
    Nulls,
}

/// Why the first row is, or isn't, a header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeaderWhy {
    Override,
    /// A value in it isn't of column `column`'s kind.
    NotOfKind {
        column: u32,
    },
    /// Every column is strings, as DuckDB assumes.
    Strings,
    Empty,
    /// It's years over columns of numbers, as in a wide time series.
    Years,
    /// It's the only row, and not all numbers or dates.
    Alone,
    /// Every value in it fits its column's kind.
    Fits,
}

impl Sniffed {
    pub fn name(&self, column: usize) -> &str {
        self.str(at!(self.columns, column).name)
    }

    pub fn str(&self, (start, end): (u32, u32)) -> &str {
        core::str::from_utf8(at!(self.text, start as usize..end as usize)).unwrap_or("?")
    }
}

/// What a column's sampled values, but nulls, can all be: `types` bits;
/// the row and value that last narrowed them, if any did; and whether any
/// value, even a null, wasn't empty.
#[derive(Clone, Copy)]
struct Stats {
    can: u8,
    why: Option<(u64, (u32, u32))>,
    filled: bool,
}

const FRESH: Stats = Stats { can: ANY, why: None, filled: false };

/// Sniffs `samples`, where each `(bytes, whole)` is a prefix of a file and
/// whether it is the entire file. Finds the dialect from the first sample with
/// any rows, and types from as many as it takes to have `SAMPLE_ROWS` rows.
pub fn sniff(env: &Env, samples: &[(&[u8], bool)], options: &Options) -> Result<Sniffed, Error> {
    let sniffed = (|| {
        for (i, &(bytes, whole)) in samples.iter().enumerate() {
            let head = at!(bytes, ..bytes.len().min(DIALECT_BYTES));
            if head.starts_with(&[0xFF, 0xFE]) || head.starts_with(&[0xFE, 0xFF]) {
                return Err(Error::Utf16);
            }
            let head_whole = whole && head.len() == bytes.len();
            let text = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
            if let Some((dialect, skip, consistent)) =
                choose_dialect(env, text, head_whole, options)?
            {
                return sniff_columns(env, at!(samples, i..), dialect, (skip, consistent), options);
            }
        }
        Err(Error::Empty)
    })();
    sniffed.map_err(|e| if e == Error::OutOfMemory { Error::BudgetTooSmallToSniff } else { e })
}

/// A dialect, how many rows of preamble it reads, its commonest width, and
/// how many rows had it of how many.
type Choice = (Dialect, usize, (u32, u32, u32));

/// The dialect that reads `head` most consistently, how many rows of
/// preamble it has, and how many rows had its width of how many, or
/// `None` if it has no rows. `whole` says whether `head` is all of the
/// file, or else its last row may be cut off, and is left out.
fn choose_dialect(
    env: &Env,
    head: &[u8],
    whole: bool,
    options: &Options,
) -> Result<Option<Choice>, Error> {
    let comment = head.first() == Some(&b'#') || head.windows(2).any(|w| w == b"\n#");
    let backslash = head.windows(2).any(|w| w == b"\\\"");
    let mut widths = SmallVec::fixed(env, DIALECT_ROWS)?;
    let mut best: Option<((bool, u64, u32), Choice)> = None;
    // A delimiter that's set is the only one, even if it's not a candidate.
    let delimiters = options.delim.as_ref().map_or(&DELIMITERS[..], core::slice::from_ref);
    for &delimiter in delimiters {
        if delimiter != b',' && options.delim.is_none() && !head.contains(&delimiter) {
            continue;
        }
        let quotes = QUOTES.into_iter().filter(|q| options.quote.is_none_or(|o| o == *q));
        for quote in
            quotes.filter(|q| options.quote.is_some() || q.is_none_or(|q| head.contains(&q)))
        {
            let backslash = backslash || options.escape.is_some();
            let escapes = [Some(b'\\'), quote].into_iter().skip(usize::from(!backslash));
            let escapes = escapes.take(if quote.is_some() { 2 } else { 1 });
            let escapes = escapes.filter(|e| options.escape.is_none_or(|o| o == *e));
            for escape in escapes.map(|e| e.filter(|_| quote.is_some())) {
                for comment in [Some(b'#'), None].into_iter().skip(usize::from(!comment)) {
                    let dialect = Dialect { delimiter, quote, escape, comment };
                    widths.clear();
                    let machine = Machine::new(dialect);
                    let mut at = 0;
                    while widths.len() < DIALECT_ROWS {
                        let mut filled = 0;
                        match machine
                            .row(head, at, whole, |_, f| filled += u32::from(f.end > f.start))
                        {
                            Row::Fields { end, fields } => {
                                widths.extend_within(core::iter::once((fields, filled)));
                                at = end;
                            }
                            Row::Empty { end } if end < head.len() => at = end,
                            _ => break,
                        }
                    }
                    let (width, rows) = mode(&widths);
                    #[expect(clippy::cast_possible_truncation, reason = "below `DIALECT_ROWS`")]
                    let consistent = (width, rows as u32, widths.len() as u32);
                    // The share of rows of that width, in parts per million.
                    let share = (rows as u64 * 1_000_000).checked_div(widths.len() as u64);
                    let key = (width > 1, share.unwrap_or(0), width);
                    if best.as_ref().is_none_or(|b| key > b.0) {
                        best = Some((key, (dialect, preamble(&widths, width), consistent)));
                    }
                }
            }
        }
    }
    let skip = |skip| options.skip.map_or(skip, |s| s as usize);
    Ok(best
        .filter(|b| b.0.1 > 0)
        .map(|(_, (dialect, s, consistent))| (dialect, skip(s), consistent)))
}

/// How many of the rows, of `widths` fields with as many filled, come
/// before the table of `width` columns: a preamble of narrower rows, half
/// as wide or two fields at most, or with one field filled at most, and
/// some text.
fn preamble(widths: &[(u32, u32)], width: u32) -> usize {
    let narrow = |&(n, filled): &(u32, u32)| {
        (n < width && n <= (width / 2).max(2)) || (width >= 3 && filled <= 1)
    };
    let skip = widths.iter().position(|row| !narrow(row)).unwrap_or(0);
    let text = at!(widths, ..skip).iter().any(|&(n, filled)| filled > 0 || n < width);
    let starts = widths.get(skip).is_some_and(|&(n, _)| n == width);
    if skip <= PREAMBLE_ROWS_MAX && starts && text { skip } else { 0 }
}

/// The field count most of `widths` have, the larger if tied, and how many.
fn mode(widths: &[(u32, u32)]) -> (u32, usize) {
    let mut best = (0, 0);
    for &(w, _) in widths {
        let rows = widths.iter().filter(|&&(x, _)| x == w).count();
        if (rows, w) > (best.1, best.0) {
            best = (w, rows);
        }
    }
    best
}

/// The fields of the last row `rows` found, with escapes removed, one
/// after another in `bytes`, ending at `ends`.
struct Values {
    bytes: SmallVec<u8>,
    ends: SmallVec<usize>,
}

impl Values {
    fn new(env: &Env) -> Result<Values, Error> {
        Ok(Values { bytes: SmallVec::new(env, 1 << 30)?, ends: SmallVec::new(env, 1 << 24)? })
    }

    /// Replaces the values with those of `fields`, of the row in `bytes`.
    fn read(&mut self, machine: &Machine, bytes: &[u8], fields: &[Field]) -> Result<(), Error> {
        self.bytes.clear();
        self.ends.clear();
        for &f in fields {
            let start = self.bytes.len();
            self.bytes.extend_zeroed((f.end - f.start) as usize)?;
            let n = machine.unescape(bytes, f, at_mut!(self.bytes, start..));
            self.bytes.truncate(start + n);
            self.ends.push(self.bytes.len())?;
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    /// Field `i`, or nothing if there are fewer.
    fn get(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends.get(i - 1).copied().unwrap_or(0) };
        self.ends.get(i).map_or(&[], |&end| at!(self.bytes, start..end))
    }
}

/// Cursor scanning rows from a single sample slice.
struct SliceRows<'a> {
    bytes: &'a [u8],
    at: usize,
    whole: bool,
    row: u64,
}

impl<'a> SliceRows<'a> {
    fn new(bytes: &'a [u8], whole: bool) -> SliceRows<'a> {
        let at = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) { 3 } else { 0 };
        SliceRows { bytes, at, whole, row: 0 }
    }

    fn next(
        &mut self,
        machine: &Machine,
        fields: &mut SmallVec<Field>,
    ) -> Result<Option<usize>, Error> {
        loop {
            fields.clear();
            let mut full = false;
            let start = self.at;
            match machine.row(self.bytes, start, self.whole, |_, f| {
                full |= fields.push(f).is_err();
            }) {
                Row::Fields { end, .. } => {
                    if full {
                        return Err(Error::OutOfMemory);
                    }
                    self.at = end;
                    self.row += 1;
                    return Ok(Some(start));
                }
                Row::Empty { end } => {
                    self.at = end;
                    if end >= self.bytes.len() {
                        return Ok(None);
                    }
                }
                Row::More | Row::Unterminated => return Ok(None),
            }
        }
    }
}

/// Sniffs the header, names and types of `samples` in `dialect`, the first
/// of which has `skip` rows of preamble.
fn sniff_columns(
    env: &Env,
    samples: &[(&[u8], bool)],
    dialect: Dialect,
    (skip, (common, rows, of)): (usize, (u32, u32, u32)),
    options: &Options,
) -> Result<Sniffed, Error> {
    let consistent = (rows, of);
    let machine = Machine::new(dialect);
    let (first_bytes, first_whole) = *at!(samples, 0);
    let mut rows = SliceRows::new(first_bytes, first_whole);
    let mut fields = SmallVec::new(env, 1 << 24)?;
    let mut offset = 0;
    for _ in 0..=skip {
        offset = rows.next(&machine, &mut fields)?.unwrap_or(offset);
    }
    let skip_lines =
        if skip == 0 { 0 } else { count_lines_in(at!(first_bytes, ..offset), false).0 };
    let first_row = rows.row;
    let mut first = Values::new(env)?;
    first.read(&machine, rows.bytes, &fields)?;
    let mut text = SmallVec::new(env, 1 << 30)?;
    let mut stats = SmallVec::new(env, 1 << 24)?;
    let mut values = Values::new(env)?;
    let mut seen = 0;
    let mut more = at!(samples, 1..).iter();
    while seen < SAMPLE_ROWS {
        if rows.next(&machine, &mut fields)?.is_none() {
            let Some(&(bytes, whole)) = more.next() else { break };
            rows = SliceRows::new(bytes, whole);
            // Later files' preambles and headers are as the first's.
            for _ in 0..=skip {
                rows.next(&machine, &mut fields)?;
            }
            continue;
        }
        values.read(&machine, rows.bytes, &fields)?;
        note_row(options, &mut stats, &mut text, &values, rows.row)?;
        seen += 1;
    }
    // As DuckDB, the table is as wide as most rows. Columns empty in every
    // row, as a trailing delimiter makes, are left out.
    let mut width = common as usize;
    while width > 1
        && stats.get(width - 1).is_none_or(|s| !s.filled)
        && first.get(width - 1).is_empty()
    {
        width -= 1;
    }
    while stats.len() < width {
        stats.push(FRESH)?;
    }
    let kinds = |s: &Stats| types::kind_of(s.can, s.why.is_some());
    let (header, header_why) = match options.header {
        Some(header) => (header, HeaderWhy::Override),
        None => is_header(&first, at!(stats, ..width), (seen, options), kinds),
    };
    if !header {
        note_row(options, &mut stats, &mut text, &first, first_row)?;
    }
    let columns =
        columns(env, &mut text, &stats[..width], header.then_some(&first), options, kinds)?;
    #[expect(clippy::cast_possible_truncation, reason = "below `PREAMBLE_ROWS_MAX`")]
    let skip_rows = skip as u32;
    Ok(Sniffed { dialect, consistent, skip_rows, skip_lines, header, header_why, columns, text })
}

/// The columns `stats` describe, named by the header `names`, if there is
/// one, in `text`, or else numbered.
fn columns(
    env: &Env,
    text: &mut SmallVec<u8>,
    stats: &[Stats],
    names: Option<&Values>,
    options: &Options,
    kinds: impl Fn(&Stats) -> Kind,
) -> Result<SmallVec<Column>, Error> {
    let mut columns = SmallVec::fixed(env, stats.len())?;
    for (i, s) in stats.iter().enumerate() {
        let start = text.len();
        let name = names.map_or(&[][..], |n| n.get(i).trim_ascii());
        #[expect(clippy::cast_possible_truncation, reason = "below 2^24 columns")]
        let name = core::str::from_utf8(name).map_err(|_| Error::NotUtf8 { column: i as u32 })?;
        text.extend_from_slice(name.as_bytes())?;
        if text.len() == start {
            append_number(text, b"column", i)?;
        }
        dedupe(text, &columns, start)?;
        #[expect(clippy::cast_possible_truncation, reason = "names are below 1 GiB")]
        let name = (start as u32, text.len() as u32);
        let (kind, why) = match (options.types.get(i).copied().flatten(), s.why) {
            (Some(kind), _) => (kind, KindWhy::Override),
            (None, Some((row, value))) => (kinds(s), KindWhy::Sampled { row, value }),
            (None, None) => (Kind::Null, KindWhy::Nulls),
        };
        columns.push(Column { kind, name, why })?;
    }
    Ok(columns)
}

/// Narrows `stats` by the values of row `row`, keeping in `text` each that
/// narrowed its column's kinds.
fn note_row(
    options: &Options,
    stats: &mut SmallVec<Stats>,
    text: &mut SmallVec<u8>,
    values: &Values,
    row: u64,
) -> Result<(), Error> {
    while stats.len() < values.len() {
        stats.push(FRESH)?;
    }
    for (i, s) in stats.iter_mut().enumerate().take(values.len()) {
        let value = values.get(i);
        s.filled |= !value.is_empty();
        if types::is_null(value, options.nullstr) || (s.why.is_some() && s.can == 0) {
            continue;
        }
        let can = types::classify(value, s.can, options.decimal_separator);
        if can != s.can || s.why.is_none() {
            let start = text.len();
            text.extend_from_slice(at!(value, ..value.len().min(EVIDENCE_BYTES)))?;
            #[expect(clippy::cast_possible_truncation, reason = "below 1 GiB")]
            let span = (start as u32, text.len() as u32);
            *s = Stats { can, why: Some((row, span)), filled: true };
        }
    }
    Ok(())
}

/// Whether `row`, the first, names the columns, given `stats` of `rows`
/// rows after it, as DuckDB decides: if a value in it isn't of its column's
/// kind, or every column is strings. A row of years over columns of
/// numbers, as in a wide time series, does too.
fn is_header(
    row: &Values,
    stats: &[Stats],
    (rows, options): (u64, &Options),
    kinds: impl Fn(&Stats) -> Kind,
) -> (bool, HeaderWhy) {
    let mark = options.decimal_separator;
    let null = |v: &[u8]| types::is_null(v, options.nullstr);
    let typed = |i: usize| types::classify(row.get(i), ANY, mark) != 0;
    if rows == 0 {
        let alone = (0..row.len()).any(|i| !null(row.get(i)) && !typed(i));
        return (alone, if alone { HeaderWhy::Alone } else { HeaderWhy::Fits });
    }
    let strings = |s: &Stats| matches!(kinds(s), Kind::String | Kind::Null);
    let year = |i| types::parse_int(row.get(i).trim_ascii()).filter(|y| (1000..3000).contains(y));
    let mismatch = stats.iter().enumerate().position(|(i, s)| {
        let v = row.get(i);
        !strings(s) && !null(v) && types::classify(v, s.can, mark) == 0
    });
    if let Some(column) = mismatch {
        #[expect(clippy::cast_possible_truncation, reason = "below 2^24 columns")]
        return (true, HeaderWhy::NotOfKind { column: column as u32 });
    }
    if stats.iter().all(strings) {
        (true, HeaderWhy::Strings)
    } else if (0..row.len()).all(|i| row.get(i).trim_ascii().is_empty()) {
        (true, HeaderWhy::Empty)
    } else if (1..row.len()).any(|i| year(i - 1).zip(year(i)).is_some_and(|(a, b)| b == a + 1)) {
        (true, HeaderWhy::Years)
    } else {
        (false, HeaderWhy::Fits)
    }
}

fn append_number(text: &mut SmallVec<u8>, prefix: &[u8], n: usize) -> Result<(), Error> {
    text.extend_from_slice(prefix)?;
    let digits = n.checked_ilog10().unwrap_or(0) + 1;
    for d in (0..digits).rev() {
        text.push(b'0' + u8::try_from(n / 10usize.pow(d) % 10).unwrap_or(0))?;
    }
    Ok(())
}

/// Makes the name from `start` of `text` differ from every name in
/// `columns`, by appending `_1`, `_2` and so on.
fn dedupe(text: &mut SmallVec<u8>, columns: &[Column], start: usize) -> Result<(), Error> {
    let base = text.len();
    for suffix in 1.. {
        let taken = columns.iter().any(|c| {
            at!(text, c.name.0 as usize..c.name.1 as usize).eq_ignore_ascii_case(at!(text, start..))
        });
        if !taken {
            break;
        }
        text.truncate(base);
        append_number(text, b"_", suffix)?;
    }
    Ok(())
}
