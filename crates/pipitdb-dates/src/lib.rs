//! Dates and times in expressions, of integers as Parquet encodes them: a
//! date as days since 1970-01-01, a timestamp as seconds, milliseconds,
//! microseconds or nanoseconds since then, in UTC. Each function is told
//! which, by its last argument, a literal: `'days'`, `'s'` (or SQLite's
//! `'unixepoch'`), `'ms'`, `'us'` or `'ns'`. An embedder registers them as
//! the set `DATE_FUNCTIONS`.
//!
//! - `date_part(part, t, encoding)`: `t`'s `'year'`, `'month'`, `'day'`,
//!   `'hour'`, `'minute'`, `'second'`, `'dow'`, from 0 on Sunday, or `'doy'`,
//!   from 1, as Postgres's and DuckDB's.
//! - `date_trunc(unit, t, encoding)`: `t`, in its encoding, at the start of
//!   its `'year'`, `'month'`, `'week'`, which starts on Monday, `'day'`,
//!   `'hour'`, `'minute'` or `'second'`.
//! - `add_days(t, n, encoding)`: `t`, `n` days later.
//! - `date(t, encoding)` and `datetime(t, encoding)`: `t` as
//!   `YYYY-MM-DD` or `YYYY-MM-DD HH:MM:SS`, as SQLite's.

#![no_std]

use pipit_kernel::column::{ColumnView, DataType};
use pipit_kernel::context::Context;
use pipit_kernel::error::Error;
use pipit_kernel::function::validity_of;
use pipit_kernel::function::{DynFunction, Function};
use pipit_kernel::query::{Binary, Value};
use pipit_pipesql::ast::Node;
use pipit_pipesql::compile::Compiler;
use pipit_pipesql::error::{Error as CompileError, ErrorCode};
use pipit_pipesql::expression::{Bind, call_bound, compile_arguments};
use pipit_pipesql::registry::FunctionRule;

pub const DATE_FUNCTIONS: &[FunctionRule] = &[
    FunctionRule {
        name: "date_part",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, node| bind_of(c, node, &PARTS);
            call_bound(compiler, (node, depth), PART, bind)
        },
    },
    FunctionRule {
        name: "date_trunc",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, node| bind_of(c, node, &UNITS);
            call_bound(compiler, (node, depth), PART, bind)
        },
    },
    FunctionRule { name: "add_days", compile: add_days },
    FunctionRule {
        name: "date",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, node| bind_format(c, node, false);
            call_bound(compiler, (node, depth), FORMAT, bind)
        },
    },
    FunctionRule {
        name: "datetime",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, node| bind_format(c, node, true);
            call_bound(compiler, (node, depth), FORMAT, bind)
        },
    },
];

/// A part's name, a time, and its encoding's, and an integer result.
const PART: (&[DataType], DataType) =
    (&[DataType::String, DataType::Int64, DataType::String], DataType::Int64);

/// A time and its encoding's name, and a string result.
const FORMAT: (&[DataType], DataType) = (&[DataType::Int64, DataType::String], DataType::String);

/// How a time is held as an integer: in units since 1970-01-01.
#[derive(Clone, Copy)]
struct Encoding {
    /// Units in a day.
    per_day: i64,
    /// Units in a second, or 1 for days, whose seconds are all 0.
    per_second: i64,
}

static ENCODINGS: [(&str, Encoding); 6] = [
    ("days", Encoding { per_day: 1, per_second: 1 }),
    ("s", Encoding { per_day: 86_400, per_second: 1 }),
    ("unixepoch", Encoding { per_day: 86_400, per_second: 1 }),
    ("ms", Encoding { per_day: 86_400_000, per_second: 1_000 }),
    ("us", Encoding { per_day: 86_400_000_000, per_second: 1_000_000 }),
    ("ns", Encoding { per_day: 86_400_000_000_000, per_second: 1_000_000_000 }),
];

impl Encoding {
    /// The day `t` is in, and the seconds into it.
    fn split(self, t: i64) -> (i64, i64) {
        (t.div_euclid(self.per_day), t.rem_euclid(self.per_day) / self.per_second)
    }

    /// The time `seconds` into `day`, or the nearest it can hold.
    fn join(self, day: i64, seconds: i64) -> i64 {
        day.saturating_mul(self.per_day).saturating_add(seconds * self.per_second)
    }
}

/// What a function computes of a time, of its encoding.
type Of = fn(Encoding, i64) -> i64;

/// `date_part`'s parts.
static PARTS: [(&str, Of); 8] = [
    ("year", |e, t| civil(e.split(t).0).year),
    ("month", |e, t| civil(e.split(t).0).month),
    ("day", |e, t| civil(e.split(t).0).day),
    ("hour", |e, t| e.split(t).1 / 3600),
    ("minute", |e, t| e.split(t).1 / 60 % 60),
    ("second", |e, t| e.split(t).1 % 60),
    ("dow", |e, t| (weekday_from_monday(e.split(t).0) + 1) % 7),
    ("doy", |e, t| civil(e.split(t).0).day_of_year + 1),
];

/// `date_trunc`'s units: where each starts, in the time's encoding.
static UNITS: [(&str, Of); 7] = [
    ("year", |e, t| days_back(e, t, |day| civil(day).day_of_year)),
    ("month", |e, t| days_back(e, t, |day| civil(day).day - 1)),
    ("week", |e, t| days_back(e, t, weekday_from_monday)),
    ("day", |e, t| days_back(e, t, |_| 0)),
    ("hour", |e, t| seconds_back(e, t, 3600)),
    ("minute", |e, t| seconds_back(e, t, 60)),
    ("second", |e, t| seconds_back(e, t, 1)),
];

/// The start of the day `back(day)` days before `t`'s.
fn days_back(encoding: Encoding, t: i64, back: fn(i64) -> i64) -> i64 {
    let day = encoding.split(t).0;
    encoding.join(day - back(day), 0)
}

/// `t`, back to a whole number of `seconds` into its day.
fn seconds_back(encoding: Encoding, t: i64, seconds: i64) -> i64 {
    let (day, within) = encoding.split(t);
    encoding.join(day, within - within % seconds)
}

/// What argument `i` of the call `node`, a string literal, names in
/// `table`, ignoring case.
fn named<T: Copy>(
    compiler: &Compiler<'_, '_>,
    node: Node,
    i: u32,
    table: &[(&str, T)],
) -> Result<T, CompileError> {
    let argument = compiler.node(node.first_child() + i);
    let name = compiler.string_literal(argument)?;
    let found = name.and_then(|name| {
        table.iter().find(|(n, _)| n.as_bytes().eq_ignore_ascii_case(&name)).map(|&(_, t)| t)
    });
    found.ok_or_else(|| CompileError::new(ErrorCode::InvalidArgument, compiler.span(argument)))
}

/// A date: its year, month and day, from 1, and its day of the year, from
/// 0.
struct Civil {
    year: i64,
    month: i64,
    day: i64,
    day_of_year: i64,
}

/// The date `days` after 1970-01-01, in the proleptic Gregorian calendar,
/// as Howard Hinnant's `civil_from_days`, from years that start in March.
fn civil(days: i64) -> Civil {
    // Days from 0000-03-01, in 400-year eras, split so as not to overflow.
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097) + 719_468);
    let (era, day_of_era) = (era + day / 146_097, day % 146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_march_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_march_year + 2) / 153;
    let day = day_of_march_year - (153 * march_month + 2) / 5 + 1;
    let (month, january) =
        if march_month < 10 { (march_month + 3, false) } else { (march_month - 9, true) };
    let year = year_of_era + era * 400 + i64::from(january);
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    // March to December come after January's 31 days and February's.
    let day_of_year =
        if january { day_of_march_year - 306 } else { day_of_march_year + 59 + i64::from(leap) };
    Civil { year, month, day, day_of_year }
}

/// Monday to Sunday as 0 to 6: 1970-01-01 was a Thursday.
fn weekday_from_monday(days: i64) -> i64 {
    (days.rem_euclid(7) + 3) % 7
}

/// Binds `date_part` or `date_trunc`, whose first argument names one of
/// `table`, and last an encoding.
fn bind_of(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    table: &[(&str, Of)],
) -> Result<DynFunction, CompileError> {
    let of = named(compiler, node, 1, table)?;
    let encoding = named(compiler, node, 3, &ENCODINGS)?;
    Ok(DynFunction::new(compiler.env(), Compute { encoding, of })?)
}

fn bind_format(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    time: bool,
) -> Result<DynFunction, CompileError> {
    let encoding = named(compiler, node, 2, &ENCODINGS)?;
    Ok(DynFunction::new(compiler.env(), Format { encoding, time })?)
}

/// `add_days(t, n, encoding)`: `t + n * per_day`, which the kernel computes,
/// failing if it overflows.
fn add_days(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let values = compile_arguments(compiler, (node, depth), 3, 3)?;
    let encoding = named(compiler, node, 3, &ENCODINGS)?;
    let (t, n) = (*pipit_kernel::at!(values, 0), *pipit_kernel::at!(values, 1));
    let builder = &mut compiler.builder;
    let per_day = builder.int(encoding.per_day)?;
    let days = builder.binary(Binary::Multiply, n, per_day)?;
    Ok(builder.binary(Binary::Add, t, days)?)
}

/// `date_part` or `date_trunc`: an integer of each time.
struct Compute {
    encoding: Encoding,
    of: Of,
}

impl Function for Compute {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let Some(&t) = arguments.get(1) else { pipit_kernel::failed!() };
        let validity = validity_of(context, arguments)?;
        let mut values = context.values_buffer(t.row_count() as usize * 8)?;
        for (o, &t) in values.as_mut_slice::<i64>().iter_mut().zip(t.int64s()) {
            *o = (self.of)(self.encoding, t);
        }
        Ok(ColumnView::new(context, DataType::Int64, values, validity)?)
    }
}

/// `date` and `datetime`: a time as text.
struct Format {
    encoding: Encoding,
    /// Whether the time of day follows the date.
    time: bool,
}

/// The longest text: a 17-digit year, signed, as days since 1970 can
/// reach, then `-MM-DD HH:MM:SS`.
const TEXT_MAX: usize = 18 + 15;

impl Function for Format {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let Some(&t) = arguments.first() else { pipit_kernel::failed!() };
        let rows = t.row_count() as usize;
        let validity = validity_of(context, arguments)?;
        let mut words = context.values_buffer(rows * 8)?;
        // An empty string first, which nulls are; then each row's, its
        // length first.
        let mut bytes = context.bytes_buffer(4 + rows * (4 + TEXT_MAX))?;
        let out = bytes.as_mut_slice::<u8>();
        pipit_kernel::at_mut!(out, ..4).fill(0);
        let mut end = 4;
        for (row, word) in words.as_mut_slice::<u64>().iter_mut().enumerate() {
            *word = 0;
            #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
            if t.is_null(row as u32) {
                continue;
            }
            let text = pipit_kernel::at_mut!(out, end + 4..end + 4 + TEXT_MAX);
            let len = self.write(*pipit_kernel::at!(t.int64s(), row), text);
            #[expect(clippy::cast_possible_truncation, reason = "at most `TEXT_MAX`")]
            pipit_kernel::at_mut!(out, end..end + 4).copy_from_slice(&(len as u32).to_le_bytes());
            *word = end as u64;
            end += 4 + len;
        }
        Ok(ColumnView::strings(context, words, bytes, validity)?)
    }
}

impl Format {
    /// Writes `t` as text to the start of `out`, and returns its length.
    fn write(&self, t: i64, out: &mut [u8]) -> usize {
        let (day, seconds) = self.encoding.split(t);
        let date = civil(day);
        let mut len = year(date.year, out);
        let mut put = |separator: u8, value: i64| {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "below 100"
            )]
            let value = value as u8;
            pipit_kernel::at_mut!(out, len..len + 3).copy_from_slice(&[
                separator,
                b'0' + value / 10,
                b'0' + value % 10,
            ]);
            len += 3;
        };
        put(b'-', date.month);
        put(b'-', date.day);
        if self.time {
            put(b' ', seconds / 3600);
            put(b':', seconds / 60 % 60);
            put(b':', seconds % 60);
        }
        len
    }
}

/// Writes `year` to the start of `out`, in at least four digits, and with a
/// sign if it's negative, as ISO 8601 extends years; returns its length.
fn year(year: i64, out: &mut [u8]) -> usize {
    const DIGITS: usize = 20;
    let mut digits = [0_u8; DIGITS];
    let (mut rest, mut count) = (year.unsigned_abs(), 0);
    while rest != 0 || count < 4 {
        let digit = (rest % 10) as u8;
        *pipit_kernel::at_mut!(digits, DIGITS - 1 - count) = b'0' + digit;
        (rest, count) = (rest / 10, count + 1);
    }
    let sign = usize::from(year < 0);
    if year < 0 {
        *pipit_kernel::at_mut!(out, 0) = b'-';
    }
    let digits = pipit_kernel::at!(digits, DIGITS - count..);
    pipit_kernel::at_mut!(out, sign..sign + count).copy_from_slice(digits);
    sign + count
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::String;
    use std::vec::Vec;

    use pipit_kernel::scannable::{Catalog, DynScannable};
    use pipit_kernel::session::Session;
    use pipit_kernel::table::Table;
    use pipit_pipesql::compile::compile;
    use pipit_pipesql::registry::Registry;
    use pipit_pipesql::stages::RELATIONAL;

    use super::*;
    use pipit_testing::ExpectReady;

    static REGISTRY: Registry = Registry::new(&[RELATIONAL]).with_functions(&[DATE_FUNCTIONS]);

    /// Table `t`: `d`, days, and `ms`, milliseconds, of the same times.
    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    /// 2024-02-29 13:45:30.250, 1969-12-31 23:59:59.999, 1970-01-01, and
    /// 1900-03-01 06:00, which is before a year that isn't leap.
    const MS: [i64; 4] = [1_709_214_330_250, -1, 0, -2_203_891_200_000 + 6 * 3_600_000];

    fn catalog() -> Tables {
        let context = &mut Context::new(pipit_testing::env(), None);
        let days = MS.map(|ms| Some(ms.div_euclid(86_400_000)));
        let d = ColumnView::from_int64s(context, days.into_iter()).unwrap();
        let ms = ColumnView::from_int64s(context, MS.map(Some).into_iter()).unwrap();
        let columns = &[("d", DataType::Int64), ("ms", DataType::Int64)];
        let table = Table::new(pipit_testing::env(), columns, &[&[d, ms]]).unwrap();
        Tables(DynScannable::new(pipit_testing::env(), table).unwrap())
    }

    /// The values of `expression` at each row of `t`, as text.
    fn select(expression: &str) -> Vec<String> {
        let catalog = catalog();
        let query = std::format!("FROM t |> SELECT {expression} AS y");
        let mut session = Session::new(pipit_testing::env());
        let query = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(query).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = rows.poll_next().expect_ready().unwrap() {
            let column = batch.column(prepared.columns()[0].position);
            for i in 0..batch.selection().len() {
                let row = batch.selection().kept().row(i) as usize;
                out.push(match column.data_type() {
                    DataType::String => {
                        String::from_utf8(column.string_values().get(row).to_vec()).unwrap()
                    }
                    _ => std::format!("{}", column.int64s()[row]),
                });
            }
        }
        out
    }

    #[test]
    fn extracts_parts() {
        assert_eq!(select("date_part('year', ms, 'ms')"), ["2024", "1969", "1970", "1900"]);
        assert_eq!(select("date_part('month', d, 'days')"), ["2", "12", "1", "3"]);
        assert_eq!(select("date_part('day', ms, 'ms')"), ["29", "31", "1", "1"]);
        assert_eq!(select("date_part('HOUR', ms * 1000, 'us')"), ["13", "23", "0", "6"]);
        assert_eq!(select("date_part('minute', ms / 1000, 's')"), ["45", "0", "0", "0"]);
        assert_eq!(select("date_part('dow', d, 'days')"), ["4", "3", "4", "4"]);
        assert_eq!(select("date_part('doy', ms, 'ms')"), ["60", "365", "1", "60"]);
    }

    #[test]
    fn truncates_and_formats() {
        let datetime =
            |unit| select(&std::format!("datetime(date_trunc('{unit}', ms, 'ms'), 'ms')"));
        assert_eq!(datetime("year")[0], "2024-01-01 00:00:00");
        assert_eq!(datetime("month")[1], "1969-12-01 00:00:00");
        assert_eq!(datetime("week")[0], "2024-02-26 00:00:00");
        assert_eq!(datetime("hour")[0], "2024-02-29 13:00:00");
        assert_eq!(select("date(add_days(d, 1, 'days'), 'days')")[0], "2024-03-01");
        assert_eq!(select("datetime(add_days(ms, -1, 'ms'), 'ms')")[3], "1900-02-28 06:00:00");
        assert_eq!(select("date(-800000, 'days')")[0], "-0221-09-04");
    }

    #[test]
    fn needs_known_names() {
        let catalog = catalog();
        for query in ["date_part('fortnight', d, 'days')", "date(d, 'hours')", "date(d, ms)"] {
            let query = std::format!("FROM t |> SELECT {query} AS y");
            let error = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes());
            assert_eq!(error.err().map(|e| e.code), Some(ErrorCode::InvalidArgument));
        }
    }
}
