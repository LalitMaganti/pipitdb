//! What a field's text can be read as, and reading it.

/// What a column holds, as sniffed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Only nulls were seen: read as strings.
    Null,
    /// `true`, `false`, `t` or `f`, read as 1 or 0.
    Bool,
    Int,
    /// With `Options::decimal_separator` as its decimal mark.
    Float,
    /// A date with its parts in this order, read as `YYYY-MM-DD` text.
    Date(Order),
    String,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Null => "null",
            Kind::Bool => "bool",
            Kind::Int => "int",
            Kind::Float => "float",
            Kind::Date(_) => "date",
            Kind::String => "string",
        }
    }
}

/// Which part of a date comes first, then second.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    YearMonthDay,
    DayMonthYear,
    MonthDayYear,
}

// What a value can be, as bits, so a column's candidates are their `&`.
// When several fit every value, the lowest wins.
pub const BOOL: u8 = 1;
pub const INT: u8 = 2;
pub const FLOAT: u8 = 4;
/// A date in `ORDERS[i]`, by bit `DATE << i`.
pub const DATE: u8 = 8;
pub const ANY: u8 = 63;

/// The orders dates are tried in: DuckDB's, so a date that reads day
/// first and month first, such as 01/02/2024, is day first.
const ORDERS: [Order; 3] = [Order::YearMonthDay, Order::DayMonthYear, Order::MonthDayYear];

/// Whether `value` is null: empty, or one of `nullstr`.
pub fn is_null(value: &[u8], nullstr: &[&[u8]]) -> bool {
    value.trim_ascii().is_empty() || nullstr.contains(&value)
}

/// Which of `can` `value`, not null, can be read as, with `mark` as the
/// decimal mark.
pub fn classify(value: &[u8], can: u8, mark: u8) -> u8 {
    let v = value.trim_ascii();
    let mut out = 0;
    if [&b"true"[..], b"false", b"t", b"f"].iter().any(|b| v.eq_ignore_ascii_case(b)) {
        out |= BOOL;
    }
    if parse_int(v).is_some() {
        out |= INT | FLOAT;
    } else if can & FLOAT != 0 && parse_float(v, mark).is_some() {
        out |= FLOAT;
    }
    for (i, &order) in ORDERS.iter().enumerate() {
        if can & (DATE << i) != 0 && date(v, order).is_some() {
            out |= DATE << i;
        }
    }
    out & can
}

/// The kind a column whose values can all be `can` is read as, if `seen`
/// any.
pub fn kind_of(can: u8, seen: bool) -> Kind {
    match can.trailing_zeros() {
        _ if !seen => Kind::Null,
        0 => Kind::Bool,
        1 => Kind::Int,
        2 => Kind::Float,
        bit @ 3..=5 => Kind::Date(*at!(ORDERS, bit as usize - 3)),
        _ => Kind::String,
    }
}

/// An integer, with an optional minus. A leading zero or plus makes it a
/// code, such as a postal code or a phone number, not a number.
pub fn parse_int(v: &[u8]) -> Option<i64> {
    let digits = v.strip_prefix(b"-").unwrap_or(v);
    if digits.is_empty() || (digits.len() > 1 && digits[0] == b'0') {
        return None;
    }
    let mut n: i64 = 0;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        n = n.checked_mul(10)?.checked_sub(i64::from(d - b'0'))?;
    }
    if digits.len() == v.len() { n.checked_neg() } else { Some(n) }
}

/// A decimal number with `mark` as its decimal mark, and an optional
/// exponent. A leading zero before more digits makes it a code.
pub fn parse_float(v: &[u8], mark: u8) -> Option<f64> {
    let mut text = [0u8; 64];
    let digits = v.strip_prefix(b"-").or_else(|| v.strip_prefix(b"+")).unwrap_or(v);
    let code = digits.len() > 1 && digits[0] == b'0' && digits[1].is_ascii_digit();
    if !digits.first()?.is_ascii_digit() && digits[0] != mark || v.len() > text.len() || code {
        return None;
    }
    for (t, &b) in text.iter_mut().zip(v) {
        *t = match b {
            b'0'..=b'9' | b'-' | b'+' | b'e' | b'E' => b,
            _ if b == mark => b'.',
            _ => return None,
        };
    }
    core::str::from_utf8(at!(text, ..v.len())).ok()?.parse::<f64>().ok()
}

/// A date's year, month and day, in `order`, separated by `-` or `/`, or
/// by `.` if the year is first, as DuckDB reads them.
pub fn date(v: &[u8], order: Order) -> Option<(u32, u32, u32)> {
    let separator = *v.iter().find(|b| !b.is_ascii_digit())?;
    if !matches!(separator, b'-' | b'/' | b'.') {
        return None;
    }
    let mut parts = v.split(|&b| b == separator);
    let mut part = || -> Option<(u32, usize)> {
        let p = parts.next().filter(|p| !p.is_empty() && p.len() <= 4)?;
        let n =
            p.iter().try_fold(0, |n, &d| d.is_ascii_digit().then(|| n * 10 + u32::from(d - b'0')));
        Some((n?, p.len()))
    };
    let (a, b, c) = (part()?, part()?, part()?);
    let year = |(n, len): (u32, usize)| match len {
        4 => Some(n),
        2 => Some(2000 + n),
        _ => None,
    };
    let (year, month, day) = match order {
        Order::YearMonthDay if a.1 == 4 => (year(a)?, b, c),
        Order::MonthDayYear if a.1 <= 2 && separator != b'.' => (year(c)?, a, b),
        Order::DayMonthYear if a.1 <= 2 && separator != b'.' => (year(c)?, b, a),
        _ => return None,
    };
    if parts.next().is_some() || month.1 > 2 || day.1 > 2 {
        return None;
    }
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let last = *days.get(usize::try_from(month.0).ok()?.checked_sub(1)?)?;
    (1..=last).contains(&day.0).then_some((year, month.0, day.0))
}

/// A date's `YYYY-MM-DD` text.
pub fn iso_date((year, month, day): (u32, u32, u32)) -> [u8; 10] {
    let mut out = *b"0000-00-00";
    for (at, n, width) in [(0, year, 4), (5, month, 2), (8, day, 2)] {
        let mut n = n;
        for i in (at..at + width).rev() {
            *at_mut!(out, i) = b'0' + u8::try_from(n % 10).unwrap_or(0);
            n /= 10;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_values_as_duckdb_does() {
        assert_eq!(classify(b" 42 ", ANY, b'.') & INT, INT);
        assert_eq!(classify(b"01234", ANY, b'.') & (INT | FLOAT), 0);
        assert_eq!(classify(b"+318855443322", ANY, b'.') & INT, 0);
        assert_eq!(classify(b"3.25", ANY, b'.'), FLOAT);
        assert_eq!(classify(b"1,25", ANY, b'.'), 0);
        assert_eq!(classify(b"1,25", ANY, b','), FLOAT);
        assert_eq!(classify(b"T", ANY, b'.'), BOOL);
        assert_eq!(classify(b"2024-02-29", ANY, b'.'), DATE);
        assert_eq!(classify(b"2024.02.29", ANY, b'.'), DATE);
        assert_eq!(classify(b"31.03.2024", ANY, b'.'), 0);
        assert_eq!(
            kind_of(classify(b"01/02/2023", ANY, b'.'), true),
            Kind::Date(Order::DayMonthYear)
        );
        assert_eq!(
            kind_of(classify(b"12/31/2023", ANY, b'.'), true),
            Kind::Date(Order::MonthDayYear)
        );
        assert_eq!(parse_int(b"-9223372036854775808"), Some(i64::MIN));
        assert!(is_null(b"", &[]) && !is_null(b"NA", &[]) && is_null(b"NA", &[b"NA"]));
        assert_eq!(&iso_date(date(b"1/2/23", Order::MonthDayYear).unwrap()), b"2023-01-02");
    }
}
