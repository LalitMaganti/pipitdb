//! Our parser against csv-core's, on random CSV in the dialects both read
//! the same way: quotes doubled or escaped with a backslash, any line
//! endings, ragged rows, empty fields and a byte order mark. Every row's
//! fields must match, and a scan must find them whatever the size of reads.

mod common;

use pipit_csv::dialect::{ESCAPED, Machine, Row};
use pipit_csv::{Dialect, Kind, Options};

/// xorshift64*, so the cases are the same on every run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        usize::try_from(self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64).unwrap_or(0)
    }
}

/// A random file in `dialect`: rows of `width` fields, or up to `width`
/// if `ragged`.
#[expect(clippy::expect_used, reason = "a test, of quoted dialects")]
fn file(random: &mut Random, dialect: Dialect, width: usize, ragged: bool) -> Vec<u8> {
    let quote = dialect.quote.expect("quoted dialects");
    let escape = dialect.escape.expect("quoted dialects");
    let alphabet: [&[u8]; 12] =
        [b"a", b"Z", b"7", b" ", b",", b";", b"\t", b"|", b"\"", b"\r", b"\n", "\u{e9}".as_bytes()];
    let mut out = Vec::new();
    if random.below(4) == 0 {
        out.extend_from_slice(b"\xEF\xBB\xBF");
    }
    let rows = random.below(30);
    for row in 0..rows {
        let fields = if ragged { 1 + random.below(width) } else { width };
        for f in 0..fields {
            if f > 0 {
                out.push(dialect.delimiter);
            }
            let mut value = Vec::new();
            for _ in 0..random.below(6) {
                value.extend_from_slice(alphabet[random.below(alphabet.len())]);
            }
            if escape == b'\\' && random.below(3) == 0 {
                value.push(b'\\');
            }
            let special = value.iter().any(|&b| {
                b == dialect.delimiter || b == quote || b == b'\r' || b == b'\n' || b == b'\\'
            });
            if special || random.below(4) == 0 {
                out.push(quote);
                for &b in &value {
                    if b == quote || (b == b'\\' && escape == b'\\') {
                        out.push(escape);
                    }
                    out.push(b);
                }
                out.push(quote);
            } else {
                out.extend_from_slice(&value);
            }
        }
        // The last row may end the file without a line ending.
        let endings: [&[u8]; 3] = [b"\n", b"\r\n", b"\r"];
        if row + 1 < rows || random.below(8) != 0 {
            out.extend_from_slice(endings[random.below(3)]);
        }
    }
    out
}

/// Every row's fields as csv-core reads `bytes`.
fn theirs(dialect: Dialect, bytes: &[u8]) -> Vec<Vec<Vec<u8>>> {
    let backslash = dialect.escape == Some(b'\\');
    let mut reader = csv_core::ReaderBuilder::new()
        .delimiter(dialect.delimiter)
        .escape(backslash.then_some(b'\\'))
        .double_quote(!backslash)
        .build();
    let (mut rows, mut input) = (Vec::new(), bytes);
    let (mut out, mut ends) = (vec![0; bytes.len() + 1], vec![0; bytes.len() + 1]);
    // A record read in several calls continues where the last one stopped.
    let (mut wrote, mut ended) = (0, 0);
    loop {
        let (result, read, w, e) = reader.read_record(input, &mut out[wrote..], &mut ends[ended..]);
        (input, wrote, ended) = (&input[read..], wrote + w, ended + e);
        match result {
            csv_core::ReadRecordResult::Record => {
                let mut start = 0;
                let fields = ends[..ended].iter().map(|&end| {
                    let field = out[start..end].to_vec();
                    start = end;
                    field
                });
                rows.push(fields.collect());
                (wrote, ended) = (0, 0);
            }
            csv_core::ReadRecordResult::End => return rows,
            _ => {}
        }
    }
}

/// Every row's fields as our `Machine` reads `bytes`.
fn ours(dialect: Dialect, bytes: &[u8]) -> Vec<Vec<Vec<u8>>> {
    let machine = Machine::new(&dialect);
    let (mut rows, mut at) = (Vec::new(), 0);
    loop {
        let mut row = Vec::new();
        match machine.row(bytes, at, true, |_, f| {
            let mut value = vec![0; (f.end - f.start) as usize];
            let n = if f.flags & ESCAPED != 0 {
                machine.unescape(bytes, f, &mut value)
            } else {
                value.copy_from_slice(&bytes[f.start as usize..f.end as usize]);
                value.len()
            };
            value.truncate(n);
            row.push(value);
        }) {
            Row::Fields { end, .. } => {
                rows.push(row);
                at = end;
            }
            Row::Empty { end } if end > at => at = end,
            _ => return rows,
        }
    }
}

const DIALECTS: [Dialect; 4] = [
    Dialect { delimiter: b',', quote: Some(b'"'), escape: Some(b'"'), comment: None },
    Dialect { delimiter: b';', quote: Some(b'"'), escape: Some(b'\\'), comment: None },
    Dialect { delimiter: b'\t', quote: Some(b'"'), escape: Some(b'"'), comment: None },
    Dialect { delimiter: b':', quote: Some(b'"'), escape: Some(b'"'), comment: None },
];

#[test]
fn finds_the_fields_csv_core_does() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for case in 0..20_000 {
        let dialect = DIALECTS[case % DIALECTS.len()];
        let mut bytes = file(&mut random, dialect, 5, true);
        // Neither parser skips a byte order mark: a scan does.
        if bytes.starts_with(b"\xEF\xBB\xBF") {
            bytes.drain(..3);
        }
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(ours(dialect, &bytes), theirs(dialect, &bytes), "case {case}: {text:?}");
    }
}

/// The rows a scan of a file csv-core reads as `rows` gives: each the width
/// of the widest, less columns empty in every row, padded with nulls.
fn scanned(rows: &[Vec<Vec<u8>>]) -> String {
    let widest = rows.iter().map(Vec::len).max().unwrap_or(0);
    let filled = |i: usize| rows.iter().any(|r| r.get(i).is_some_and(|v| !v.is_empty()));
    let width = (1..=widest).rev().find(|&w| filled(w - 1)).unwrap_or(1);
    let mut out = String::new();
    for row in rows {
        for i in 0..width {
            match row.get(i).filter(|v| !v.is_empty()) {
                Some(v) => out.push_str(&String::from_utf8_lossy(v)),
                None => out.push('\u{1}'),
            }
            out.push('\u{2}');
        }
        out.push('\n');
    }
    out
}

#[test]
fn scans_the_rows_csv_core_finds_at_every_size_of_read() {
    let mut random = Random(0x0123_4567_89AB_CDEF);
    let strings = [Some(Kind::String); 6];
    for case in 0..2_000 {
        let dialect = DIALECTS[case % DIALECTS.len()];
        // Two columns at least: in one, a blank line is a null row, as in DuckDB.
        let bytes = file(&mut random, dialect, 2 + case % 5, false);
        let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
        let rows = theirs(dialect, text);
        if rows.is_empty() {
            continue;
        }
        let want = scanned(&rows);
        let options = Options {
            delim: Some(dialect.delimiter),
            quote: Some(dialect.quote),
            escape: Some(dialect.escape),
            skip: Some(0),
            header: Some(false),
            types: &strings,
            ..Options::default()
        };
        let text = String::from_utf8_lossy(&bytes);
        for buffer_size in [1, 3, 64, 1 << 20] {
            let options = Options { buffer_size, ..options };
            let (got, end) = common::read(&bytes, &options, 1 << 30).unwrap();
            assert!(end.ends_with(&format!("rows={}", rows.len())), "case {case}: {end} {text:?}");
            // Past the summary and names, before the count.
            let got = got.splitn(3, '\n').nth(2).unwrap();
            let got = got.rsplit_once('\n').map_or("", |(rows, _)| rows);
            assert_eq!(
                got,
                want.trim_end_matches('\n'),
                "case {case}, reads of {buffer_size}: {text:?}"
            );
        }
    }
}
