//! `Dialect`: how a file separates and quotes its fields, and `Machine`,
//! which finds a row's fields in a dialect.

/// How fields are separated and quoted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Dialect {
    /// Between fields.
    pub delimiter: u8,
    /// Around a field that holds delimiters, newlines or quotes, if any.
    pub quote: Option<u8>,
    /// Before a quote inside a quoted field: the quote itself, doubled, or
    /// another byte, such as a backslash.
    pub escape: Option<u8>,
    /// Starts a comment, which runs to the end of its line, if any.
    pub comment: Option<u8>,
}

impl Dialect {
    pub const RFC_4180: Dialect =
        Dialect { delimiter: b',', quote: Some(b'"'), escape: Some(b'"'), comment: None };
}

/// Where a field is in a buffer, and how it was written.
#[derive(Clone, Copy, Default, Debug)]
pub struct Field {
    /// Its first byte, inside quotes if it's quoted.
    pub start: u32,
    /// One past its last byte, before a closing quote.
    pub end: u32,
    /// `QUOTED`, `ESCAPED` and `DIRTY`.
    pub flags: u8,
}

/// The field was quoted.
pub const QUOTED: u8 = 1;
/// The field holds escapes, which reading its value removes.
pub const ESCAPED: u8 = 2;
/// The field had bytes after its closing quote: it's read as written.
pub const DIRTY: u8 = 4;

/// What `Machine::row` found from where it started.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Row {
    /// A row of `fields` fields, ending before `end`.
    Fields { end: usize, fields: u32 },
    /// A line with nothing on it, or only a comment.
    Empty { end: usize },
    /// The row goes past the bytes there are, which aren't the last.
    More,
    /// The file ends in a quoted field.
    Unterminated,
}

// Byte classes, so a field's bytes are scanned with one lookup each.
const OTHER: u8 = 0;
const DELIMITER: u8 = 1;
const CR: u8 = 2;
const LF: u8 = 3;
const COMMENT: u8 = 4;

/// Finds fields in a dialect.
pub struct Machine {
    /// What each byte is, outside quotes.
    class: [u8; 256],
    /// The quote, if any.
    quote: Option<u8>,
    /// The escape, if it isn't the quote doubled.
    escape: Option<u8>,
    /// Whether a doubled quote is a quote.
    doubled: bool,
}

impl Machine {
    pub fn new(dialect: &Dialect) -> Machine {
        let mut class = [OTHER; 256];
        class[usize::from(b'\r')] = CR;
        class[usize::from(b'\n')] = LF;
        if let Some(comment) = dialect.comment {
            class[usize::from(comment)] = COMMENT;
        }
        class[usize::from(dialect.delimiter)] = DELIMITER;
        let doubled = dialect.quote.is_some() && dialect.escape == dialect.quote;
        let escape = dialect.escape.filter(|_| !doubled);
        Machine { class, quote: dialect.quote, escape, doubled }
    }

    /// Finds the row from `start` of `bytes`, giving each field to `field`
    /// with its index. `last` says whether the file ends where `bytes` do.
    #[inline]
    pub fn row(
        &self,
        bytes: &[u8],
        start: usize,
        last: bool,
        mut field: impl FnMut(u32, Field),
    ) -> Row {
        let len = bytes.len();
        let mut at = start;
        // A line that's empty, or only a comment, isn't a row.
        match bytes.get(at).map(|&b| self.class[usize::from(b)]) {
            None => return if last { Row::Empty { end: len } } else { Row::More },
            Some(CR | LF) => return Self::newline(bytes, at, last).map_or(Row::More, end_empty),
            Some(COMMENT) => return Self::comment(bytes, at, last).map_or(Row::More, end_empty),
            _ => {}
        }
        let mut index = 0;
        loop {
            let mut begin = at;
            let mut flags = 0;
            let mut end;
            // Spaces before an opening quote, as after `, `, are left out.
            if self.quote.is_some() && bytes.get(at) == Some(&b' ') {
                let spaces = bytes[at..].iter().take_while(|&&b| b == b' ').count();
                match bytes.get(at + spaces) {
                    None if !last => return Row::More,
                    Some(b) if Some(b) == self.quote.as_ref() => {
                        at += spaces;
                        begin = at;
                    }
                    _ => {}
                }
            }
            if self.quote.is_some() && bytes.get(at) == self.quote.as_ref() {
                match self.quoted(bytes, at + 1, last) {
                    Quoted::Closed { end: close, escaped } => {
                        flags = QUOTED | if escaped { ESCAPED } else { 0 };
                        end = close;
                        at = close + 1;
                        // Spaces may follow the closing quote; anything else
                        // means the field wasn't quoted after all.
                        while bytes.get(at) == Some(&b' ') {
                            at += 1;
                        }
                        if bytes.get(at).is_some_and(|&b| self.class[usize::from(b)] == OTHER) {
                            flags = DIRTY;
                            at = self.unquoted(bytes, at);
                            end = at;
                        }
                    }
                    Quoted::More => return Row::More,
                    Quoted::Unterminated => return Row::Unterminated,
                }
            } else {
                at = self.unquoted(bytes, at);
                end = at;
            }
            let (start, end) = if flags & QUOTED != 0 { (begin + 1, end) } else { (begin, end) };
            #[expect(clippy::cast_possible_truncation, reason = "buffers are below 4 GiB")]
            field(index, Field { start: start as u32, end: end as u32, flags });
            index += 1;
            match bytes.get(at).map(|&b| self.class[usize::from(b)]) {
                Some(DELIMITER) => at += 1,
                None if !last => return Row::More,
                None => return Row::Fields { end: len, fields: index },
                Some(COMMENT) => {
                    return match Self::comment(bytes, at, last) {
                        Some(end) => Row::Fields { end, fields: index },
                        None => Row::More,
                    };
                }
                Some(_) => {
                    return match Self::newline(bytes, at, last) {
                        Some(end) => Row::Fields { end, fields: index },
                        None => Row::More,
                    };
                }
            }
        }
    }

    /// Where an unquoted field from `at` ends.
    #[inline]
    fn unquoted(&self, bytes: &[u8], mut at: usize) -> usize {
        while let Some(&b) = bytes.get(at) {
            if self.class[usize::from(b)] != OTHER {
                break;
            }
            at += 1;
        }
        at
    }

    /// Where a quoted field whose bytes start at `at` closes.
    fn quoted(&self, bytes: &[u8], mut at: usize, last: bool) -> Quoted {
        let Some(quote) = self.quote else { return Quoted::Unterminated };
        let mut escaped = false;
        loop {
            let Some(&b) = bytes.get(at) else {
                return if last { Quoted::Unterminated } else { Quoted::More };
            };
            if Some(b) == self.escape {
                if at + 1 >= bytes.len() {
                    return if last { Quoted::Unterminated } else { Quoted::More };
                }
                escaped = true;
                at += 2;
            } else if b == quote {
                if self.doubled {
                    match bytes.get(at + 1) {
                        Some(&next) if next == quote => {
                            escaped = true;
                            at += 2;
                            continue;
                        }
                        None if !last => return Quoted::More,
                        _ => {}
                    }
                }
                return Quoted::Closed { end: at, escaped };
            } else {
                at += 1;
            }
        }
    }

    /// Where the line ending at `at` ends, or `None` if that's past `bytes`.
    fn newline(bytes: &[u8], at: usize, last: bool) -> Option<usize> {
        if bytes.get(at) == Some(&b'\r') {
            match bytes.get(at + 1) {
                Some(b'\n') => Some(at + 2),
                None if !last => None,
                _ => Some(at + 1),
            }
        } else {
            Some(at + 1)
        }
    }

    /// Where the comment from `at` ends, with its line.
    fn comment(bytes: &[u8], mut at: usize, last: bool) -> Option<usize> {
        while let Some(&b) = bytes.get(at) {
            if b == b'\n' || b == b'\r' {
                return Self::newline(bytes, at, last);
            }
            at += 1;
        }
        last.then_some(at)
    }

    /// The value of `field`, in `bytes`, with escapes removed, written to
    /// `out`, which has room for `field`'s bytes.
    pub fn unescape(&self, bytes: &[u8], field: Field, out: &mut [u8]) -> usize {
        let mut n = 0;
        for b in self.unescaped(bytes, field) {
            *at_mut!(out, n) = b;
            n += 1;
        }
        n
    }

    /// The bytes of `field` of `bytes`, with escapes removed, as `unescape`
    /// writes them.
    pub fn unescaped<'a>(&self, bytes: &'a [u8], field: Field) -> impl Iterator<Item = u8> + 'a {
        let value = at!(bytes, field.start as usize..field.end as usize);
        let (doubled, quote, escape) = (self.doubled, self.quote, self.escape);
        let mut i = 0;
        core::iter::from_fn(move || {
            let &b = value.get(i)?;
            let skip = (doubled && Some(b) == quote) || Some(b) == escape;
            let b = if skip {
                i += 1;
                value.get(i).copied().unwrap_or(b)
            } else {
                b
            };
            i += 1;
            Some(b)
        })
    }
}

fn end_empty(end: usize) -> Row {
    Row::Empty { end }
}

enum Quoted {
    Closed { end: usize, escaped: bool },
    More,
    Unterminated,
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    use super::*;

    fn fields(dialect: Dialect, bytes: &[u8]) -> (Row, Vec<Vec<u8>>) {
        let machine = Machine::new(&dialect);
        let mut out = Vec::new();
        let row = machine.row(bytes, 0, true, |_, f| {
            let mut value = vec![0; (f.end - f.start) as usize];
            let n = if f.flags & ESCAPED != 0 {
                machine.unescape(bytes, f, &mut value)
            } else {
                value.copy_from_slice(&bytes[f.start as usize..f.end as usize]);
                value.len()
            };
            value.truncate(n);
            out.push(value);
        });
        (row, out)
    }

    #[test]
    fn finds_quoted_and_escaped_fields() {
        let (row, f) = fields(Dialect::RFC_4180, b"a,\"b,\"\"c\"\"\nd\",e\r\nnext");
        assert_eq!(row, Row::Fields { end: 17, fields: 3 });
        assert_eq!(f, [b"a".to_vec(), b"b,\"c\"\nd".to_vec(), b"e".to_vec()]);
        let backslash = Dialect { escape: Some(b'\\'), ..Dialect::RFC_4180 };
        let (_, f) = fields(backslash, b"\"say \\\"hi\\\"\",x");
        assert_eq!(f, [b"say \"hi\"".to_vec(), b"x".to_vec()]);
    }

    #[test]
    fn reads_quotes_after_text_as_text() {
        let (_, f) = fields(Dialect::RFC_4180, b"5'11\",\"a\"b,\"c\"  ");
        assert_eq!(f, [b"5'11\"".to_vec(), b"\"a\"b".to_vec(), b"c".to_vec()]);
    }

    #[test]
    fn asks_for_more_or_fails_at_the_end() {
        let machine = Machine::new(&Dialect::RFC_4180);
        assert_eq!(machine.row(b"a,\"b", 0, false, |_, _| {}), Row::More);
        assert_eq!(machine.row(b"a,\"b", 0, true, |_, _| {}), Row::Unterminated);
        assert_eq!(machine.row(b"a,b\r", 0, false, |_, _| {}), Row::More);
        assert_eq!(machine.row(b"\r\nx", 0, false, |_, _| {}), Row::Empty { end: 2 });
    }
}
