//! Splits query text into tokens.
//!
//! Keywords come out as identifiers: the parser decides what they mean, so
//! modules can add their own.

use crate::error::{Error, ErrorCode, Span};
pub use crate::keywords::{KeywordTable, same_word};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TokenKind {
    Identifier,
    Integer,
    Float,
    String,
    Pipe,
    Concat,
    LeftParen,
    RightParen,
    Comma,
    Dot,
    Semicolon,
    Star,
    Plus,
    Minus,
    Slash,
    Percent,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Quoted,
    End,
}

impl TokenKind {
    /// The kind whose value is `value`, if any.
    pub(crate) const fn from_u8(value: u8) -> Option<TokenKind> {
        Some(match value {
            0 => TokenKind::Identifier,
            1 => TokenKind::Integer,
            2 => TokenKind::Float,
            3 => TokenKind::String,
            4 => TokenKind::Pipe,
            5 => TokenKind::Concat,
            6 => TokenKind::LeftParen,
            7 => TokenKind::RightParen,
            8 => TokenKind::Comma,
            9 => TokenKind::Dot,
            10 => TokenKind::Semicolon,
            11 => TokenKind::Star,
            12 => TokenKind::Plus,
            13 => TokenKind::Minus,
            14 => TokenKind::Slash,
            15 => TokenKind::Percent,
            16 => TokenKind::Equal,
            17 => TokenKind::NotEqual,
            18 => TokenKind::Less,
            19 => TokenKind::LessEqual,
            20 => TokenKind::Greater,
            21 => TokenKind::GreaterEqual,
            22 => TokenKind::Quoted,
            23 => TokenKind::End,
            _ => return None,
        })
    }
}

// `from_u8` gives each kind for its own value.
const _: () = {
    let mut value = 0;
    while value <= u8::MAX as usize {
        #[expect(clippy::cast_possible_truncation, reason = "at most `u8::MAX`")]
        if let Some(found) = TokenKind::from_u8(value as u8) {
            assert!(found as usize == value);
        }
        value += 1;
    }
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

// Classes of bytes that aren't a token on their own.
const SPACE: u8 = 32;
// Identifiers continue with `DIGIT..=IDENTIFIER`.
const DIGIT: u8 = 33;
const IDENTIFIER: u8 = 34;
const QUOTE: u8 = 35;
const PIPE: u8 = 36;
const BANG: u8 = 37;
const LESS: u8 = 38;
const GREATER: u8 = 39;
const DOUBLE_QUOTE: u8 = 40;
const INVALID: u8 = 41;

const _: () = assert!((TokenKind::End as u8) < SPACE);

/// The class of each byte, as in SQLite's `aiClass`. A byte that is a token
/// on its own maps to its `TokenKind`. Rust always computes a `static` at
/// compile time; a `classes()` that couldn't be would fail to build.
static CLASSES: [u8; 256] = classes();

const fn classes() -> [u8; 256] {
    let mut classes = [INVALID; 256];
    let mut byte: u8 = 0;
    loop {
        classes[byte as usize] = match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => IDENTIFIER,
            b'0'..=b'9' => DIGIT,
            _ if byte.is_ascii_whitespace() => SPACE,
            b'\'' => QUOTE,
            b'"' => DOUBLE_QUOTE,
            b'|' => PIPE,
            b'!' => BANG,
            b'<' => LESS,
            b'>' => GREATER,
            b'(' => TokenKind::LeftParen as u8,
            b')' => TokenKind::RightParen as u8,
            b',' => TokenKind::Comma as u8,
            b'.' => TokenKind::Dot as u8,
            b';' => TokenKind::Semicolon as u8,
            b'*' => TokenKind::Star as u8,
            b'+' => TokenKind::Plus as u8,
            b'-' => TokenKind::Minus as u8,
            b'/' => TokenKind::Slash as u8,
            b'%' => TokenKind::Percent as u8,
            b'=' => TokenKind::Equal as u8,
            _ => INVALID,
        };
        if byte == u8::MAX {
            return classes;
        }
        byte += 1;
    }
}

fn class(byte: u8) -> u8 {
    CLASSES[byte as usize]
}

fn is_digit(byte: u8) -> bool {
    class(byte) == DIGIT
}

/// The index of the first `needle` in `haystack`. Checks eight bytes at a
/// time: a byte of `word ^ pattern` is zero where it matches, and
/// `(x - 0x01..) & !x & 0x80..` sets the top bit of the first zero byte.
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;
    let pattern = ONES * u64::from(needle);
    let (words, tail) = haystack.as_chunks::<8>();
    for (i, word) in words.iter().enumerate() {
        let x = u64::from_le_bytes(*word) ^ pattern;
        let found = x.wrapping_sub(ONES) & !x & HIGHS;
        if found != 0 {
            return Some(i * 8 + found.trailing_zeros() as usize / 8);
        }
    }
    tail.iter().position(|&byte| byte == needle).map(|i| words.len() * 8 + i)
}

pub struct Lexer<'a> {
    source: &'a [u8],
    position: u32,
    previous_end: u32,
}

impl<'a> Lexer<'a> {
    pub fn new(source: &'a [u8]) -> Result<Lexer<'a>, Error> {
        Lexer::new_at(source, 0)
    }

    /// Creates a lexer over `source` starting at byte `offset`, keeping all
    /// token spans relative to the start of `source`.
    pub(crate) fn new_at(source: &'a [u8], offset: u32) -> Result<Lexer<'a>, Error> {
        if u32::try_from(source.len()).is_err() {
            return Err(Error::new(ErrorCode::QueryTooLarge, Span { start: 0, len: 1 }));
        }
        check!((offset as usize) <= source.len());
        Ok(Lexer { source, position: offset, previous_end: offset })
    }

    /// Returns `TokenKind::End` once the source is used up.
    pub fn next_token(&mut self) -> Result<Token, Error> {
        self.previous_end = self.position;
        self.skip_whitespace_and_comments()?;
        let start = self.position;
        let Some(byte) = self.peek(0) else {
            return Ok(self.token(TokenKind::End, start));
        };
        self.position += 1;
        let class = class(byte);
        if class < SPACE {
            // Classes below `SPACE` are `TokenKind`s.
            let Some(kind) = TokenKind::from_u8(class) else { failed!() };
            return Ok(self.token(kind, start));
        }
        let kind = match class {
            IDENTIFIER => {
                self.skip_classes(DIGIT, IDENTIFIER);
                TokenKind::Identifier
            }
            DIGIT => self.number(),
            QUOTE => self.string(start)?,
            DOUBLE_QUOTE => return self.quoted(start),
            PIPE if self.eat(b'>') => TokenKind::Pipe,
            PIPE if self.eat(b'|') => TokenKind::Concat,
            BANG if self.eat(b'=') => TokenKind::NotEqual,
            LESS if self.eat(b'=') => TokenKind::LessEqual,
            LESS if self.eat(b'>') => TokenKind::NotEqual,
            LESS => TokenKind::Less,
            GREATER if self.eat(b'=') => TokenKind::GreaterEqual,
            GREATER => TokenKind::Greater,
            _ => return Err(self.error(ErrorCode::UnexpectedCharacter, start)),
        };
        Ok(self.token(kind, start))
    }

    /// Where the token before the one last returned ends, past any quote.
    pub(crate) fn previous_end(&self) -> u32 {
        self.previous_end
    }

    fn token(&self, kind: TokenKind, start: u32) -> Token {
        Token { kind, span: Span { start, len: self.position - start } }
    }

    fn error(&self, code: ErrorCode, start: u32) -> Error {
        Error::new(code, Span { start, len: self.position - start })
    }

    fn number(&mut self) -> TokenKind {
        self.skip_classes(DIGIT, DIGIT);
        let mut float = false;
        if self.peek(0) == Some(b'.') && self.peek(1).is_some_and(is_digit) {
            self.position += 1;
            self.skip_classes(DIGIT, DIGIT);
            float = true;
        }
        if matches!(self.peek(0), Some(b'e' | b'E')) {
            let sign = u32::from(matches!(self.peek(1), Some(b'+' | b'-')));
            if self.peek(1 + sign).is_some_and(is_digit) {
                self.position += 1 + sign;
                self.skip_classes(DIGIT, DIGIT);
                float = true;
            }
        }
        if float { TokenKind::Float } else { TokenKind::Integer }
    }

    /// Strings are in single quotes; `''` inside one is a quote.
    fn string(&mut self, start: u32) -> Result<TokenKind, Error> {
        loop {
            let Some(quote) = find_byte(self.rest(), b'\'') else {
                self.position = u32::try_from(self.source.len()).unwrap_or(u32::MAX);
                return Err(self.error(ErrorCode::UnterminatedString, start));
            };
            self.advance(quote + 1);
            if !self.eat(b'\'') {
                return Ok(TokenKind::String);
            }
        }
    }

    /// A name in double quotes, as `"my col"`, which can hold any UTF-8 but a
    /// double quote: an identifier whose span is inside the quotes.
    #[inline(never)]
    fn quoted(&mut self, start: u32) -> Result<Token, Error> {
        let Some(end) = find_byte(self.rest(), b'"') else {
            self.position = u32::try_from(self.source.len()).unwrap_or(u32::MAX);
            return Err(self.error(ErrorCode::UnterminatedString, start));
        };
        let name = at!(self.rest(), ..end);
        self.advance(end + 1);
        if name.is_empty() || core::str::from_utf8(name).is_err() {
            return Err(self.error(ErrorCode::UnexpectedCharacter, start));
        }
        let span = Span { start: start + 1, len: self.position - start - 2 };
        Ok(Token { kind: TokenKind::Quoted, span })
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), Error> {
        loop {
            self.skip_classes(SPACE, SPACE);
            if self.peek(0) == Some(b'-') && self.peek(1) == Some(b'-') {
                self.skip_comment();
            } else if self.peek(0) == Some(b'/') && self.peek(1) == Some(b'*') {
                self.skip_block_comment()?;
            } else {
                return Ok(());
            }
        }
    }

    #[inline(never)]
    fn skip_block_comment(&mut self) -> Result<(), Error> {
        let start = self.position;
        self.position += 2;
        loop {
            let Some(star) = find_byte(self.rest(), b'*') else {
                self.position = u32::try_from(self.source.len()).unwrap_or(u32::MAX);
                return Err(self.error(ErrorCode::UnterminatedString, start));
            };
            self.advance(star + 1);
            if self.eat(b'/') {
                return Ok(());
            }
        }
    }

    #[inline(never)]
    fn skip_comment(&mut self) {
        let rest = self.rest();
        self.advance(find_byte(rest, b'\n').unwrap_or(rest.len()));
    }

    /// Skips bytes whose class is in `first..=last`.
    fn skip_classes(&mut self, first: u8, last: u8) {
        while self.peek(0).is_some_and(|byte| (first..=last).contains(&class(byte))) {
            self.position += 1;
        }
    }

    fn rest(&self) -> &'a [u8] {
        at!(self.source, self.position as usize..)
    }

    fn advance(&mut self, count: usize) {
        check!(count <= self.rest().len());
        let Ok(count) = u32::try_from(count) else { pipit_kernel::failed!() };
        self.position += count;
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.peek(0) != Some(byte) {
            return false;
        }
        self.position += 1;
        true
    }

    fn peek(&self, offset: u32) -> Option<u8> {
        self.source.get((self.position + offset) as usize).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds_and_text(source: &str) -> alloc::vec::Vec<(TokenKind, &str)> {
        let mut lexer = Lexer::new(source.as_bytes()).unwrap();
        let mut tokens = alloc::vec::Vec::new();
        loop {
            let token = lexer.next_token().unwrap();
            if token.kind == TokenKind::End {
                return tokens;
            }
            let start = token.span.start as usize;
            tokens.push((token.kind, &source[start..start + token.span.len as usize]));
        }
    }

    #[test]
    fn lexes_a_query() {
        use TokenKind::*;
        let query = "FROM t -- the table\n|> WHERE x >= 1.5 AND name <> 'it''s' |> SELECT count(*)";
        assert_eq!(
            kinds_and_text(query),
            [
                (Identifier, "FROM"),
                (Identifier, "t"),
                (Pipe, "|>"),
                (Identifier, "WHERE"),
                (Identifier, "x"),
                (GreaterEqual, ">="),
                (Float, "1.5"),
                (Identifier, "AND"),
                (Identifier, "name"),
                (NotEqual, "<>"),
                (String, "'it''s'"),
                (Pipe, "|>"),
                (Identifier, "SELECT"),
                (Identifier, "count"),
                (LeftParen, "("),
                (Star, "*"),
                (RightParen, ")"),
            ]
        );
    }

    #[test]
    fn lexes_long_strings_and_comments() {
        use TokenKind::*;
        let query = "-- a comment longer than eight bytes\nx = 'a string longer than eight, with a '' in it'";
        assert_eq!(
            kinds_and_text(query),
            [
                (Identifier, "x"),
                (Equal, "="),
                (String, "'a string longer than eight, with a '' in it'")
            ]
        );
    }

    #[test]
    fn reports_errors() {
        let mut lexer = Lexer::new(b"x = 'abc").unwrap();
        lexer.next_token().unwrap();
        lexer.next_token().unwrap();
        let error = lexer.next_token().unwrap_err();
        assert_eq!(error.code, ErrorCode::UnterminatedString);
        assert_eq!(error.span, Span { start: 4, len: 4 });

        let mut lexer = Lexer::new(b"x | y").unwrap();
        lexer.next_token().unwrap();
        let error = lexer.next_token().unwrap_err();
        assert_eq!(error.code, ErrorCode::UnexpectedCharacter);
        assert_eq!(error.span, Span { start: 2, len: 1 });

        let mut lexer = Lexer::new(b"/* unterminated").unwrap();
        assert_eq!(lexer.next_token().unwrap_err().code, ErrorCode::UnterminatedString);
    }

    #[test]
    fn lexes_block_comments_and_scientific_notation() {
        use TokenKind::*;
        let query = "/* head */ 1e5 + 1.5e-3 /* mid * / still */ * 2E+10;";
        assert_eq!(
            kinds_and_text(query),
            [
                (Float, "1e5"),
                (Plus, "+"),
                (Float, "1.5e-3"),
                (Star, "*"),
                (Float, "2E+10"),
                (Semicolon, ";"),
            ]
        );
    }
}
