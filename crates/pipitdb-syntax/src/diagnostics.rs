//! Error messages and compact encoding for query errors.
//!
//! Errors carry no text, so that small builds stay small. They can be printed
//! in a compact form, `pipit:E0007:2+0:5` (code, span start and length,
//! detail), and explained later against the query.

use alloc::format;
use alloc::string::{String, ToString};
use core::fmt::Write;

use crate::error::{Error, ErrorCode, Span, Unsupported};
use crate::lexer::TokenKind;

/// An error as numbers, which is all its compact form holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Compact {
    code: u16,
    start: u32,
    len: u32,
    detail: u16,
}

impl Compact {
    /// The error `text`, as `format` writes it, describes; `None` if it isn't
    /// one.
    fn parse(text: &str) -> Option<Compact> {
        let rest = text.strip_prefix("pipit:E")?;
        let mut parts = rest.split(':');
        let code = parts.next()?.parse().ok()?;
        let (start, len) = parts.next()?.split_once('+')?;
        let detail = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Compact { code, start: start.parse().ok()?, len: len.parse().ok()?, detail })
    }

    fn format(&self) -> String {
        let Compact { code, start, len, detail } = self;
        format!("pipit:E{code:04}:{start}+{len}:{detail}")
    }
}

/// What a message says: a title, and a label under the source.
struct Message {
    title: String,
    label: String,
}

/// `error` in its compact form, `pipit:E0007:2+0:5`.
pub fn compact(error: &Error) -> String {
    let Span { start, len } = error.span;
    Compact { code: error.code as u16, start, len, detail: error.detail }.format()
}

/// The error a compact form describes, or `None` if it isn't one.
pub fn parse_compact(text: &str) -> Option<Error> {
    let Compact { code, start, len, detail } = Compact::parse(text)?;
    Some(Error { code: ErrorCode::from_u16(code)?, detail, span: Span { start, len } })
}

/// `error` as a message about `source`, which is called `name`.
pub fn render(source: &str, name: &str, error: &Error) -> String {
    let Span { start, len } = error.span;
    let message = describe(&found(source, start, len), error);
    render_message(source, name, error.code as u16, start, len, &message)
}

/// Lays out `message`, about error `code` at bytes `start..start + len` of
/// `source`, which is called `name`.
fn render_message(
    source: &str,
    name: &str,
    code: u16,
    start: u32,
    len: u32,
    message: &Message,
) -> String {
    let (line_number, line, column) = locate(source, start as usize);
    let width = underline_width(line, column, len as usize);
    let gutter = " ".repeat(line_number.to_string().len());

    let mut out = format!("error[E{code:04}]: {}\n", message.title);
    let _ = writeln!(out, "{gutter}--> {name}:{line_number}:{}", column + 1);
    let _ = writeln!(out, "{gutter} |");
    let _ = writeln!(out, "{line_number} | {line}");
    let carets = "^".repeat(width);
    let _ = writeln!(out, "{gutter} | {}{carets} {}", " ".repeat(column), message.label);
    out
}

/// What bytes `start..start + len` of `source` hold, for "found ...".
fn found(source: &str, start: u32, len: u32) -> String {
    let start = start as usize;
    match source.get(start..start + len as usize) {
        Some("") | None => "the end of the query".into(),
        Some(text) => format!("`{text}`"),
    }
}

/// The 1-based line number of byte `offset`, that line's text, and the
/// 0-based column of `offset` in characters.
fn locate(source: &str, offset: usize) -> (usize, &str, usize) {
    let offset = offset.min(source.len());
    let line_start = at!(source, ..offset).rfind('\n').map_or(0, |i| i + 1);
    let line_end = at!(source, offset..).find('\n').map_or(source.len(), |i| offset + i);
    let line_number = at!(source, ..line_start).matches('\n').count() + 1;
    let column = at!(source, line_start..offset).chars().count();
    (line_number, at!(source, line_start..line_end), column)
}

/// How many carets to draw: the span's characters on its first line, and at
/// least one.
fn underline_width(line: &str, column: usize, len: usize) -> usize {
    let rest: String = line.chars().skip(column).collect();
    let covered = rest.char_indices().take_while(|&(i, _)| i < len).count();
    covered.max(1)
}

/// The title and the label under the source for `error`.
fn describe(found: &str, error: &Error) -> Message {
    let (title, label): (String, String) = match error.code {
        ErrorCode::QueryTooLarge
        | ErrorCode::UnexpectedCharacter
        | ErrorCode::UnterminatedString
        | ErrorCode::TokenTooLong
        | ErrorCode::ExpectedExpression
        | ErrorCode::UnexpectedToken
        | ErrorCode::ExpectedToken
        | ErrorCode::NestingTooDeep => syntax(found, error),
        ErrorCode::OutOfMemory => ("out of memory".into(), "while parsing this query".into()),
        ErrorCode::UnknownStage => (format!("unknown stage {found}"), "not a stage".into()),
        ErrorCode::ExpectedSource => (
            format!("a query must start with a source, found {found}"),
            "expected a source, such as `FROM`".into(),
        ),
        ErrorCode::UnexpectedSource => {
            (format!("{found} can only start a query"), "a source can't follow `|>`".into())
        }
        ErrorCode::ListTooLong => (
            "the list is too long".into(),
            format!("lists are limited to {} items", crate::parser::LIST_MAX),
        ),
        ErrorCode::ExpectedWord => (
            format!("expected another word, found {found}"),
            "such as `NULL` after `IS`, or `BY` after `GROUP`".into(),
        ),
        ErrorCode::ExpectedAs => {
            (format!("expected `AS`, found {found}"), "expected `AS` here".into())
        }
        ErrorCode::NumberTooLarge => {
            (format!("{found} is too large"), "doesn't fit in 64 bits".into())
        }
        ErrorCode::ConditionTooLarge => (
            "the condition is too large".into(),
            format!(
                "conditions are limited to {} parts",
                pipit_kernel::predicate::PREDICATE_NODES_MAX
            ),
        ),
        ErrorCode::ExpressionTooLarge
        | ErrorCode::ExpectedNumber
        | ErrorCode::ExpectedName
        | ErrorCode::ExpectedInteger
        | ErrorCode::ExpectedOneKind
        | ErrorCode::ExpectedString
        | ErrorCode::ArgumentCount
        | ErrorCode::ChoicesOfOneType
        | ErrorCode::NumberCondition
        | ErrorCode::ArgumentType
        | ErrorCode::InvalidArgument
        | ErrorCode::ColumnCount => expression(error.code),
        ErrorCode::UnknownTable
        | ErrorCode::UnknownColumn
        | ErrorCode::AmbiguousColumn
        | ErrorCode::ListedTwice
        | ErrorCode::NoColumnsLeft
        | ErrorCode::DuplicateColumn
        | ErrorCode::UnknownFunction => named(found, error.code),
        ErrorCode::UnreadableColumn => unreadable(found, error.detail),
        ErrorCode::Unsupported => unsupported(found, error.detail),
    };
    Message { title, label }
}

/// The title and label for an error in the query's tokens or nesting, `error`.
fn syntax(found: &str, error: &Error) -> (String, String) {
    let kind = u8::try_from(error.detail).ok().and_then(TokenKind::from_u8);
    let expected = kind.map_or("?", token);
    match error.code {
        ErrorCode::QueryTooLarge => {
            ("the query is too large to parse".into(), "parsing stopped here".into())
        }
        ErrorCode::UnexpectedCharacter => {
            (format!("unexpected character {found}"), "not part of any token".into())
        }
        ErrorCode::UnterminatedString => {
            ("unterminated string".into(), "this string has no closing `'`".into())
        }
        ErrorCode::TokenTooLong => ("token too long".into(), "tokens are limited to 16 MiB".into()),
        ErrorCode::ExpectedExpression => {
            (format!("expected an expression, found {found}"), "expected an expression".into())
        }
        ErrorCode::UnexpectedToken => (format!("unexpected {found}"), "unexpected".into()),
        ErrorCode::ExpectedToken => {
            (format!("expected {expected}, found {found}"), format!("expected {expected}"))
        }
        ErrorCode::NestingTooDeep => (
            "expression nests too deeply, or has too many arguments".into(),
            format!("nesting is limited to {} levels", crate::parser::NESTING_MAX),
        ),
        _ => pipit_kernel::failed!(),
    }
}

/// The title and label for an error about a computed column, `code`.
fn expression(code: ErrorCode) -> (String, String) {
    match code {
        ErrorCode::ExpressionTooLarge => (
            "the expression is too large".into(),
            format!("expressions are limited to {} parts", pipit_kernel::query::EXPR_NODES_MAX),
        ),
        ErrorCode::ExpectedNumber => {
            ("arithmetic needs numbers".into(), "this reads a string".into())
        }
        ErrorCode::ExpectedName => (
            "a computed column needs a name".into(),
            "name it with `AS`, as in `x + 1 AS y`".into(),
        ),
        ErrorCode::ExpectedInteger => ("`%` needs integers".into(), "this reads a float".into()),
        ErrorCode::ExpectedOneKind => (
            "a comparison needs values of one kind".into(),
            "this compares a number with a string".into(),
        ),
        ErrorCode::ExpectedString => ("`LIKE` needs a string".into(), "this reads a number".into()),
        ErrorCode::ArgumentCount => (
            "a function has the wrong number of arguments".into(),
            "`iif` takes 3, `ifnull` 2, and `coalesce` at least 2".into(),
        ),
        ErrorCode::ChoicesOfOneType => (
            "`coalesce` and `iif` can't mix strings and numbers".into(),
            "these are a string and a number".into(),
        ),
        ErrorCode::NumberCondition => {
            ("`iif`'s condition needs a number".into(), "this is a string".into())
        }
        ErrorCode::ArgumentType => {
            ("a function's argument is of a type it doesn't take".into(), "this call".into())
        }
        ErrorCode::InvalidArgument => (
            "a function can't take this argument".into(),
            "such as a pattern that isn't a valid string literal".into(),
        ),
        ErrorCode::ColumnCount => (
            "set operation inputs must have the same number of columns".into(),
            "this query has a different number of columns".into(),
        ),
        _ => pipit_kernel::failed!(),
    }
}

/// The title and label for an error about what a name names, `code`.
fn named(found: &str, code: ErrorCode) -> (String, String) {
    match code {
        ErrorCode::UnknownTable => (format!("no table {found}"), "not in the catalog".into()),
        ErrorCode::UnknownColumn => (format!("no column {found}"), "not a column here".into()),
        ErrorCode::AmbiguousColumn => {
            (format!("more than one column named {found}"), "could be any of them".into())
        }
        ErrorCode::ListedTwice => {
            (format!("{found} is listed twice"), "already listed in this stage".into())
        }
        ErrorCode::NoColumnsLeft => {
            ("no columns would be left".into(), "dropped with every other column".into())
        }
        ErrorCode::DuplicateColumn => (
            format!("{found} has two columns of one name"),
            "a table's columns need their own names".into(),
        ),
        ErrorCode::UnknownFunction => {
            (format!("no function {found}"), "not a function there is".into())
        }
        _ => pipit_kernel::failed!(),
    }
}

/// The title and label for an `UnreadableColumn` error of kind `detail`.
fn unreadable(found: &str, detail: u16) -> (String, String) {
    use pipit_kernel::scannable::Unreadable;
    let kind = match Unreadable::from_u16(detail) {
        Some(Unreadable::Int96) => "INT96",
        Some(Unreadable::FixedLenByteArray) => "FIXED_LEN_BYTE_ARRAY",
        Some(Unreadable::Uint64) => "UINT64",
        Some(Unreadable::Decimal) => "DECIMAL",
        Some(Unreadable::Nested) => "nested",
        Some(Unreadable::Repeated) => "repeated",
        None => "unsupported",
    };
    (
        format!("column {found} is {kind}, which pipitdb can't read yet"),
        format!("can't read {kind} columns yet"),
    )
}

/// The title and label for an `Unsupported` error about `detail`.
fn unsupported(found: &str, detail: u16) -> (String, String) {
    match detail {
        what if what == Unsupported::SelectExpression as u16 => {
            (
                "only arithmetic, comparisons, `IN` lists and `AND`, `OR` and `NOT` of columns, integers, strings and `NULL` can be computed yet"
                    .into(),
                "can't compute this yet".into(),
            )
        }
        what if what == Unsupported::Where as u16 => (
            "only comparisons of a column with a number, or of a string column with a string, can filter yet"
                .into(),
            "can't filter on this yet".into(),
        ),
        what if what == Unsupported::NumberType as u16 => (
            format!("{found} can't be compared with this column yet"),
            "a float can't hold this integer exactly".into(),
        ),
        what if what == Unsupported::Decimal as u16 => (
            "this decimal can't be read yet".into(),
            "it has more digits than a double holds exactly".into(),
        ),
        what if what == Unsupported::Limit as u16 => {
            ("`LIMIT` and `OFFSET` take an integer".into(), "not an integer".into())
        }
        what if what == Unsupported::Aggregate as u16 => (
            "only calls of aggregate functions, or `count(*)`, can be aggregated".into(),
            "not an aggregate function's call".into(),
        ),
        what if what == Unsupported::AggregateType as u16 => (
            "strings can't be summed or averaged".into(),
            "a string column".into(),
        ),
        what if what == Unsupported::OrderBy as u16 => {
            ("a column's position can't be sorted by yet".into(), "name the column".into())
        }
        what if what == Unsupported::Join as u16 => {
            ("joins can't be run yet".into(), "a join".into())
        }
        what if what == Unsupported::WindowFrame as u16 => (
            "window frame clauses aren't supported yet".into(),
            "frame clause inside `OVER`".into(),
        ),
        _ => ("not supported yet".into(), "this can't be run yet".into()),
    }
}

fn token(kind: TokenKind) -> &'static str {
    match kind {
        TokenKind::Identifier | TokenKind::Quoted => "a name",
        TokenKind::Integer => "an integer",
        TokenKind::Float => "a number",
        TokenKind::String => "a string",
        TokenKind::Pipe => "`|>`",
        TokenKind::Concat => "`||`",
        TokenKind::LeftParen => "`(`",
        TokenKind::RightParen => "`)`",
        TokenKind::Comma => "`,`",
        TokenKind::Dot => "`.`",
        TokenKind::Semicolon => "`;`",
        TokenKind::Star => "`*`",
        TokenKind::Plus => "`+`",
        TokenKind::Minus => "`-`",
        TokenKind::Slash => "`/`",
        TokenKind::Percent => "`%`",
        TokenKind::Equal => "`=`",
        TokenKind::NotEqual => "`!=`",
        TokenKind::Less => "`<`",
        TokenKind::LessEqual => "`<=`",
        TokenKind::Greater => "`>`",
        TokenKind::GreaterEqual => "`>=`",
        TokenKind::End => "the end of the query",
    }
}

#[cfg(test)]
mod tests {

    use crate::parser::parse_expression;

    use super::*;

    #[test]
    fn renders_a_parse_error() {
        let source = "a +\n  (b * c";
        let error = parse_expression(pipit_testing::env(), source.as_bytes()).unwrap_err();
        assert_eq!(
            render(source, "query", &error),
            "error[E0007]: expected `)`, found the end of the query\n \
             --> query:2:9\n  |\n2 |   (b * c\n  |         ^ expected `)`\n"
        );
    }

    #[test]
    fn compact_round_trips() {
        let error = parse_expression(pipit_testing::env(), b"a b").unwrap_err();
        let text = compact(&error);
        assert_eq!(text, "pipit:E0006:2+1:0");
        assert_eq!(parse_compact(&text), Some(error));
        assert_eq!(parse_compact("pipit:E0099:0+0:0"), None);
    }
}
