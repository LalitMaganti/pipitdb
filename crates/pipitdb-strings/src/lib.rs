//! String functions in expressions, under each name DuckDB, Postgres,
//! `BigQuery` and SQLite give them, and as they do, or as most do where they
//! differ. An embedder registers them as the set `STRING_FUNCTIONS`, and
//! regular expressions, behind a feature, as `REGEX_FUNCTIONS`.

#![no_std]

#[cfg(any(feature = "regex", feature = "regex-full"))]
mod regex;
#[cfg(any(feature = "regex", feature = "regex-full"))]
pub use self::regex::REGEX_FUNCTIONS;

use pipit_kernel::allocator::AllocError;
use pipit_kernel::at;
use pipit_kernel::column::{ColumnView, DataType};
use pipit_kernel::containers::SmallVec;
use pipit_kernel::context::Context;
use pipit_kernel::error::Error;
use pipit_kernel::function::validity_of;
use pipit_kernel::function::{DynFunction, Function};
use pipit_kernel::query::{SMALL_VEC_MAX, Value};
use pipit_pipesql::ast::Node;
use pipit_pipesql::compile::Compiler;
use pipit_pipesql::error::Error as CompileError;
use pipit_pipesql::expression::{Bind, call_bound, compile_arguments};
use pipit_pipesql::registry::FunctionRule;

pub const STRING_FUNCTIONS: &[FunctionRule] = &[
    FunctionRule { name: "length", compile: length },
    FunctionRule { name: "char_length", compile: length },
    FunctionRule { name: "character_length", compile: length },
    FunctionRule {
        name: "octet_length",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Length { bytes: true })?);
            call_bound(compiler, (node, depth), STRING_TO_INT, bind)
        },
    },
    FunctionRule {
        name: "lower",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(lower))?);
            call_bound(compiler, (node, depth), (&[DataType::String], DataType::String), bind)
        },
    },
    FunctionRule {
        name: "upper",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(upper))?);
            call_bound(compiler, (node, depth), (&[DataType::String], DataType::String), bind)
        },
    },
    FunctionRule { name: "substr", compile: substr_call },
    FunctionRule { name: "substring", compile: substr_call },
    FunctionRule { name: "trim", compile: trim_call },
    FunctionRule { name: "btrim", compile: trim_call },
    FunctionRule {
        name: "ltrim",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(ltrim))?);
            call_bound(compiler, (node, depth), (trimmed(node), DataType::String), bind)
        },
    },
    FunctionRule {
        name: "rtrim",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(rtrim))?);
            call_bound(compiler, (node, depth), (trimmed(node), DataType::String), bind)
        },
    },
    FunctionRule {
        name: "replace",
        compile: |compiler, node, depth| {
            let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(replace))?);
            call_bound(compiler, (node, depth), (&[DataType::String; 3], DataType::String), bind)
        },
    },
    FunctionRule { name: "instr", compile: instr },
    FunctionRule { name: "strpos", compile: instr },
    FunctionRule { name: "concat", compile: concat_call },
    FunctionRule { name: "||", compile: concat_op },
];

fn length(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Length { bytes: false })?);
    call_bound(compiler, (node, depth), STRING_TO_INT, bind)
}

/// `substr(s, start)` or `substr(s, start, length)`: the name and its
/// arguments are the call's children.
fn substr_call(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(substr))?);
    let types: &[DataType] = if node.child_count() == 3 {
        &[DataType::String, DataType::Int64]
    } else {
        &[DataType::String, DataType::Int64, DataType::Int64]
    };
    call_bound(compiler, (node, depth), (types, DataType::String), bind)
}

fn trim_call(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(trim))?);
    call_bound(compiler, (node, depth), (trimmed(node), DataType::String), bind)
}

/// The arguments of a trim's call `node`: a string, and the characters to
/// trim if not spaces.
fn trimmed(node: Node) -> &'static [DataType] {
    if node.child_count() == 2 { &[DataType::String] } else { &[DataType::String; 2] }
}

fn instr(compiler: &mut Compiler<'_, '_>, node: Node, depth: usize) -> Result<Value, CompileError> {
    let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Instr)?);
    call_bound(compiler, (node, depth), (&[DataType::String; 2], DataType::Int64), bind)
}

/// `concat(a, b, ...)`: skips `NULL` arguments, returning `''` if none remain.
fn concat_call(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    #[expect(clippy::cast_possible_truncation, reason = "`SMALL_VEC_MAX` fits in u32")]
    let values = compile_arguments(compiler, (node, depth), 0, SMALL_VEC_MAX as u32)?;
    if values.is_empty() {
        return Ok(compiler.builder.string(b"")?);
    }
    let function = DynFunction::new(compiler.env(), Concat)?;
    let mut typed = SmallVec::fixed(compiler.env(), values.len())?;
    for &value in values.iter() {
        typed.push((value, DataType::String))?;
    }
    Ok(compiler.builder.call(function, &typed, DataType::String)?)
}

/// `a || b`: returns `NULL` if either operand is `NULL`.
fn concat_op(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
) -> Result<Value, CompileError> {
    let bind: Bind = |c, _| Ok(DynFunction::new(c.env(), Strings(concat_pair))?);
    call_bound(compiler, (node, depth), (&[DataType::String; 2], DataType::String), bind)
}

struct Concat;

impl Function for Concat {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let Some(&first) = arguments.first() else { pipit_kernel::failed!() };
        let rows = first.row_count() as usize;
        let mut words = context.values::<u64>(rows)?;
        let mut out = SmallVec::new(context.env(), 1 << 31)?;
        out.extend_from_slice(&[0; 4])?;
        for row in 0..rows {
            let start = out.len();
            out.extend_from_slice(&[0; 4])?;
            for &argument in arguments {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                if !argument.is_null(row as u32) {
                    out.extend_from_slice(argument.string_values().get(row))?;
                }
            }
            let len = out.len() - start - 4;
            if len == 0 {
                out.truncate(start);
                words.push(0);
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "at most `1 << 31` bytes")]
            pipit_kernel::at_mut!(out, start..start + 4)
                .copy_from_slice(&(len as u32).to_le_bytes());
            words.push(start as u64);
        }
        let mut bytes = context.bytes::<u8>(out.len())?;
        bytes.extend_from_slice(&out);
        Ok(ColumnView::strings(context, words.finish(), bytes.finish(), None)?)
    }
}

fn concat_pair(
    arguments: &[&ColumnView],
    row: usize,
    out: &mut SmallVec<u8>,
) -> Result<(), AllocError> {
    out.extend_from_slice(string(arguments, 0, row))?;
    out.extend_from_slice(string(arguments, 1, row))
}

/// A string's arguments and an integer result.
const STRING_TO_INT: (&[DataType], DataType) = (&[DataType::String], DataType::Int64);

/// A string's length: in bytes, or in characters.
struct Length {
    bytes: bool,
}

impl Function for Length {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let &[text] = arguments else { pipit_kernel::failed!() };
        let rows = text.row_count() as usize;
        let validity = validity_of(context, arguments)?;
        let mut values = context.values::<i64>(rows)?;
        let strings = text.string_values();
        values.extend((0..rows).map(|row| {
            #[expect(clippy::cast_possible_wrap, reason = "a string's length fits")]
            let len = strings.len_of(row) as i64;
            // A null's view may not be of its bytes.
            #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
            let null = text.is_null(row as u32);
            if self.bytes {
                len
            } else if null {
                0
            } else {
                characters(strings.get(row))
            }
        }));
        Ok(ColumnView::new(context, DataType::Int64, values.finish(), validity)?)
    }
}

/// The characters in `text`: the bytes that don't continue one in UTF-8.
fn characters(text: &[u8]) -> i64 {
    text.iter().map(|&byte| i64::from(starts(byte))).sum()
}

/// A string function: `self.0` appends its result at a row whose arguments
/// aren't null to the bytes it's given. Through a pointer, so that each
/// function doesn't have a loop of its own.
struct Strings(Appends);

/// Appends a string function's result at a row to the bytes it's given.
type Appends = fn(&[&ColumnView], usize, &mut SmallVec<u8>) -> Result<(), AllocError>;

impl Function for Strings {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let Some(&first) = arguments.first() else { pipit_kernel::failed!() };
        let rows = first.row_count() as usize;
        let validity = validity_of(context, arguments)?;
        let mut words = context.values::<u64>(rows)?;
        // An empty string first, which every null and empty string is.
        let mut out = SmallVec::new(context.env(), 1 << 31)?;
        out.extend_from_slice(&[0; 4])?;
        for row in 0..rows {
            #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
            if arguments.iter().any(|argument| argument.is_null(row as u32)) {
                words.push(0);
                continue;
            }
            // Its length is written once it's known.
            let start = out.len();
            out.extend_from_slice(&[0; 4])?;
            (self.0)(arguments, row, &mut out)?;
            let len = out.len() - start - 4;
            if len == 0 {
                out.truncate(start);
                words.push(0);
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "at most `1 << 31` bytes")]
            pipit_kernel::at_mut!(out, start..start + 4)
                .copy_from_slice(&(len as u32).to_le_bytes());
            words.push(start as u64);
        }
        let mut bytes = context.bytes::<u8>(out.len())?;
        bytes.extend_from_slice(&out);
        Ok(ColumnView::strings(context, words.finish(), bytes.finish(), validity)?)
    }
}

/// Argument `i`'s string at `row`.
fn string<'a>(arguments: &[&'a ColumnView], i: usize, row: usize) -> &'a [u8] {
    at!(arguments, i).string_values().get(row)
}

/// Argument `i`'s integer at `row`.
fn int(arguments: &[&ColumnView], i: usize, row: usize) -> i64 {
    *at!(at!(arguments, i).int64s(), row)
}

fn lower(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    cased(string(arguments, 0, row), char::to_lowercase, out)
}

fn upper(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    cased(string(arguments, 0, row), char::to_uppercase, out)
}

/// Appends `text` with each character as `case` maps it if that's to one
/// character, as Postgres and DuckDB do, so `ß` stays `ß` in `upper`, as in
/// Postgres. Bytes that aren't UTF-8 are kept.
fn cased<I: ExactSizeIterator<Item = char>>(
    text: &[u8],
    case: fn(char) -> I,
    out: &mut SmallVec<u8>,
) -> Result<(), AllocError> {
    for chunk in text.utf8_chunks() {
        for c in chunk.valid().chars() {
            let mut mapped = case(c);
            let c = if mapped.len() == 1 { mapped.next().unwrap_or(c) } else { c };
            out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes())?;
        }
        out.extend_from_slice(chunk.invalid())?;
    }
    Ok(())
}

/// Whether `byte` starts a character in UTF-8, rather than continuing one.
fn starts(byte: u8) -> bool {
    #[expect(clippy::cast_possible_wrap, reason = "bytes 0x80 to 0xbf continue")]
    let starts = byte as i8 >= -0x40;
    starts
}

/// Where in `text` character `n` starts, or its end if it has fewer.
fn character(text: &[u8], n: i64) -> usize {
    let mut seen = 0;
    for (at, &byte) in text.iter().enumerate() {
        if starts(byte) {
            if seen == n {
                return at;
            }
            seen += 1;
        }
    }
    text.len()
}

/// `substr(s, start, length)`, of characters from 1: a negative start
/// counts from the end, as all but Postgres's do, and a negative length
/// takes the characters before the start, as DuckDB's and SQLite's do.
fn substr(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    let text = string(arguments, 0, row);
    let len = i128::from(text.iter().map(|&byte| i64::from(starts(byte))).sum::<i64>());
    let mut first = i128::from(int(arguments, 1, row));
    let (mut count, negative) = match arguments.len() {
        3 => {
            let count = i128::from(int(arguments, 2, row));
            (count.abs(), count < 0)
        }
        _ => (i128::from(i64::MAX), false),
    };
    if first < 0 {
        first += len;
        if first < 0 {
            count = (count + first).max(0);
            first = 0;
        }
    } else if first > 0 {
        first -= 1;
    } else if count > 0 {
        count -= 1;
    }
    if negative {
        first -= count;
        if first < 0 {
            count += first;
            first = 0;
        }
    }
    let end = (first + count).min(len);
    #[expect(clippy::cast_possible_truncation, reason = "at most `len`")]
    let (start, end) = (character(text, first as i64), character(text, end.max(first) as i64));
    out.extend_from_slice(at!(text, start..end))
}

/// `trim(s)`, `s` without spaces at its ends, or `trim(s, chars)`, without
/// any of the characters of `chars`.
fn trim(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    out.extend_from_slice(trimmed_ends(arguments, row, (true, true)))
}

/// As `trim`, at the start.
fn ltrim(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    out.extend_from_slice(trimmed_ends(arguments, row, (true, false)))
}

/// As `trim`, at the end.
fn rtrim(arguments: &[&ColumnView], row: usize, out: &mut SmallVec<u8>) -> Result<(), AllocError> {
    out.extend_from_slice(trimmed_ends(arguments, row, (false, true)))
}

/// The string at `row` without the characters to trim at its `start` and
/// its `end`.
fn trimmed_ends<'a>(
    arguments: &[&'a ColumnView],
    row: usize,
    (start, end): (bool, bool),
) -> &'a [u8] {
    let mut text = string(arguments, 0, row);
    let chars = if arguments.len() == 2 { string(arguments, 1, row) } else { b" " };
    // Each character of `chars`, as its bytes.
    let each = || {
        let mut rest = chars;
        core::iter::from_fn(move || {
            let len = 1 + rest.get(1..)?.iter().take_while(|&&byte| !starts(byte)).count();
            let (char, after) = rest.split_at(len.min(rest.len()));
            rest = after;
            (!char.is_empty()).then_some(char)
        })
    };
    while let Some(char) = each().find(|char| start && text.starts_with(char)) {
        text = at!(text, char.len()..);
    }
    while let Some(char) = each().find(|char| end && text.ends_with(char)) {
        text = at!(text, ..text.len() - char.len());
    }
    text
}

/// `replace(s, from, to)`: `s` with each `from` in it, from the left, as
/// `to`. An empty `from` leaves it as it is, and a null `to` makes it null,
/// as all but SQLite's do.
fn replace(
    arguments: &[&ColumnView],
    row: usize,
    out: &mut SmallVec<u8>,
) -> Result<(), AllocError> {
    let (mut text, from, to) =
        (string(arguments, 0, row), string(arguments, 1, row), string(arguments, 2, row));
    if from.is_empty() {
        return out.extend_from_slice(text);
    }
    while let Some(at) = find(text, from) {
        out.extend_from_slice(at!(text, ..at))?;
        out.extend_from_slice(to)?;
        text = at!(text, at + from.len()..);
    }
    out.extend_from_slice(text)
}

/// Where `needle` first is in `text`.
fn find(text: &[u8], needle: &[u8]) -> Option<usize> {
    text.windows(needle.len()).position(|window| window == needle)
}

/// `instr(s, sub)` or `strpos(s, sub)`: the character, from 1, where `sub`
/// first is in `s`, 1 if it's empty, or 0 if it isn't in it.
struct Instr;

impl Function for Instr {
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error> {
        let Some(&first) = arguments.first() else { pipit_kernel::failed!() };
        let rows = first.row_count() as usize;
        let validity = validity_of(context, arguments)?;
        let mut values = context.values::<i64>(rows)?;
        values.extend((0..rows).map(|row| {
            #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
            let null = arguments.iter().any(|argument| argument.is_null(row as u32));
            let (text, sub) = if null {
                (&[][..], &[][..])
            } else {
                (string(arguments, 0, row), string(arguments, 1, row))
            };
            if sub.is_empty() {
                1
            } else {
                find(text, sub).map_or(0, |at| characters(at!(text, ..at)) + 1)
            }
        }));
        Ok(ColumnView::new(context, DataType::Int64, values.finish(), validity)?)
    }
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

    static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[RELATIONAL]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL]).with_functions(&[STRING_FUNCTIONS]);

    /// Table `t`, of one row.
    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    /// The value of `expression` over `t`, as text, a null as "null".
    fn value(expression: &str) -> String {
        let context = &mut Context::new(pipit_testing::env(), None);
        let i = ColumnView::from_int64s(context, [Some(1)].into_iter()).unwrap();
        let table = Table::new(pipit_testing::env(), &[("i", DataType::Int64)], &[&[i]]).unwrap();
        let catalog = Tables(DynScannable::new(pipit_testing::env(), table).unwrap());
        let mut session = Session::new(pipit_testing::env());
        let query = std::format!("FROM t |> SELECT {expression} AS y");
        let query = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(query).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = rows.next().unwrap() {
            let column = batch.column(prepared.columns()[0].position);
            let row = batch.selection().kept().row(0);
            out.push(match column.data_type() {
                _ if column.is_null(row) => String::from("null"),
                DataType::Int64 => std::format!("{}", column.int64s()[row as usize]),
                _ => String::from_utf8(column.string_values().get(row as usize).to_vec()).unwrap(),
            });
        }
        out.concat()
    }

    /// Each function, as DuckDB answers it, but for `ß`, which it uppercases
    /// to `ẞ`, and `btrim`, which only Postgres has.
    #[test]
    fn computes_strings() {
        for (call, want) in [
            ("length('h\u{e9}llo')", "5"),
            ("char_length('a\u{0}b')", "3"),
            ("octet_length('h\u{e9}llo')", "6"),
            ("lower('AbÇ')", "abç"),
            ("upper('straße ﬁ')", "STRAßE ﬁ"),
            ("substr('hello', 2)", "ello"),
            ("substring('hello', 2, 3)", "ell"),
            ("substr('hello', -3)", "llo"),
            ("substr('hello', 0, 2)", "h"),
            ("substr('hello', 3, -2)", "he"),
            ("substr('h\u{e9}llo', 2, 2)", "\u{e9}l"),
            ("substr('hello', -7, 3)", "h"),
            ("substr('hello', 9)", ""),
            ("substr('hello', 0)", "hello"),
            ("trim('  hi  ')", "hi"),
            ("btrim('xxhixx', 'x')", "hi"),
            ("trim('éaé', 'é')", "a"),
            ("ltrim('xxhixx', 'x')", "hixx"),
            ("rtrim('  hi  ')", "  hi"),
            ("replace('aXbXc', 'X', '--')", "a--b--c"),
            ("replace('abc', '', NULL)", "null"),
            ("instr('h\u{e9}llo', 'l')", "3"),
            ("strpos('abc', '')", "1"),
            ("instr('abc', 'z')", "0"),
            ("lower(NULL)", "null"),
            ("concat()", ""),
            ("concat('a')", "a"),
            ("concat(NULL)", ""),
            ("concat('a', NULL, 'b')", "ab"),
            ("concat(NULL, NULL)", ""),
            ("'a' || 'b'", "ab"),
            ("'a' || 'b' || 'c'", "abc"),
            ("'a' || NULL", "null"),
            ("NULL || 'b'", "null"),
        ] {
            assert_eq!(value(call), want, "{call}");
        }
    }
}
