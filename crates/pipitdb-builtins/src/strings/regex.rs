//! Regular expressions in expressions: `regexp_replace`. The engine is a
//! feature: `regex`, the small `regex-lite`, or `regex-full`, the fast `regex`.

use pipit_kernel::Error;
use pipit_kernel::batch::{ColumnView, DataType, EvalContext, Kept, Selection};
use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::validity_of;
use pipit_kernel::function::{DynFunction, Function};
use pipit_kernel::memory::AllocError;
use pipit_syntax::ast::Node;
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::{Error as CompileError, ErrorCode};
use pipit_syntax::expression::{Bind, call_bound};
use pipit_syntax::registry::FunctionRule;

pub const REGEX_FUNCTIONS: &[FunctionRule] = &[FunctionRule {
    name: "regexp_replace",
    compile: |compiler, node, depth| call_bound(compiler, (node, depth), STRINGS, bind as Bind),
}];

/// Three strings, and a string result.
const STRINGS: (&[DataType], DataType) = (&[DataType::String; 3], DataType::String);

/// Every match of `pattern` in a string, replaced with `replacement`: in
/// which `\0` is the match, `\1` to `\9` its groups, and `\\` a backslash, as
/// in `ClickHouse`'s and `DuckDB`'s.
struct Replace {
    pattern: engine::Pattern,
    replacement: SmallVec<u8>,
    /// Whether the replacement has a backslash: if not, it's as it is, and
    /// the matches' groups, which cost more to find, needn't be.
    groups: bool,
}

/// Binds the call `node`, whose pattern and replacement must be string
/// literals, compiling the pattern once.
fn bind(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<DynFunction, CompileError> {
    let argument = |compiler: &Compiler<'_, '_>, i| compiler.node(node.first_child() + i);
    let invalid = |compiler: &Compiler<'_, '_>, i| {
        CompileError::new(ErrorCode::InvalidArgument, compiler.span(argument(compiler, i)))
    };
    let pattern = compiler.string_literal(argument(compiler, 2))?;
    let Some(pattern) = pattern.and_then(engine::compile) else {
        return Err(invalid(compiler, 2));
    };
    let Some(replacement) = compiler.string_literal(argument(compiler, 3))? else {
        return Err(invalid(compiler, 3));
    };
    let groups = replacement.contains(&b'\\');
    let replacement = compiler.copy_bytes(replacement)?;
    Ok(compiler.function(Replace { pattern, replacement, groups })?)
}

impl Function for Replace {
    fn run(
        &self,
        context: &mut EvalContext,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error> {
        let Some(&text) = arguments.first() else { pipit_kernel::failed!() };
        let rows = text.row_count() as usize;
        let validity = validity_of(context, arguments)?;
        let strings = text.string_values();
        let mut words = context.values::<u64>(rows)?;
        // An empty string first, which every null and empty string is.
        let mut out = SmallVec::new(context.env(), 1 << 31)?;
        out.extend_from_slice(&[0; 4])?;
        let words = match selection.kept() {
            Kept::None => {
                words.fill(0);
                words.finish()
            }
            Kept::Prefix => {
                let kept = selection.len() as usize;
                for row in 0..kept {
                    #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
                    if text.is_null(row as u32) {
                        words.push(0);
                        continue;
                    }
                    words.push(self.replace_one(strings.get(row), &mut out)?);
                }
                words.fill(0);
                words.finish()
            }
            Kept::Select(indices) => {
                words.fill(0);
                let mut words = words.finish();
                let slice = words.as_mut_slice::<u64>();
                for &idx in indices {
                    let row = usize::from(idx);
                    if text.is_null(u32::from(idx)) {
                        continue;
                    }
                    *pipit_kernel::at_mut!(slice, row) =
                        self.replace_one(strings.get(row), &mut out)?;
                }
                words
            }
        };
        let mut bytes = context.bytes::<u8>(out.len())?;
        bytes.extend_from_slice(&out);
        Ok(ColumnView::strings(context, words, bytes.finish(), validity)?)
    }
}

impl Replace {
    /// Replaces matches in one string, appending to `out` and returning its
    /// offset word (or 0 if empty).
    fn replace_one(&self, text: &[u8], out: &mut SmallVec<u8>) -> Result<u64, AllocError> {
        let start = out.len();
        out.extend_from_slice(&[0; 4])?;
        self.replace(text, out)?;
        let len = out.len() - start - 4;
        if len == 0 {
            out.truncate(start);
            return Ok(0);
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `1 << 31` bytes")]
        pipit_kernel::at_mut!(out, start..start + 4).copy_from_slice(&(len as u32).to_le_bytes());
        Ok(start as u64)
    }
    /// Appends `text`, with each match replaced, to `out`.
    fn replace(&self, text: &[u8], out: &mut SmallVec<u8>) -> Result<(), AllocError> {
        let mut last = 0;
        each_match(&self.pattern, text, self.groups, |start, end, group| {
            out.extend_from_slice(at(text, last, start))?;
            self.expand(group, text, out)?;
            last = end;
            Ok(())
        })?;
        out.extend_from_slice(at(text, last, text.len()))
    }

    /// Appends the replacement for a match of `text` whose groups are
    /// `group`'s, by number, to `out`.
    fn expand(
        &self,
        group: &dyn Fn(usize) -> Option<(usize, usize)>,
        text: &[u8],
        out: &mut SmallVec<u8>,
    ) -> Result<(), AllocError> {
        if !self.groups {
            return out.extend_from_slice(&self.replacement);
        }
        let mut bytes = self.replacement.iter();
        while let Some(&byte) = bytes.next() {
            let escaped = (byte == b'\\').then(|| bytes.clone().next()).flatten();
            match escaped {
                Some(&digit) if digit.is_ascii_digit() => {
                    bytes.next();
                    if let Some((start, end)) = group(usize::from(digit - b'0')) {
                        out.extend_from_slice(at(text, start, end))?;
                    }
                }
                Some(&b'\\') => {
                    bytes.next();
                    out.push(b'\\')?;
                }
                _ => out.push(byte)?,
            }
        }
        Ok(())
    }
}

/// `text[start..end]`, which the engine found.
fn at(text: &[u8], start: usize, end: usize) -> &[u8] {
    text.get(start..end).unwrap_or_default()
}

/// Calls `each` with each match of `pattern` in `text`'s start and end, in
/// order, and its groups' if `groups`.
fn each_match(
    pattern: &engine::Pattern,
    text: &[u8],
    groups: bool,
    mut each: impl FnMut(
        usize,
        usize,
        &dyn Fn(usize) -> Option<(usize, usize)>,
    ) -> Result<(), AllocError>,
) -> Result<(), AllocError> {
    let Some(text) = engine::text(text) else { return Ok(()) };
    if !groups {
        for found in pattern.find_iter(text) {
            each(found.start(), found.end(), &|_| None)?;
        }
        return Ok(());
    }
    for captures in pattern.captures_iter(text) {
        let Some(found) = captures.get(0) else { continue };
        each(found.start(), found.end(), &|i| captures.get(i).map(|g| (g.start(), g.end())))?;
    }
    Ok(())
}

#[cfg(feature = "regex-full")]
mod engine {
    pub type Pattern = ::regex::bytes::Regex;

    pub fn compile(pattern: &[u8]) -> Option<Pattern> {
        Pattern::new(core::str::from_utf8(pattern).ok()?).ok()
    }

    /// `text`, as the engine matches it.
    #[expect(clippy::unnecessary_wraps, reason = "as `lite`'s, which can fail")]
    pub fn text(text: &[u8]) -> Option<&[u8]> {
        Some(text)
    }
}

/// Matches strings that are UTF-8: one that isn't has no matches.
#[cfg(all(feature = "regex", not(feature = "regex-full")))]
mod engine {
    pub type Pattern = regex_lite::Regex;

    pub fn compile(pattern: &[u8]) -> Option<Pattern> {
        Pattern::new(core::str::from_utf8(pattern).ok()?).ok()
    }

    /// `text`, as the engine matches it.
    pub fn text(text: &[u8]) -> Option<&str> {
        core::str::from_utf8(text).ok()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::{String, ToString};
    use std::vec::Vec;

    use pipit_kernel::batch::Kept;
    use pipit_kernel::query::Session;
    use pipit_kernel::table::Table;
    use pipit_kernel::table::{Catalog, DynScannable};
    use pipit_pipesql::stages::RELATIONAL;
    use pipit_syntax::compile::compile;
    use pipit_syntax::registry::Registry;

    use super::*;

    static PIPESQL: pipit_pipesql::PipeSql = pipit_pipesql::PipeSql::new(&[RELATIONAL]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL]).with_functions(&[REGEX_FUNCTIONS]);

    const ROWS: [&str; 3] = ["https://www.example.com/a/b", "plain", "a1b22"];

    /// Table `t`, whose `s` is `ROWS`.
    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    fn catalog() -> Tables {
        let context = &mut EvalContext::new(pipit_testing::env());
        let s = ColumnView::from_strings(context, ROWS.len(), |row| Some(ROWS[row].as_bytes()))
            .unwrap();
        let table = Table::new(pipit_testing::env(), &[("s", DataType::String)], &[&[s]]).unwrap();
        Tables(DynScannable::new(pipit_testing::env(), table).unwrap())
    }

    /// The strings of `query`'s one column, a null as `None`.
    fn strings(query: &str) -> Vec<Option<String>> {
        let catalog = catalog();
        let mut session = Session::new(pipit_testing::env());
        let query = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(query).unwrap();
        let mut rows = prepared.run(&mut session).unwrap();
        let mut out = Vec::new();
        while let Some(batch) = rows.next().unwrap() {
            assert!(matches!(batch.selection().kept(), Kept::Prefix));
            let column = batch.column(prepared.columns()[0].position);
            for row in 0..batch.selection().len() {
                let string = column.string_values().get(row as usize);
                let string = String::from_utf8(string.to_vec()).unwrap();
                out.push((!column.is_null(row)).then_some(string));
            }
        }
        out
    }

    fn error(query: &str) -> (ErrorCode, u32) {
        let catalog = catalog();
        let error =
            compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).err().unwrap();
        (error.code, error.span.start)
    }

    #[test]
    fn replaces_matches() {
        let some = |rows: [&str; 3]| rows.map(|row| Some(row.to_string())).to_vec();
        // ClickBench's Q28: a URL's host, and other strings as they are.
        let host =
            r"FROM t |> SELECT regexp_replace(s, '^https?://(?:www\.)?([^/]+)/.*$', '\1') AS x";
        assert_eq!(strings(host), some(["example.com", "plain", "a1b22"]));
        let every = r"FROM t |> SELECT regexp_replace(s, '[0-9]+', '<\0\\>') AS x";
        assert_eq!(strings(every), some(["https://www.example.com/a/b", "plain", r"a<1\>b<22\>"]));
        // With no backslash, the replacement is as it is.
        let plain = r"FROM t |> SELECT regexp_replace(s, '[0-9]', '#') AS x";
        assert_eq!(strings(plain), some(["https://www.example.com/a/b", "plain", "a#b##"]));
        let null = "FROM t |> SELECT regexp_replace(NULL, 'a', 'b') AS x";
        assert_eq!(strings(null), [None, None, None]);
    }

    #[test]
    fn needs_a_valid_literal_pattern() {
        let column = "FROM t |> SELECT regexp_replace(s, s, 'x') AS x";
        assert_eq!(error(column), (ErrorCode::InvalidArgument, 35));
        let invalid = "FROM t |> SELECT regexp_replace(s, '(', 'x') AS x";
        assert_eq!(error(invalid), (ErrorCode::InvalidArgument, 35));
    }
}
