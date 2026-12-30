//! PipeSQL frontend: `Rule`, `PipeSql`, and `|>` stage parsing and compilation.
//!
//! `PipeSql` implements `pipit_syntax::registry::Frontend` so it composes with
//! any other query frontend in a `Registry` at query/subquery/`WITH` boundaries.

use pipit_kernel::settings::build_setting;
use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::{Error, ErrorCode, Span};
use pipit_syntax::keywords::{KeywordTable, same_word};
use pipit_syntax::lexer::{Token, TokenKind};
use pipit_syntax::parser::{Parser, leaf};
use pipit_syntax::registry::Frontend;

/// How many stage keywords a `PipeSql` frontend has room for. Set at build
/// time with `PIPIT_STAGE_SLOTS`.
pub const STAGE_SLOTS: usize = build_setting(option_env!("PIPIT_STAGE_SLOTS"), 32);

/// How many items a stage rule can have.
pub const ITEMS_MAX: usize = 8;

/// Where a PipeSQL stage can go: first in a query, or after `|>`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Point {
    /// First in a query, as `FROM`.
    Source,
    /// After `|>`.
    Stage,
}

/// What comes after a stage's keyword. Each item is one child of the stage's
/// node, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Item {
    /// Exactly one.
    One(Shared),
    /// One or more, separated by commas, under a `List` node.
    List(Shared),
    /// As `List`, unless the query has this word next: then an empty `List`,
    /// as AGGREGATE's before `GROUP BY`.
    ListUnless(&'static str, Shared),
    /// If the query has these space-separated words next, a list of the rest
    /// after them, as `List` does; if not, an empty `List`. Words are matched
    /// ignoring case.
    Clause(&'static str, Shared),
    /// These space-separated words, then a list, as `List` does: `Clause`,
    /// but required.
    After(&'static str, Shared),
    /// This word, if the query has it next, as `OUTER` in `LEFT OUTER JOIN`:
    /// an empty `List` either way.
    Optional(&'static str),
    /// If the query has these space-separated words next, a list, as `List`
    /// does, in parentheses, as `USING (a, b)`; if not, an empty `List`.
    Parenthesized(&'static str, Shared),
    /// One or more `name AS (query)` CTE definitions, separated by commas
    /// with an optional trailing comma, under a `List` node.
    Ctes,
}

/// The pieces of grammar PipeSQL stages are built from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shared {
    /// A name, as a `Name`.
    Name,
    /// A column's name, or an alias's column's, as `t.x`: as one `Name` or
    /// `Qualified`.
    Column,
    /// What rows are read from: a table's or a `WITH` query's name, as a
    /// `Name`, or a query in parentheses, as a `Query`, optionally followed
    /// by `AS` and an alias, as a `Named`.
    Source,
    /// An expression.
    Expr,
    /// An expression, then maybe `AS` and its name: a `Named` if there is
    /// one.
    Aliased,
    /// As `Aliased`, but an expression other than a name, without `AS`, is
    /// named as it's written, as `sum(a + 1)`.
    Written,
    /// A column's name, `AS`, and a new name for it, as a `Named`.
    Renamed,
    /// A name, `=`, and an expression for it, as a `Named`.
    Assigned,
    /// An expression, then optional `ASC`/`DESC` and `NULLS FIRST`/`LAST`, as
    /// a `SortKey`.
    Ordered,
}

/// A PipeSQL stage rule: its keyword, where it can appear, its items, and its
/// compiler function.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// The word a stage starts with, matched ignoring ASCII case.
    pub keyword: &'static str,
    /// Where the stage can go.
    pub point: Point,
    /// What comes after the keyword.
    pub items: &'static [Item],
    /// Adds the stage, whose node is passed, to the plan being compiled.
    pub compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
}

/// The PipeSQL query frontend, parameterized by its stage rule sets.
/// A rule's id is `set << 8 | index in set`.
pub struct PipeSql {
    /// The rules, in sets.
    sets: &'static [&'static [Rule]],
    /// Each rule's id, by its keyword.
    keywords: KeywordTable<STAGE_SLOTS>,
}

impl PipeSql {
    pub const fn new(sets: &'static [&'static [Rule]]) -> PipeSql {
        // Ids fit in 16 bits, and the keyword table reserves 0xffff.
        assert!(sets.len() < 256, "too many rule sets");
        let mut keywords = KeywordTable::new();
        let mut set = 0;
        while set < sets.len() {
            assert!(sets[set].len() <= 256, "too many rules in a set");
            let mut index = 0;
            while index < sets[set].len() {
                let rule = &sets[set][index];
                assert!(rule.items.len() <= ITEMS_MAX, "too many items in a rule");
                #[expect(clippy::cast_possible_truncation, reason = "checked above")]
                let id = (set << 8 | index) as u16;
                keywords = keywords.insert(rule.keyword.as_bytes(), id);
                index += 1;
            }
            set += 1;
        }
        PipeSql { sets, keywords }
    }

    /// The id of the rule whose keyword is `word`, ignoring ASCII case.
    pub fn find(&self, word: &[u8]) -> Option<u16> {
        self.keywords.get(word, |id| same_word(self.rule(id).keyword.as_bytes(), word))
    }

    pub fn rule(&self, id: u16) -> &'static Rule {
        let id = usize::from(id);
        at!(at!(self.sets, id >> 8), id & 0xff)
    }

    fn parse_stage(&self, parser: &mut Parser<'_>, point: Point) -> Result<Node, Error> {
        let keyword = parser.advance()?;
        let id = match keyword.kind {
            TokenKind::Identifier => self.find(parser.text(keyword)),
            _ => None,
        };
        let Some(id) = id else {
            let code = match point {
                Point::Source => ErrorCode::ExpectedSource,
                Point::Stage => ErrorCode::UnknownStage,
            };
            return Err(Error::new(code, keyword.span));
        };
        let rule = self.rule(id);
        if rule.point != point {
            let code = match point {
                Point::Source => ErrorCode::ExpectedSource,
                Point::Stage => ErrorCode::UnexpectedSource,
            };
            return Err(Error::new(code, keyword.span));
        }
        let mut children = [Node::empty(); ITEMS_MAX];
        for (i, item) in rule.items.iter().enumerate() {
            *at_mut!(children, i) = match *item {
                Item::One(shared) => parse_shared(parser, shared)?,
                Item::ListUnless(word, _) if parser.at_word(word) => parser.list(Tag::List, &[]),
                Item::List(shared) | Item::ListUnless(_, shared) => parse_list_of(parser, shared)?,
                Item::Clause(words, shared) => parse_clause(parser, words, shared, false)?,
                Item::After(words, shared) => parse_clause(parser, words, shared, true)?,
                Item::Parenthesized(words, shared) => parse_parenthesized(parser, words, shared)?,
                Item::Ctes => parser.with_list(true)?,
                Item::Optional(word) => {
                    if parser.at_word(word) {
                        parser.advance()?;
                    }
                    parser.list(Tag::List, &[])
                }
            };
        }
        let first_child = parser.write(at!(children, ..rule.items.len()));
        Ok(Node::custom(id, first_child))
    }
}

impl Frontend for PipeSql {
    fn starts(&self, parser: &Parser<'_>) -> bool {
        let current = parser.current();
        current.kind == TokenKind::Identifier
            && self
                .find(parser.text(current))
                .is_some_and(|id| self.rule(id).point == Point::Source)
    }

    fn parse(&self, parser: &mut Parser<'_>) -> Result<Node, Error> {
        parser.items(Tag::List, TokenKind::Pipe, &mut |parser, first| {
            let point = if first { Point::Source } else { Point::Stage };
            self.parse_stage(parser, point)
        })
    }

    fn compile(&self, compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
        for i in 0..node.child_count() {
            let stage = compiler.child(node, i);
            (self.rule(stage.custom_kind()).compile)(compiler, stage)?;
        }
        Ok(())
    }
}

fn parse_shared(parser: &mut Parser<'_>, shared: Shared) -> Result<Node, Error> {
    match shared {
        Shared::Name => Ok(Node::leaf(Tag::Name, parser.name()?.span)),
        Shared::Column => {
            let token = parser.name()?;
            parser.qualified(token)
        }
        Shared::Source => {
            let source = if parser.current().kind == TokenKind::LeftParen {
                parser.subquery()?
            } else {
                parse_shared(parser, Shared::Name)?
            };
            parse_as_name(parser, source, false)
        }
        Shared::Expr => parser.expression(),
        Shared::Aliased | Shared::Written | Shared::Renamed | Shared::Assigned => {
            parse_named(parser, shared)
        }
        Shared::Ordered => parser.ordered(),
    }
}

fn parse_as_name(parser: &mut Parser<'_>, node: Node, required: bool) -> Result<Node, Error> {
    if !parser.at_word("as") {
        if required {
            return Err(Error::new(ErrorCode::ExpectedAs, parser.current().span));
        }
        return Ok(node);
    }
    parser.advance()?;
    let name = parse_shared(parser, Shared::Name)?;
    Ok(Node::list(Tag::Named, 2, parser.write(&[node, name])))
}

fn parse_named(parser: &mut Parser<'_>, shared: Shared) -> Result<Node, Error> {
    if shared == Shared::Assigned {
        let name = parse_shared(parser, Shared::Column)?;
        parser.expect(TokenKind::Equal)?;
        let expression = parser.expression()?;
        return Ok(Node::list(Tag::Named, 2, parser.write(&[expression, name])));
    }
    let aliased = matches!(shared, Shared::Aliased | Shared::Written);
    let current = parser.current();
    let start = current.span.start - u32::from(current.kind == TokenKind::Quoted);
    let expression = parse_shared(parser, if aliased { Shared::Expr } else { Shared::Column })?;
    if shared == Shared::Written
        && !parser.at_word("as")
        && !matches!(expression.tag(), Tag::Name | Tag::Qualified)
    {
        let end = parser.previous_end();
        let span = Span { start, len: end - start };
        if core::str::from_utf8(parser.bytes(span)).is_ok() {
            let name = leaf(Token { kind: TokenKind::Identifier, span })?;
            return Ok(Node::list(Tag::Named, 2, parser.write(&[expression, name])));
        }
    }
    parse_as_name(parser, expression, !aliased)
}

fn parse_list_of(parser: &mut Parser<'_>, shared: Shared) -> Result<Node, Error> {
    parser.items(Tag::List, TokenKind::Comma, &mut |parser, _| parse_shared(parser, shared))
}

fn parse_clause(
    parser: &mut Parser<'_>,
    words: &str,
    shared: Shared,
    required: bool,
) -> Result<Node, Error> {
    parse_words_list(parser, words, shared, required, false)
}

fn parse_parenthesized(
    parser: &mut Parser<'_>,
    words: &str,
    shared: Shared,
) -> Result<Node, Error> {
    parse_words_list(parser, words, shared, false, true)
}

#[inline(never)]
fn parse_words_list(
    parser: &mut Parser<'_>,
    words: &str,
    shared: Shared,
    required: bool,
    parenthesized: bool,
) -> Result<Node, Error> {
    let mut rest = words;
    let mut first = true;
    while !rest.is_empty() {
        let (word, tail) = match rest.as_bytes().iter().position(|&b| b == b' ') {
            Some(i) => (at!(rest, ..i), at!(rest, i + 1..)),
            None => (rest, ""),
        };
        if !parser.at_word(word) {
            if first && !required {
                return Ok(parser.list(Tag::List, &[]));
            }
            return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
        }
        parser.advance()?;
        rest = tail;
        first = false;
    }
    if parenthesized {
        parser.expect(TokenKind::LeftParen)?;
    }
    let list = parse_list_of(parser, shared)?;
    if parenthesized {
        parser.expect(TokenKind::RightParen)?;
    }
    Ok(list)
}
