//! PipeSQL frontend: `Rule`, `PipeSql`, and `|>` stage parsing and compilation.
//!
//! `PipeSql` implements `pipit_syntax::registry::Frontend` so it composes with
//! any other query frontend in a `Registry` at query/subquery/`WITH` boundaries.

use pipit_kernel::settings::build_setting;
use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::{Error, ErrorCode};
use pipit_syntax::keywords::{KeywordTable, same_word};
use pipit_syntax::lexer::TokenKind;
use pipit_syntax::parser::Parser;
use pipit_syntax::registry::Frontend;

/// How many stage keywords a `PipeSql` frontend has room for. Set at build
/// time with `PIPIT_STAGE_SLOTS`.
pub const STAGE_SLOTS: usize = build_setting(option_env!("PIPIT_STAGE_SLOTS"), 32);

/// Where a PipeSQL stage can go: first in a query, or after `|>`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Point {
    /// First in a query, as `FROM`.
    Source,
    /// After `|>`.
    Stage,
}

/// A PipeSQL stage rule: its keyword, where it can appear, and its parse and
/// compile functions.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// The word a stage starts with, matched ignoring ASCII case.
    pub keyword: &'static str,
    /// Where the stage can go.
    pub point: Point,
    /// Parses what comes after the keyword, returning the stage's payload node.
    pub parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
    /// Adds the stage, whose payload node is passed, to the plan being compiled.
    pub compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
}

impl Rule {
    /// A source rule that starts a query (such as `FROM`).
    pub const fn source(
        keyword: &'static str,
        parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
        compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
    ) -> Rule {
        Rule { keyword, point: Point::Source, parse, compile }
    }

    /// A pipe stage rule that follows `|>`.
    pub const fn stage(
        keyword: &'static str,
        parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
        compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
    ) -> Rule {
        Rule { keyword, point: Point::Stage, parse, compile }
    }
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
        let payload = (rule.parse)(parser)?;
        let first_child = parser.write(&[payload]);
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
            (self.rule(stage.custom_kind()).compile)(compiler, compiler.child(stage, 0))?;
        }
        Ok(())
    }
}
