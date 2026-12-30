//! TODO(#1087)

use pipit_kernel::settings::build_setting;
use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::{Error, ErrorCode};
use pipit_syntax::keywords::{KeywordTable, same_word};
use pipit_syntax::lexer::TokenKind;
use pipit_syntax::parser::Parser;
use pipit_syntax::registry::Frontend;

/// TODO(#1087)
pub const STAGE_SLOTS: usize = build_setting(option_env!("PIPIT_STAGE_SLOTS"), 32);

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Point {
    /// TODO(#1087)
    Source,
    /// TODO(#1087)
    Stage,
}

/// TODO(#1087)
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// TODO(#1087)
    pub keyword: &'static str,
    /// TODO(#1087)
    pub point: Point,
    /// TODO(#1087)
    pub parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
    /// TODO(#1087)
    pub compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
}

impl Rule {
    /// TODO(#1087)
    pub const fn source(
        keyword: &'static str,
        parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
        compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
    ) -> Rule {
        Rule { keyword, point: Point::Source, parse, compile }
    }

    /// TODO(#1087)
    pub const fn stage(
        keyword: &'static str,
        parse: fn(&mut Parser<'_>) -> Result<Node, Error>,
        compile: fn(&mut Compiler<'_, '_>, Node) -> Result<(), Error>,
    ) -> Rule {
        Rule { keyword, point: Point::Stage, parse, compile }
    }
}

/// TODO(#1087)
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

    /// TODO(#1087)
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
