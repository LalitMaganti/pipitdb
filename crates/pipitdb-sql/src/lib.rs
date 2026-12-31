//! Plain SQL frontend for pipitdb (`SELECT ... FROM ...`), implementing
//! `pipit_syntax::registry::Frontend` so it composes with PipeSQL and any
//! other frontend at query boundaries (`WITH` CTEs and subqueries).

#![no_std]

extern crate alloc;

#[macro_use]
extern crate pipit_kernel;

mod compile;
mod parse;
#[cfg(test)]
mod tests;

use pipit_syntax::ast::Node;
use pipit_syntax::compile::Compiler;
use pipit_syntax::error::Error;
use pipit_syntax::lexer::TokenKind;
use pipit_syntax::parser::Parser;
use pipit_syntax::registry::Frontend;

/// Plain SQL query frontend (`SELECT ...`, set operations, `ORDER BY`, `LIMIT`).
pub struct Sql;

/// Shared static instance of [`Sql`], passed to `Registry::new(&[&SQL, ...])`.
pub static SQL: Sql = Sql;

impl Frontend for Sql {
    fn starts(&self, parser: &Parser<'_>) -> bool {
        parser.at_word("select")
            || parser.at_word("values")
            || parser.current().kind == TokenKind::LeftParen
    }

    fn parse(&self, parser: &mut Parser<'_>) -> Result<Node, Error> {
        parse::parse_sql(parser)
    }

    fn compile(&self, compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
        compile::compile_sql(compiler, node)
    }
}
