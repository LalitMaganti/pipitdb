//! PipeSQL: query text, parsed into an `Ast`.

#![no_std]

extern crate alloc;

#[macro_use]
extern crate pipit_kernel;

pub use pipit_syntax::aggregate;
pub use pipit_syntax::ast;
pub use pipit_syntax::choices;
pub use pipit_syntax::compile;
#[cfg(feature = "diagnostics")]
pub use pipit_syntax::diagnostics;
pub use pipit_syntax::error;
pub use pipit_syntax::expression;
pub use pipit_syntax::keywords;
pub use pipit_syntax::lexer;
pub use pipit_syntax::parser;
pub use pipit_syntax::registry;
pub use pipit_syntax::subquery;

#[cfg(test)]
mod compile_tests;
pub mod frontend;
#[cfg(test)]
mod join_tests;
pub mod stages;

pub use frontend::{Item, PipeSql, Point, Rule, Shared};
