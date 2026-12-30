//! Shared query syntax primitives for pipitdb: lexing, expressions, AST,
//! registry, aggregates, and compiler.

#![no_std]

extern crate alloc;

#[macro_use]
extern crate pipit_kernel;

pub(crate) mod aggregate;
pub mod ast;
pub(crate) mod choices;
pub mod compile;
#[cfg(feature = "diagnostics")]
pub mod diagnostics;
pub mod error;
pub mod expression;
pub(crate) mod keywords;
pub mod lexer;
pub mod parser;
pub mod registry;
pub(crate) mod subquery;
pub(crate) mod window;
