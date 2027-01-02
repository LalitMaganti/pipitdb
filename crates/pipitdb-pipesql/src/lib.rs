//! PipeSQL: query text, parsed into an `Ast`.

#![no_std]

extern crate alloc;

#[macro_use]
extern crate pipit_kernel;

#[cfg(test)]
mod compile_tests;
mod frontend;
#[cfg(test)]
mod join_tests;
pub mod stages;
#[cfg(test)]
mod window_tests;

pub use frontend::{PipeSql, Point, Rule};
