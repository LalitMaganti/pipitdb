//! Built-in functions and extensions for pipitdb, each family gated behind a
//! Cargo feature so minimal builds pay only for what they register.

#![no_std]

mod aggregates;
#[cfg(feature = "dates")]
mod dates;
#[cfg(feature = "math")]
mod math;
#[cfg(feature = "strings")]
mod strings;
mod windows;

pub use aggregates::{AGGREGATE_FUNCTIONS, Avg, BuiltinAggregate, Count, Max, Min, Sum};
#[cfg(feature = "dates")]
pub use dates::DATE_FUNCTIONS;
#[cfg(feature = "math")]
pub use math::MATH_FUNCTIONS;
#[cfg(any(feature = "regex", feature = "regex-full"))]
pub use strings::REGEX_FUNCTIONS;
#[cfg(feature = "strings")]
pub use strings::STRING_FUNCTIONS;
pub use windows::{BuiltinWindow, DenseRank, Lag, Lead, Rank, RowNumber, WINDOW_FUNCTIONS};
