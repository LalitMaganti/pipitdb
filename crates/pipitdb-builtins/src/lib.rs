//! Built-in functions and extensions for pipitdb, each family gated behind a
//! Cargo feature so minimal builds pay only for what they register.

#![no_std]

#[cfg(feature = "dates")]
pub mod dates;
#[cfg(feature = "math")]
pub mod math;
#[cfg(feature = "strings")]
pub mod strings;

#[cfg(feature = "dates")]
pub use dates::DATE_FUNCTIONS;
#[cfg(feature = "math")]
pub use math::MATH_FUNCTIONS;
#[cfg(any(feature = "regex", feature = "regex-full"))]
pub use strings::REGEX_FUNCTIONS;
#[cfg(feature = "strings")]
pub use strings::STRING_FUNCTIONS;
