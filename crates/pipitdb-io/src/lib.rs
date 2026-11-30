//! Where pipitdb reads files from, as `ByteSource`s, and how they read
//! ahead. The kernel holds only the interface its readers call; strategies
//! and sources live here. Without features this is `no_std`; sources that
//! need the operating system, `file`'s and `http`'s, use `std`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "pending")]
extern crate alloc;
#[cfg(any(feature = "file", feature = "http"))]
extern crate std;

#[cfg(feature = "file")]
pub mod file;
#[cfg(feature = "http")]
pub mod http;
#[cfg(feature = "pending")]
pub mod pending;
pub mod read_ahead;
