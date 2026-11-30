//! Where pipitdb reads files from, as `ByteSource`s, and how they read
//! ahead. The kernel holds only the interface its readers call; strategies
//! and sources live here. Without features this is `no_std`; sources that
//! need the operating system, such as `file`'s, use `std`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "file")]
extern crate std;

#[cfg(feature = "file")]
pub mod file;
pub mod read_ahead;
