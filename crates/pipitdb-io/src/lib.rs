//! Where pipitdb reads files from, as `ByteSource`s, and how they read
//! ahead. The kernel holds only the interface its readers call; strategies
//! and sources live here.

#![no_std]
#![forbid(unsafe_code)]

pub mod read_ahead;
