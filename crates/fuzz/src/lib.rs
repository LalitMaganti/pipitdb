//! Fuzzes pipitdb: random tables and queries, checked against DuckDB and
//! against pipitdb itself. See the README.

#![cfg(not(target_family = "wasm"))]
// A tool for finding bugs, never shipped: its casts are of small numbers,
// it fails loudly on what it can't do, and expressions read best with short
// names.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::match_same_arms,
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

pub mod case;
pub mod cli;
pub mod data;
pub mod duck;
pub mod generate;
pub mod pipit;
pub mod query;
pub mod rng;
pub mod shrink;
pub mod value;
