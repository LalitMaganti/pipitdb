#![no_std]

extern crate alloc;
#[cfg(test)]
extern crate std;

#[macro_use]
pub mod check;

pub(crate) mod aggregate;
mod aggregate_builtin;
mod algorithms;
pub(crate) mod allocator;
pub(crate) mod buffer;
pub mod bytes;
#[cfg(feature = "cast")]
pub(crate) mod cast;
pub mod column;
pub(crate) mod condition;
pub(crate) mod constraints;
pub mod containers;
pub mod context;
mod cte;
pub mod env;
mod erase;
pub(crate) mod error;
pub(crate) mod estimate;
pub(crate) mod expression;
pub(crate) mod filter;
pub mod function;
mod group_table;
pub(crate) mod join;
pub(crate) mod join_planner;
pub(crate) mod like;
pub(crate) mod limit;
pub(crate) mod lower;
pub(crate) mod names;
pub(crate) mod ops;
pub(crate) mod optimize;
pub(crate) mod output_properties;
pub(crate) mod pipeline;
pub(crate) mod plan;
pub(crate) mod predicate;
pub mod query;
pub mod row_batch;
mod row_store;
pub(crate) mod scalar;
pub mod scannable;
pub(crate) mod selection;
pub mod session;
pub(crate) mod settings;
mod simd;
pub(crate) mod sort;
pub(crate) mod statement;
pub(crate) mod step;
pub(crate) mod string_pool;
pub(crate) mod table;
pub(crate) mod top_k;
pub(crate) mod union;
pub(crate) mod window;
pub(crate) mod window_builtin;

pub use error::{Error, TypeError};
