#![no_std]

extern crate alloc;
#[cfg(test)]
extern crate std;

#[macro_use]
pub mod check;

pub(crate) mod aggregate;
mod algorithms;
pub(crate) mod allocator;
pub(crate) mod buffer;
pub(crate) mod bytes;
#[cfg(feature = "cast")]
pub(crate) mod cast;
pub(crate) mod column;
pub(crate) mod condition;
pub(crate) mod constraints;
pub mod containers;
pub(crate) mod context;
mod cte;
pub(crate) mod env;
mod erase;
pub(crate) mod error;
pub(crate) mod estimate;
pub(crate) mod expression;
pub(crate) mod filter;
pub mod function;
mod group_table;
#[path = "table.rs"]
pub(crate) mod in_memory_table;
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
pub(crate) mod row_batch;
mod row_store;
pub(crate) mod scalar;
pub(crate) mod scannable;
pub(crate) mod selection;
pub(crate) mod session;
pub(crate) mod settings;
mod simd;
pub(crate) mod sort;
pub(crate) mod statement;
pub(crate) mod step;
pub(crate) mod string_pool;
pub(crate) mod top_k;
pub(crate) mod union;
pub(crate) mod values;
pub(crate) mod window;

pub use error::{Error, TypeError};

/// Memory budgets, allocators, and shared buffers.
pub mod memory {
    pub use crate::allocator::{AllocError, Allocator, Heap, ScopedAllocator};
    pub use crate::buffer::{Buffer, Primitive, Unwritten};
    pub use crate::env::{Env, Memory, OwnedEnv};
}

/// Decoding with each target's vector instructions, for tables' readers.
pub mod decode {
    pub use crate::simd::{spread, unpack};
}

/// Sans-I/O byte range requests and synchronous driving.
pub mod io {
    pub use crate::bytes::{ByteRange, NeedBytes, ReadStep, drive};
}

/// Columnar batches, column views, selections, and evaluation context.
pub mod batch {
    pub use crate::column::{
        ColumnView, DataType, Form, Forms, PlainStrings, Strings, StringsBuilder, Values,
    };
    pub use crate::context::EvalContext;
    pub use crate::row_batch::{BATCH_ROWS_MAX, Kept, RowBatch, Selection};
}

/// Table, catalog, and predicate-pushdown interfaces.
pub mod table {
    pub use crate::column::Bounds;
    pub use crate::condition::{Bound, CONDITIONS_MAX, Condition, Dynamic, float_key, string_key};
    pub use crate::context::ScanContext;
    pub use crate::in_memory_table::Table;
    pub use crate::scannable::{Catalog, DynScannable, Key, Scannable, Summary, Unreadable};
}
