//! `Function`: a function expressions call, which any crate can add. A
//! frontend binds one to a statement, with what it needs computed once, such
//! as a compiled pattern, and fixes the types it takes and gives.

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::context::EvalContext;
use crate::env::Env;
use crate::erase::{Erased, FunctionTable, Opaque};
use crate::error::Error;
pub use crate::expression::validity_of;
pub use crate::ops::{DynAggregate, DynWindowFunction, aggregates, windows};

pub trait Function {
    /// Computes it at every row of a batch from its arguments' columns, of
    /// the types it was bound with: null where any argument is, and only
    /// there, as most of SQLite's functions are. It runs for rows the batch
    /// doesn't keep, so it fails only for memory.
    fn run(
        &self,
        context: &mut EvalContext,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error>;
}

/// A `Function` of any type, owned in memory from an `Env`, and its type's
/// functions.
pub struct DynFunction(Erased<'static, FunctionTable<Opaque>>);

/// Holds `T`'s table.
struct Functions<T>(PhantomData<T>);

impl<T: Function> Functions<T> {
    const TABLE: FunctionTable<T> =
        FunctionTable { run: |function, context, arguments| function.run(context, arguments) };
}

impl DynFunction {
    pub fn new<T: Function + 'static>(env: &Env, function: T) -> Result<DynFunction, AllocError> {
        Ok(DynFunction(Erased::with_table(env, function, &Functions::<T>::TABLE)?))
    }

    pub fn run(
        &self,
        context: &mut EvalContext,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error> {
        self.0.run(context, arguments)
    }
}
