//! `Function`: a function expressions call, which any crate can add. A
//! frontend binds one to a statement, with what it needs computed once, such
//! as a compiled pattern, and fixes the types it takes and gives.

use core::marker::PhantomData;

pub use crate::aggregate::{Aggregate, AggregateInfo, DynAggregate, SummaryValue};
use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::context::EvalContext;
use crate::env::Env;
use crate::erase::{Erased, FunctionTable, Opaque};
use crate::error::Error;
pub use crate::expression::validity_of;
use crate::selection::Selection;
pub use crate::window::{
    DynWindowFunction, GatheredRow, WindowArgs, WindowFunction, WindowInfo, WindowPartitions,
};

pub trait Function {
    /// Computes it for the rows `selection` keeps of a batch from its
    /// arguments' columns, of the types it was bound with, returning a column
    /// of the same row count. Unselected rows may hold any value and should
    /// not cause data errors.
    fn run(
        &self,
        context: &mut EvalContext,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error>;
}

/// A `Function` of any type, owned in memory from an `Env`, and its type's
/// functions.
pub struct DynFunction(Erased<'static, FunctionTable<Opaque>>);

/// Holds `T`'s table.
struct Functions<T>(PhantomData<T>);

impl<T: Function> Functions<T> {
    const TABLE: FunctionTable<T> = FunctionTable {
        run: |function, context, selection, arguments| function.run(context, selection, arguments),
    };
}

impl DynFunction {
    pub fn new<T: Function + 'static>(env: &Env, function: T) -> Result<DynFunction, AllocError> {
        Ok(DynFunction(Erased::with_table(env, function, &Functions::<T>::TABLE)?))
    }

    pub fn run(
        &self,
        context: &mut EvalContext,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error> {
        self.0.run(context, selection, arguments)
    }
}
