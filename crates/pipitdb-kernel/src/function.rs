//! TODO(#1087)

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::context::Context;
use crate::env::Env;
use crate::erase::{Erased, FunctionTable, Opaque};
use crate::error::Error;
pub use crate::expression::validity_of;

pub trait Function {
    /// TODO(#1087)
    fn run(&self, context: &mut Context, arguments: &[&ColumnView]) -> Result<ColumnView, Error>;
}

/// TODO(#1087)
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
        context: &mut Context,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error> {
        self.0.run(context, arguments)
    }
}
