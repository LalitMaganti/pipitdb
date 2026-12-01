//! Type erasure: a `Dyn*` holds a value of any type, and a table of
//! functions made for that type. The tables are `#[repr(C)]` structs of
//! plain function pointers, called with one indirect jump, so code in other
//! languages can implement them.
//!
//! HARD RULE: only this file calls a table's functions, makes the pointers
//! they take, or pairs a value with a table. Everything else fills tables
//! with safe functions and calls the safe methods `tables!` makes. Don't
//! break this: a table called with another type's value is undefined
//! behaviour, and keeping every such call here is what lets the rest of the
//! kernel go without unsafe.

#![allow(unsafe_code)]

use core::marker::PhantomData;
use core::ops::Deref;
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::column::ColumnView;
use crate::containers::{Box, ErasedBox};
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;

/// `value` as the `T` it is.
///
/// # Safety
///
/// `value` must point to a live `T`, for `'a`.
pub(crate) unsafe fn value_of<'a, T>(value: NonNull<()>) -> &'a T {
    // SAFETY: upheld by the caller.
    unsafe { value.cast().as_ref() }
}

/// `value` as the `T` it is, to change.
///
/// # Safety
///
/// `value` must point to a live `T`, not otherwise borrowed, for `'a`.
pub(crate) unsafe fn value_mut_of<'a, T>(value: NonNull<()>) -> &'a mut T {
    // SAFETY: upheld by the caller.
    unsafe { value.cast().as_mut() }
}

/// `state` as the `S` it is.
///
/// # Safety
///
/// `state` must point to a live `S`, not otherwise borrowed, for `'a`.
pub(crate) unsafe fn state_of<'a, S>(state: NonNull<u8>) -> &'a mut S {
    // SAFETY: upheld by the caller.
    unsafe { state.cast().as_mut() }
}

/// Writes `value` to `state`.
///
/// # Safety
///
/// `state` must be valid for writes of an `S`.
pub(crate) unsafe fn write_state<S>(state: NonNull<u8>, value: S) {
    // SAFETY: upheld by the caller.
    unsafe { state.cast().write(value) }
}

/// Drops the `S` at `state`.
///
/// # Safety
///
/// `state` must point to a live `S`, which isn't used again.
pub(crate) unsafe fn drop_state<S>(state: NonNull<u8>) {
    // SAFETY: upheld by the caller.
    unsafe { state.cast::<S>().drop_in_place() }
}

/// Stands in for the type of a value whose table is erased: never made.
pub enum Opaque {}

/// A table's value, lent to one of its functions for `'v`. Only this file
/// makes one, from the value its table was made for.
#[repr(transparent)]
pub struct ValueRef<'v, V>(NonNull<V>, PhantomData<&'v V>);

impl<V> Deref for ValueRef<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        // SAFETY: made from a live `V`, which `'v` borrows.
        unsafe { self.0.as_ref() }
    }
}

/// A table made for values of type `T`.
///
/// # Safety
///
/// `Raw` must be the same `#[repr(C)]` table for `Opaque`, whose functions
/// take the value only through a `ValueRef`.
pub unsafe trait TableOf<T> {
    type Raw: 'static;
}

/// A value of a type only its table knows, owned in memory from an `Env`,
/// and that table, whose functions it's passed to.
pub struct Erased<'a, Raw: 'static> {
    value: ErasedBox,
    table: &'a Raw,
}

impl<'a, Raw: 'static> Erased<'a, Raw> {
    pub fn new<T: 'a, Of: TableOf<T, Raw = Raw>>(
        env: &Env,
        value: T,
        table: &'a Of,
    ) -> Result<Erased<'a, Raw>, AllocError> {
        let value = Box::new(env, value)?.erase();
        // SAFETY: as `TableOf` promises, the same table for `Opaque`.
        let table = unsafe { NonNull::from(table).cast::<Raw>().as_ref() };
        Ok(Erased { value, table })
    }

    /// The value, to pass to its table's functions.
    fn value(&self) -> ValueRef<'_, Opaque> {
        ValueRef(self.value.as_ptr().cast(), PhantomData)
    }
}

/// Declares tables of functions over a value of any type `V`, each a
/// `#[repr(C)]` struct generic over it: code that knows `V` fills one with
/// safe functions, and an `Erased` holding a `V` calls them through the same
/// table for `Opaque`, which is what C sees.
macro_rules! tables {
    ($(
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                $field:ident: fn(value: ValueRef<V> $(, $arg:ident: $ty:ty)* $(,)?) -> $ret:ty,
            )*
        }
    )*) => {$(
        $(#[$meta])*
        #[repr(C)]
        $vis struct $name<V> {
            $( $(#[$field_meta])* pub $field: for<'v> fn(ValueRef<'v, V> $(, $ty)*) -> $ret, )*
        }

        // SAFETY: the same struct, for `Opaque`.
        unsafe impl<V> TableOf<V> for $name<V> {
            type Raw = $name<Opaque>;
        }

        impl Erased<'_, $name<Opaque>> {
            $(
                $(#[$field_meta])*
                #[inline]
                pub fn $field(&self $(, $arg: $ty)*) -> $ret {
                    (self.table.$field)(self.value() $(, $arg)*)
                }
            )*
        }
    )*};
}

tables! {
    /// A `Function` type's functions.
    pub struct FunctionTable {
        run: fn(
            value: ValueRef<V>,
            context: &mut Context,
            arguments: &[&ColumnView],
        ) -> Result<ColumnView, Error>,
    }
}

#[cfg(test)]
mod tests {
    use alloc::rc::Rc;
    use alloc::vec::Vec;

    use super::*;

    tables! {
        struct SumTable {
            sum: fn(value: ValueRef<V>, more: u64) -> u64,
        }
    }

    #[test]
    fn calls_its_value_through_its_table_and_drops_it() {
        let live = Rc::new(());
        let table: SumTable<(Vec<u64>, Rc<()>)> =
            SumTable { sum: |value, more| (*value).0.iter().sum::<u64>() + more };
        let erased =
            Erased::new(Env::current(), (alloc::vec![1, 2, 3], live.clone()), &table).unwrap();
        assert_eq!(erased.sum(4), 10);
        drop(erased);
        assert_eq!(Rc::strong_count(&live), 1);
    }
}
