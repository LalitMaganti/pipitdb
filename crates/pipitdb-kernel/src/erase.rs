//! Type erasure: a `Dyn*` holds a value of any type, and a table of
//! functions made for that type. The tables are `#[repr(C)]` structs of
//! plain function pointers, called with one indirect jump, so code in other
//! languages can implement them.
//!
//! HARD RULE: only this module, `erase` and the files under it, calls a
//! table's functions, makes the pointers they take, or pairs a value with a
//! table, or a state with the step that made it. Everything else fills
//! tables with safe functions and calls the safe methods made here. Don't
//! break this: a table called with another type's value is undefined
//! behaviour, and keeping every such call here is what lets the rest of the
//! kernel go without unsafe.

#![allow(unsafe_code)]

mod run;

pub(crate) use run::{RunCalls, RunStates};

use core::alloc::Layout;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use crate::allocator::AllocError;
use crate::buffer::BUFFER_ALIGNMENT_BYTES;
use crate::column::ColumnView;
use crate::containers::{Array, Box, ErasedBox};
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::step::{Name, Progress};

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

impl<V> Clone for ValueRef<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for ValueRef<'_, V> {}

impl<'v, V> ValueRef<'v, V> {
    /// The value, for all of `'v`.
    pub fn get(this: ValueRef<'v, V>) -> &'v V {
        // SAFETY: made from a live `V`, which `'v` borrows.
        unsafe { this.0.as_ref() }
    }
}

impl<V> Deref for ValueRef<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        // SAFETY: as in `get`.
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
    type Raw;
}

/// A value of a type only its table knows, owned in memory from an `Env`,
/// and that table, whose functions it's passed to.
pub struct Erased<'a, Raw: 'a> {
    value: ErasedBox,
    table: &'a Raw,
}

impl<'a, Raw: 'a> Erased<'a, Raw> {
    pub fn with_table<T: 'a, Of: TableOf<T, Raw = Raw>>(
        env: &Env,
        value: T,
        table: &'a Of,
    ) -> Result<Erased<'a, Raw>, AllocError> {
        Ok(Erased::from_box(Box::new(env, value)?, table))
    }

    /// As `with_table`, of a value already boxed.
    pub fn from_box<T: 'a, Of: TableOf<T, Raw = Raw>>(
        value: Box<T>,
        table: &'a Of,
    ) -> Erased<'a, Raw> {
        // SAFETY: `table` is made for `T`.
        unsafe { Erased::from_raw(value, Erased::raw_table(table)) }
    }

    /// `table`, made for a `T`, as C sees it.
    pub(crate) const fn raw_table<T, Of: TableOf<T, Raw = Raw>>(table: &'a Of) -> &'a Raw {
        // SAFETY: as `TableOf` promises, the same table for `Opaque`.
        unsafe { NonNull::from_ref(table).cast::<Raw>().as_ref() }
    }

    /// `value` with `table`.
    ///
    /// # Safety
    ///
    /// `table` must be made for a `T`, as `raw_table` gives it.
    pub(crate) unsafe fn from_raw<T: 'a>(value: Box<T>, table: &'a Raw) -> Erased<'a, Raw> {
        Erased { value: value.erase(), table }
    }

    /// The value, to pass to its table's functions.
    fn value(&self) -> ValueRef<'_, Opaque> {
        ValueRef(self.value.as_ptr().cast(), PhantomData)
    }

    /// Where the value is, which no two live values share.
    pub(crate) fn value_ptr(&self) -> NonNull<()> {
        self.value.as_ptr()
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

// Steps: a step's tables also make, lend and drop its state.

/// A step's state, lent to one of its table's functions for `'v`. Only this
/// file makes one, from the state its step made.
#[repr(transparent)]
pub struct StateRef<'v, S>(NonNull<S>, PhantomData<&'v mut S>);

impl<S> Deref for StateRef<'_, S> {
    type Target = S;

    fn deref(&self) -> &S {
        // SAFETY: made from a live `S`, which `'v` borrows alone.
        unsafe { self.0.as_ref() }
    }
}

impl<S> DerefMut for StateRef<'_, S> {
    fn deref_mut(&mut self) -> &mut S {
        // SAFETY: as in `deref`.
        unsafe { self.0.as_mut() }
    }
}

/// Where a step's new state goes, lent to its table's `new_state`, which
/// must write it. Only this file makes one.
#[repr(transparent)]
pub struct Place<'v, S>(NonNull<S>, PhantomData<&'v mut S>);

/// That a `Place` was written: `'v` is the `Place`'s, and no other's.
pub struct Written<'v>(PhantomData<fn(&'v ()) -> &'v ()>);

impl<'v, S> Place<'v, S> {
    pub fn write(self, state: S) -> Written<'v> {
        // SAFETY: the place has room for an `S`, aligned for it, which is
        // written once.
        unsafe { self.0.write(state) };
        Written(PhantomData)
    }
}

/// A step's state's layout, and how to drop one.
#[repr(C)]
pub struct StateInfo<S> {
    layout: Layout,
    drop: unsafe fn(NonNull<u8>),
    _state: PhantomData<fn() -> S>,
}

impl<S> StateInfo<S> {
    pub const fn new() -> StateInfo<S> {
        const { assert!(align_of::<S>() <= BUFFER_ALIGNMENT_BYTES) };
        StateInfo { layout: Layout::new::<S>(), drop: drop_state::<S>, _state: PhantomData }
    }
}

/// Makes a step's state, unless it fails.
pub type NewState<V, S> =
    for<'v> fn(ValueRef<'v, V>, &mut Context, Place<'v, S>) -> Result<Written<'v>, Error>;

// The functions steps' tables hold, as `Source` and the rest describe.
pub type SourceNext<'a, V, S> = for<'v> fn(
    ValueRef<'a, V>,
    &mut Context,
    StateRef<'v, S>,
    &mut RowBatch<'a>,
) -> Result<bool, Error>;
pub type TransformProcess<V, S> =
    for<'v> fn(ValueRef<'v, V>, &mut Context, StateRef<'v, S>, &mut RowBatch) -> Result<(), Error>;
pub type OperatorExecute<V, S> = for<'v> fn(
    ValueRef<'v, V>,
    &mut Context,
    StateRef<'v, S>,
    &RowBatch,
    &mut RowBatch,
) -> Result<Progress, Error>;
pub type OperatorFinish<V, S> = for<'v> fn(
    ValueRef<'v, V>,
    &mut Context,
    StateRef<'v, S>,
    &mut RowBatch,
) -> Result<Progress, Error>;
pub type SinkConsume<V, L> =
    for<'v> fn(ValueRef<'v, V>, &mut Context, StateRef<'v, L>, &RowBatch) -> Result<(), Error>;
pub type SinkCombine<V, S, L> = for<'v> fn(
    ValueRef<'v, V>,
    &mut Context,
    StateRef<'v, S>,
    StateRef<'v, L>,
) -> Result<(), Error>;
pub type SinkFinalize<V, S> =
    for<'v> fn(ValueRef<'v, V>, &mut Context, StateRef<'v, S>) -> Result<(), Error>;

/// A `Source` type's table, whose batches may view the source, for `'a`.
#[repr(C)]
pub struct SourceTable<'a, V, S> {
    pub name: Name,
    pub state: StateInfo<S>,
    pub new_state: NewState<V, S>,
    pub next: SourceNext<'a, V, S>,
}

/// A `Transform` type's table.
#[repr(C)]
pub struct TransformTable<V, S> {
    pub name: Name,
    pub state: StateInfo<S>,
    pub new_state: NewState<V, S>,
    pub process: TransformProcess<V, S>,
}

/// An `Operator` type's table.
#[repr(C)]
pub struct OperatorTable<V, S> {
    pub name: Name,
    pub state: StateInfo<S>,
    pub new_state: NewState<V, S>,
    pub execute: OperatorExecute<V, S>,
    pub finish: OperatorFinish<V, S>,
}

/// A `Sink` type's table: its shared state, `S`, and each run's, `L`.
#[repr(C)]
pub struct SinkTable<V, S, L> {
    pub name: Name,
    pub state: StateInfo<S>,
    pub new_state: NewState<V, S>,
    pub local: StateInfo<L>,
    pub new_local: NewState<V, L>,
    pub consume: SinkConsume<V, L>,
    pub combine: SinkCombine<V, S, L>,
    pub finalize: SinkFinalize<V, S>,
}

// SAFETY: each is the same struct, for `Opaque`.
// Its batches' lifetime too, which `next` gives back, so a `DynSource`
// can be lent for less than it lives, as a borrow can.
unsafe impl<V, S> TableOf<V> for SourceTable<'_, V, S> {
    type Raw = SourceTable<'static, Opaque, Opaque>;
}
// SAFETY: as above.
unsafe impl<V, S> TableOf<V> for TransformTable<V, S> {
    type Raw = TransformTable<Opaque, Opaque>;
}
// SAFETY: as above.
unsafe impl<V, S> TableOf<V> for OperatorTable<V, S> {
    type Raw = OperatorTable<Opaque, Opaque>;
}
// SAFETY: as above.
unsafe impl<V, S, L> TableOf<V> for SinkTable<V, S, L> {
    type Raw = SinkTable<Opaque, Opaque, Opaque>;
}

/// What every step's table has: its name, and its state's.
pub trait StepTable {
    fn name(&self) -> Name;
    fn state(&self) -> (&StateInfo<Opaque>, NewState<Opaque, Opaque>);
}

macro_rules! step_tables {
    ($($table:ty),*) => {$(
        impl StepTable for $table {
            fn name(&self) -> Name {
                self.name
            }

            fn state(&self) -> (&StateInfo<Opaque>, NewState<Opaque, Opaque>) {
                (&self.state, self.new_state)
            }
        }
    )*};
}

step_tables!(
    SourceTable<'static, Opaque, Opaque>,
    TransformTable<Opaque, Opaque>,
    OperatorTable<Opaque, Opaque>,
    SinkTable<Opaque, Opaque, Opaque>
);

impl<Raw: StepTable> Erased<'_, Raw> {
    #[cfg(any(test, feature = "explain"))]
    pub(crate) fn name(&self) -> Name {
        self.table.name()
    }

    pub(crate) fn state_layout(&self) -> Layout {
        self.table.state().0.layout
    }

    /// Makes this step's state at `at`, unless it fails.
    ///
    /// # Safety
    ///
    /// `at` must be valid for writes of the state's layout.
    pub(crate) unsafe fn new_state_at(
        &self,
        context: &mut Context,
        at: NonNull<u8>,
    ) -> Result<(), Error> {
        let new_state = self.table.state().1;
        new_state(self.value(), context, Place(at.cast(), PhantomData)).map(|_| ())
    }

    /// Drops this step's state at `at`.
    ///
    /// # Safety
    ///
    /// `at` must hold a state `new_state_at` made, which isn't used again.
    pub(crate) unsafe fn drop_state_at(&self, at: NonNull<u8>) {
        // SAFETY: upheld by the caller.
        unsafe { (self.table.state().0.drop)(at) }
    }
}

impl<'a> Erased<'a, SourceTable<'static, Opaque, Opaque>> {
    /// As `Source::next`.
    ///
    /// # Safety
    ///
    /// `state` must hold a state `new_state_at` made, not otherwise borrowed.
    pub(crate) unsafe fn next(
        &'a self,
        context: &mut Context,
        state: NonNull<u8>,
        batch: &mut RowBatch<'a>,
    ) -> Result<bool, Error> {
        let state = StateRef(state.cast(), PhantomData);
        let source = ValueRef(self.value.as_ptr().cast(), PhantomData);
        // SAFETY: as when the source's type was erased: its batches view it
        // for as long as it lives, which `'a` doesn't outlast.
        let batch = unsafe { NonNull::from(batch).cast::<RowBatch<'static>>().as_mut() };
        (self.table.next)(source, context, state, batch)
    }
}

impl Erased<'_, TransformTable<Opaque, Opaque>> {
    /// As `Transform::process`.
    ///
    /// # Safety
    ///
    /// As for `next`.
    pub(crate) unsafe fn process(
        &self,
        context: &mut Context,
        state: NonNull<u8>,
        batch: &mut RowBatch,
    ) -> Result<(), Error> {
        (self.table.process)(self.value(), context, StateRef(state.cast(), PhantomData), batch)
    }
}

impl Erased<'_, OperatorTable<Opaque, Opaque>> {
    /// As `Operator::execute`.
    ///
    /// # Safety
    ///
    /// As for `next`.
    pub(crate) unsafe fn execute(
        &self,
        context: &mut Context,
        state: NonNull<u8>,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        let state = StateRef(state.cast(), PhantomData);
        (self.table.execute)(self.value(), context, state, input, output)
    }

    /// As `Operator::finish`.
    ///
    /// # Safety
    ///
    /// As for `next`.
    pub(crate) unsafe fn finish(
        &self,
        context: &mut Context,
        state: NonNull<u8>,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        (self.table.finish)(self.value(), context, StateRef(state.cast(), PhantomData), output)
    }
}

impl Erased<'_, SinkTable<Opaque, Opaque, Opaque>> {
    /// A new local state, for a run of its pipeline.
    pub(crate) fn new_local(&self, context: &mut Context) -> Result<OwnedState, Error> {
        let table = self.table;
        OwnedState::new(context, self.value(), &table.local, table.new_local)
    }

    /// Its new shared state.
    pub(crate) fn new_shared(&self, context: &mut Context) -> Result<OwnedState, Error> {
        let (info, new) = self.table.state();
        OwnedState::new(context, self.value(), info, new)
    }

    /// As `Sink::consume`.
    ///
    /// # Safety
    ///
    /// `local` must be one of this sink's local states, from `new_local`.
    pub(crate) unsafe fn consume(
        &self,
        context: &mut Context,
        local: &OwnedState,
        input: &RowBatch,
    ) -> Result<(), Error> {
        (self.table.consume)(self.value(), context, local.lend(), input)
    }

    /// As `Sink::combine`.
    ///
    /// # Safety
    ///
    /// `state` and `local` must be this sink's, from `new_shared` and
    /// `new_local`.
    pub(crate) unsafe fn combine(
        &self,
        context: &mut Context,
        state: &OwnedState,
        local: &OwnedState,
    ) -> Result<(), Error> {
        (self.table.combine)(self.value(), context, state.lend(), local.lend())
    }

    /// As `Sink::finalize`.
    ///
    /// # Safety
    ///
    /// `state` must be this sink's, from `new_shared`.
    pub(crate) unsafe fn finalize(
        &self,
        context: &mut Context,
        state: &OwnedState,
    ) -> Result<(), Error> {
        (self.table.finalize)(self.value(), context, state.lend())
    }
}

/// A step's state outside a run's memory, such as a sink's, in memory of its
/// own from an `Env`: dropped with it.
pub(crate) struct OwnedState {
    /// Where the state is, in `_memory`.
    state: NonNull<u8>,
    /// Drops it.
    drop: unsafe fn(NonNull<u8>),
    /// Holds it.
    _memory: Array<u8>,
}

impl OwnedState {
    /// A state of `info`'s, which `new` makes for `step`.
    #[inline(never)]
    fn new(
        context: &mut Context,
        step: ValueRef<'_, Opaque>,
        info: &StateInfo<Opaque>,
        new: NewState<Opaque, Opaque>,
    ) -> Result<OwnedState, Error> {
        // SAFETY: `new` writes the state, and nothing reads the rest.
        let memory = unsafe { Array::<u8>::uninit(context.env(), info.layout.size().max(1))? };
        let state = memory.as_non_null();
        // The step's own table's, which writes a state of `info`'s layout.
        new(step, context, Place(state.cast(), PhantomData))?;
        Ok(OwnedState { state, drop: info.drop, _memory: memory })
    }

    /// Where the state is.
    pub(crate) fn as_ptr(&self) -> NonNull<u8> {
        self.state
    }

    /// The state, for its step's table, which callers make sure is the one
    /// that made it.
    fn lend(&self) -> StateRef<'_, Opaque> {
        StateRef(self.state.cast(), PhantomData)
    }
}

impl Drop for OwnedState {
    fn drop(&mut self) {
        // SAFETY: `new` made the state, which is dropped once.
        unsafe { (self.drop)(self.state) }
    }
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
            Erased::with_table(Env::current(), (alloc::vec![1, 2, 3], live.clone()), &table)
                .unwrap();
        assert_eq!(erased.sum(4), 10);
        drop(erased);
        assert_eq!(Rc::strong_count(&live), 1);
    }
}
