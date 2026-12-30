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

pub use plan::OpTable;
pub(crate) use run::{RunCalls, RunStates};
#[cfg(test)]
pub(crate) use sinks::SharedState;
#[cfg(any(test, feature = "explain"))]
pub(crate) use sinks::SinkPipeline;
pub(crate) use sinks::{
    BreakerId, LocalState, RunSinks, is_built, poll_stream, serve, sink_pipeline, store_built,
    unbuilt_publisher, with_built,
};
pub use sinks::{SinkId, Sinks};

use core::alloc::Layout;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use crate::aggregate::{Aggregate, AggregateInfo};
use crate::allocator::AllocError;
use crate::buffer::BUFFER_ALIGNMENT_BYTES;
use crate::column::{ColumnView, DataType, Forms};
use crate::condition::Condition;
use crate::containers::{Box, ErasedBox, SmallVec};
use crate::context::{Context, EvalContext};
use crate::env::Env;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::scannable::{Key, Summary, Unreadable};
use crate::selection::Selection;
use crate::step::{DynSource, DynTransform, Name, Progress};
use crate::window::{WindowArgs, WindowFunction, WindowInfo, WindowPartition};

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

/// A table's value, lent to one of its functions to change, for `'v`. Only
/// this file makes one, from the value its table was made for, borrowed
/// mutably.
#[repr(transparent)]
pub struct ValueMut<'v, V>(NonNull<V>, PhantomData<&'v mut V>);

impl<V> Deref for ValueMut<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        // SAFETY: made from a live `V`, which `'v` borrows alone.
        unsafe { self.0.as_ref() }
    }
}

impl<V> DerefMut for ValueMut<'_, V> {
    fn deref_mut(&mut self) -> &mut V {
        // SAFETY: as in `deref`.
        unsafe { self.0.as_mut() }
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
    pub(crate) fn from_box<T: 'a, Of: TableOf<T, Raw = Raw>>(
        value: Box<T>,
        table: &'a Of,
    ) -> Erased<'a, Raw> {
        // SAFETY: as `TableOf` promises, the same table for `Opaque`.
        let table = unsafe { NonNull::from(table).cast::<Raw>().as_ref() };
        Erased { value: value.erase(), table }
    }

    /// The value, to pass to its table's functions.
    fn value(&self) -> ValueRef<'_, Opaque> {
        ValueRef(self.value.as_ptr().cast(), PhantomData)
    }

    /// The value, to pass to its table's functions that change it.
    fn value_mut(&mut self) -> ValueMut<'_, Opaque> {
        ValueMut(self.value.as_ptr().cast(), PhantomData)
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
            $( $(#[$field_meta])* pub(crate) $field: for<'v> fn(ValueRef<'v, V> $(, $ty)*) -> $ret, )*
        }

        // SAFETY: the same struct, for `Opaque`.
        unsafe impl<V> TableOf<V> for $name<V> {
            type Raw = $name<Opaque>;
        }
    )*};
}

tables! {
    /// A `Function` type's functions.
    pub struct FunctionTable {
        run: fn(
            value: ValueRef<V>,
            context: &mut EvalContext,
            selection: &Selection,
            arguments: &[&ColumnView],
        ) -> Result<ColumnView, Error>,
    }

    /// An `Aggregate` type's functions.
    pub struct AggregateTable {
        info: fn(value: ValueRef<V>) -> AggregateInfo,
        open: fn(value: ValueRef<V>, env: &Env) -> Result<ErasedBox, AllocError>,
        update: fn(
            value: ValueRef<V>,
            context: &mut EvalContext,
            state: &mut ErasedBox,
            group_count: u32,
            groups: Option<&[u32]>,
            selection: &Selection,
            arguments: &[&ColumnView],
        ) -> Result<(), Error>,
        finalize: fn(
            value: ValueRef<V>,
            context: &mut EvalContext,
            state: &mut ErasedBox,
            groups: &[u32],
        ) -> Result<ColumnView, Error>,
    }

    /// A `WindowFunction` type's functions.
    pub struct WindowTable {
        info: fn(value: ValueRef<V>) -> WindowInfo,
        open: fn(value: ValueRef<V>, env: &Env) -> Result<ErasedBox, AllocError>,
        update: fn(
            value: ValueRef<V>,
            context: &mut EvalContext,
            state: &mut ErasedBox,
            selection: &Selection,
            arguments: &[&ColumnView],
            ties: &[u32],
        ) -> Result<(), Error>,
        emit: fn(
            value: ValueRef<V>,
            context: &mut EvalContext,
            state: &mut ErasedBox,
            partition: &mut WindowPartition<'_>,
            args: WindowArgs,
        ) -> Result<ColumnView, Error>,
    }
}

impl Erased<'_, FunctionTable<Opaque>> {
    #[inline]
    pub fn run(
        &self,
        context: &mut EvalContext,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<ColumnView, Error> {
        (self.table.run)(self.value(), context, selection, arguments)
    }
}

impl<T: Aggregate> AggregateTable<T> {
    pub(crate) const fn of() -> AggregateTable<T> {
        AggregateTable {
            info: |function| function.info(),
            open: |function, env| Ok(Box::new(env, function.open(env)?)?.erase()),
            update: |function, context, state, group_count, groups, selection, arguments| {
                // SAFETY: `state` was made by `open` for this `T`.
                let state = unsafe { state.as_ptr().cast::<T::State>().as_mut() };
                function.update(context, state, group_count, groups, selection, arguments)
            },
            finalize: |function, context, state, groups| {
                // SAFETY: `state` was made by `open` for this `T`.
                let state = unsafe { state.as_ptr().cast::<T::State>().as_mut() };
                function.finalize(context, state, groups)
            },
        }
    }
}

impl<T: WindowFunction> WindowTable<T> {
    pub(crate) const fn of() -> WindowTable<T> {
        WindowTable {
            info: |function| function.info(),
            open: |function, env| Ok(Box::new(env, function.open(env)?)?.erase()),
            update: |function, context, state, selection, arguments, ties| {
                // SAFETY: `state` was made by `open` for this `T`.
                let state = unsafe { state.as_ptr().cast::<T::State>().as_mut() };
                function.update(context, state, selection, arguments, ties)
            },
            emit: |function, context, state, partition, args| {
                // SAFETY: `state` was made by `open` for this `T`.
                let state = unsafe { state.as_ptr().cast::<T::State>().as_mut() };
                function.emit(context, state, partition, args)
            },
        }
    }
}

impl Erased<'_, AggregateTable<Opaque>> {
    #[inline]
    pub fn info(&self) -> AggregateInfo {
        (self.table.info)(self.value())
    }

    #[inline]
    pub(crate) fn open(&self, env: &Env) -> Result<ErasedBox, AllocError> {
        (self.table.open)(self.value(), env)
    }

    #[inline]
    pub(crate) fn update(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<(), Error> {
        (self.table.update)(self.value(), context, state, group_count, groups, selection, arguments)
    }

    #[inline]
    pub(crate) fn finalize(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        (self.table.finalize)(self.value(), context, state, groups)
    }
}

impl Erased<'_, WindowTable<Opaque>> {
    #[inline]
    pub fn info(&self) -> WindowInfo {
        (self.table.info)(self.value())
    }

    #[inline]
    pub(crate) fn open(&self, env: &Env) -> Result<ErasedBox, AllocError> {
        (self.table.open)(self.value(), env)
    }

    #[inline]
    pub(crate) fn update(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        selection: &Selection,
        arguments: &[&ColumnView],
        ties: &[u32],
    ) -> Result<(), Error> {
        (self.table.update)(self.value(), context, state, selection, arguments, ties)
    }

    #[inline]
    pub(crate) fn emit(
        &self,
        context: &mut EvalContext,
        state: &mut ErasedBox,
        partition: &mut WindowPartition<'_>,
        args: WindowArgs,
    ) -> Result<ColumnView, Error> {
        (self.table.emit)(self.value(), context, state, partition, args)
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
pub type OperatorStart<V, S> =
    for<'v> fn(ValueRef<'v, V>, &mut Context, StateRef<'v, S>) -> Result<Progress, Error>;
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
pub type SinkServe<V, S> = for<'v> fn(
    ValueRef<'v, V>,
    &mut Context,
    StateRef<'v, S>,
    &mut RowBatch,
) -> Result<bool, Error>;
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
    pub start: OperatorStart<V, S>,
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
    pub serve: SinkServe<V, S>,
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
    #[cfg(any(test, feature = "explain"))]
    fn name(&self) -> Name;
    fn state(&self) -> (&StateInfo<Opaque>, NewState<Opaque, Opaque>);
}

macro_rules! step_tables {
    ($($table:ty),*) => {$(
        impl StepTable for $table {
            #[cfg(any(test, feature = "explain"))]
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
    unsafe fn new_state_at(&self, context: &mut Context, at: NonNull<u8>) -> Result<(), Error> {
        let new_state = self.table.state().1;
        new_state(self.value(), context, Place(at.cast(), PhantomData)).map(|_| ())
    }

    /// Drops this step's state at `at`.
    ///
    /// # Safety
    ///
    /// `at` must hold a state `new_state_at` made, which isn't used again.
    unsafe fn drop_state_at(&self, at: NonNull<u8>) {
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
    unsafe fn next(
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
    unsafe fn process(
        &self,
        context: &mut Context,
        state: NonNull<u8>,
        batch: &mut RowBatch,
    ) -> Result<(), Error> {
        (self.table.process)(self.value(), context, StateRef(state.cast(), PhantomData), batch)
    }
}

impl Erased<'_, OperatorTable<Opaque, Opaque>> {
    /// As `Operator::start`.
    ///
    /// # Safety
    ///
    /// As for `next`.
    unsafe fn start(&self, context: &mut Context, state: NonNull<u8>) -> Result<Progress, Error> {
        (self.table.start)(self.value(), context, StateRef(state.cast(), PhantomData))
    }

    /// As `Operator::execute`.
    ///
    /// # Safety
    ///
    /// As for `next`.
    unsafe fn execute(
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
    unsafe fn finish(
        &self,
        context: &mut Context,
        state: NonNull<u8>,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        (self.table.finish)(self.value(), context, StateRef(state.cast(), PhantomData), output)
    }
}

/// A step's value that reads a value an `Erased` holds, `V`, for `'a`, with
/// what else the step keeps, `X`. Only this file makes one, from a value it
/// holds, so the step's table, made for `V`, finds it.
#[repr(C)]
pub struct Reads<'a, V, X> {
    value: ValueRef<'a, V>,
    extra: X,
}

impl<'a, V, X> Reads<'a, V, X> {
    pub fn value(&self) -> &'a V {
        ValueRef::get(self.value)
    }

    pub fn extra(&self) -> &X {
        &self.extra
    }
}

/// Which of its columns a scan reads, in order, each with the forms it may
/// be written in.
pub type Columns = (SmallVec<(u32, Forms)>, SmallVec<Condition>);

/// Which lazy columns a `Materialize` loads: where they are in batches, and
/// the forms each may be loaded in.
pub type LazyColumns = (SmallVec<u32>, SmallVec<Forms>);

/// `Scannable::unreadable_column` in a `ScannableTable`.
type UnreadableColumn<V> = for<'v> fn(ValueRef<'v, V>, u32) -> Option<(&'v str, Unreadable)>;

/// A `Scannable` type's table: what it holds, and the tables of the steps
/// that read it, which only this file pairs with a `Reads` of it.
#[repr(C)]
pub struct ScannableTable<'a, V> {
    pub column_count: for<'v> fn(ValueRef<'v, V>) -> u32,
    pub column_name: for<'v> fn(ValueRef<'v, V>, u32) -> &'v str,
    pub column_type: for<'v> fn(ValueRef<'v, V>, u32) -> DataType,
    pub column_nullable: for<'v> fn(ValueRef<'v, V>, u32) -> bool,
    pub column_key: for<'v> fn(ValueRef<'v, V>, u32) -> Key,
    pub unreadable_column: UnreadableColumn<V>,
    pub forms: for<'v> fn(ValueRef<'v, V>, u32) -> Forms,
    pub summary: for<'v> fn(ValueRef<'v, V>, Option<u32>) -> Option<Summary>,
    pub sorted_by: SortedBy<V>,
    pub scan: &'a SourceTable<'a, Reads<'a, V, Columns>, Opaque>,
    pub materialize: &'a TransformTable<Reads<'a, V, LazyColumns>, Opaque>,
}

/// The orders a scannable's rows are in, as `Scannable::sorted_by`.
pub type SortedBy<V> = for<'v> fn(ValueRef<'v, V>) -> &'v [&'v [(u32, bool)]];

// SAFETY: the same struct, for `Opaque`, and its steps' tables' lifetime
// too, which `scan` and `materialize` give back, as `next` does.
unsafe impl<V> TableOf<V> for ScannableTable<'_, V> {
    type Raw = ScannableTable<'static, Opaque>;
}

impl<'a, V, X, S> SourceTable<'a, Reads<'a, V, X>, S> {
    /// The table, its state's type forgotten, as a `ScannableTable` holds
    /// it: its functions take only states it made.
    pub const fn of_reads(&'a self) -> &'a SourceTable<'a, Reads<'a, V, X>, Opaque> {
        // SAFETY: the same struct, for `Opaque` as the state's type.
        unsafe { NonNull::from_ref(self).cast().as_ref() }
    }
}

impl<'a, V, X, S> TransformTable<Reads<'a, V, X>, S> {
    /// As `SourceTable::of_reads`.
    pub const fn of_reads(&'a self) -> &'a TransformTable<Reads<'a, V, X>, Opaque> {
        // SAFETY: as in `SourceTable::of_reads`.
        unsafe { NonNull::from_ref(self).cast().as_ref() }
    }
}

impl Erased<'_, ScannableTable<'static, Opaque>> {
    pub(crate) fn column_count(&self) -> u32 {
        (self.table.column_count)(self.value())
    }

    pub(crate) fn column_name(&self, column: u32) -> &str {
        (self.table.column_name)(self.value(), column)
    }

    pub(crate) fn column_type(&self, column: u32) -> DataType {
        (self.table.column_type)(self.value(), column)
    }

    pub(crate) fn column_nullable(&self, column: u32) -> bool {
        (self.table.column_nullable)(self.value(), column)
    }

    pub(crate) fn column_key(&self, column: u32) -> Key {
        (self.table.column_key)(self.value(), column)
    }

    pub(crate) fn unreadable_column(&self, index: u32) -> Option<(&str, Unreadable)> {
        (self.table.unreadable_column)(self.value(), index)
    }

    pub(crate) fn forms(&self, column: u32) -> Forms {
        (self.table.forms)(self.value(), column)
    }

    pub(crate) fn summary(&self, column: Option<u32>) -> Option<Summary> {
        (self.table.summary)(self.value(), column)
    }

    pub(crate) fn sorted_by(&self) -> &[&[(u32, bool)]] {
        (self.table.sorted_by)(self.value())
    }

    /// A source of `columns` of it, from its first row: one type of step for
    /// every scannable's, so only its table is made for each.
    pub(crate) fn scan(&self, env: &Env, columns: Columns) -> Result<DynSource<'_>, AllocError> {
        let value = Box::new(env, Reads { value: self.value(), extra: columns })?.erase();
        // SAFETY: the table is made for a `Reads` of the scannable's type,
        // which `value` is, and its value lives as long as the source.
        let table = unsafe { NonNull::from(self.table.scan).cast().as_ref() };
        Ok(Erased { value, table })
    }

    /// A transform that loads its lazy columns, as `scan`.
    pub(crate) fn materialize(
        &self,
        env: &Env,
        lazy: LazyColumns,
    ) -> Result<DynTransform<'_>, AllocError> {
        let value = Box::new(env, Reads { value: self.value(), extra: lazy })?.erase();
        // SAFETY: as in `scan`.
        let table = unsafe { NonNull::from(self.table.materialize).cast().as_ref() };
        Ok(Erased { value, table })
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
            Erased::with_table(Env::current(), (alloc::vec![1, 2, 3], live.clone()), &table)
                .unwrap();
        assert_eq!((erased.table.sum)(erased.value(), 4), 10);
        drop(erased);
        assert_eq!(Rc::strong_count(&live), 1);
    }
}

/// A run's states: one block of memory, laid out and lent to its steps.
mod run {
    use core::alloc::{Layout, LayoutError};
    use core::marker::PhantomData;
    use core::ptr::NonNull;

    use crate::buffer::BUFFER_ALIGNMENT_BYTES;
    use crate::containers::Array;
    use crate::context::Context;
    use crate::error::Error;
    use crate::pipeline::Pipeline;
    use crate::row_batch::RowBatch;
    use crate::step::{Progress, Step};

    /// One run of a pipeline's states, in one block of memory, lent to the run
    /// or its own: the run's `heads` records of `H`, a record of `R` for each
    /// step, where each step's state is, then the source's state and each
    /// step's. Each state is made by its step, and lent only to it.
    pub(crate) struct RunStates<'p, H, R> {
        /// What's run, with a record of `H` for each of its segments.
        pipeline: &'p Pipeline<'p>,
        memory: NonNull<u8>,
        /// Where the steps' records, their states' offsets, and the source's
        /// state start.
        records: u32,
        offsets: u32,
        source_state: u32,
        /// How many records of each are written, and states made: the
        /// source's, then each step's, in order.
        written: (u32, u32),
        made: u32,
        _owned: Option<Array<u8>>,
        _lent: PhantomData<(&'p mut Array<u8>, H, R)>,
    }

    /// A step's state's layout.
    fn state_layout(step: &Step<'_>) -> Layout {
        match step {
            Step::Transform(transform) => transform.state_layout(),
            Step::Operator(operator) => operator.state_layout(),
        }
    }

    /// Makes `step`'s state at `at`, unless it fails.
    ///
    /// # Safety
    ///
    /// As for `Erased::new_state_at`.
    unsafe fn make_state(
        step: &Step<'_>,
        context: &mut Context,
        at: NonNull<u8>,
    ) -> Result<(), Error> {
        // SAFETY: upheld by the caller.
        unsafe {
            match step {
                Step::Transform(transform) => transform.new_state_at(context, at),
                Step::Operator(operator) => operator.new_state_at(context, at),
            }
        }
    }

    /// Drops `step`'s state at `at`.
    ///
    /// # Safety
    ///
    /// As for `Erased::drop_state_at`.
    unsafe fn drop_state(step: &Step<'_>, at: NonNull<u8>) {
        // SAFETY: upheld by the caller.
        unsafe {
            match step {
                Step::Transform(transform) => transform.drop_state_at(at),
                Step::Operator(operator) => operator.drop_state_at(at),
            }
        }
    }

    impl<'p, H, R> RunStates<'p, H, R> {
        /// The states of `pipeline`'s source and steps, made in order, unless
        /// one fails, a record for each of its segments, each `head` of its
        /// index, and one for each step, each `record` of its index, in `lent`
        /// memory, grown if it's too small, or memory of its own.
        pub(crate) fn new(
            context: &mut Context,
            pipeline: &'p Pipeline<'p>,
            lent: Option<&'p mut Array<u8>>,
            mut head: impl FnMut(usize) -> H,
            mut record: impl FnMut(usize) -> R,
        ) -> Result<RunStates<'p, H, R>, Error> {
            let (source, steps) = (pipeline.source(), pipeline.steps());
            let Ok((layout, records, offsets, source_state)) = Self::layout(pipeline) else {
                failed!();
            };
            check!(
                layout.align() <= BUFFER_ALIGNMENT_BYTES && u32::try_from(layout.size()).is_ok()
            );
            // What follows writes every byte it reads, so what an earlier run
            // left in lent memory is never read.
            let (memory, owned) = if let Some(lent) = lent {
                if lent.len() < layout.size() {
                    // SAFETY: as above.
                    *lent = unsafe { Array::<u8>::uninit(context.env(), layout.size())? };
                }
                (lent.as_non_null(), None)
            } else {
                // SAFETY: as above.
                let owned = unsafe { Array::<u8>::uninit(context.env(), layout.size())? };
                (owned.as_non_null(), Some(owned))
            };
            #[expect(clippy::cast_possible_truncation, reason = "checked above")]
            let mut run = RunStates {
                pipeline,
                memory,
                records: records as u32,
                offsets: offsets as u32,
                source_state: source_state as u32,
                written: (0, 0),
                made: 0,
                _owned: owned,
                _lent: PhantomData,
            };
            for k in 0..pipeline.segment_count() {
                // SAFETY: the layout has room for a record of each segment first.
                unsafe { memory.cast::<H>().add(k).write(head(k)) };
                run.written.0 += 1;
            }
            // SAFETY: each state's place is in the layout, and dropping `run`
            // drops those made if one fails.
            unsafe { source.new_state_at(context, memory.add(source_state))? };
            run.made += 1;
            let mut offset = source_state + source.state_layout().size();
            for (i, step) in steps.iter().enumerate() {
                let state = state_layout(step);
                offset = offset.next_multiple_of(state.align());
                // SAFETY: then a record and an offset for each step, and its
                // state at that offset, as above.
                unsafe {
                    memory.add(records).cast::<R>().add(i).write(record(i));
                    #[expect(clippy::cast_possible_truncation, reason = "checked above")]
                    memory.add(offsets).cast::<u32>().add(i).write(offset as u32);
                    run.written.1 += 1;
                    make_state(step, context, memory.add(offset))?;
                }
                run.made += 1;
                offset += state.size();
            }
            Ok(run)
        }

        /// The layout of a record for each segment, then a record and an offset
        /// for each step, then the states, and where the records, the offsets
        /// and the source's state start.
        fn layout(pipeline: &Pipeline<'_>) -> Result<(Layout, usize, usize, usize), LayoutError> {
            let steps = pipeline.steps();
            let layout = Layout::array::<H>(pipeline.segment_count())?;
            let (layout, records) = layout.extend(Layout::array::<R>(steps.len())?)?;
            let (layout, offsets) = layout.extend(Layout::array::<u32>(steps.len())?)?;
            let (mut layout, source_state) = layout.extend(pipeline.source().state_layout())?;
            for step in steps {
                (layout, _) = layout.extend(state_layout(step))?;
            }
            Ok((layout, records, offsets, source_state))
        }

        pub(crate) fn pipeline(&self) -> &'p Pipeline<'p> {
            self.pipeline
        }

        /// Where step `i`'s state is.
        ///
        /// # Safety
        ///
        /// `i` must be one of the steps.
        unsafe fn state(&self, i: usize) -> NonNull<u8> {
            // SAFETY: `new` wrote an offset for each step, in the memory.
            unsafe { state_at(self.memory, self.offsets as usize, i) }
        }

        /// The run's own records, its steps', and calls to the steps, with
        /// their states.
        pub(crate) fn split(&mut self) -> (&mut [H], &mut [R], RunCalls<'_, 'p>) {
            // SAFETY: `new` wrote `heads` records, then one for each step at
            // `records`, apart from the offsets and states, which only
            // `RunCalls` reads.
            let (heads, records) = unsafe {
                let heads = self.memory.cast::<H>().as_ptr();
                let records = self.memory.add(self.records as usize).cast::<R>().as_ptr();
                (
                    core::slice::from_raw_parts_mut(heads, self.pipeline.segment_count()),
                    core::slice::from_raw_parts_mut(records, self.pipeline.steps().len()),
                )
            };
            let calls = RunCalls {
                pipeline: self.pipeline,
                memory: self.memory,
                offsets: self.offsets as usize,
                source_state: self.source_state as usize,
                _states: PhantomData,
            };
            (heads, records, calls)
        }
    }

    /// Where the state of step `i` is, in a run's `memory`, whose offsets are at
    /// `offsets`.
    ///
    /// # Safety
    ///
    /// `i` must be one of the run's steps.
    unsafe fn state_at(memory: NonNull<u8>, offsets: usize, i: usize) -> NonNull<u8> {
        // SAFETY: as the caller promises, and `RunStates::new` wrote it.
        unsafe { memory.add(*memory.add(offsets).cast::<u32>().add(i).as_ptr() as usize) }
    }

    impl<H, R> Drop for RunStates<'_, H, R> {
        fn drop(&mut self) {
            let pipeline = self.pipeline;
            if self.made > 0 {
                // SAFETY: made by `new`, and dropped once.
                let at = unsafe { self.memory.add(self.source_state as usize) };
                // SAFETY: as above.
                unsafe { pipeline.source().drop_state_at(at) };
            }
            for i in 0..self.made.saturating_sub(1) as usize {
                // SAFETY: as above, of step `i`.
                unsafe { drop_state(at!(pipeline.steps(), i), self.state(i)) };
            }
            // SAFETY: those `new` wrote, each dropped once.
            unsafe {
                let (heads, records) = self.written;
                let at = self.memory.cast::<H>().as_ptr();
                core::ptr::slice_from_raw_parts_mut(at, heads as usize).drop_in_place();
                let at = self.memory.add(self.records as usize).cast::<R>().as_ptr();
                core::ptr::slice_from_raw_parts_mut(at, records as usize).drop_in_place();
            }
        }
    }

    /// Calls to a run's source and steps, each lent its own state.
    pub(crate) struct RunCalls<'r, 'p> {
        pipeline: &'p Pipeline<'p>,
        memory: NonNull<u8>,
        offsets: usize,
        source_state: usize,
        _states: PhantomData<&'r mut ()>,
    }

    impl<'p> RunCalls<'_, 'p> {
        /// As `Source::next`.
        pub(crate) fn next(
            &mut self,
            context: &mut Context,
            batch: &mut RowBatch<'p>,
        ) -> Result<bool, Error> {
            // SAFETY: the source's state, which its source made, lent one call
            // at a time.
            unsafe {
                self.pipeline.source().next(context, self.memory.add(self.source_state), batch)
            }
        }

        /// As `Transform::process`, of step `i`, which must be a transform.
        pub(crate) fn process(
            &mut self,
            i: usize,
            context: &mut Context,
            batch: &mut RowBatch,
        ) -> Result<(), Error> {
            let Step::Transform(transform) = at!(self.pipeline.steps(), i) else { failed!() };
            // SAFETY: as in `next`, of step `i`, which `at!` checked is a step.
            unsafe { transform.process(context, state_at(self.memory, self.offsets, i), batch) }
        }

        /// As `Operator::execute`, of step `i`, which must be an operator.
        pub(crate) fn execute(
            &mut self,
            i: usize,
            context: &mut Context,
            input: &RowBatch,
            output: &mut RowBatch,
        ) -> Result<Progress, Error> {
            let Step::Operator(operator) = at!(self.pipeline.steps(), i) else { failed!() };
            // SAFETY: as in `process`.
            unsafe {
                let state = state_at(self.memory, self.offsets, i);
                operator.execute(context, state, input, output)
            }
        }

        /// As `Operator::finish`, of step `i`, which must be an operator.
        pub(crate) fn start(&mut self, i: usize, context: &mut Context) -> Result<Progress, Error> {
            let Step::Operator(operator) = at!(self.pipeline.steps(), i) else { failed!() };
            // SAFETY: as in `process`.
            unsafe { operator.start(context, state_at(self.memory, self.offsets, i)) }
        }

        pub(crate) fn finish(
            &mut self,
            i: usize,
            context: &mut Context,
            output: &mut RowBatch,
        ) -> Result<Progress, Error> {
            let Step::Operator(operator) = at!(self.pipeline.steps(), i) else { failed!() };
            // SAFETY: as in `process`.
            unsafe { operator.finish(context, state_at(self.memory, self.offsets, i), output) }
        }
    }
}

/// A plan's sinks and each run's states of them.
mod sinks {
    use core::alloc::Layout;
    use core::marker::PhantomData;
    use core::ptr::NonNull;
    use core::sync::atomic::{AtomicU32, Ordering};

    use super::{
        NewState, Opaque, Place, StateInfo, StateRef, StepTable, ValueRef, Written, drop_state,
    };
    use crate::allocator::AllocError;
    use crate::buffer::BUFFER_ALIGNMENT_BYTES;
    use crate::containers::{SmallVec, allocate_bytes, free_bytes};
    use crate::context::Context;
    use crate::env::Env;
    use crate::error::Error;
    #[cfg(test)]
    use crate::pipeline::build;
    use crate::pipeline::{Pipeline, Run, RunPoll};
    use crate::plan::PLAN_NODES_MAX;
    use crate::row_batch::RowBatch;
    use crate::step::{DynSink, Sink};

    /// A plan's pipelines that end in sinks, which the steps of its other
    /// pipelines read by id, with `with_built`.
    pub struct Sinks<'a> {
        pipelines: SmallVec<SinkPipeline<'a>>,
        /// Each slot a sink's state publishes a `Bound` in once built, and the
        /// sink's index.
        publishers: SmallVec<(u32, u32)>,
        /// A number no other list has, which its ids carry, so an id is only
        /// read in a run of its own list's plan.
        list: u32,
    }

    /// A side pipeline: either ending in a terminal `sink` (such as a join's hash
    /// table or a breaker) or streamed directly (`sink: None`, as for `Union`).
    pub(crate) struct SinkPipeline<'a> {
        pub(crate) pipeline: Pipeline<'a>,
        pub(crate) sink: Option<DynSink<'a>>,
    }

    /// The next list's number. 0 is no list's: a run without sinks has it.
    static LISTS: AtomicU32 = AtomicU32::new(1);

    impl<'a> Sinks<'a> {
        pub fn new(env: &Env) -> Result<Sinks<'a>, AllocError> {
            let pipelines = SmallVec::new(env, PLAN_NODES_MAX)?;
            let publishers = SmallVec::new(env, PLAN_NODES_MAX)?;
            Ok(Sinks { pipelines, publishers, list: LISTS.fetch_add(1, Ordering::Relaxed) })
        }

        /// Notes that sink `id`, once built, has published a `Bound` in `slot`.
        pub(crate) fn publishes<T>(&mut self, slot: u32, id: SinkId<T>) -> Result<(), AllocError> {
            self.publishers.push((slot, id.index))
        }

        /// Ends `pipeline` in `sink`, and returns its id.
        pub fn add<T: Sink + 'a>(
            &mut self,
            env: &Env,
            pipeline: Pipeline<'a>,
            sink: T,
        ) -> Result<SinkId<T>, AllocError> {
            let BreakerId { index, list } = self.add_breaker(pipeline, DynSink::new(env, sink)?)?;
            Ok(SinkId { index, list, sink: PhantomData })
        }

        /// Ends `pipeline` in a breaker, as `sink`, and returns its id, for the
        /// source that serves what it builds. Not generic, so each breaker type
        /// adds only what makes its sink.
        pub(crate) fn add_breaker(
            &mut self,
            pipeline: Pipeline<'a>,
            sink: DynSink<'a>,
        ) -> Result<BreakerId, AllocError> {
            #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
            let index = self.pipelines.len() as u32;
            self.pipelines.push(SinkPipeline { pipeline, sink: Some(sink) })?;
            Ok(BreakerId { index, list: self.list })
        }

        /// Registers a streaming side pipeline (with no terminal sink) and returns
        /// its id, to be pulled batch-by-batch via `poll_stream`.
        pub(crate) fn add_stream(
            &mut self,
            pipeline: Pipeline<'a>,
        ) -> Result<BreakerId, AllocError> {
            #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
            let index = self.pipelines.len() as u32;
            self.pipelines.push(SinkPipeline { pipeline, sink: None })?;
            Ok(BreakerId { index, list: self.list })
        }

        #[cfg(any(test, feature = "explain"))]
        pub(crate) fn pipelines(&self) -> &[SinkPipeline<'a>] {
            &self.pipelines
        }
    }

    /// The id of a sink of type `T` in a list of `Sinks`, which makes it: so
    /// the state `with_built` gives for it is a `T`'s.
    pub struct SinkId<T> {
        /// Where it is in its list.
        index: u32,
        /// Its list's number.
        list: u32,
        /// Its type.
        sink: PhantomData<fn() -> T>,
    }

    impl<T> Clone for SinkId<T> {
        fn clone(&self) -> SinkId<T> {
            *self
        }
    }

    impl<T> Copy for SinkId<T> {}

    impl<T> SinkId<T> {
        pub(crate) fn index(self) -> u32 {
            self.index
        }
    }

    /// The id of a breaker in a list of `Sinks`, of a type only its table
    /// knows.
    #[derive(Clone, Copy)]
    pub(crate) struct BreakerId {
        /// Where it is in its list.
        index: u32,
        /// Its list's number.
        list: u32,
    }

    impl BreakerId {
        pub(crate) fn index(self) -> u32 {
            self.index
        }
    }

    /// A run's plan's sinks, and their states (or live runs for streaming side
    /// pipelines), each at its index.
    pub(crate) struct RunSinks<'a> {
        sinks: &'a Sinks<'a>,
        /// Made when first built or streamed: most runs need none.
        built: Option<SmallVec<Option<OwnedState>>>,
    }

    impl<'a> RunSinks<'a> {
        pub(crate) fn new(sinks: &'a Sinks<'a>) -> RunSinks<'a> {
            RunSinks { sinks, built: None }
        }
    }

    /// Calls `f` with sink `id`, and its state, finalized: built by running its
    /// pipeline to its end the first time the run asks for it. The run keeps it
    /// until it ends, so it outlives the states of the steps that read it.
    pub(crate) fn with_built<T: Sink, R>(
        context: &mut Context,
        id: SinkId<T>,
        f: impl FnOnce(&mut Context, &T, &mut T::State) -> R,
    ) -> Result<R, Error> {
        let (sink, lent) = take(context, id.index, id.list)?;
        // SAFETY: `Sinks::add` made sink `index` a `T`, and `take` lends its
        // shared state, which nothing else reaches until it's given back.
        let (sink, built) = unsafe {
            (sink.value_ptr().cast::<T>().as_ref(), lent.at().cast::<T::State>().as_mut())
        };
        let made = f(context, sink, built);
        lent.give_back();
        Ok(made)
    }

    /// As `Sink::serve`, of breaker `id`, its state built as `with_built` builds
    /// it.
    pub(crate) fn serve(
        context: &mut Context,
        id: BreakerId,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let (sink, lent) = take(context, id.index, id.list)?;
        // The sink's own shared state, as in `with_built`.
        let more = (sink.table.serve)(sink.value(), context, lent.lend(), output);
        lent.give_back();
        more
    }

    pub(crate) fn is_built(context: &Context, index: u32) -> bool {
        let Some(run) = context.run_sinks_ref() else { return false };
        matches!(run.built.as_deref().and_then(|built| built.get(index as usize)), Some(Some(_)))
    }

    pub(crate) fn unbuilt_publisher(context: &Context, slot: u32) -> Option<u32> {
        let run = context.run_sinks_ref()?;
        let &(_, index) = run.sinks.publishers.iter().find(|&&(s, _)| s == slot)?;
        (!is_built(context, index)).then_some(index)
    }

    pub(crate) fn sink_pipeline<'r>(
        context: &Context<'r>,
        index: u32,
    ) -> (&'r Pipeline<'r>, &'r DynSink<'r>) {
        let Some(run) = context.run_sinks_ref() else { failed!() };
        let SinkPipeline { pipeline, sink } = at!(run.sinks.pipelines, index as usize);
        let Some(sink) = sink else { failed!() };
        (pipeline, sink)
    }

    #[inline(never)]
    fn slot_mut<'a>(
        context: &'a mut Context<'_>,
        index: u32,
    ) -> Result<&'a mut Option<OwnedState>, AllocError> {
        let env = context.env();
        let Some(run) = context.run_sinks() else { failed!() };
        if run.built.is_none() {
            run.built = Some(SmallVec::new(env, PLAN_NODES_MAX)?);
        }
        let Some(built) = &mut run.built else { failed!() };
        while built.len() <= index as usize {
            built.push(None)?;
        }
        Ok(at_mut!(built, index as usize))
    }

    pub(crate) fn store_built<'r>(
        context: &mut Context<'r>,
        index: u32,
        state: SharedState<'r>,
        sink: &'r DynSink<'r>,
    ) -> Result<(), Error> {
        let slot = slot_mut(context, index)?;
        check!(slot.is_none());
        *slot = Some(state.of(sink));
        Ok(())
    }

    /// Initializes a streaming side pipeline's `Run` into `OwnedState` storage.
    #[expect(clippy::needless_pass_by_value, reason = "matches NewState signature")]
    fn init_stream<'v>(
        pipeline: ValueRef<'v, Opaque>,
        context: &mut Context,
        place: Place<'v, Opaque>,
    ) -> Result<Written<'v>, Error> {
        // SAFETY: `poll_stream` passes a `ValueRef` pointing to a `Pipeline` that
        // outlives the run, and `place` has the layout of `Run`.
        let pipeline = unsafe { pipeline.0.cast::<Pipeline>().as_ref() };
        let run = Run::new_deferred(pipeline, context, None)?;
        Ok(Place(place.0.cast::<Run>(), PhantomData).write(run))
    }

    /// Pulls the next batch from streaming side pipeline `id` directly into
    /// `output`. Returns `Ok(false)` once the stream ends.
    #[inline(never)]
    pub(crate) fn poll_stream(
        context: &mut Context,
        id: BreakerId,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let pipeline = {
            let Some(run) = context.run_sinks_ref() else { failed!() };
            check!(run.sinks.list == id.list);
            let entry = at!(run.sinks.pipelines, id.index as usize);
            check!(entry.sink.is_none());
            &entry.pipeline
        };
        let lent = if let Some(state) = slot_mut(context, id.index)? {
            state.lend_out()
        } else {
            let info = StateInfo {
                layout: Layout::new::<Run<'_>>(),
                drop: drop_state::<Run<'_>>,
                _state: PhantomData,
            };
            let state = OwnedState::new(
                context,
                ValueRef(NonNull::from(pipeline).cast(), PhantomData),
                &info,
                init_stream,
            )?;
            let slot = slot_mut(context, id.index)?;
            *slot = Some(state);
            let Some(state) = slot else { failed!() };
            state.lend_out()
        };
        // SAFETY: `id` is a streaming side pipeline (`sink.is_none()`), so its
        // slot holds a `Run` initialized by `init_stream`, exclusively lent here.
        let stream = unsafe { lent.at().cast::<Run>().as_mut() };
        let polled = stream.poll_next(context, output);
        lent.give_back();
        match polled {
            Ok(RunPoll::Batch) => Ok(true),
            Ok(RunPoll::Pending) => Err(Error::Pending),
            Ok(RunPoll::NeedSink(sink)) => {
                context.set_need_sink(sink);
                Err(Error::Pending)
            }
            other => {
                if let Ok(slot) = slot_mut(context, id.index) {
                    *slot = None;
                }
                other.map(|_| false)
            }
        }
    }

    #[cfg(not(test))]
    #[expect(clippy::unnecessary_wraps, reason = "test fallback builds sinks on demand")]
    fn take<'r>(
        context: &mut Context<'r>,
        index: u32,
        list: u32,
    ) -> Result<(&'r DynSink<'r>, Lent), Error> {
        let Some(run) = context.run_sinks() else { failed!() };
        check!(run.sinks.list == list);
        let Some(sink) = &at!(run.sinks.pipelines, index as usize).sink else { failed!() };
        let Some(built) = &mut run.built else { failed!() };
        let Some(state) = at!(built, index as usize) else { failed!() };
        Ok((sink, state.lend_out()))
    }

    #[cfg(test)]
    fn take<'r>(
        context: &mut Context<'r>,
        index: u32,
        list: u32,
    ) -> Result<(&'r DynSink<'r>, Lent), Error> {
        let env = context.env();
        let Some(run) = context.run_sinks() else { failed!() };
        check!(run.sinks.list == list);
        let SinkPipeline { pipeline, sink } = at!(run.sinks.pipelines, index as usize);
        let Some(sink) = sink else { failed!() };
        let built = match &mut run.built {
            Some(built) => built,
            None => run.built.insert(SmallVec::new(env, PLAN_NODES_MAX)?),
        };
        while built.len() <= index as usize {
            built.push(None)?;
        }
        if let Some(state) = at!(built, index as usize) {
            return Ok((sink, state.lend_out()));
        }
        let state = build(context, pipeline, sink)?.of(sink);
        // Kept by the run until it ends.
        let Some(run) = context.run_sinks() else { failed!() };
        let Some(built) = &mut run.built else { failed!() };
        let slot = at_mut!(built, index as usize);
        check!(slot.is_none());
        *slot = Some(state);
        let Some(state) = slot else { failed!() };
        Ok((sink, state.lend_out()))
    }

    impl<'s> DynSink<'s> {
        /// A new local state, for a run of its pipeline.
        pub(crate) fn new_local(&'s self, context: &mut Context) -> Result<LocalState<'s>, Error> {
            let table = self.table;
            let state = OwnedState::new(context, self.value(), &table.local, table.new_local)?;
            Ok(LocalState { sink: self, state })
        }

        /// Its new shared state.
        pub(crate) fn new_shared(
            &'s self,
            context: &mut Context,
        ) -> Result<SharedState<'s>, Error> {
            let (info, new) = self.table.state();
            Ok(SharedState {
                sink: self,
                state: OwnedState::new(context, self.value(), info, new)?,
            })
        }
    }

    /// One of a sink's local states, and the sink, which made it.
    pub(crate) struct LocalState<'s> {
        sink: &'s DynSink<'s>,
        state: OwnedState,
    }

    impl LocalState<'_> {
        /// As `Sink::consume`.
        pub(crate) fn consume(
            &mut self,
            context: &mut Context,
            input: &RowBatch,
        ) -> Result<(), Error> {
            let sink = self.sink;
            (sink.table.consume)(sink.value(), context, self.state.lend(), input)
        }
    }

    /// A sink's shared state, and the sink, which made it.
    pub(crate) struct SharedState<'s> {
        sink: &'s DynSink<'s>,
        state: OwnedState,
    }

    impl SharedState<'_> {
        /// As `Sink::combine`, with one of the sink's local states.
        pub(crate) fn combine(
            &mut self,
            context: &mut Context,
            mut local: LocalState,
        ) -> Result<(), Error> {
            let sink = self.sink;
            check!(core::ptr::eq(sink, local.sink));
            (sink.table.combine)(sink.value(), context, self.state.lend(), local.state.lend())
        }

        /// As `Sink::finalize`.
        pub(crate) fn finalize(&mut self, context: &mut Context) -> Result<(), Error> {
            let sink = self.sink;
            (sink.table.finalize)(sink.value(), context, self.state.lend())
        }

        /// The state, which must be `sink`'s.
        fn of(self, sink: &DynSink) -> OwnedState {
            check!(core::ptr::eq(self.sink, sink));
            self.state
        }
    }

    /// A sink's state in memory of its own, from an `Env`: dropped with it. One
    /// pointer, so moving it costs nothing, to a `StateHeader`, then the state,
    /// `STATE_AT` bytes after it.
    pub(crate) struct OwnedState(NonNull<StateHeader>);

    /// What an `OwnedState` keeps of its state, before it.
    struct StateHeader {
        /// Whether it's lent, which it can be once at a time.
        lent: bool,
        /// Drops it.
        drop: unsafe fn(NonNull<u8>),
        /// What its memory came from, and how much there is.
        env: NonNull<Env>,
        bytes: usize,
    }

    /// Where an `OwnedState`'s state is, after its header, aligned as any is.
    const STATE_AT: usize = BUFFER_ALIGNMENT_BYTES;

    impl OwnedState {
        /// A state of `info`'s, which `new` makes for `sink`.
        #[inline(never)]
        fn new(
            context: &mut Context,
            sink: ValueRef<'_, Opaque>,
            info: &StateInfo<Opaque>,
            new: NewState<Opaque, Opaque>,
        ) -> Result<OwnedState, Error> {
            const { assert!(size_of::<StateHeader>() <= STATE_AT) };
            let env = context.env();
            let bytes = STATE_AT + info.layout.size();
            let memory = allocate_bytes(env, bytes, false)?;
            let header =
                StateHeader { lent: false, drop: info.drop, env: NonNull::from(env), bytes };
            // SAFETY: the memory has room for the header, then the state, each
            // aligned as `allocate_bytes` aligns buffers.
            let at = unsafe {
                memory.cast::<StateHeader>().write(header);
                memory.add(STATE_AT)
            };
            // The sink's own table's, which writes a state of `info`'s layout.
            if let Err(error) = new(sink, context, Place(at.cast(), PhantomData)) {
                // SAFETY: allocated above, with nothing to drop in it.
                unsafe { free_bytes(env, memory, bytes) };
                return Err(error);
            }
            Ok(OwnedState(memory.cast()))
        }

        /// Where the state is.
        fn at(&self) -> NonNull<u8> {
            // SAFETY: `new` allocated room for the state there.
            unsafe { self.0.cast::<u8>().add(STATE_AT) }
        }

        /// The state, for its sink's table.
        fn lend(&mut self) -> StateRef<'_, Opaque> {
            StateRef(self.at().cast(), PhantomData)
        }

        /// The state, lent until it's given back, once at a time.
        fn lend_out(&self) -> Lent {
            // SAFETY: `new` wrote the header, which only this file reads or
            // writes, and never while a reference to it lives.
            unsafe {
                let lent = &raw mut (*self.0.as_ptr()).lent;
                check!(!lent.read());
                lent.write(true);
            }
            Lent(self.0)
        }
    }

    /// A sink's state, lent from where it's kept, until it's given back: kept
    /// apart from what lends it, so dropping that while it's lent leaks the
    /// state rather than freeing it.
    struct Lent(NonNull<StateHeader>);

    impl Lent {
        /// Where the state is.
        fn at(&self) -> NonNull<u8> {
            // SAFETY: as in `OwnedState::at`.
            unsafe { self.0.cast::<u8>().add(STATE_AT) }
        }

        /// The state, for its sink's table.
        fn lend(&self) -> StateRef<'_, Opaque> {
            StateRef(self.at().cast(), PhantomData)
        }

        fn give_back(self) {
            // SAFETY: as in `lend_out`; the memory is freed only once it's given
            // back.
            unsafe { (&raw mut (*self.0.as_ptr()).lent).write(false) };
        }
    }

    impl Drop for OwnedState {
        #[inline(never)]
        fn drop(&mut self) {
            // SAFETY: `new` made the state, which is dropped once, then frees
            // its memory, from its `Env`, which outlives it.
            unsafe {
                let StateHeader { lent, drop, env, bytes } = self.0.read();
                // A state lent while what keeps it is dropped is leaked, as
                // what it's lent to may still use it.
                if lent {
                    return;
                }
                let memory = self.0.cast::<u8>();
                drop(memory.add(STATE_AT));
                free_bytes(env.as_ref(), memory, bytes);
            }
        }
    }
}

/// A plan's ops' table: what the planner and lowering call each op through.
mod plan {
    use super::{Erased, Opaque, TableOf, ValueMut, ValueRef};
    use crate::allocator::AllocError;
    use crate::column::{DataType, Forms};
    use crate::containers::SmallVec;
    use crate::env::Env;
    use crate::error::Error;
    use crate::estimate::Estimate;
    use crate::expression::Exprs;
    use crate::join::JoinOp;
    use crate::lower::{LowerError, Lowering};
    use crate::optimize::{Needed, Pruned};
    use crate::output_properties::{DeriveContext, InputNeeds, OutputProperties};
    use crate::plan::{
        Bounded, ColumnId, Conjuncts, DynOp, FilterOp, Given, Moved, PlanNode, Scope,
    };
    use crate::scannable::Summary;

    /// An `Op` type's table, for ops that live for `'c`.
    #[repr(C)]
    pub struct OpTable<'c, V> {
        pub prune: for<'v> fn(ValueMut<'v, V>, &mut Needed) -> Pruned,
        pub reads: for<'v> fn(ValueRef<'v, V>, &mut Needed),
        pub scope: for<'v> fn(ValueRef<'v, V>, &mut Scope<'_>) -> Result<(), Error>,
        pub accepts: for<'v> fn(ValueRef<'v, V>, &Exprs, ColumnId, DataType) -> Forms,
        pub passes_through: for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool,
        pub allow: for<'v> fn(ValueMut<'v, V>, ColumnId, Forms) -> Forms,
        pub give_condition: GiveCondition<V>,
        pub takes_condition: for<'v> fn(ValueRef<'v, V>, ColumnId) -> bool,
        pub take_condition: TakeCondition<V>,
        pub materialize: Materialize<'c, V>,
        pub summary: for<'v> fn(ValueRef<'v, V>, Option<ColumnId>) -> Option<Summary>,
        pub use_summary: for<'v> fn(ValueMut<'v, V>, &Env, &DynOp<'c>) -> Result<bool, AllocError>,
        pub moves_condition: for<'v> fn(ValueRef<'v, V>, ColumnId) -> Option<u32>,
        pub split_below: SplitBelow<'c, V>,
        pub estimate: for<'v> fn(ValueRef<'v, V>, &Exprs, &[Estimate]) -> Option<Estimate>,
        pub choose: for<'v> fn(ValueMut<'v, V>, &Exprs, &[Estimate]),
        pub as_join: for<'v> fn(ValueRef<'v, V>) -> Option<&'v JoinOp>,
        pub as_read_cte: for<'v> fn(ValueRef<'v, V>) -> Option<&'v crate::cte::ReadCteOp>,
        pub defers: for<'v> fn(ValueRef<'v, V>) -> bool,
        pub as_filter: for<'v> fn(ValueRef<'v, V>) -> Option<&'v FilterOp>,
        pub give_bound: GiveBound<V>,
        pub needs: for<'v> fn(ValueRef<'v, V>, u32) -> InputNeeds<'v>,
        pub derive: Derive<'c, V>,
        pub lower: Lower<'c, V>,
    }

    /// As `Op::give_condition`.
    pub type GiveCondition<V> =
        for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, ColumnId) -> Result<Given, AllocError>;

    /// As `Op::give_bound`.
    pub type GiveBound<V> =
        for<'v> fn(ValueMut<'v, V>, &Exprs, u32, Bounded<'_>) -> Option<(u32, ColumnId)>;

    /// As `Op::take_condition`.
    pub type TakeCondition<V> = for<'v> fn(
        ValueMut<'v, V>,
        &Exprs,
        Option<&crate::string_pool::StringPool>,
        &Env,
        ColumnId,
        Conjuncts,
    ) -> Result<(), AllocError>;

    /// As `Op::materialize`.
    pub type Materialize<'c, V> = for<'v> fn(
        ValueRef<'v, V>,
        &Env,
        SmallVec<(ColumnId, Forms)>,
    ) -> Result<DynOp<'c>, AllocError>;

    /// As `Op::split_below`.
    pub type SplitBelow<'c, V> =
        for<'v> fn(ValueMut<'v, V>, &Exprs, &Env, &DynOp<'c>) -> Result<Moved<'c>, AllocError>;

    /// As `Op::derive`.
    pub type Derive<'c, V> = for<'v, 'p, 'a> fn(
        ValueRef<'v, V>,
        &mut DeriveContext<'p, 'a, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError>;

    /// As `Op::lower`.
    pub type Lower<'c, V> = for<'v, 'a, 'p> fn(
        ValueRef<'v, V>,
        &PlanNode<'c>,
        &mut Lowering<'a, 'p, 'c>,
    ) -> Result<(), LowerError>;

    // SAFETY: the same struct, for `Opaque`.
    unsafe impl<'c, V> TableOf<V> for OpTable<'c, V> {
        type Raw = OpTable<'c, Opaque>;
    }

    impl<'c> Erased<'c, OpTable<'c, Opaque>> {
        #[inline]
        pub(crate) fn prune(&mut self, needed: &mut Needed) -> Pruned {
            (self.table.prune)(self.value_mut(), needed)
        }

        #[inline]
        pub(crate) fn reads(&self, reads: &mut Needed) {
            (self.table.reads)(self.value(), reads);
        }

        #[inline]
        pub(crate) fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
            (self.table.scope)(self.value(), scope)
        }

        #[inline]
        pub(crate) fn accepts(
            &self,
            exprs: &Exprs,
            column: ColumnId,
            data_type: DataType,
        ) -> Forms {
            (self.table.accepts)(self.value(), exprs, column, data_type)
        }

        #[inline]
        pub(crate) fn passes_through(&self, column: ColumnId) -> bool {
            (self.table.passes_through)(self.value(), column)
        }

        #[inline]
        pub(crate) fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
            (self.table.allow)(self.value_mut(), column, allowed)
        }

        #[inline]
        pub(crate) fn give_condition(
            &mut self,
            exprs: &Exprs,
            env: &Env,
            column: ColumnId,
        ) -> Result<Given, AllocError> {
            (self.table.give_condition)(self.value_mut(), exprs, env, column)
        }

        #[inline]
        pub(crate) fn takes_condition(&self, column: ColumnId) -> bool {
            (self.table.takes_condition)(self.value(), column)
        }

        #[inline]
        pub(crate) fn take_condition(
            &mut self,
            exprs: &Exprs,
            literals: Option<&crate::string_pool::StringPool>,
            env: &Env,
            column: ColumnId,
            condition: Conjuncts,
        ) -> Result<(), AllocError> {
            (self.table.take_condition)(self.value_mut(), exprs, literals, env, column, condition)
        }

        #[inline]
        pub(crate) fn materialize(
            &self,
            env: &Env,
            columns: SmallVec<(ColumnId, Forms)>,
        ) -> Result<DynOp<'c>, AllocError> {
            (self.table.materialize)(self.value(), env, columns)
        }

        #[inline]
        pub fn summary(&self, column: Option<ColumnId>) -> Option<Summary> {
            (self.table.summary)(self.value(), column)
        }

        #[inline]
        pub(crate) fn use_summary(
            &mut self,
            env: &Env,
            child: &DynOp<'c>,
        ) -> Result<bool, AllocError> {
            (self.table.use_summary)(self.value_mut(), env, child)
        }

        #[inline]
        pub(crate) fn moves_condition(&self, column: ColumnId) -> Option<u32> {
            (self.table.moves_condition)(self.value(), column)
        }

        #[inline]
        pub(crate) fn split_below(
            &mut self,
            exprs: &Exprs,
            env: &Env,
            below: &DynOp<'c>,
        ) -> Result<Moved<'c>, AllocError> {
            (self.table.split_below)(self.value_mut(), exprs, env, below)
        }

        #[inline]
        /// The op's own estimate, if it gives one.
        pub(crate) fn op_estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
            (self.table.estimate)(self.value(), exprs, inputs)
        }

        #[inline]
        pub(crate) fn choose(&mut self, exprs: &Exprs, inputs: &[Estimate]) {
            (self.table.choose)(self.value_mut(), exprs, inputs);
        }

        #[inline]
        pub(crate) fn as_join(&self) -> Option<&JoinOp> {
            (self.table.as_join)(self.value())
        }

        #[inline]
        pub(crate) fn as_read_cte(&self) -> Option<&crate::cte::ReadCteOp> {
            (self.table.as_read_cte)(self.value())
        }

        #[inline]
        pub(crate) fn defers(&self) -> bool {
            (self.table.defers)(self.value())
        }

        #[inline]
        pub(crate) fn as_filter(&self) -> Option<&FilterOp> {
            (self.table.as_filter)(self.value())
        }

        #[inline]
        pub(crate) fn give_bound(
            &mut self,
            exprs: &Exprs,
            slot: u32,
            bounded: Bounded<'_>,
        ) -> Option<(u32, ColumnId)> {
            (self.table.give_bound)(self.value_mut(), exprs, slot, bounded)
        }

        #[inline]
        pub(crate) fn needs(&self, input: u32) -> InputNeeds<'_> {
            (self.table.needs)(self.value(), input)
        }

        #[inline]
        pub(crate) fn derive<'p>(
            &self,
            derive: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            (self.table.derive)(self.value(), derive)
        }

        #[inline]
        pub(crate) fn lower(
            &self,
            node: &PlanNode<'c>,
            lowering: &mut Lowering<'_, '_, 'c>,
        ) -> Result<(), LowerError> {
            (self.table.lower)(self.value(), node, lowering)
        }
    }
}
