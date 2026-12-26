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

mod plan;
mod run;
mod sinks;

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
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use crate::aggregate::{Accumulators, AggregateInfo, GroupedValues};
use crate::allocator::AllocError;
use crate::buffer::BUFFER_ALIGNMENT_BYTES;
use crate::column::{ColumnView, DataType, Forms};
use crate::condition::Condition;
use crate::containers::{Box, ErasedBox, SmallVec};
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;
use crate::row_batch::RowBatch;
use crate::scannable::{Key, Summary, Unreadable};
use crate::step::{DynSource, DynTransform, Name, Progress};
use crate::window::{WindowArgs, WindowInfo, WindowPartition};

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
    pub fn from_box<T: 'a, Of: TableOf<T, Raw = Raw>>(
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

/// A value of a type only its table knows, as `Erased` holds, but small and
/// `Copy`, so held in place, and copied with it.
pub struct Copied<'a, Raw: 'a, const WORDS: usize = 3> {
    value: MaybeUninit<[u64; WORDS]>,
    table: &'a Raw,
}

impl<Raw, const WORDS: usize> Clone for Copied<'_, Raw, WORDS> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Raw, const WORDS: usize> Copy for Copied<'_, Raw, WORDS> {}

impl<'a, Raw: 'a, const WORDS: usize> Copied<'a, Raw, WORDS> {
    pub fn with_table<T: Copy + 'a, Of: TableOf<T, Raw = Raw>>(
        value: T,
        table: &'a Of,
    ) -> Copied<'a, Raw, WORDS> {
        const { assert!(size_of::<T>() <= WORDS * 8 && align_of::<T>() <= 8) };
        let mut bytes = MaybeUninit::<[u64; WORDS]>::uninit();
        // SAFETY: the bytes have room for a `T`, and are aligned for one.
        unsafe { bytes.as_mut_ptr().cast::<T>().write(value) };
        // SAFETY: as `TableOf` promises, the same table for `Opaque`.
        let table = unsafe { NonNull::from(table).cast::<Raw>().as_ref() };
        Copied { value: bytes, table }
    }

    /// The value, to pass to its table's functions.
    fn value(&self) -> ValueRef<'_, Opaque> {
        ValueRef(NonNull::from(&self.value).cast(), PhantomData)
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

    /// An `AggregateFunction` type's functions.
    pub struct AggregateTable {
        info: fn(value: ValueRef<V>) -> AggregateInfo,
        update: fn(
            value: ValueRef<V>,
            context: &mut Context,
            input: &GroupedValues<'_>,
            accumulators: Accumulators<'_>,
        ) -> Result<(), Error>,
        finalize: fn(
            value: ValueRef<V>,
            context: &mut Context,
            accumulators: Accumulators<'_>,
            groups: &[u32],
        ) -> Result<ColumnView, Error>,
    }

    /// A `WindowFunction` type's functions.
    pub struct WindowTable {
        info: fn(value: ValueRef<V>) -> WindowInfo,
        update: fn(
            value: ValueRef<V>,
            context: &mut Context,
            batch: &mut RowBatch<'_>,
            inputs: &[u32],
            ties: &[u32],
            prev_ties: u32,
            accumulators: Accumulators<'_>,
        ) -> Result<(), Error>,
        emit: fn(
            value: ValueRef<V>,
            context: &mut Context,
            partition: &mut WindowPartition<'_>,
            args: WindowArgs<'_>,
        ) -> Result<ColumnView, Error>,
    }
}

impl<const WORDS: usize> Copied<'_, AggregateTable<Opaque>, WORDS> {
    #[inline]
    pub fn info(&self) -> AggregateInfo {
        (self.table.info)(self.value())
    }

    #[inline]
    pub(crate) fn update(
        &self,
        context: &mut Context,
        input: &GroupedValues<'_>,
        accumulators: Accumulators<'_>,
    ) -> Result<(), Error> {
        (self.table.update)(self.value(), context, input, accumulators)
    }

    #[inline]
    pub(crate) fn finalize(
        &self,
        context: &mut Context,
        accumulators: Accumulators<'_>,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        (self.table.finalize)(self.value(), context, accumulators, groups)
    }
}

impl<const WORDS: usize> Copied<'_, WindowTable<Opaque>, WORDS> {
    #[inline]
    pub fn info(&self) -> WindowInfo {
        (self.table.info)(self.value())
    }

    #[inline]
    pub(crate) fn update(
        &self,
        context: &mut Context,
        batch: &mut RowBatch<'_>,
        inputs: &[u32],
        ties: &[u32],
        prev_ties: u32,
        accumulators: Accumulators<'_>,
    ) -> Result<(), Error> {
        (self.table.update)(self.value(), context, batch, inputs, ties, prev_ties, accumulators)
    }

    #[inline]
    pub(crate) fn emit(
        &self,
        context: &mut Context,
        partition: &mut WindowPartition<'_>,
        args: WindowArgs<'_>,
    ) -> Result<ColumnView, Error> {
        (self.table.emit)(self.value(), context, partition, args)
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
pub type Columns = SmallVec<(u32, Forms)>;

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
    pub scan_within: ScanWithin<V>,
    pub scan: &'a SourceTable<'a, Reads<'a, V, Columns>, Opaque>,
    pub materialize: &'a TransformTable<Reads<'a, V, LazyColumns>, Opaque>,
}

/// The orders a scannable's rows are in, as `Scannable::sorted_by`.
pub type SortedBy<V> = for<'v> fn(ValueRef<'v, V>) -> &'v [&'v [(u32, bool)]];

/// A scannable's source that may skip rows, as `Scannable::scan_within`.
pub type ScanWithin<V> = for<'v> fn(
    ValueRef<'v, V>,
    &Env,
    &[(u32, Forms)],
    &[Condition],
) -> Result<Option<DynSource<'v>>, AllocError>;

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

    pub(crate) fn scan_within(
        &self,
        env: &Env,
        columns: &[(u32, Forms)],
        conditions: &[Condition],
    ) -> Result<Option<DynSource<'_>>, AllocError> {
        (self.table.scan_within)(self.value(), env, columns, conditions)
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
        assert_eq!(erased.sum(4), 10);
        drop(erased);
        assert_eq!(Rc::strong_count(&live), 1);
    }
}
