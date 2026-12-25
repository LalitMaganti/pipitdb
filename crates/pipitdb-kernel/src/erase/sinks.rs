//! A plan's sinks, which the steps of its other pipelines read by id once
//! built, and each run's states of them. Kept here, by `erase`, which puts
//! sink `i` and its state each at `i`, so an id finds both with nothing to
//! check.

#![allow(unsafe_code)]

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
    pub(crate) fn add_stream(&mut self, pipeline: Pipeline<'a>) -> Result<BreakerId, AllocError> {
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
    let (sink, built) =
        unsafe { (sink.value_ptr().cast::<T>().as_ref(), lent.at().cast::<T::State>().as_mut()) };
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
    pub(crate) fn new_shared(&'s self, context: &mut Context) -> Result<SharedState<'s>, Error> {
        let (info, new) = self.table.state();
        Ok(SharedState { sink: self, state: OwnedState::new(context, self.value(), info, new)? })
    }
}

/// One of a sink's local states, and the sink, which made it.
pub(crate) struct LocalState<'s> {
    sink: &'s DynSink<'s>,
    state: OwnedState,
}

impl LocalState<'_> {
    /// As `Sink::consume`.
    pub(crate) fn consume(&mut self, context: &mut Context, input: &RowBatch) -> Result<(), Error> {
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
        let header = StateHeader { lent: false, drop: info.drop, env: NonNull::from(env), bytes };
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
