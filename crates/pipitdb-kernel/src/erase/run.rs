//! A run's states: one block of memory, lent to the run or its own, laid
//! out and lent to its steps here, so each step gets only its own state.

#![allow(unsafe_code)]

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
unsafe fn make_state(step: &Step<'_>, context: &mut Context, at: NonNull<u8>) -> Result<(), Error> {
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
        check!(layout.align() <= BUFFER_ALIGNMENT_BYTES && u32::try_from(layout.size()).is_ok());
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

    /// What's run.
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
        let source = self.pipeline.source();
        // SAFETY: the source's state, which its source made, lent one call
        // at a time.
        let more = unsafe { source.next(context, self.memory.add(self.source_state), batch) };
        #[cfg(feature = "explain")]
        if let Ok(true) = more {
            source.counted.add(batch);
        }
        more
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
        let done =
            unsafe { transform.process(context, state_at(self.memory, self.offsets, i), batch) };
        #[cfg(feature = "explain")]
        transform.counted.add(batch);
        done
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
        let progress = unsafe {
            let state = state_at(self.memory, self.offsets, i);
            operator.execute(context, state, input, output)
        };
        #[cfg(feature = "explain")]
        operator.counted.add(output);
        progress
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
        let progress =
            unsafe { operator.finish(context, state_at(self.memory, self.offsets, i), output) };
        #[cfg(feature = "explain")]
        operator.counted.add(output);
        progress
    }
}
