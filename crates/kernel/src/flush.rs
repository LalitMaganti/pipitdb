//! `Flushed`: a breaker run in its input's pipeline, which outputs and drops
//! what it holds each time its input says no row so far gets another, so it
//! holds only the rows since.

#![allow(unsafe_code)]

use crate::allocator::AllocError;
use crate::column::Forms;
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;
use crate::pipeline::{Serve, serve};
use crate::row_batch::RowBatch;
use crate::step::{Breaker, DynOperator, DynSink, Operator, OwnedState, Progress};

/// The operator that runs `breaker` on rows grouped by the key at `key`, an
/// `Int64` without nulls, flushing it where a batch's first value of the key
/// differs from the last before it.
pub fn flushed<'a, B: Breaker + 'a>(
    env: &Env,
    breaker: B,
    key: u32,
) -> Result<DynOperator<'a>, AllocError> {
    let sink = DynSink::new(env, breaker)?;
    DynOperator::new(env, Flushed { sink, serve: serve::<B>, key })
}

struct Flushed<'a> {
    /// The breaker, as a sink.
    sink: DynSink<'a>,
    /// The breaker's `serve`.
    serve: Serve,
    /// Where the key is in batches.
    key: u32,
}

struct FlushedState {
    /// What the breaker consumes the rows since the last flush into.
    local: OwnedState,
    /// What the breaker serves while flushing, finalized.
    flushing: Option<OwnedState>,
    /// Whether the breaker consumed rows since the last flush.
    held: bool,
    /// The last value of the key consumed.
    last: i64,
}

impl Flushed<'_> {
    /// Ends `state`'s local state, to serve it, and starts another.
    fn flush(&self, context: &mut Context, state: &mut FlushedState) -> Result<(), Error> {
        let local = core::mem::replace(&mut state.local, self.sink.new_local(context)?);
        let shared = self.sink.new_shared(context)?;
        // SAFETY: both are the sink's, from `new_shared` and `new_local`.
        unsafe {
            self.sink.combine(context, &shared, &local)?;
            self.sink.finalize(context, &shared)?;
        }
        state.flushing = Some(shared);
        state.held = false;
        Ok(())
    }

    /// Serves what `state` is flushing into `output`, returning whether
    /// more is left.
    fn serve(
        &self,
        context: &mut Context,
        state: &mut FlushedState,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let Some(flushing) = &state.flushing else { return Ok(false) };
        // SAFETY: `serve` is the breaker's, and `flushing` its state,
        // finalized.
        let more = unsafe { (self.serve)(self.sink.step(), context, flushing.as_ptr(), output)? };
        if !more {
            state.flushing = None;
        }
        Ok(more)
    }
}

impl Operator for Flushed<'_> {
    const NAME: &'static str = "Flushed";
    type State = FlushedState;

    fn new_state(&self, context: &mut Context) -> Result<FlushedState, Error> {
        let local = self.sink.new_local(context)?;
        Ok(FlushedState { local, flushing: None, held: false, last: 0 })
    }

    fn execute(
        &self,
        context: &mut Context,
        state: &mut FlushedState,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if state.flushing.is_none() {
            let kept = input.selection().kept();
            let len = input.selection().len();
            if len == 0 {
                return Ok(Progress::NeedInput);
            }
            let mut key = input.column(self.key).clone();
            key.make_in(context, Forms::FLAT)?;
            let values = key.int64s();
            let first = *at!(values, kept.row(0) as usize);
            let flush = first != state.last;
            state.last = *at!(values, kept.row(len - 1) as usize);
            if flush && state.held {
                self.flush(context, state)?;
            }
        }
        if self.serve(context, state, output)? {
            return Ok(Progress::MoreOutput);
        }
        // SAFETY: `local` is the sink's.
        unsafe { self.sink.consume(context, &state.local, input)? };
        state.held = true;
        Ok(Progress::NeedInput)
    }

    fn finish(
        &self,
        context: &mut Context,
        state: &mut FlushedState,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if state.flushing.is_none() {
            if !state.held {
                return Ok(Progress::Done);
            }
            self.flush(context, state)?;
        }
        if self.serve(context, state, output)? {
            Ok(Progress::MoreOutput)
        } else {
            Ok(Progress::Done)
        }
    }
}
