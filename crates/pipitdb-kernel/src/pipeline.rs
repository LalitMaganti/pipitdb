//! `Pipeline`: a source and the steps its batches go through. `Execution`: one
//! run of it.
//!
//! A pipeline is also a source, of the batches it outputs, as Perfetto's
//! is: `as_source` makes one, whose runs are on their caller's `Context`.
//!
//! A pipeline can also end in a sink, which consumes what it outputs and
//! builds what a step of another pipeline reads whole, such as a join's hash
//! table of its build side. A plan's sinks are built when first read, by
//! `built`, once in a run, so a join whose probe side is empty builds none.
//!
//! The steps are cut into segments at each operator. The first segment is the
//! source and the transforms after it; each other is an operator and the
//! transforms after it. A segment's transforms run in place on the batches its
//! head makes, and each segment's batches are the next operator's input.

use core::cell::Cell;

use crate::containers::{Array, SmallVec};
use crate::context::{Context, ParamValue};
use crate::env::Env;
#[cfg(test)]
use crate::erase::SharedState;
#[cfg(any(test, feature = "explain"))]
use crate::erase::SinkPipeline;
pub(crate) use crate::erase::with_built;
use crate::erase::{
    BreakerId, LocalState, RunCalls, RunStates, is_built, serve, sink_pipeline, store_built,
    unbuilt_publisher,
};
pub use crate::erase::{SinkId, Sinks};
use crate::error::Error;
use crate::plan::PLAN_NODES_MAX;
use crate::row_batch::RowBatch;
use crate::session::Step as RunStep;
use crate::statement::Statement;
use crate::step::{DynSink, DynSource, Progress, Source, Step};

/// A static sink dependency of a pipeline, recorded during lowering.
#[derive(Clone, Copy)]
pub(crate) enum Dependency {
    /// Needed before `segment`'s operator `start` runs.
    BeforeStart { segment: u32, sink: u32 },
    /// Needed before segment `0`'s source runs.
    BeforeSource { sink: u32 },
    /// Needed before `segment` executes on a batch.
    #[cfg(test)]
    BeforeSegment { segment: u32, sink: u32 },
    /// Needed before `segment` executes: the sink publishing bound `slot`.
    BoundPublisher { segment: u32, slot: u32 },
}

/// Read-only, so it can be run any number of times. Owns its source and steps.
pub struct Pipeline<'a> {
    source: DynSource<'a>,
    steps: SmallVec<Step<'a>>,
    segment_count: usize,
    dependencies: Option<SmallVec<Dependency>>,
}

impl<'a> Pipeline<'a> {
    pub(crate) fn with_dependencies(
        source: DynSource<'a>,
        steps: SmallVec<Step<'a>>,
        dependencies: SmallVec<Dependency>,
    ) -> Pipeline<'a> {
        let operators = steps.iter().filter(|step| matches!(step, Step::Operator(_))).count();
        let dependencies = (!dependencies.is_empty()).then_some(dependencies);
        Pipeline { source, steps, segment_count: operators + 1, dependencies }
    }

    pub(crate) fn source(&self) -> &DynSource<'a> {
        &self.source
    }

    pub(crate) fn steps(&self) -> &[Step<'a>] {
        &self.steps
    }

    /// How many segments its steps are cut into: one at each operator,
    /// after the source's.
    pub(crate) fn segment_count(&self) -> usize {
        self.segment_count
    }

    #[cfg(test)]
    /// Creates the state of a run, in one allocation from `env`'s base
    /// allocator, which steps' states also allocate from; batches allocate
    /// from its slab allocators. Its steps read its `statement`, if it has
    /// one.
    pub fn start<'r>(
        &'r self,
        env: &'r Env,
        statement: Option<&'r Statement>,
    ) -> Result<Execution<'r>, Error> {
        let mut context = Context::new(env, statement);
        let run = Run::new(self, &mut context, None)?;
        Ok(Execution {
            run,
            builds: SmallVec::new(env, PLAN_NODES_MAX)?,
            context,
            output: RowBatch::new(),
        })
    }

    /// As `start`, of a plan whose pipelines that end in sinks are `sinks`,
    /// which its steps read by their ids, binding `params` to `statement`'s
    /// declared parameter slots if any.
    #[inline]
    pub(crate) fn start_with_sinks<'r>(
        &'r self,
        env: &'r Env,
        statement: Option<&'r Statement>,
        sinks: &'r Sinks<'r>,
        memory: Option<&'r mut Array<u8>>,
        params: &[ParamValue<'_>],
    ) -> Result<Execution<'r>, Error> {
        let mut context = Context::with_sinks(env, statement, sinks);
        if let Some(statement) = statement {
            context.init_params(statement.param_slots())?;
            context.bind_params(statement.params(), params)?;
        } else if !params.is_empty() {
            return Err(Error::ParameterCount);
        }
        let run = Run::new_deferred(self, &mut context, memory)?;
        Ok(Execution {
            run,
            builds: SmallVec::new(env, PLAN_NODES_MAX)?,
            context,
            output: RowBatch::new(),
        })
    }

    #[cfg(test)]
    /// This pipeline as a source of the batches it outputs. Each run of it
    /// is on the `Context` of the run it's in, so shares its memory, string
    /// pool and statement.
    pub fn as_source(&'a self, env: &Env) -> Result<DynSource<'a>, crate::allocator::AllocError> {
        DynSource::new(env, AsSource(self))
    }
}

/// The source of a pipeline after a breaker, which serves what the breaker
/// built of the pipeline before. One type for every breaker's.
pub(crate) struct Served(pub(crate) BreakerId);

impl Source for Served {
    const NAME: &'static str = "Served";
    /// Whether the breaker has served all it holds.
    type State = bool;

    fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
        Ok(false)
    }

    fn next(
        &self,
        context: &mut Context,
        done: &mut bool,
        batch: &mut RowBatch,
    ) -> Result<bool, Error> {
        if *done {
            return Ok(false);
        }
        batch.reset(0);
        *done = !serve(context, self.0, batch)?;
        Ok(true)
    }
}

/// `sink`'s state, built by running `pipeline` to its end in one run,
/// consuming into one local state, which it combines, then finalized.
#[cfg(test)]
pub(crate) fn build<'s>(
    context: &mut Context,
    pipeline: &'s Pipeline<'s>,
    sink: &'s DynSink<'s>,
) -> Result<SharedState<'s>, Error> {
    let mut local = sink.new_local(context)?;
    {
        let mut run = Run::new(pipeline, context, None)?;
        let mut batch = RowBatch::new();
        while run.next(context, &mut batch)? {
            local.consume(context, &batch)?;
        }
    }
    let mut state = sink.new_shared(context)?;
    state.combine(context, local)?;
    state.finalize(context)?;
    Ok(state)
}

#[cfg(any(test, feature = "explain"))]
impl Sinks<'_> {
    /// Writes each pipeline, then the sink it ends in, and `then` after,
    /// such as `Scan | Sort / Served`.
    pub(crate) fn explain(
        &self,
        out: &mut impl core::fmt::Write,
        then: &Pipeline,
    ) -> core::fmt::Result {
        for SinkPipeline { pipeline, sink } in self.pipelines() {
            pipeline.explain(out)?;
            if let Some(sink) = sink {
                out.write_str(" | ")?;
                out.write_str(sink.name().0)?;
            }
            out.write_str(" / ")?;
        }
        then.explain(out)
    }
}

#[cfg(any(test, feature = "explain"))]
impl Pipeline<'_> {
    /// Writes its source's and steps' names, in order, such as
    /// `Scan | Filter`.
    pub(crate) fn explain(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        out.write_str(self.source.name().0)?;
        for step in self.steps.iter() {
            out.write_str(" | ")?;
            out.write_str(match step {
                Step::Transform(transform) => transform.name().0,
                Step::Operator(operator) => operator.name().0,
            })?;
        }
        Ok(())
    }
}

/// Where a run is with a segment. Kept together, apart from the slots, so
/// moving between segments touches little memory.
#[derive(Clone, Copy)]
struct Segment {
    /// The operator heading it; unused for the source's.
    head: usize,
    /// Where its transforms end: the next operator, or the number of steps.
    end: usize,
    /// For an operator's segment: where the operator is with its input.
    status: Status,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Status {
    /// Needs another input batch.
    Waiting,
    /// Its input holds a batch to execute.
    Ready,
    /// There's no more input; the operator is finishing.
    Ended,
    /// The operator has nothing left to output.
    Done,
}

/// The status an operator leaves its segment in, by what it said it did and
/// the status it ran in: a lookup, as every operator call makes one.
static NEXT: [[Status; 4]; 3] = next();

const fn next() -> [[Status; 4]; 3] {
    use Status::{Done, Ended, Ready, Waiting};
    let mut next = [[Waiting, Ready, Ended, Done]; 3];
    next[Progress::NeedInput as usize] = [Waiting, Waiting, Done, Done];
    next[Progress::Done as usize] = [Done; 4];
    next
}

/// What a run keeps for a step.
struct Slot<'p> {
    /// For operators: their input.
    input: RowBatch<'p>,
}

/// What a segment did when run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Made {
    /// A batch with rows.
    Batch,
    /// A batch with no rows, which is dropped.
    Nothing,
    /// No more batches.
    End,
    /// A step needs bytes filled before continuing.
    Pending,
}

struct ActiveBuild<'p> {
    index: u32,
    sink: &'p DynSink<'p>,
    run: Run<'p>,
    local: LocalState<'p>,
    batch: RowBatch<'p>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunPoll {
    Batch,
    End,
    Pending,
    NeedSink(u32),
}

pub struct Execution<'p> {
    run: Run<'p>,
    builds: SmallVec<ActiveBuild<'p>>,
    context: Context<'p>,
    output: RowBatch<'p>,
}

/// Where a run suspended on `Error::Pending`, so the next `poll_next`
/// resumes without resetting an in-progress batch or re-running earlier steps.
#[derive(Clone, Copy)]
enum Paused {
    /// Not suspended.
    None,
    /// An operator in segment `k` suspended; resume without resetting `output`.
    Operator(usize),
    /// Transform `step` in segment `k` suspended on its batch.
    Transform(usize, usize),
}

/// A run's records and states, and how it went.
pub(crate) struct Run<'p> {
    /// What's run, with its segments, its steps' slots, and its source's
    /// and steps' states.
    states: RunStates<'p, Segment, Slot<'p>>,
    /// The next operator segment whose `start` hasn't run yet.
    started: usize,
    /// Where this run suspended on `Error::Pending`, if it did.
    paused: Paused,
    /// Why a step failed, if one has. Its segment then reports that it
    /// ended, so the loop pays for failures only where segments end.
    failed: Cell<Option<Error>>,
}

#[cfg(test)]
/// A pipeline as a source, whose state is a run of it.
struct AsSource<'a>(&'a Pipeline<'a>);

#[cfg(test)]
impl<'a> Source for AsSource<'a> {
    const NAME: &'static str = "Pipeline";
    type State = Run<'a>;

    fn new_state(&self, context: &mut Context) -> Result<Run<'a>, Error> {
        Run::new(self.0, context, None)
    }

    fn next<'s>(
        &'s self,
        context: &mut Context,
        run: &mut Run<'a>,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error> {
        let mut out = RowBatch::new();
        let more = run.next(context, &mut out)?;
        *batch = out;
        Ok(more)
    }
}

impl<'p> Execution<'p> {
    #[cfg(test)]
    /// As `Run::next`.
    pub fn next(&mut self, output: &mut RowBatch<'p>) -> Result<bool, Error> {
        self.run.next(&mut self.context, output)
    }

    /// The next batch, in the execution's own output batch, lent until the
    /// next call, or `None` once there are no more.
    #[inline]
    pub(crate) fn next_batch(&mut self) -> Result<Option<&RowBatch<'p>>, Error> {
        match self.step()? {
            RunStep::Batch(_) => Ok(Some(&self.output)),
            RunStep::Done => Ok(None),
            RunStep::NeedBytes(_) => Err(Error::Pending),
        }
    }

    /// As `next_batch`, returning [`RunStep::NeedBytes`] when a source or
    /// transform needs bytes filled before continuing. Sinks are built in this
    /// top-level loop, only once a step needs them.
    pub fn step(&mut self) -> Result<RunStep<'_>, Error> {
        let result = loop {
            if let Some(top) = self.builds.last_mut() {
                match top.run.poll_next(&mut self.context, &mut top.batch)? {
                    RunPoll::Pending => {
                        if let Some(sink) = self.context.take_need_sink() {
                            self.push_build(sink)?;
                            continue;
                        }
                        break RunPoll::Pending;
                    }
                    RunPoll::NeedSink(index) => self.push_build(index)?,
                    RunPoll::Batch => top.local.consume(&mut self.context, &top.batch)?,
                    RunPoll::End => {
                        let Some(top) = self.builds.pop() else { failed!() };
                        let mut state = top.sink.new_shared(&mut self.context)?;
                        state.combine(&mut self.context, top.local)?;
                        state.finalize(&mut self.context)?;
                        store_built(&mut self.context, top.index, state, top.sink)?;
                    }
                }
            } else {
                match self.run.poll_next(&mut self.context, &mut self.output)? {
                    RunPoll::Pending => {
                        if let Some(sink) = self.context.take_need_sink() {
                            self.push_build(sink)?;
                            continue;
                        }
                        break RunPoll::Pending;
                    }
                    RunPoll::NeedSink(index) => self.push_build(index)?,
                    done => break done,
                }
            }
        };
        match result {
            RunPoll::Pending => {
                let Some(need) = self.context.need_bytes() else { failed!() };
                Ok(RunStep::NeedBytes(need))
            }
            RunPoll::Batch => Ok(RunStep::Batch(&self.output)),
            RunPoll::End => Ok(RunStep::Done),
            RunPoll::NeedSink(_) => failed!(),
        }
    }

    fn push_build(&mut self, index: u32) -> Result<(), Error> {
        let (pipeline, sink) = sink_pipeline(&self.context, index);
        let local = sink.new_local(&mut self.context)?;
        let run = Run::new_deferred(pipeline, &mut self.context, None)?;
        self.builds.push(ActiveBuild { index, sink, run, local, batch: RowBatch::new() })?;
        Ok(())
    }

    /// The batch `next_batch` last filled.
    pub(crate) fn batch(&self) -> &RowBatch<'p> {
        &self.output
    }
}

impl<'p> Run<'p> {
    /// A run of `pipeline` on `context`, whose `Env` its memory is from,
    /// with every state made, or, if one fails, those made dropped.
    #[cfg(test)]
    fn new(
        pipeline: &'p Pipeline<'p>,
        context: &mut Context,
        lent: Option<&'p mut Array<u8>>,
    ) -> Result<Run<'p>, Error> {
        let mut run = Self::new_states(pipeline, context, lent)?;
        // Each operator, from the first, as each gets input before the next:
        // once one will output nothing, those before it never run, and those
        // after get no input.
        let (segments, _, mut calls) = run.states.split();
        for segment in segments.iter_mut().skip(1) {
            if calls.start(segment.head, context)? == Progress::Done {
                segment.status = Status::Done;
                break;
            }
        }
        run.started = pipeline.segment_count;
        Ok(run)
    }

    /// As `new`, deferring `Operator::start` until `poll_next` so sinks an
    /// operator needs can be built in the top-level loop.
    pub(crate) fn new_deferred(
        pipeline: &'p Pipeline<'p>,
        context: &mut Context,
        lent: Option<&'p mut Array<u8>>,
    ) -> Result<Run<'p>, Error> {
        Self::new_states(pipeline, context, lent)
    }

    fn new_states(
        pipeline: &'p Pipeline<'p>,
        context: &mut Context,
        lent: Option<&'p mut Array<u8>>,
    ) -> Result<Run<'p>, Error> {
        let steps = &pipeline.steps;
        let mut operators = steps.iter().enumerate().filter_map(|(i, step)| match step {
            Step::Operator(_) => Some(i),
            Step::Transform(_) => None,
        });
        // The source's segment, then one headed by each operator.
        let mut head = None;
        let segment = |_| {
            let end = operators.next().unwrap_or(steps.len());
            let segment = match head {
                None => Segment { head: 0, end, status: Status::Ready },
                Some(head) => Segment { head, end, status: Status::Waiting },
            };
            head = Some(end);
            segment
        };
        let states =
            RunStates::new(context, pipeline, lent, segment, |_| Slot { input: RowBatch::new() })?;
        Ok(Run { states, started: 1, paused: Paused::None, failed: Cell::new(None) })
    }

    pub(crate) fn poll_next(
        &mut self,
        context: &mut Context,
        output: &mut RowBatch<'p>,
    ) -> Result<RunPoll, Error> {
        if let Some(error) = self.failed.get() {
            return Err(error);
        }
        let count = self.states.pipeline().segment_count;
        while self.started < count {
            if let Some(sink) = self.unbuilt_start_dep(self.started, context) {
                return Ok(RunPoll::NeedSink(sink));
            }
            let (segments, _, mut calls) = self.states.split();
            let head = at!(segments, self.started).head;
            match calls.start(head, context) {
                Ok(Progress::Done) => {
                    at_mut!(segments, self.started).status = Status::Done;
                    self.started = count;
                }
                Ok(_) => self.started += 1,
                Err(error) => {
                    self.failed.set(Some(error));
                    return Err(error);
                }
            }
        }
        let last = count - 1;
        let (mut k, mut resume) = match core::mem::replace(&mut self.paused, Paused::None) {
            Paused::None => (self.ready(last), Paused::None),
            Paused::Operator(k) => (k, Paused::Operator(k)),
            Paused::Transform(k, i) => (k, Paused::Transform(k, i)),
        };
        loop {
            if matches!(resume, Paused::None)
                && let Some(sink) = self.unbuilt_segment_dep(k, context)
            {
                return Ok(RunPoll::NeedSink(sink));
            }
            let made = match core::mem::replace(&mut resume, Paused::None) {
                Paused::Transform(_, first) => self.resume_transform(context, k, first, output),
                Paused::Operator(_) => self.make(context, k, true, output),
                Paused::None => self.make(context, k, false, output),
            };
            match made {
                Made::Nothing => k = self.ready(k),
                Made::Pending => return Ok(RunPoll::Pending),
                Made::Batch if k == last => return Ok(RunPoll::Batch),
                Made::End if let Some(error) = self.failed.get() => return Err(error),
                Made::End if k == last => return Ok(RunPoll::End),
                made => {
                    k += 1;
                    let status = if made == Made::Batch { Status::Ready } else { Status::Ended };
                    self.segment(k).status = status;
                }
            }
        }
    }

    #[inline]
    fn unbuilt_start_dep(&self, segment: usize, context: &Context) -> Option<u32> {
        let deps = self.states.pipeline().dependencies.as_deref()?;
        deps.iter().find_map(|&dep| match dep {
            Dependency::BeforeStart { segment: s, sink }
                if s as usize == segment && !is_built(context, sink) =>
            {
                Some(sink)
            }
            Dependency::BoundPublisher { segment: s, slot } if s as usize == segment => {
                unbuilt_publisher(context, slot)
            }
            _ => None,
        })
    }

    #[inline]
    fn unbuilt_segment_dep(&mut self, k: usize, context: &Context) -> Option<u32> {
        let deps = self.states.pipeline().dependencies.as_deref()?;
        let ready = k == 0 || self.segment(k).status == Status::Ready;
        deps.iter().find_map(|&dep| match dep {
            Dependency::BeforeSource { sink } if k == 0 && !is_built(context, sink) => Some(sink),
            #[cfg(test)]
            Dependency::BeforeSegment { segment, sink }
                if ready && segment as usize == k && !is_built(context, sink) =>
            {
                Some(sink)
            }
            Dependency::BoundPublisher { segment, slot } if ready && segment as usize == k => {
                unbuilt_publisher(context, slot)
            }
            _ => None,
        })
    }

    /// Fills `output` with the next batch, or returns false when there are
    /// none left. Fails if a step does, such as if it can't allocate what it
    /// needs; the run can't go on after that, so later calls fail too.
    ///
    /// Starting from the last segment, it moves to the one before when a
    /// segment's operator needs input, and to the one after when a segment
    /// makes a batch or ends.
    #[cfg(test)]
    fn next(&mut self, context: &mut Context, output: &mut RowBatch<'p>) -> Result<bool, Error> {
        if let Some(error) = self.failed.get() {
            return Err(error);
        }
        let last = self.states.pipeline().segment_count - 1;
        let mut k = self.ready(last);
        loop {
            match self.make(context, k, false, output) {
                Made::Nothing => k = self.ready(k),
                Made::Batch if k == last => return Ok(true),
                Made::End if let Some(error) = self.failed.get() => return Err(error),
                Made::End if k == last => return Ok(false),
                made => {
                    k += 1;
                    let status = if made == Made::Batch { Status::Ready } else { Status::Ended };
                    self.segment(k).status = status;
                }
            }
        }
    }

    /// The nearest segment from `k` back whose head can run: the first whose
    /// operator isn't waiting for input, or the source's.
    #[inline]
    fn ready(&mut self, k: usize) -> usize {
        if k > 0 && self.waiting(k) { self.ready_before(k) } else { k }
    }

    /// As `ready`, for segment `k`, which is waiting.
    #[inline(never)]
    fn ready_before(&mut self, mut k: usize) -> usize {
        k -= 1;
        while k > 0 && self.waiting(k) {
            k -= 1;
        }
        k
    }

    fn waiting(&mut self, k: usize) -> bool {
        self.segment(k).status == Status::Waiting
    }

    fn segment(&mut self, k: usize) -> &mut Segment {
        at_mut!(self.states.split().0, k)
    }

    /// Runs segment `k` once. Its batch goes to the next operator's input, or
    /// to `output` if it is the last segment.
    fn make(
        &mut self,
        context: &mut Context,
        k: usize,
        resuming: bool,
        output: &mut RowBatch<'p>,
    ) -> Made {
        let (segments, slots, mut calls) = self.states.split();
        let segment = at_mut!(segments, k);
        let end = segment.end;
        let Some((before, after)) = slots.split_at_mut_checked(end) else { failed!() };
        let batch = if after.is_empty() { output } else { &mut at_mut!(after, 0).input };
        let failed = &self.failed;
        let (made, first) = if k == 0 {
            (Self::read_source(failed, &mut calls, context, batch), 0)
        } else {
            let input = &at!(before, segment.head).input;
            let made = Self::execute(failed, &mut calls, context, segment, resuming, input, batch);
            if made == Made::Pending {
                self.paused = Paused::Operator(k);
            }
            (made, segment.head + 1)
        };
        if made == Made::Batch {
            Self::transform(failed, &mut self.paused, k, &mut calls, context, (first, end), batch)
        } else {
            made
        }
    }

    fn resume_transform(
        &mut self,
        context: &mut Context,
        k: usize,
        first: usize,
        output: &mut RowBatch<'p>,
    ) -> Made {
        let (segments, slots, mut calls) = self.states.split();
        let end = at!(segments, k).end;
        let Some((_, after)) = slots.split_at_mut_checked(end) else { failed!() };
        let batch = if after.is_empty() { output } else { &mut at_mut!(after, 0).input };
        Self::transform(&self.failed, &mut self.paused, k, &mut calls, context, (first, end), batch)
    }

    /// Runs transforms `first` to `end` over `batch`.
    fn transform(
        failed: &Cell<Option<Error>>,
        paused: &mut Paused,
        k: usize,
        calls: &mut RunCalls<'_, 'p>,
        context: &mut Context,
        (first, end): (usize, usize),
        batch: &mut RowBatch,
    ) -> Made {
        let mut i = first;
        // No step gets a batch with no rows: it would do nothing with it, or
        // load values no one reads, and one served empty may have no columns.
        while !batch.selection().is_empty() {
            if i == end {
                return Made::Batch;
            }
            match calls.process(i, context, batch) {
                Ok(()) => {}
                Err(Error::Pending) => {
                    *paused = Paused::Transform(k, i);
                    return Made::Pending;
                }
                Err(error) => return Self::fail(failed, error),
            }
            i += 1;
        }
        Made::Nothing
    }

    fn read_source(
        failed: &Cell<Option<Error>>,
        calls: &mut RunCalls<'_, 'p>,
        context: &mut Context,
        batch: &mut RowBatch<'p>,
    ) -> Made {
        // Not reset here: the source resets it as it fills it.
        match calls.next(context, batch) {
            Ok(true) => Made::Batch,
            Ok(false) => Self::end(batch),
            Err(Error::Pending) => Made::Pending,
            Err(error) => Self::fail(failed, error),
        }
    }

    /// Ends a segment, freeing its last batch's buffers before what follows
    /// finishes.
    #[cold]
    fn end(batch: &mut RowBatch) -> Made {
        batch.reset(0);
        Made::End
    }

    /// Records that a step failed, and ends its segment.
    #[cold]
    fn fail(failed: &Cell<Option<Error>>, error: Error) -> Made {
        failed.set(Some(error));
        Made::End
    }

    /// Runs the operator heading `segment` once, on `input`.
    fn execute(
        failed: &Cell<Option<Error>>,
        calls: &mut RunCalls<'_, 'p>,
        context: &mut Context,
        segment: &mut Segment,
        resuming: bool,
        input: &RowBatch,
        output: &mut RowBatch<'p>,
    ) -> Made {
        let op = segment.head;
        let progress = match segment.status {
            Status::Done => return Self::end(output),
            Status::Ready => {
                if !resuming {
                    output.reset(0);
                }
                calls.execute(op, context, input, output)
            }
            Status::Ended => {
                if !resuming {
                    output.reset(0);
                }
                calls.finish(op, context, output)
            }
            Status::Waiting => failed!(),
        };
        let progress = match progress {
            Ok(progress) => progress,
            Err(Error::Pending) => return Made::Pending,
            Err(error) => return Self::fail(failed, error),
        };
        segment.status = *at!(at!(NEXT, progress as usize), segment.status as usize);
        // As in Perfetto, steps after an operator see only batches with rows.
        if output.selection().is_empty() { Made::Nothing } else { Made::Batch }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::buffer::Buffer;
    use alloc::rc::Rc;
    use alloc::vec::Vec;

    use super::*;
    use crate::allocator::Heap;

    /// How `plan` runs, as it explains it.
    fn explained(plan: &Pipeline<'_>) -> alloc::string::String {
        let mut out = alloc::string::String::new();
        plan.explain(&mut out).unwrap();
        out
    }

    use crate::column::{ColumnView, DataType};
    use crate::context::Context;
    use crate::env::Env;
    use crate::selection::Kept;
    use crate::step::{Breaker, DynOperator, DynTransform, Operator, Sink, Source, Transform};

    /// `after`, run after `breaker` of `input`'s rows, as a plan runs them:
    /// `input` ends in it, and `after` starts with the source that serves it.
    /// Returns the sinks the second reads, and it.
    pub(crate) fn after_breaker<'a, B: Breaker + 'a>(
        input: Pipeline<'a>,
        breaker: B,
        after: impl IntoIterator<Item = Step<'a>, IntoIter: ExactSizeIterator>,
    ) -> (Sinks<'a>, Pipeline<'a>) {
        let env = Env::current();
        let mut sinks = Sinks::new(env).unwrap();
        let sink = DynSink::new(env, breaker).unwrap();
        let breaker = sinks.add_breaker(input, sink).unwrap();
        let served = DynSource::new(env, Served(breaker)).unwrap();
        let steps = SmallVec::fixed_from(env, after.into_iter()).unwrap();
        (sinks, Pipeline::with_dependencies(served, steps, SmallVec::fixed(env, 0).unwrap()))
    }

    fn int64s(values: &[i64]) -> ColumnView {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, values.len() * 8).unwrap();
        buffer.as_mut_slice::<i64>().copy_from_slice(values);
        ColumnView::new(&mut crate::context::EvalContext::new(env), DataType::Int64, buffer, None)
            .unwrap()
    }

    /// `batches` batches of two rows, with two columns, `[2i, 2i + 1]` and
    /// their negations.
    struct Numbers {
        batches: i64,
    }

    impl Source for Numbers {
        const NAME: &'static str = "Numbers";
        type State = i64;

        fn new_state(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn next(&self, _: &mut Context, i: &mut i64, batch: &mut RowBatch) -> Result<bool, Error> {
            if *i == self.batches {
                return Ok(false);
            }
            batch.reset(2);
            let first = *i * 2;
            assert!(batch.push_column(Env::current(), int64s(&[first, first + 1])).is_ok());
            assert!(batch.push_column(Env::current(), int64s(&[-first, -first - 1])).is_ok());
            *i += 1;
            Ok(true)
        }
    }

    struct Reverse;

    impl Transform for Reverse {
        const NAME: &'static str = "Reverse";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn process(&self, _: &mut Context, (): &mut (), batch: &mut RowBatch) -> Result<(), Error> {
            let count = batch.column_count();
            let reversed: Vec<ColumnView> =
                (0..count).rev().map(|i| batch.column(i).clone()).collect();
            for (i, column) in (0..).zip(reversed) {
                batch.set_column(i, column);
            }
            Ok(())
        }
    }

    /// Adds the batch's position in the run as a column. The state holds
    /// `live`, to check states are dropped.
    struct Position {
        live: Rc<()>,
    }

    impl Transform for Position {
        const NAME: &'static str = "Position";
        type State = (i64, Rc<()>);

        fn new_state(&self, _: &mut Context) -> Result<(i64, Rc<()>), Error> {
            Ok((0, self.live.clone()))
        }

        fn process(
            &self,
            _: &mut Context,
            (position, _): &mut (i64, Rc<()>),
            batch: &mut RowBatch,
        ) -> Result<(), Error> {
            let column = int64s(&alloc::vec![*position; batch.row_count() as usize]);
            assert!(batch.push_column(Env::current(), column).is_ok());
            *position += 1;
            Ok(())
        }
    }

    /// Empties every other batch.
    struct SkipOdd;

    impl Transform for SkipOdd {
        const NAME: &'static str = "SkipOdd";
        type State = bool;

        fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
            Ok(false)
        }

        fn process(
            &self,
            _: &mut Context,
            odd: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<(), Error> {
            if *odd {
                batch.reset(0);
            }
            *odd = !*odd;
            Ok(())
        }
    }

    /// Keeps the rows whose first column is even.
    struct KeepEven;

    impl Transform for KeepEven {
        const NAME: &'static str = "KeepEven";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn process(&self, _: &mut Context, (): &mut (), batch: &mut RowBatch) -> Result<(), Error> {
            let column = batch.column(0).clone();
            batch.selection_mut().retain(|row| column.int64s()[row as usize] % 2 == 0);
            Ok(())
        }
    }

    /// Keeps no rows.
    struct KeepNone;

    impl Transform for KeepNone {
        const NAME: &'static str = "KeepNone";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn process(&self, _: &mut Context, (): &mut (), batch: &mut RowBatch) -> Result<(), Error> {
            batch.selection_mut().retain(|_| false);
            Ok(())
        }
    }

    /// One batch of one row, its column's values allocated from `live`.
    struct Counted<'a> {
        live: &'a Env,
    }

    impl Source for Counted<'_> {
        const NAME: &'static str = "Counted";
        type State = bool;

        fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            _: &mut Context,
            made: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let env = Env::current();
            if *made {
                return Ok(false);
            }
            *made = true;
            batch.reset(1);
            let values = Buffer::allocate(self.live, 8).unwrap();
            let column = ColumnView::new(
                &mut crate::context::EvalContext::new(env),
                DataType::Int64,
                values,
                None,
            )
            .unwrap();
            assert!(batch.push_column(env, column).is_ok());
            Ok(true)
        }
    }

    /// Outputs nothing, and checks when it finishes that nothing allocated
    /// from `live` is held: it uses only `empty` bytes.
    struct Released<'a> {
        live: &'a Env,
        empty: usize,
    }

    impl Operator for Released<'_> {
        const NAME: &'static str = "Released";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn execute(
            &self,
            _: &mut Context,
            (): &mut (),
            _: &RowBatch,
            _: &mut RowBatch,
        ) -> Result<Progress, Error> {
            Ok(Progress::NeedInput)
        }

        fn finish(
            &self,
            _: &mut Context,
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<Progress, Error> {
            assert_eq!(self.live.used(), self.empty);
            Ok(Progress::NeedInput)
        }
    }

    /// Outputs each input a row at a time.
    struct Split;

    impl Operator for Split {
        const NAME: &'static str = "Split";
        type State = u32;

        fn new_state(&self, _: &mut Context) -> Result<u32, Error> {
            Ok(0)
        }

        fn execute(
            &self,
            _: &mut Context,
            row: &mut u32,
            input: &RowBatch,
            output: &mut RowBatch,
        ) -> Result<Progress, Error> {
            output.reset(1);
            for column in 0..input.column_count() {
                assert!(
                    output.push_column(Env::current(), input.column(column).slice(*row, 1)).is_ok()
                );
            }
            *row += 1;
            if *row < input.row_count() {
                return Ok(Progress::MoreOutput);
            }
            *row = 0;
            Ok(Progress::NeedInput)
        }

        fn finish(
            &self,
            _: &mut Context,
            _: &mut u32,
            _: &mut RowBatch,
        ) -> Result<Progress, Error> {
            Ok(Progress::NeedInput)
        }
    }

    /// Outputs one row, the sum of its input's first column, once the input
    /// ends.
    struct Sum;

    impl Operator for Sum {
        const NAME: &'static str = "Sum";
        type State = i64;

        fn new_state(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn execute(
            &self,
            _: &mut Context,
            sum: &mut i64,
            input: &RowBatch,
            _: &mut RowBatch,
        ) -> Result<Progress, Error> {
            *sum += input.column(0).int64s().iter().sum::<i64>();
            Ok(Progress::NeedInput)
        }

        fn finish(
            &self,
            _: &mut Context,
            sum: &mut i64,
            output: &mut RowBatch,
        ) -> Result<Progress, Error> {
            output.reset(1);
            assert!(output.push_column(Env::current(), int64s(&[*sum])).is_ok());
            Ok(Progress::NeedInput)
        }
    }

    /// Allocates its state, a number, from the run's `Env`, or fails to
    /// if `fail`.
    struct Boxed {
        fail: bool,
    }

    impl Transform for Boxed {
        const NAME: &'static str = "Boxed";
        type State = crate::containers::Box<i64>;

        fn new_state(&self, context: &mut Context) -> Result<Self::State, Error> {
            if self.fail {
                return Err(Error::OutOfMemory);
            }
            Ok(crate::containers::Box::new(context.env(), 7)?)
        }

        fn process(
            &self,
            _: &mut Context,
            number: &mut Self::State,
            batch: &mut RowBatch,
        ) -> Result<(), Error> {
            let column = int64s(&alloc::vec![**number; batch.row_count() as usize]);
            assert!(batch.push_column(Env::current(), column).is_ok());
            Ok(())
        }
    }

    /// Outputs its input's first column backwards, two rows at a time.
    struct Backwards;

    impl Breaker for Backwards {
        const NAME: &'static str = "Backwards";
        type State = Vec<i64>;

        fn new_state(&self, _: &mut Context) -> Result<Vec<i64>, Error> {
            Ok(Vec::new())
        }

        fn consume(
            &self,
            _: &mut Context,
            values: &mut Vec<i64>,
            input: &RowBatch,
        ) -> Result<(), Error> {
            let column = input.column(0).int64s();
            match input.selection().kept() {
                Kept::Prefix => {
                    values.extend_from_slice(&column[..input.selection().len() as usize]);
                }
                Kept::None => {}
                Kept::Select(rows) => {
                    values.extend(rows.iter().map(|&row| column[usize::from(row)]));
                }
            }
            Ok(())
        }

        fn finalize(&self, _: &mut Context, values: &mut Vec<i64>) -> Result<(), Error> {
            values.reverse();
            Ok(())
        }

        fn serve(
            &self,
            _: &mut Context,
            values: &mut Vec<i64>,
            output: &mut RowBatch,
        ) -> Result<bool, Error> {
            let n = values.len().min(2);
            output.reset(u32::try_from(n).unwrap());
            assert!(output.push_column(Env::current(), int64s(&values[..n])).is_ok());
            values.drain(..n);
            Ok(!values.is_empty())
        }
    }

    /// Fails on its second batch, as a step reading damaged data would.
    struct FailSecond;

    impl Transform for FailSecond {
        const NAME: &'static str = "FailSecond";
        type State = bool;

        fn new_state(&self, _: &mut Context) -> Result<bool, Error> {
            Ok(false)
        }

        fn process(&self, _: &mut Context, seen: &mut bool, _: &mut RowBatch) -> Result<(), Error> {
            if *seen {
                return Err(Error::Corrupt);
            }
            *seen = true;
            Ok(())
        }
    }

    /// The sum of the first column of what it consumes. It counts in
    /// `builds` how many times it's finalized.
    struct Total<'a> {
        builds: &'a Cell<u32>,
    }

    impl Sink for Total<'_> {
        const NAME: &'static str = "Total";
        type State = i64;
        type Local = i64;

        fn new_state(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn new_local(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn consume(&self, _: &mut Context, sum: &mut i64, input: &RowBatch) -> Result<(), Error> {
            *sum += input.column(0).int64s().iter().sum::<i64>();
            Ok(())
        }

        fn combine(&self, _: &mut Context, total: &mut i64, sum: &mut i64) -> Result<(), Error> {
            *total += *sum;
            Ok(())
        }

        fn finalize(&self, _: &mut Context, _: &mut i64) -> Result<(), Error> {
            self.builds.set(self.builds.get() + 1);
            Ok(())
        }
    }

    /// Adds a column of sink `total`'s sum to each batch.
    struct WithTotal<'a> {
        total: SinkId<Total<'a>>,
    }

    impl Operator for WithTotal<'_> {
        const NAME: &'static str = "WithTotal";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn execute(
            &self,
            context: &mut Context,
            (): &mut (),
            input: &RowBatch,
            output: &mut RowBatch,
        ) -> Result<Progress, Error> {
            let total = with_built(context, self.total, |_, _, total| *total)?;
            output.copy_from(context.env(), input)?;
            let column = int64s(&alloc::vec![total; input.row_count() as usize]);
            assert!(output.push_column(context.env(), column).is_ok());
            Ok(Progress::NeedInput)
        }

        fn finish(
            &self,
            _: &mut Context,
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<Progress, Error> {
            Ok(Progress::NeedInput)
        }
    }

    /// Each batch's rows, as lists of values.
    fn batches(execution: &mut Execution) -> Vec<Vec<Vec<i64>>> {
        let mut batch = RowBatch::new();
        let mut batches = Vec::new();
        while execution.next(&mut batch).unwrap() {
            let rows = (0..batch.row_count() as usize).map(|row| {
                (0..batch.column_count()).map(|i| batch.column(i).int64s()[row]).collect()
            });
            batches.push(rows.collect());
        }
        batches
    }

    fn transform<'a>(transform: impl Transform + 'a) -> Step<'a> {
        let env = Env::current();
        Step::Transform(DynTransform::new(env, transform).unwrap())
    }

    fn operator<'a>(operator: impl Operator + 'a) -> Step<'a> {
        let env = Env::current();
        Step::Operator(DynOperator::new(env, operator).unwrap())
    }

    fn pipeline<'a>(
        source: impl Source + 'a,
        steps: impl IntoIterator<Item = Step<'a>>,
    ) -> Pipeline<'a> {
        let env = Env::current();
        with_source(DynSource::new(env, source).unwrap(), steps)
    }

    /// `steps` after `inner`, run as a source.
    fn nested<'a>(
        inner: &'a Pipeline<'a>,
        steps: impl IntoIterator<Item = Step<'a>>,
    ) -> Pipeline<'a> {
        let env = Env::current();
        with_source(inner.as_source(env).unwrap(), steps)
    }

    fn with_source<'a>(
        source: DynSource<'a>,
        steps: impl IntoIterator<Item = Step<'a>>,
    ) -> Pipeline<'a> {
        let env = Env::current();
        let mut owned = crate::containers::SmallVec::new(env, 8).unwrap();
        for step in steps {
            assert!(owned.push(step).is_ok());
        }
        Pipeline::with_dependencies(source, owned, SmallVec::fixed(env, 0).unwrap())
    }

    #[test]
    fn runs_a_source_alone() {
        let pipeline = pipeline(Numbers { batches: 2 }, []);
        let expected = [[[0, 0], [1, -1]], [[2, -2], [3, -3]]];
        let query = Env::current();
        assert_eq!(batches(&mut pipeline.start(query, None).unwrap()), expected);
    }

    #[test]
    fn transforms_each_batch_in_order() {
        let position = Position { live: Rc::new(()) };
        let pipeline = pipeline(Numbers { batches: 2 }, [transform(Reverse), transform(position)]);
        let expected = [[[0, 0, 0], [-1, 1, 0]], [[-2, 2, 1], [-3, 3, 1]]];
        let query = Env::current();
        assert_eq!(batches(&mut pipeline.start(query, None).unwrap()), expected);
    }

    #[test]
    fn operators_output_more_than_once_for_an_input() {
        let position = Position { live: Rc::new(()) };
        let pipeline = pipeline(Numbers { batches: 2 }, [operator(Split), transform(position)]);
        let expected = [[[0, 0, 0]], [[1, -1, 1]], [[2, -2, 2]], [[3, -3, 3]]];
        let query = Env::current();
        assert_eq!(batches(&mut pipeline.start(query, None).unwrap()), expected);
    }

    #[test]
    fn operators_finish_after_their_input_ends() {
        let steps = [operator(Split), transform(SkipOdd), operator(Sum)];
        let pipeline = pipeline(Numbers { batches: 3 }, steps);
        let query = Env::current();
        assert_eq!(batches(&mut pipeline.start(query, None).unwrap()), [[[2 + 4]]]);
    }

    #[test]
    fn operators_finish_without_their_last_input() {
        let live = Env::new(crate::env::Memory::new(Heap, usize::MAX)).unwrap();
        let empty = live.used();
        let released = Released { live: &live, empty };
        let pipeline = pipeline(Counted { live: &live }, [operator(released)]);
        assert!(batches(&mut pipeline.start(Env::current(), None).unwrap()).is_empty());
    }

    #[test]
    fn breakers_output_once_their_input_ends() {
        let input = pipeline(Numbers { batches: 3 }, []);
        let (sinks, pipeline) = after_breaker(input, Backwards, []);
        assert_eq!(explained(&pipeline), "Served");
        let query = Env::current();
        assert_eq!(
            batches(&mut pipeline.start_with_sinks(query, None, &sinks, None, &[]).unwrap()),
            [[[5], [4]], [[3], [2]], [[1], [0]]]
        );
    }

    #[test]
    fn steps_after_a_source_see_only_batches_with_rows() {
        let input = pipeline(Numbers { batches: 3 }, []);
        let (sinks, pipeline) = after_breaker(input, Backwards, [transform(SkipOdd)]);
        let query = Env::current();
        let mut execution = pipeline.start_with_sinks(query, None, &sinks, None, &[]).unwrap();
        assert_eq!(batches(&mut execution), [[[5], [4]], [[1], [0]]]);
    }

    #[test]
    fn each_run_has_its_own_state() {
        let live = Rc::new(());
        let position = Position { live: live.clone() };
        let pipeline = pipeline(Numbers { batches: 2 }, [operator(Split), transform(position)]);

        let query = Env::current();
        let mut first = pipeline.start(query, None).unwrap();
        let query = Env::current();
        let mut second = pipeline.start(query, None).unwrap();
        assert_eq!(batches(&mut first), batches(&mut second));
        // Ours, the pipeline's step, and a state for each run.
        assert_eq!(Rc::strong_count(&live), 4);
        drop((first, second));
        assert_eq!(Rc::strong_count(&live), 2);
        drop(pipeline);
        assert_eq!(Rc::strong_count(&live), 1);
    }

    #[test]
    fn states_allocate_and_can_fail() {
        let boxed = pipeline(Numbers { batches: 1 }, [transform(Boxed { fail: false })]);
        let query = Env::current();
        assert_eq!(batches(&mut boxed.start(query, None).unwrap()), [[[0, 0, 7], [1, -1, 7]]]);

        // The states made before the one that fails are dropped.
        let live = Rc::new(());
        let position = Position { live: live.clone() };
        let steps = [transform(position), transform(Boxed { fail: true })];
        let failing = pipeline(Numbers { batches: 1 }, steps);
        let query = Env::current();
        assert!(failing.start(query, None).is_err());
        assert_eq!(Rc::strong_count(&live), 2);
    }

    #[test]
    fn passes_selections_on_and_skips_batches_with_none() {
        let even = pipeline(Numbers { batches: 3 }, [transform(KeepEven), transform(KeepEven)]);
        let query = Env::current();
        let mut execution = even.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        let mut kept = alloc::vec::Vec::new();
        while execution.next(&mut batch).unwrap() {
            let Kept::Select(rows) = batch.selection().kept() else { panic!("not narrowed") };
            kept.extend(rows.iter().map(|&row| batch.column(0).int64s()[row as usize]));
        }
        // Each batch has 2i and 2i + 1, so one row of each is kept.
        assert_eq!(kept, [0, 2, 4]);

        let none = pipeline(Numbers { batches: 3 }, [transform(KeepNone)]);
        let query = Env::current();
        assert!(!none.start(query, None).unwrap().next(&mut RowBatch::new()).unwrap());
        // Steps after one that keeps no rows don't run: this one would fail.
        let stopped =
            pipeline(Numbers { batches: 3 }, [transform(KeepNone), transform(FailSecond)]);
        assert_eq!(stopped.start(query, None).unwrap().next(&mut RowBatch::new()), Ok(false));
    }

    #[test]
    fn a_failing_step_ends_the_run() {
        let failing = pipeline(Numbers { batches: 3 }, [transform(FailSecond)]);
        let query = Env::current();
        let mut execution = failing.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        assert_eq!(execution.next(&mut batch), Ok(true));
        assert_eq!(execution.next(&mut batch), Err(Error::Corrupt));
        // Rows aren't skipped: the run stays failed.
        assert_eq!(execution.next(&mut batch), Err(Error::Corrupt));
    }

    /// Interns `string` in the run's string pool, checking it's numbered
    /// `number`.
    struct Interns {
        string: &'static [u8],
        number: u32,
    }

    impl Transform for Interns {
        const NAME: &'static str = "Interns";
        type State = ();

        fn new_state(&self, _: &mut Context) -> Result<(), Error> {
            Ok(())
        }

        fn process(
            &self,
            context: &mut Context,
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<(), Error> {
            let env = context.env();
            let (_, number) = context.string_pool()?.intern_numbered(env, self.string)?;
            assert_eq!(number, self.number);
            Ok(())
        }
    }

    #[test]
    fn runs_a_pipeline_as_a_source() {
        // As its steps would run after its source, before the others.
        let flat = pipeline(Numbers { batches: 2 }, [transform(Reverse), operator(Split)]);
        let inner = pipeline(Numbers { batches: 2 }, [transform(Reverse)]);
        let split = nested(&inner, [operator(Split)]);
        assert_eq!(explained(&split), "Pipeline | Split");
        let query = Env::current();
        let expected = batches(&mut flat.start(query, None).unwrap());
        assert_eq!(batches(&mut split.start(query, None).unwrap()), expected);
    }

    #[test]
    fn a_pipeline_as_a_source_runs_on_its_callers_context() {
        let live = Rc::new(());
        let position = Position { live: live.clone() };
        let steps = [transform(position), transform(Interns { string: b"x", number: 0 })];
        let inner = pipeline(Numbers { batches: 1 }, steps);
        // The outer run's pool already has the inner run's string.
        let outer = nested(&inner, [transform(Interns { string: b"y", number: 1 })]);
        let query = Env::current();
        let mut execution = outer.start(query, None).unwrap();
        assert_eq!(batches(&mut execution).len(), 1);
        // Ours, the inner pipeline's step, and its run's state, dropped
        // with the outer run.
        assert_eq!(Rc::strong_count(&live), 3);
        drop(execution);
        assert_eq!(Rc::strong_count(&live), 2);

        // A failure within it ends the run it's in.
        let failing = pipeline(Numbers { batches: 3 }, [transform(FailSecond)]);
        let outer = nested(&failing, [operator(Sum)]);
        let mut execution = outer.start(query, None).unwrap();
        assert_eq!(execution.next(&mut RowBatch::new()), Err(Error::Corrupt));
    }

    #[test]
    fn builds_a_sink_once_when_first_read() {
        let (env, builds) = (Env::current(), Cell::new(0));
        let built = pipeline(Numbers { batches: 2 }, []);
        let mut sinks = Sinks::new(env).unwrap();
        let total = sinks.add(env, built, Total { builds: &builds }).unwrap();
        let reads = pipeline(Numbers { batches: 2 }, [operator(WithTotal { total })]);
        let mut execution = reads.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        // 0 + 1 + 2 + 3, built once for both batches.
        let expected = [[[0, 0, 6], [1, -1, 6]], [[2, -2, 6], [3, -3, 6]]];
        assert_eq!(batches(&mut execution), expected);
        assert_eq!(builds.get(), 1);
        // A step with no input never reads it, so it isn't built.
        let empty = pipeline(Numbers { batches: 0 }, [operator(WithTotal { total })]);
        let mut execution = empty.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        assert!(batches(&mut execution).is_empty());
        assert_eq!(builds.get(), 1);
    }

    #[test]
    fn operators_dont_finish_after_a_failure_before_them() {
        let failing = pipeline(Numbers { batches: 3 }, [transform(FailSecond), operator(Sum)]);
        let query = Env::current();
        let mut execution = failing.start(query, None).unwrap();
        let mut batch = RowBatch::new();
        // A sum of the first batch alone would be wrong.
        assert_eq!(execution.next(&mut batch), Err(Error::Corrupt));
    }

    struct WaitingNumbers {
        numbers: Numbers,
        file: u32,
    }

    impl Source for WaitingNumbers {
        const NAME: &'static str = "WaitingNumbers";
        type State = i64;

        fn new_state(&self, _: &mut Context) -> Result<i64, Error> {
            Ok(0)
        }

        fn next<'s>(
            &'s self,
            context: &mut Context,
            state: &mut i64,
            batch: &mut RowBatch<'s>,
        ) -> Result<bool, Error> {
            if *state >= self.numbers.batches {
                return Ok(false);
            }
            let offset = (*state).cast_unsigned() * 8;
            let plan = [crate::bytes::ByteRange { offset, len: 8 }];
            let buf = context.scan().read_bytes(self.file, offset, 8, 0, &plan)?;
            assert_eq!(buf.as_slice::<u8>(), &offset.to_le_bytes());
            self.numbers.next(context, state, batch)
        }
    }

    struct WaitingTransform {
        file: u32,
    }

    impl Transform for WaitingTransform {
        const NAME: &'static str = "WaitingTransform";
        type State = u64;

        fn new_state(&self, _: &mut Context) -> Result<u64, Error> {
            Ok(0)
        }

        fn process(
            &self,
            context: &mut Context,
            offset: &mut u64,
            _batch: &mut RowBatch,
        ) -> Result<(), Error> {
            let buf = context.scan().read_bytes(self.file, *offset, 8, 0, &[])?;
            assert_eq!(buf.as_slice::<u8>(), &offset.to_le_bytes());
            *offset += 8;
            Ok(())
        }
    }

    #[test]
    fn waits_on_need_bytes_in_sources_transforms_and_sinks() {
        fn with_steps<'a>(
            env: &Env,
            source: WaitingNumbers,
            extra: impl IntoIterator<Item = Step<'a>>,
            sink: u32,
        ) -> Pipeline<'a> {
            let mut steps = SmallVec::new(env, 8).unwrap();
            for step in extra {
                steps.push(step).unwrap();
            }
            let mut deps = SmallVec::new(env, 8).unwrap();
            deps.push(Dependency::BeforeSegment { segment: 1, sink }).unwrap();
            Pipeline::with_dependencies(DynSource::new(env, source).unwrap(), steps, deps)
        }
        let (env, builds_a, builds_b) = (Env::current(), Cell::new(0), Cell::new(0));
        let mut sinks = Sinks::new(env).unwrap();
        let pipe_a = pipeline(WaitingNumbers { numbers: Numbers { batches: 2 }, file: 1 }, []);
        let sink_a = sinks.add(env, pipe_a, Total { builds: &builds_a }).unwrap();
        let pipe_b = with_steps(
            env,
            WaitingNumbers { numbers: Numbers { batches: 2 }, file: 2 },
            [operator(WithTotal { total: sink_a })],
            sink_a.index(),
        );
        let sink_b = sinks.add(env, pipe_b, Total { builds: &builds_b }).unwrap();
        let outer = with_steps(
            env,
            WaitingNumbers { numbers: Numbers { batches: 2 }, file: 3 },
            [transform(WaitingTransform { file: 4 }), operator(WithTotal { total: sink_b })],
            sink_b.index(),
        );
        let mut execution = outer.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        let (mut reads, mut out) = (0, Vec::new());
        loop {
            match execution.step().unwrap() {
                RunStep::NeedBytes(mut req) => {
                    reads += 1;
                    let offset = req.offset();
                    if req.file() != 4 {
                        assert_eq!(req.plan(), &[crate::bytes::ByteRange { offset, len: 8 }]);
                    }
                    req.dst().copy_from_slice(&offset.to_le_bytes());
                    req.complete();
                }
                RunStep::Batch(batch) => {
                    let rows = (0..batch.selection().len() as usize)
                        .map(|r| {
                            (0..batch.column_count())
                                .map(|c| batch.column(c).int64s()[r])
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    out.push(rows);
                }
                RunStep::Done => break,
            }
        }
        assert_eq!((reads, builds_a.get(), builds_b.get()), (8, 1, 1));
        assert_eq!(out, [[[0, 0, 6], [1, -1, 6]], [[2, -2, 6], [3, -3, 6]]]);
        let empty = with_steps(
            env,
            WaitingNumbers { numbers: Numbers { batches: 0 }, file: 5 },
            [operator(WithTotal { total: sink_b })],
            sink_b.index(),
        );
        let mut execution = empty.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        assert!(matches!(execution.step().unwrap(), RunStep::Done));
        assert_eq!(builds_b.get(), 1);
    }

    #[test]
    fn waits_on_need_bytes_in_operator_finish_without_resetting_output() {
        struct AppendStream {
            right: BreakerId,
        }
        impl Operator for AppendStream {
            const NAME: &'static str = "AppendStream";
            type State = ();
            fn new_state(&self, _: &mut Context) -> Result<(), Error> {
                Ok(())
            }
            fn execute(
                &self,
                context: &mut Context,
                (): &mut (),
                input: &RowBatch,
                output: &mut RowBatch,
            ) -> Result<Progress, Error> {
                output.copy_from(context.env(), input)?;
                Ok(Progress::NeedInput)
            }
            fn finish(
                &self,
                context: &mut Context,
                (): &mut (),
                output: &mut RowBatch,
            ) -> Result<Progress, Error> {
                if crate::erase::poll_stream(context, self.right, output)? {
                    Ok(Progress::MoreOutput)
                } else {
                    Ok(Progress::Done)
                }
            }
        }
        let env = Env::current();
        let mut sinks = Sinks::new(env).unwrap();
        // Right stream has both a suspending source and a suspending transform
        // in its final segment, so `output` already holds rows when the
        // transform suspends on `Error::Pending`.
        let right_pipe = pipeline(
            WaitingNumbers { numbers: Numbers { batches: 2 }, file: 1 },
            [transform(WaitingTransform { file: 2 })],
        );
        let right = sinks.add_stream(right_pipe).unwrap();
        let outer = pipeline(Numbers { batches: 1 }, [operator(AppendStream { right })]);
        let mut execution = outer.start_with_sinks(env, None, &sinks, None, &[]).unwrap();
        let (mut reads, mut out) = (0, Vec::new());
        loop {
            match execution.step().unwrap() {
                RunStep::NeedBytes(mut req) => {
                    reads += 1;
                    let offset = req.offset();
                    req.dst().copy_from_slice(&offset.to_le_bytes());
                    req.complete();
                }
                RunStep::Batch(batch) => {
                    let rows = (0..batch.selection().len() as usize)
                        .map(|r| batch.column(0).int64s()[r])
                        .collect::<Vec<_>>();
                    out.push(rows);
                }
                RunStep::Done => break,
            }
        }
        assert_eq!(reads, 4);
        assert_eq!(out, [[0, 1], [0, 1], [2, 3]]);
    }
}
