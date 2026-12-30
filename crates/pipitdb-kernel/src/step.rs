//! The steps of a pipeline: `Source`, `Transform` and `Operator`, and
//! `DynSource`, `DynTransform` and `DynOperator`, the forms a pipeline stores.
//!
//! A step is a plan node: read-only while it runs. What changes lives in its
//! `State`, which each run creates. What a run's steps share is its
//! `Context`, passed to each.
//!
//! A step fails, with an `Error`, if it can't allocate what it needs or
//! read its data, which ends the run.

use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::column::{ColumnView, DataType};
use crate::containers::SmallVec;
use crate::context::Context;
use crate::env::Env;
use crate::erase::{
    Erased, Opaque, OperatorTable, SinkTable, SourceTable, StateInfo, TransformTable, ValueRef,
};
use crate::error::Error;
use crate::row_batch::RowBatch;

/// Produces the batches a pipeline runs over.
pub trait Source {
    /// What a query's explanation calls it, such as `Filter`.
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    /// Resets `batch`, which holds the last batch, and fills it, or returns
    /// false when no batches are left. Its columns may view what the source
    /// holds.
    fn next<'s>(
        &'s self,
        context: &mut Context,
        state: &mut Self::State,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error>;
}

/// Changes each batch in place, such as by keeping some of its columns.
pub trait Transform {
    /// What a query's explanation calls it, such as `Filter`.
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    fn process(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        batch: &mut RowBatch,
    ) -> Result<(), Error>;
}

/// Turns input batches into output batches, for steps that hold rows back or
/// output more than one batch for an input.
pub trait Operator {
    /// What a query's explanation calls it, such as `Filter`.
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    /// Called once a run's states are made, from its first operator, until
    /// one returns `Done`: it will output nothing, whatever its input, so
    /// nothing before it runs. Those after it aren't called, and finish
    /// with no input. By default, it may output rows.
    fn start(&self, _: &mut Context, _: &mut Self::State) -> Result<Progress, Error> {
        Ok(Progress::NeedInput)
    }

    /// `output` is empty when called.
    fn execute(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error>;

    /// Called after the last input, to output the rows held back, if any.
    /// Required, so an operator that holds rows can't drop them by default.
    fn finish(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<Progress, Error>;
}

/// Holds back every row of its input, then outputs rows made from them, such
/// as a sort or an aggregation: the sink of the pipeline it consumes, which
/// it finalizes once that ends, and served by the source of the next.
pub trait Breaker {
    /// What a query's explanation calls it, such as `Filter`.
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    fn consume(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        input: &RowBatch,
    ) -> Result<(), Error>;

    /// Called once, after every input is consumed.
    fn finalize(&self, context: &mut Context, state: &mut Self::State) -> Result<(), Error>;

    /// Fills `output`, which is empty when called, with the next rows,
    /// returning whether any are left after them.
    fn serve(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<bool, Error>;
}

/// A breaker is the sink of the pipeline it consumes: one run's state. A
/// `Served` source serves it, as the next pipeline's.
impl<B: Breaker> Sink for B {
    const NAME: &'static str = B::NAME;
    type State = Option<B::State>;
    type Local = Option<B::State>;

    fn new_state(&self, _: &mut Context) -> Result<Self::State, Error> {
        Ok(None)
    }

    fn new_local(&self, context: &mut Context) -> Result<Self::Local, Error> {
        Ok(Some(Breaker::new_state(self, context)?))
    }

    fn consume(
        &self,
        context: &mut Context,
        local: &mut Self::Local,
        input: &RowBatch,
    ) -> Result<(), Error> {
        let Some(local) = local else { failed!() };
        Breaker::consume(self, context, local, input)
    }

    fn combine(
        &self,
        _: &mut Context,
        state: &mut Self::State,
        local: &mut Self::Local,
    ) -> Result<(), Error> {
        check!(state.is_none());
        *state = local.take();
        Ok(())
    }

    fn finalize(&self, context: &mut Context, state: &mut Self::State) -> Result<(), Error> {
        let Some(state) = state else { failed!() };
        Breaker::finalize(self, context, state)
    }

    fn serve(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let Some(state) = state else { failed!() };
        Breaker::serve(self, context, state, output)
    }
}

/// Consumes every batch of the pipeline it ends, building what a step of
/// another pipeline reads once it's finalized, such as a join's hash table
/// of its build side. Each run of the pipeline consumes into a local state
/// of its own, combined into the shared one when that run ends.
pub trait Sink {
    /// What a query's explanation calls it, such as `Filter`.
    const NAME: &'static str;

    /// What it builds, which what reads it gets once it's finalized.
    type State;
    /// What a run of its pipeline builds, until it's combined.
    type Local;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    fn new_local(&self, context: &mut Context) -> Result<Self::Local, Error>;

    fn consume(
        &self,
        context: &mut Context,
        local: &mut Self::Local,
        input: &RowBatch,
    ) -> Result<(), Error>;

    /// Moves what `local` holds into `state`, once its run ends. `local` is
    /// dropped after.
    fn combine(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        local: &mut Self::Local,
    ) -> Result<(), Error>;

    /// Called once, after every run is combined.
    fn finalize(&self, context: &mut Context, state: &mut Self::State) -> Result<(), Error>;

    /// As `Breaker::serve`, for a sink that's a breaker.
    fn serve(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        let _ = (context, state, output);
        failed!()
    }
}

/// What an operator did with its input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Progress {
    /// The output holds everything left for this input, maybe nothing.
    NeedInput,
    /// The output holds some of it. Call again with the same input.
    MoreOutput,
    /// The output holds the last rows it will make, maybe none: it needs no
    /// more input, nor to finish, so nothing before it runs again.
    Done,
}

/// A step after a pipeline's source.
pub enum Step<'a> {
    Transform(DynTransform<'a>),
    Operator(DynOperator<'a>),
}

/// A step type's name, which only builds that explain queries keep.
#[derive(Clone, Copy)]
pub struct Name(#[cfg(any(test, feature = "explain"))] pub(crate) &'static str);

impl Name {
    pub(crate) const fn new(name: &'static str) -> Name {
        #[cfg(not(any(test, feature = "explain")))]
        let _ = name;
        Name(
            #[cfg(any(test, feature = "explain"))]
            name,
        )
    }
}

pub type DynSource<'a> = Erased<'a, SourceTable<'static, Opaque, Opaque>>;
pub type DynTransform<'a> = Erased<'a, TransformTable<Opaque, Opaque>>;
pub type DynOperator<'a> = Erased<'a, OperatorTable<Opaque, Opaque>>;
pub type DynSink<'a> = Erased<'a, SinkTable<Opaque, Opaque, Opaque>>;

/// Holds `T`'s table.
struct Functions<'a, T>(PhantomData<(&'a (), T)>);

impl<'a, T: Source + 'a> Functions<'a, T> {
    const SOURCE: SourceTable<'a, T, T::State> = SourceTable {
        name: Name::new(T::NAME),
        state: StateInfo::new(),
        new_state: |source, context, state| Ok(state.write(source.new_state(context)?)),
        next: |source, context, mut state, batch| {
            let source: &'a T = ValueRef::get(source);
            source.next(context, &mut state, batch)
        },
    };
}

impl<'a, T: Transform + 'a> Functions<'a, T> {
    const TRANSFORM: TransformTable<T, T::State> = TransformTable {
        name: Name::new(T::NAME),
        state: StateInfo::new(),
        new_state: |transform, context, state| Ok(state.write(transform.new_state(context)?)),
        process: |transform, context, mut state, batch| {
            transform.process(context, &mut state, batch)
        },
    };
}

impl<'a, T: Operator + 'a> Functions<'a, T> {
    const OPERATOR: OperatorTable<T, T::State> = OperatorTable {
        name: Name::new(T::NAME),
        state: StateInfo::new(),
        new_state: |operator, context, state| Ok(state.write(operator.new_state(context)?)),
        start: |operator, context, mut state| operator.start(context, &mut state),
        execute: |operator, context, mut state, input, output| {
            operator.execute(context, &mut state, input, output)
        },
        finish: |operator, context, mut state, output| operator.finish(context, &mut state, output),
    };
}

impl<'a, T: Sink + 'a> Functions<'a, T> {
    const SINK: SinkTable<T, T::State, T::Local> = SinkTable {
        name: Name::new(T::NAME),
        state: StateInfo::new(),
        new_state: |sink, context, state| Ok(state.write(sink.new_state(context)?)),
        local: StateInfo::new(),
        new_local: |sink, context, local| Ok(local.write(sink.new_local(context)?)),
        consume: |sink, context, mut local, input| sink.consume(context, &mut local, input),
        combine: |sink, context, mut state, mut local| {
            sink.combine(context, &mut state, &mut local)
        },
        finalize: |sink, context, mut state| sink.finalize(context, &mut state),
        serve: |sink, context, mut state, output| sink.serve(context, &mut state, output),
    };
}

impl<'a> DynSource<'a> {
    pub fn new<T: Source + 'a>(env: &Env, source: T) -> Result<DynSource<'a>, AllocError> {
        Erased::with_table(env, source, &Functions::<'a, T>::SOURCE)
    }
}

impl<'a> DynTransform<'a> {
    pub fn new<T: Transform + 'a>(env: &Env, transform: T) -> Result<DynTransform<'a>, AllocError> {
        Erased::with_table(env, transform, &Functions::<'a, T>::TRANSFORM)
    }
}

impl<'a> DynOperator<'a> {
    pub fn new<T: Operator + 'a>(env: &Env, operator: T) -> Result<DynOperator<'a>, AllocError> {
        Erased::with_table(env, operator, &Functions::<'a, T>::OPERATOR)
    }
}

impl<'a> DynSink<'a> {
    pub fn new<T: Sink + 'a>(env: &Env, sink: T) -> Result<DynSink<'a>, AllocError> {
        Erased::with_table(env, sink, &Functions::<'a, T>::SINK)
    }
}

/// Outputs one row: each column's `Int64`, such as an aggregate known without
/// reading any rows.
pub struct Values {
    pub values: SmallVec<i64>,
}

impl Source for Values {
    const NAME: &'static str = "Values";
    /// Whether the row was output.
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
        if core::mem::replace(done, true) {
            return Ok(false);
        }
        batch.reset(1);
        for &value in self.values.iter() {
            let mut values = context.values::<i64>(1)?;
            values.push(value);
            let column = ColumnView::new(context.eval(), DataType::Int64, values.finish(), None)?;
            batch.push_column(context.env(), column)?;
        }
        Ok(true)
    }
}
