//! TODO(#1087)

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

/// TODO(#1087)
pub trait Source {
    /// TODO(#1087)
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    /// TODO(#1087)
    fn next<'s>(
        &'s self,
        context: &mut Context,
        state: &mut Self::State,
        batch: &mut RowBatch<'s>,
    ) -> Result<bool, Error>;
}

/// TODO(#1087)
pub trait Transform {
    /// TODO(#1087)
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

/// TODO(#1087)
pub trait Operator {
    /// TODO(#1087)
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    /// TODO(#1087)
    fn start(&self, _: &mut Context, _: &mut Self::State) -> Result<Progress, Error> {
        Ok(Progress::NeedInput)
    }

    /// TODO(#1087)
    fn execute(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error>;

    /// TODO(#1087)
    fn finish(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<Progress, Error>;
}

/// TODO(#1087)
pub trait Breaker {
    /// TODO(#1087)
    const NAME: &'static str;

    type State;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    fn consume(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        input: &RowBatch,
    ) -> Result<(), Error>;

    /// TODO(#1087)
    fn finalize(&self, context: &mut Context, state: &mut Self::State) -> Result<(), Error>;

    /// TODO(#1087)
    fn serve(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        output: &mut RowBatch,
    ) -> Result<bool, Error>;
}

/// TODO(#1087)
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

/// TODO(#1087)
pub trait Sink {
    /// TODO(#1087)
    const NAME: &'static str;

    /// TODO(#1087)
    type State;
    /// TODO(#1087)
    type Local;

    fn new_state(&self, context: &mut Context) -> Result<Self::State, Error>;

    fn new_local(&self, context: &mut Context) -> Result<Self::Local, Error>;

    fn consume(
        &self,
        context: &mut Context,
        local: &mut Self::Local,
        input: &RowBatch,
    ) -> Result<(), Error>;

    /// TODO(#1087)
    fn combine(
        &self,
        context: &mut Context,
        state: &mut Self::State,
        local: &mut Self::Local,
    ) -> Result<(), Error>;

    /// TODO(#1087)
    fn finalize(&self, context: &mut Context, state: &mut Self::State) -> Result<(), Error>;

    /// TODO(#1087)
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

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Progress {
    /// TODO(#1087)
    NeedInput,
    /// TODO(#1087)
    MoreOutput,
    /// TODO(#1087)
    Done,
}

/// TODO(#1087)
pub enum Step<'a> {
    Transform(DynTransform<'a>),
    Operator(DynOperator<'a>),
}

/// TODO(#1087)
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

/// TODO(#1087)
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
            let column = ColumnView::new(context, DataType::Int64, values.finish(), None)?;
            batch.push_column(context.env(), column)?;
        }
        Ok(true)
    }
}
