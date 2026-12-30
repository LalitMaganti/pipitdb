//! TODO(#1087)

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::bytes::NeedBytes;
use crate::column::DataType;
use crate::containers::Array;
pub use crate::context::ParamValue;
use crate::env::Env;
use crate::error::Error;
pub use crate::lower::OutputColumn;
use crate::lower::PhysicalPlan;
use crate::pipeline::Execution;
use crate::query::Query;
use crate::row_batch::RowBatch;

/// The next session's id.
static SESSIONS: AtomicU32 = AtomicU32::new(0);

/// TODO(#1087)
pub struct Session<'e> {
    /// Where queries' and runs' memory comes from.
    env: &'e Env,
    /// Which session it is, so a query prepared in another isn't run in it.
    id: u32,
    /// The memory each run lays its state out in, kept from run to run and
    /// grown when a run needs more.
    memory: Array<u8>,
}

impl<'e> Session<'e> {
    /// TODO(#1087)
    pub fn new(env: &'e Env) -> Session<'e> {
        let memory = Array::empty(env);
        Session { env, id: SESSIONS.fetch_add(1, Ordering::Relaxed), memory }
    }

    /// TODO(#1087)
    pub fn prepare(&self, mut query: Query<'e>) -> Result<Prepared<'e>, Error> {
        let scoped = crate::allocator::ScopedAllocator::new(self.env);
        let plan = PhysicalPlan::from_logical(&scoped, self.env, &mut query.plan)?;
        Ok(Prepared { plan, session: self.id })
    }
}

/// TODO(#1087)
pub struct Prepared<'e> {
    /// The query, optimized and lowered.
    plan: PhysicalPlan<'e>,
    /// The session it was prepared in, which is the only one it runs in.
    session: u32,
}

impl Prepared<'_> {
    /// TODO(#1087)
    pub fn run<'r>(&'r self, session: &'r mut Session<'_>) -> Result<Rows<'r>, Error> {
        self.run_with_params(session, &[])
    }

    /// TODO(#1087)
    pub fn run_with_params<'r>(
        &'r self,
        session: &'r mut Session<'_>,
        params: &[ParamValue<'_>],
    ) -> Result<Rows<'r>, Error> {
        if session.id != self.session {
            return Err(Error::WrongSession);
        }
        let execution = self.plan.start(session.env, &mut session.memory, params)?;
        Ok(Rows { execution, lent: false, session: PhantomData })
    }

    /// TODO(#1087)
    pub fn params(&self) -> &[DataType] {
        self.plan.params()
    }

    /// TODO(#1087)
    pub fn columns(&self) -> &[OutputColumn] {
        self.plan.columns()
    }

    pub fn name(&self, column: OutputColumn) -> &str {
        self.plan.name(column)
    }

    /// TODO(#1087)
    #[cfg(feature = "explain")]
    pub fn explain(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        self.plan.explain(out)
    }
}

/// TODO(#1087)
pub enum Step<'r> {
    /// TODO(#1087)
    NeedBytes(NeedBytes<'r>),
    /// TODO(#1087)
    Batch(&'r RowBatch<'r>),
    /// TODO(#1087)
    Done,
}

/// TODO(#1087)
pub struct Rows<'r> {
    /// The run's state, and the batch `next` lends.
    execution: Execution<'r>,
    /// Whether `next` last lent a batch.
    lent: bool,
    /// The session, borrowed mutably for as long as the run lasts.
    session: PhantomData<&'r mut ()>,
}

impl<'r> Rows<'r> {
    /// TODO(#1087)
    #[expect(clippy::should_implement_trait, reason = "it lends a batch, which `Iterator` can't")]
    pub fn next(&mut self) -> Result<Option<&RowBatch<'r>>, Error> {
        self.lent = false;
        let batch = self.execution.next_batch()?;
        self.lent = batch.is_some();
        Ok(batch)
    }

    /// TODO(#1087)
    pub fn step(&mut self) -> Result<Step<'_>, Error> {
        self.lent = false;
        let step = self.execution.step()?;
        self.lent = matches!(step, Step::Batch(_));
        Ok(step)
    }

    /// TODO(#1087)
    pub fn batch(&self) -> Option<&RowBatch<'r>> {
        self.lent.then(|| self.execution.batch())
    }
}
