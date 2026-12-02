//! Running queries.
//!
//! A front end, such as PipeSQL, builds a [`Query`]: what to compute, from
//! which tables. A [`Session`] [prepares](Session::prepare) it once,
//! choosing how to compute it. The [`Prepared`] query then
//! [runs](Prepared::run) as many times as wanted, and each run's result
//! comes out as [`Rows`], a batch at a time.
//!
//! ```
//! use pipit_kernel::env::Env;
//! use pipit_kernel::error::Error;
//! use pipit_kernel::query::Query;
//! use pipit_kernel::session::Session;
//!
//! /// Runs `query` twice, and returns how many rows each run made.
//! fn count_twice<'e>(env: &'e Env, query: Query<'e>) -> Result<[u64; 2], Error> {
//!     let mut session = Session::new(env);
//!     let prepared = session.prepare(query)?;
//!     for column in prepared.columns() {
//!         println!("{}", prepared.name(*column));
//!     }
//!     let mut counts = [0; 2];
//!     for count in &mut counts {
//!         let mut rows = prepared.run(&mut session)?;
//!         while let Some(batch) = rows.next()? {
//!             *count += u64::from(batch.selection().len());
//!         }
//!     }
//!     Ok(counts)
//! }
//! ```
//!
//! # Memory
//!
//! Everything a session, its queries and their runs allocate comes from
//! the [`Env`] they're made with, and counts against its limit. They borrow
//! it, so it outlives them all.
//!
//! # One run at a time
//!
//! A session prepares any number of queries, but runs one at a time: a run
//! borrows the session mutably until its [`Rows`] are dropped.
//!
//! # Sessions
//!
//! A prepared query runs only in the session that prepared it. Running it
//! in another fails with [`Error::WrongSession`].

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::containers::Array;
use crate::env::Env;
use crate::error::Error;
pub use crate::lower::OutputColumn;
use crate::lower::PhysicalPlan;
use crate::pipeline::Execution;
use crate::query::Query;
use crate::row_batch::RowBatch;

/// The next session's id.
static SESSIONS: AtomicU32 = AtomicU32::new(0);

/// Prepares queries and runs them, one at a time: what a connection to a
/// database runs its queries in.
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
    /// A session whose queries and runs take their memory from `env`.
    pub fn new(env: &'e Env) -> Session<'e> {
        let memory = Array::empty(env);
        Session { env, id: SESSIONS.fetch_add(1, Ordering::Relaxed), memory }
    }

    /// Chooses how to compute `query`, once, so it can run any number of
    /// times in this session.
    ///
    /// # Errors
    ///
    /// [`Error::WrongType`] or [`Error::TooDeep`] if the query can't be
    /// computed as built, and [`Error::OutOfMemory`] if preparing it takes
    /// more memory than the session's `Env` has left. Its builder checked
    /// each operation reads only columns it has.
    pub fn prepare(&self, mut query: Query<'e>) -> Result<Prepared<'e>, Error> {
        let plan = PhysicalPlan::from_logical(self.env, &mut query.plan)?;
        Ok(Prepared { plan, session: self.id })
    }
}

/// A query, prepared to run in the session that prepared it. How it runs
/// is the session's choice; what it makes is its [columns](Prepared::columns).
pub struct Prepared<'e> {
    /// The query, optimized and lowered.
    plan: PhysicalPlan<'e>,
    /// The session it was prepared in, which is the only one it runs in.
    session: u32,
}

impl Prepared<'_> {
    /// Starts a run of it in `session`, which runs nothing else until the
    /// [`Rows`] are dropped.
    ///
    /// # Errors
    ///
    /// [`Error::WrongSession`] if it was prepared in another session, and
    /// [`Error::OutOfMemory`] if starting the run takes more memory than
    /// the session's `Env` has left.
    pub fn run<'r>(&'r self, session: &'r mut Session<'_>) -> Result<Rows<'r>, Error> {
        if session.id != self.session {
            return Err(Error::WrongSession);
        }
        let execution = self.plan.start(session.env, &mut session.memory)?;
        Ok(Rows { execution, lent: false, session: PhantomData })
    }

    /// The columns its runs make, in order. Each says where it is in the
    /// batches [`Rows::next`] lends.
    pub fn columns(&self) -> &[OutputColumn] {
        self.plan.columns()
    }

    /// The name of `column`.
    pub fn name(&self, column: OutputColumn) -> &str {
        self.plan.name(column)
    }

    /// Writes how it runs to `out`, such as a `String`, for people to read:
    /// each pipeline's steps, from the source that feeds it to the sink it
    /// ends in, such as `Scan | TopK / Served | Limit`. The format may
    /// change.
    ///
    /// # Errors
    ///
    /// Whatever `out` fails with.
    #[cfg(feature = "explain")]
    pub fn explain(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        self.plan.explain(out)
    }

    /// Writes, for each plan node, the rows planning expected, the rows its
    /// runs output since the last call, their q-error, the larger of the
    /// two over the other, and where the estimate came from, such as
    /// `Scan  est 100  true 80  q 1.2  [Recorded]`. Returns the joins'
    /// q-errors. The format may change.
    ///
    /// # Errors
    ///
    /// Whatever `out` fails with.
    #[cfg(feature = "explain")]
    pub fn explain_rows(
        &self,
        out: &mut impl core::fmt::Write,
    ) -> Result<alloc::vec::Vec<f64>, core::fmt::Error> {
        self.plan.explain_rows(out)
    }
}

/// One run of a prepared query: its result, a batch at a time.
pub struct Rows<'r> {
    /// The run's state, and the batch `next` lends.
    execution: Execution<'r>,
    /// Whether `next` last lent a batch.
    lent: bool,
    /// The session, borrowed mutably for as long as the run lasts.
    session: PhantomData<&'r mut ()>,
}

impl<'r> Rows<'r> {
    /// The next batch of the result, or `None` once the run has made them
    /// all. The batch is lent until the next call.
    ///
    /// Only the rows its [selection](RowBatch::selection) keeps are part of
    /// the result. Its columns are where [`Prepared::columns`] says.
    ///
    /// # Errors
    ///
    /// Why the run failed, such as [`Error::OutOfMemory`] if it takes more
    /// memory than the session's `Env` has left. A failed run fails every
    /// call after.
    #[expect(clippy::should_implement_trait, reason = "it lends a batch, which `Iterator` can't")]
    pub fn next(&mut self) -> Result<Option<&RowBatch<'r>>, Error> {
        self.lent = false;
        let batch = self.execution.next_batch()?;
        self.lent = batch.is_some();
        Ok(batch)
    }

    /// The batch `next` last lent, if it lent one, lent again.
    pub fn batch(&self) -> Option<&RowBatch<'r>> {
        self.lent.then(|| self.execution.batch())
    }
}
