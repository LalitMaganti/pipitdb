//! Running queries.
//!
//! A front end, such as PipeSQL, builds a [`Query`]: what to compute, from
//! which tables. A [`Session`] [prepares](Session::prepare) it once,
//! choosing how to compute it. The [`Prepared`] query then
//! [runs](Prepared::run) as many times as wanted, and each run's result
//! comes out as [`Rows`], a batch at a time. A run waits on I/O the host
//! does by pending, never by blocking: its next poll goes on where it
//! stopped.
//!
//! ```
//! use pipit_kernel::env::Env;
//! use pipit_kernel::error::Error;
//! use pipit_kernel::ready::Ready;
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
//!         // Its tables never wait, so it never pends.
//!         while let Ready::Now(Some(batch)) = rows.poll_next()? {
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
use crate::plan::check_scopes;
use crate::query::Query;
use crate::ready::Ready;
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
    /// [`Error::NotInScope`] if an operation reads a column the rows it
    /// reads don't have; [`Error::WrongType`] or
    /// [`Error::TooDeep`] if the query can't be computed as built, and [`Error::OutOfMemory`]
    /// if preparing it takes more memory than the session's `Env` has left.
    pub fn prepare(&self, mut query: Query<'e>) -> Result<Prepared<'e>, Error> {
        check_scopes(self.env, &query.plan)?;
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
}

/// One run of a prepared query: its result, a batch at a time.
pub struct Rows<'r> {
    /// The run's state, and the batch `poll_next` lends.
    execution: Execution<'r>,
    /// Whether `poll_next` last lent a batch.
    lent: bool,
    /// The session, borrowed mutably for as long as the run lasts.
    session: PhantomData<&'r mut ()>,
}

impl<'r> Rows<'r> {
    /// The next batch of the result, or `None` once the run has made them
    /// all, or `Later` if a source waits on I/O the host does, such as
    /// bytes it doesn't have yet: once the host has done it, the next call
    /// goes on where this one stopped. The batch is lent until the next
    /// call.
    ///
    /// Only the rows its [selection](RowBatch::selection) keeps are part of
    /// the result. Its columns are where [`Prepared::columns`] says.
    ///
    /// # Errors
    ///
    /// Why the run failed, such as [`Error::OutOfMemory`] if it takes more
    /// memory than the session's `Env` has left. A failed run fails every
    /// call after.
    pub fn poll_next(&mut self) -> Result<Ready<Option<&RowBatch<'r>>>, Error> {
        self.lent = false;
        let batch = now!(self.execution.next_batch());
        self.lent = batch.is_some();
        Ok(Ready::Now(batch))
    }

    /// The batch `poll_next` last lent, if it lent one, lent again.
    pub fn batch(&self) -> Option<&RowBatch<'r>> {
        self.lent.then(|| self.execution.batch())
    }
}
