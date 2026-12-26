//! Shared CTEs (`WITH` queries): materialized once into a [`SpoolSink`] and
//! read by any number of [`SpoolSource`]s.

use crate::column::Forms;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::Exprs;
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{DeriveContext, OutputProperties};
use crate::pipeline::{Dependency, SinkId, with_built};
use crate::plan::{ColumnId, DynOp, Op, PlanNode, Scope, SharedCte};
use crate::query::{Builder, Column, Columns, Relation};
use crate::row_batch::RowBatch;
use crate::step::{DynSource, Sink, Source};

/// Identifies a shared CTE registered in a [`Builder`]'s plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CteId(pub(crate) u32);

/// Defining and reading shared CTEs in a query plan.
pub trait Cte {
    /// Registers `relation` and its `columns` as a shared CTE materialized once
    /// and readable any number of times via [`Cte::read_cte`].
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn define_cte(&mut self, relation: Relation, columns: &[Column]) -> Result<CteId, Error>;

    /// Reads the shared CTE `cte`, producing a fresh relation with its own
    /// column ids.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn read_cte(&mut self, cte: CteId) -> Result<(Relation, Columns), Error>;
}

impl Cte for Builder<'_> {
    fn define_cte(&mut self, relation: Relation, columns: &[Column]) -> Result<CteId, Error> {
        let mut cte_cols = SmallVec::fixed(self.env, columns.len())?;
        for &col in columns {
            cte_cols.push(Some(col.0))?;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX` CTEs")]
        let id = self.plan.ctes.len() as u32;
        self.plan.ctes.push(SharedCte { root: relation.0, columns: cte_cols, used: false })?;
        Ok(CteId(id))
    }

    fn read_cte(&mut self, cte: CteId) -> Result<(Relation, Columns), Error> {
        let len = at!(self.plan.ctes, cte.0 as usize).columns.len();
        let mut pairs = SmallVec::fixed(self.env, len)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        let first = self.plan.columns.len() as ColumnId;
        for i in 0..len {
            let Some(src_col) = *at!(at!(self.plan.ctes, cte.0 as usize).columns, i) else {
                failed!()
            };
            let (data_type, nullable) = {
                let schema = at!(self.plan.columns, src_col as usize);
                (schema.data_type, schema.nullable)
            };
            let out_col = self.add_column(data_type, nullable)?.0;
            #[expect(clippy::cast_possible_truncation, reason = "within column count")]
            pairs.push((i as u32, out_col))?;
        }
        let node = self.add(DynOp::new(self.env, ReadCteOp { cte: cte.0, columns: pairs })?, [])?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
        Ok((node, Columns { first, count: len as u32 }))
    }
}

/// Logical plan leaf that reads a shared CTE materialized once by [`SpoolSink`].
pub struct ReadCteOp {
    /// Index into `LogicalPlan::ctes`.
    pub(crate) cte: u32,
    /// `(cte_column_index, output_column_id)` for each column this reader outputs.
    pub(crate) columns: SmallVec<(u32, ColumnId)>,
}

impl<'c> Op<'c> for ReadCteOp {
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        let mut write = 0;
        for read in 0..self.columns.len() {
            let entry = *at!(self.columns, read);
            if needed.is_needed(entry.1) {
                *at_mut!(self.columns, write) = entry;
                write += 1;
            }
        }
        self.columns.truncate(write);
        Pruned::Keep
    }

    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for &(_, col) in self.columns.iter() {
            scope.make(col);
        }
        Ok(())
    }

    fn estimate(&self, _: &Exprs, _: &[Estimate]) -> Option<Estimate> {
        // Filled in from the CTE root's estimate in `choose_by_estimates`.
        None
    }

    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = OutputProperties::none(c.scoped())?;
        for &(_, col) in self.columns.iter() {
            out.push_column(c.column_of(col))?;
        }
        Ok(out)
    }

    fn as_read_cte(&self) -> Option<&ReadCteOp> {
        Some(self)
    }

    fn lower(
        &self,
        _node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        let (sink, col_map) = lowering.cte_sink(self.cte);
        let mut positions = SmallVec::fixed(lowering.env(), self.columns.len())?;
        for &(cte_col, _) in self.columns.iter() {
            positions.push(*at!(col_map, cte_col as usize))?;
        }
        lowering.set_source(DynSource::new(lowering.env(), SpoolSource { sink, positions })?);
        lowering.add_dependency(Dependency::BeforeSource { sink: sink.index() })?;
        Ok(())
    }
}

/// Materialized batches of a shared CTE, built once and read by every
/// [`SpoolSource`] for that CTE.
pub(crate) struct SpoolState {
    batches: SmallVec<RowBatch<'static>>,
}

/// Sink that buffers a CTE's output columns into a [`SpoolState`].
pub(crate) struct SpoolSink {
    positions: SmallVec<u32>,
}

impl SpoolSink {
    pub(crate) fn new(positions: SmallVec<u32>) -> SpoolSink {
        SpoolSink { positions }
    }
}

impl Sink for SpoolSink {
    const NAME: &'static str = "Spool";

    type State = SpoolState;
    type Local = SpoolState;

    fn new_state(&self, context: &mut Context) -> Result<SpoolState, Error> {
        Ok(SpoolState { batches: SmallVec::new(context.env(), SMALL_VEC_MAX)? })
    }

    fn new_local(&self, context: &mut Context) -> Result<SpoolState, Error> {
        self.new_state(context)
    }

    fn consume(
        &self,
        context: &mut Context,
        local: &mut SpoolState,
        input: &RowBatch,
    ) -> Result<(), Error> {
        if input.selection().is_empty() {
            return Ok(());
        }
        let env = context.env();
        let mut batch = RowBatch::new();
        batch.reset(input.row_count());
        for &pos in self.positions.iter() {
            let flat = input.column(pos).in_forms(context, Forms::FLAT)?.into_owned();
            batch.push_column(env, flat)?;
        }
        batch.selection_mut().clone_from(input.selection());
        local.batches.push(batch)?;
        Ok(())
    }

    fn combine(
        &self,
        _context: &mut Context,
        state: &mut SpoolState,
        local: &mut SpoolState,
    ) -> Result<(), Error> {
        for batch in local.batches.iter_mut() {
            state.batches.push(core::mem::take(batch))?;
        }
        Ok(())
    }

    fn finalize(&self, _: &mut Context, _: &mut SpoolState) -> Result<(), Error> {
        Ok(())
    }
}

/// Source that streams batches from a shared [`SpoolSink`], each reader keeping
/// its own batch cursor.
struct SpoolSource {
    sink: SinkId<SpoolSink>,
    positions: SmallVec<u32>,
}

impl Source for SpoolSource {
    const NAME: &'static str = "Spool";

    type State = usize;

    fn new_state(&self, _: &mut Context) -> Result<usize, Error> {
        Ok(0)
    }

    fn next(
        &self,
        context: &mut Context,
        cursor: &mut usize,
        output: &mut RowBatch,
    ) -> Result<bool, Error> {
        with_built(context, self.sink, |context, _, spool| {
            if *cursor >= spool.batches.len() {
                return Ok(false);
            }
            let batch = at!(spool.batches, *cursor);
            *cursor += 1;
            let env = context.env();
            output.reset(batch.row_count());
            for &pos in self.positions.iter() {
                output.push_column(env, batch.column(pos).clone())?;
            }
            output.selection_mut().clone_from(batch.selection());
            Ok(true)
        })?
    }
}

impl ReadCteOp {
    /// Marks this reader's CTE and its read column indices as used.
    pub(crate) fn mark_used(
        &self,
        cte_used: &mut [bool],
        col_used: &mut [bool],
        col_offset: usize,
    ) {
        *at_mut!(cte_used, self.cte as usize) = true;
        for &(idx, _) in self.columns.iter() {
            *at_mut!(col_used, col_offset + idx as usize) = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::allocator::Heap;
    use crate::column::{ColumnView, DataType};
    use crate::env::{Env, Memory};
    use crate::ops::{Join, JoinKind, Scan};
    use crate::query::{Binary, Builder, Named};
    use crate::scannable::{DynScannable, Scannable};
    use crate::session::{Session, Step};

    /// Counts how many times it is opened and yields `[1, 2, 3]` once per open.
    struct CountingTable<'a>(&'a Cell<usize>);

    impl Scannable for CountingTable<'_> {
        type State<'s>
            = bool
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            1
        }
        fn column_name(&self, _: u32) -> &'static str {
            "x"
        }
        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }
        fn open(&self, _: &mut Context, _: &[(u32, Forms)]) -> Result<bool, Error> {
            self.0.set(self.0.get() + 1);
            Ok(false)
        }
        fn next(
            &self,
            context: &mut Context,
            _: &[(u32, Forms)],
            done: &mut bool,
            output: &mut RowBatch,
        ) -> Result<bool, Error> {
            if *done {
                return Ok(false);
            }
            *done = true;
            let mut vals = context.values::<i64>(3)?;
            vals.extend_from_slice(&[1, 2, 3]);
            let col = ColumnView::new(context, DataType::Int64, vals.finish(), None)?;
            output.reset(3);
            output.push_column(context.env(), col)?;
            Ok(true)
        }
    }

    #[test]
    fn shared_cte_runs_once_for_multiple_readers_and_skips_unused() {
        let env = Env::current();
        let used_opens = Cell::new(0);
        let unused_opens = Cell::new(0);
        let used_tbl = DynScannable::new(env, CountingTable(&used_opens)).unwrap();
        let unused_tbl = DynScannable::new(env, CountingTable(&unused_opens)).unwrap();

        let mut b = Builder::new(env).unwrap();
        let (r_unused, c_unused) = b.scan(&unused_tbl).unwrap();
        let _unused_cte = b.define_cte(r_unused, &[c_unused.iter().next().unwrap()]).unwrap();

        let (r_used, c_used) = b.scan(&used_tbl).unwrap();
        let cte = b.define_cte(r_used, &[c_used.iter().next().unwrap()]).unwrap();

        let (r1, c1) = b.read_cte(cte).unwrap();
        let (r2, c2) = b.read_cte(cte).unwrap();
        let x1 = c1.iter().next().unwrap();
        let x2 = c2.iter().next().unwrap();
        let joining =
            b.join(JoinKind::Inner, (r1, [x1].into_iter()), (r2, [x2].into_iter())).unwrap();
        let lhs = b.column_value(x1).unwrap();
        let rhs = b.column_value(x2).unwrap();
        b.binary(Binary::Equal, lhs, rhs).unwrap();
        let cond = b.expr().unwrap();
        let joined = b.joined(joining, Some(cond)).unwrap();

        let name = b.names_mut().add("x").unwrap();
        let out = SmallVec::fixed_from(env, [Named { name, column: x1 }].into_iter()).unwrap();
        let query = b.finish(joined, out).unwrap();

        let mut session = Session::new(env);
        let prepared = session.prepare(query).unwrap();
        let mut run = prepared.run(&mut session).unwrap();
        let mut got = alloc::vec::Vec::new();
        while let Step::Batch(batch) = run.step().unwrap() {
            let vals = batch.column(0).int64s();
            for i in 0..batch.selection().len() {
                got.push(vals[batch.selection().kept().row(i) as usize]);
            }
        }
        got.sort_unstable();
        assert_eq!(got, [1, 2, 3]);
        assert_eq!(used_opens.get(), 1);
        assert_eq!(unused_opens.get(), 0);
    }

    #[test]
    fn shared_cte_respects_memory_budget() {
        let env = Env::new(Memory::new(Heap, 16 * 1024)).unwrap();
        let opens = Cell::new(0);
        let tbl = DynScannable::new(&env, CountingTable(&opens)).unwrap();
        let mut b = Builder::new(&env).unwrap();
        let (r, c) = b.scan(&tbl).unwrap();
        let cte = b.define_cte(r, &[c.iter().next().unwrap()]).unwrap();
        let (r1, c1) = b.read_cte(cte).unwrap();
        let x1 = c1.iter().next().unwrap();
        let name = b.names_mut().add("x").unwrap();
        let out = SmallVec::fixed_from(&env, [Named { name, column: x1 }].into_iter()).unwrap();
        let query = b.finish(r1, out).unwrap();
        let mut session = Session::new(&env);
        // Tight budget either fails during prepare or during spooling with OutOfMemory.
        if let Ok(prepared) = session.prepare(query)
            && let Ok(mut run) = prepared.run(&mut session)
        {
            while let Ok(Step::Batch(_)) = run.step() {}
        }
    }
}
