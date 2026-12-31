//! `lower`: a `LogicalPlan` to a `PhysicalPlan`, a pipeline ready to run.
//! `plan_nodes` decides first, node by node, what each needs of its inputs
//! and what it outputs; lowering then only adds the steps that does.

use crate::allocator::AllocError;
use crate::buffer::Buffer;
use crate::column::DataType;
use crate::containers::{Array, SmallVec};
use crate::context::ParamValue;
use crate::env::Env;
use crate::erase::BreakerId;
use crate::error::Error;
use crate::expression::{ExprOp, ExprStep, Exprs};
use crate::names::{Name, Names};
use crate::ops::SpoolSink;
use crate::optimize::optimize;
use crate::output_properties::{InputSort, OutputProperties, Planned, plan_nodes};
use crate::pipeline::{Dependency, Execution, Pipeline, Served, SinkId, Sinks};
use crate::plan::{
    ColumnId, LogicalPlan, PLAN_NAME_BYTES_MAX, PLAN_NODES_MAX, PlanNode, PlanNodeId,
};
use crate::settings::PLAN_DEPTH_MAX;
use crate::sort::Sort;
use crate::statement::Statement;
use crate::step::{Breaker, DynSink, DynSource, Sink, Step};
use crate::top_k::TopK;

/// Why a plan couldn't be planned or lowered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LowerError {
    /// An allocation failed.
    OutOfMemory,
    /// An op reads a column of a type it doesn't take.
    WrongType(ColumnId),
    /// The plan is deeper than `PLAN_DEPTH_MAX`.
    TooDeep,
}

impl From<AllocError> for LowerError {
    fn from(_: AllocError) -> LowerError {
        LowerError::OutOfMemory
    }
}

/// The most steps a pipeline from a plan can have.
pub const LOWERED_STEPS_MAX: usize = 1 << 16;

/// A column of a plan's result: its name, type, nullability, and position in
/// the batches the pipeline makes.
#[derive(Clone, Copy)]
pub struct OutputColumn {
    pub name: Name,
    pub position: u32,
    pub data_type: DataType,
    pub nullable: bool,
}

/// Read-only once built, so it can be run any number of times.
pub struct PhysicalPlan<'c> {
    pipeline: Pipeline<'c>,
    /// The pipelines that end in sinks, which its steps read by id.
    sinks: Sinks<'c>,
    names: Names,
    columns: SmallVec<OutputColumn>,
    statement: Statement,
}

impl<'c> PhysicalPlan<'c> {
    /// `plan` optimized, planned and lowered: what an embedder runs.
    #[inline(never)]
    pub fn from_logical<'p>(
        scoped: &'p crate::allocator::ScopedAllocator<'p>,
        env: &Env,
        plan: &mut LogicalPlan<'c>,
    ) -> Result<PhysicalPlan<'c>, LowerError> {
        optimize(scoped, env, plan)?;
        let planned = plan_nodes(scoped, plan)?;
        lower(scoped, env, plan, planned)
    }

    /// Starts a run of its statement, in `memory`, which the run grows if
    /// it's too small, binding `params` to its declared parameter slots.
    #[inline]
    pub(crate) fn start<'r>(
        &'r self,
        env: &'r Env,
        memory: &'r mut Array<u8>,
        params: &[ParamValue<'_>],
    ) -> Result<Execution<'r>, Error> {
        self.pipeline.start_with_sinks(
            env,
            Some(&self.statement),
            &self.sinks,
            Some(memory),
            params,
        )
    }

    /// The declared parameters' types, by slot.
    pub fn params(&self) -> &[DataType] {
        self.statement.params()
    }

    /// Writes its pipelines' steps, as `Sinks::explain` does.
    #[cfg(any(test, feature = "explain"))]
    pub(crate) fn explain(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        self.sinks.explain(out, &self.pipeline)
    }

    pub fn columns(&self) -> &[OutputColumn] {
        &self.columns
    }

    pub fn name(&self, column: OutputColumn) -> &str {
        self.names.get(column.name)
    }
}

/// A pipeline being built from a planned plan, which each operation adds
/// to.
pub struct Lowering<'a, 'p, 'c> {
    /// Phase-scoped scratch for lowering.
    scoped: &'p crate::allocator::ScopedAllocator<'p>,
    /// The plan being lowered.
    plan: &'a LogicalPlan<'c>,
    /// What planning decided of each node.
    planned: &'a Planned<'p>,
    /// What steps are made with.
    env: &'a Env,
    /// The pipeline's source, once a node sets it.
    source: Option<DynSource<'c>>,
    /// The steps after it, in order.
    steps: SmallVec<Step<'c>>,
    /// Static sink dependencies of the pipeline being built.
    dependencies: SmallVec<Dependency>,
    /// What is known of the rows the steps so far output.
    rows: &'a OutputProperties<'p>,
    /// The values of the plan's expressions' `IN` lists, which each program
    /// and predicate shares.
    expr_values: Option<Buffer>,
    /// How many nodes are being lowered, each within the last.
    depth: usize,
    /// The pipelines that end in sinks, by id.
    sinks: Sinks<'c>,
    /// Lowered shared CTEs: `(sink_id, cte_col_index -> spool_position)` for each CTE.
    cte_sinks: &'p mut [Option<(SinkId<SpoolSink>, &'p [u32])>],
}

/// Its methods are named by what they do. Building ones add to the
/// pipeline, and `query_` ones only read what's known.
impl<'a, 'p, 'c> Lowering<'a, 'p, 'c> {
    /// Phase-scoped scratch for lowering.
    pub fn scoped(&self) -> &'p crate::allocator::ScopedAllocator<'p> {
        self.scoped
    }

    /// What to make steps with.
    pub fn env(&self) -> &'a Env {
        self.env
    }

    /// The plan's expressions.
    pub fn exprs(&self) -> &'a Exprs {
        &self.plan.exprs
    }

    /// The values of the plan's expressions' `IN` lists, if any.
    pub fn expr_values(&self) -> Option<&Buffer> {
        self.expr_values.as_ref()
    }

    fn lower_node(&mut self, id: PlanNodeId) -> Result<(), LowerError> {
        if self.depth == PLAN_DEPTH_MAX {
            return Err(LowerError::TooDeep);
        }
        let (plan, planned) = (self.plan, self.planned);
        let node = at!(plan.nodes, id as usize);
        let output = &at!(planned, id as usize).output;
        self.rows = output;
        self.depth += 1;
        node.op.lower(node, self)?;
        self.depth -= 1;
        self.rows = output;
        Ok(())
    }

    /// Lowers input `input` of `node`, the node being lowered, then the
    /// steps planning chose to meet its needs.
    pub fn lower_input(&mut self, node: &PlanNode<'c>, input: u32) -> Result<(), LowerError> {
        let id = self.plan.id_of(node);
        self.lower_node(*at!(node.children, input as usize))?;
        let planned = at!(at!(self.planned, id as usize).inputs, input as usize);
        self.rows = &planned.rows;
        if let Some(sort) = &planned.sort {
            self.apply(sort)?;
        }
        Ok(())
    }

    fn apply(&mut self, sort: &InputSort<'p>) -> Result<(), LowerError> {
        let InputSort { keys, keep, publish, .. } = sort;
        let keys = keys.iter().map(|key| crate::sort::SortKey {
            column: self.query_position(key.column),
            descending: key.descending,
            nulls_first: key.nulls_first,
        });
        let keys = SmallVec::fixed_from(self.env, keys)?;
        match *keep {
            Some(count) => self.add_breaker(TopK::new(keys, count, *publish)),
            None => self.add_breaker(Sort::new(keys)),
        }
    }

    /// Adds a static sink dependency to the pipeline being built.
    pub(crate) fn add_dependency(&mut self, dep: Dependency) -> Result<(), AllocError> {
        self.dependencies.push(dep)
    }

    /// Returns the lowered sink and column-position map for shared CTE `cte`.
    pub(crate) fn cte_sink(&self, cte: u32) -> (SinkId<SpoolSink>, &[u32]) {
        let Some((sink, map)) = *at!(self.cte_sinks, cte as usize) else { failed!() };
        (sink, map)
    }

    /// Ends the pipeline so far in `breaker`, as a sink, and starts the next
    /// with the source that serves what it builds.
    pub fn add_breaker<B: Breaker + 'c>(&mut self, breaker: B) -> Result<(), LowerError> {
        let sink = DynSink::new(self.env, breaker)?;
        self.add_dyn_breaker(sink)
    }

    /// As `add_breaker`, of a breaker as `sink`.
    fn add_dyn_breaker(&mut self, sink: DynSink<'c>) -> Result<(), LowerError> {
        let input = self.end_pipeline()?;
        let breaker = self.sinks.add_breaker(input, sink)?;
        self.source = Some(DynSource::new(self.env, Served(breaker))?);
        self.dependencies.push(Dependency::BeforeSource { sink: breaker.index() })?;
        Ok(())
    }

    /// The pipeline so far, ended, for the next to start afresh.
    fn end_pipeline(&mut self) -> Result<Pipeline<'c>, LowerError> {
        let Some(source) = self.source.take() else { failed!() };
        let after = SmallVec::new(self.env, LOWERED_STEPS_MAX)?;
        let steps = core::mem::replace(&mut self.steps, after);
        let deps_after = SmallVec::new(self.env, PLAN_NODES_MAX)?;
        let dependencies = core::mem::replace(&mut self.dependencies, deps_after);
        Ok(Pipeline::with_dependencies(source, steps, dependencies))
    }

    /// Lowers input `input` of `node`, the node being lowered, as a pipeline
    /// of its own, as Perfetto's `AddSidePipeline` does, for an op that reads
    /// that input whole, such as a join's build side: to end in a sink,
    /// added with `add_sink`. Returns it, and what is known of its rows.
    pub fn lower_side(
        &mut self,
        node: &PlanNode<'c>,
        input: u32,
    ) -> Result<(Pipeline<'c>, &'a OutputProperties<'p>), LowerError> {
        let side = SmallVec::new(self.env, LOWERED_STEPS_MAX)?;
        let side_deps = SmallVec::new(self.env, PLAN_NODES_MAX)?;
        let (source, steps, rows) =
            (self.source.take(), core::mem::replace(&mut self.steps, side), self.rows);
        let saved_deps = core::mem::replace(&mut self.dependencies, side_deps);
        let lowered = self.lower_input(node, input);
        let side_steps = core::mem::replace(&mut self.steps, steps);
        let side_deps = core::mem::replace(&mut self.dependencies, saved_deps);
        let (side_source, side_rows) = (core::mem::replace(&mut self.source, source), self.rows);
        self.rows = rows;
        lowered?;
        let Some(side_source) = side_source else { failed!() };
        Ok((Pipeline::with_dependencies(side_source, side_steps, side_deps), side_rows))
    }

    /// Records that the operator about to be added needs sink `id` before
    /// its `start` runs.
    pub(crate) fn depends_on_start<T>(&mut self, id: SinkId<T>) -> Result<(), AllocError> {
        let segment = self.current_segment() + 1;
        self.dependencies.push(Dependency::BeforeStart { segment, sink: id.index() })
    }

    /// Number of caller-declared external parameters on the plan.
    pub(crate) fn declared_params(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PARAMS_MAX`")]
        let count = self.plan.params().len() as u32;
        count
    }

    /// Records a dependency on the publisher of dynamic `Bound` or computed
    /// scalar `slot`. Set `operator` when attaching to an `Operator` about to
    /// be added.
    #[inline(never)]
    pub(crate) fn depends_on_slot(&mut self, slot: u32, operator: bool) -> Result<(), AllocError> {
        let segment = self.current_segment() + u32::from(operator);
        self.dependencies.push(Dependency::BoundPublisher { segment, slot })
    }

    /// Records dependencies on any dynamic `Bound` (`ExprOp::Bounded`) or
    /// computed scalar (`ExprOp::Bound` with `b != 0`) read by `steps`.
    /// Set `operator` when attaching to an `Operator` about to be added.
    pub(crate) fn depends_on_expr(
        &mut self,
        steps: &[ExprStep],
        operator: bool,
    ) -> Result<(), AllocError> {
        let segment = self.current_segment() + u32::from(operator);
        let declared = self.declared_params();
        for step in steps {
            let slot = match step.op {
                ExprOp::Bounded => step.b,
                ExprOp::Bound if step.b != 0 => declared + step.a,
                _ => continue,
            };
            self.dependencies.push(Dependency::BoundPublisher { segment, slot })?;
        }
        Ok(())
    }

    fn current_segment(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most `LOWERED_STEPS_MAX`")]
        let count =
            self.steps.iter().filter(|step| matches!(step, Step::Operator(_))).count() as u32;
        count
    }

    /// Ends `pipeline`, from `lower_side`, in `sink`. Returns the sink's id,
    /// which the step that reads what it builds gets it by, with
    /// `with_built`.
    /// Notes that sink `id`, once built, has published a `Bound` in `slot`,
    /// so a step waiting on it builds it first.
    pub(crate) fn publishes<T>(&mut self, slot: u32, id: SinkId<T>) -> Result<(), AllocError> {
        self.sinks.publishes(slot, id)
    }

    /// Lowers input `input` of `node` as a streaming side pipeline (no terminal
    /// sink) and registers it, returning its id and output properties.
    pub(crate) fn lower_stream(
        &mut self,
        node: &PlanNode<'c>,
        input: u32,
    ) -> Result<(BreakerId, &'a OutputProperties<'p>), LowerError> {
        let (pipeline, rows) = self.lower_side(node, input)?;
        Ok((self.sinks.add_stream(pipeline)?, rows))
    }

    pub fn add_sink<T: Sink + 'c>(
        &mut self,
        pipeline: Pipeline<'c>,
        sink: T,
    ) -> Result<SinkId<T>, LowerError> {
        Ok(self.sinks.add(self.env, pipeline, sink)?)
    }

    /// How many of its first rows the open sort just below outputs, if it
    /// outputs only those.
    pub fn query_sort_keep(&self) -> Option<u32> {
        let sort = self.query_rows().open_sort?;
        let node = at!(self.planned, sort.node as usize);
        let Some(InputSort { keep, .. }) = &at!(node.inputs, sort.input as usize).sort else {
            failed!()
        };
        *keep
    }

    /// What is known of the rows the steps added so far output.
    pub fn query_rows(&self) -> &'a OutputProperties<'p> {
        self.rows
    }

    /// Makes `source` the pipeline's.
    pub fn set_source(&mut self, source: DynSource<'c>) {
        check!(self.source.is_none());
        self.source = Some(source);
    }

    /// Adds `step`.
    pub fn add_operator(&mut self, step: Step<'c>) -> Result<(), LowerError> {
        Ok(self.steps.push(step)?)
    }

    /// Where `column` is in batches.
    pub fn query_position(&self, column: ColumnId) -> u32 {
        let Some(position) = self.query_rows().position_of(column) else { failed!() };
        position
    }
}

/// Builds the pipeline of `plan`, once `planned` by `plan_nodes`, from its
/// root, with memory from `env`. The physical plan takes the plan's
/// statement.
pub fn lower<'p, 'c>(
    scoped: &'p crate::allocator::ScopedAllocator<'p>,
    env: &Env,
    plan: &mut LogicalPlan<'c>,
    planned: &Planned<'p>,
) -> Result<PhysicalPlan<'c>, LowerError> {
    let cte_sinks = scoped.slice_fill(plan.ctes.len(), None)?;
    let mut lowering = Lowering {
        scoped,
        plan: &*plan,
        planned,
        env,
        source: None,
        steps: SmallVec::new(env, LOWERED_STEPS_MAX)?,
        dependencies: SmallVec::new(env, PLAN_NODES_MAX)?,
        rows: &at!(planned, plan.root as usize).output,
        expr_values: None,
        depth: 0,
        sinks: Sinks::new(env)?,
        cte_sinks,
    };
    let values = plan.exprs.values();
    if !values.is_empty() {
        let mut buffer = Buffer::allocate(env, size_of_val(values))?;
        buffer.as_mut_slice::<i64>().copy_from_slice(values);
        lowering.expr_values = Some(buffer);
    }
    for (idx, cte) in plan.ctes.iter().enumerate() {
        if !cte.used {
            continue;
        }
        lowering.lower_node(cte.root)?;
        let col_map = scoped.slice_fill(cte.columns.len(), 0_u32)?;
        let used_cols = cte.columns.iter().filter(|c| c.is_some()).count();
        let mut positions = SmallVec::fixed(env, used_cols)?;
        for (i, &col) in cte.columns.iter().enumerate() {
            if let Some(col) = col {
                #[expect(clippy::cast_possible_truncation, reason = "within column count")]
                let spool_pos = positions.len() as u32;
                *at_mut!(col_map, i) = spool_pos;
                positions.push(lowering.query_position(col))?;
            }
        }
        let pipeline = lowering.end_pipeline()?;
        let sink = lowering.add_sink(pipeline, SpoolSink::new(positions))?;
        *at_mut!(lowering.cte_sinks, idx) = Some((sink, col_map));
    }
    lowering.lower_node(plan.root)?;

    let mut names = Names::new(env, PLAN_NAME_BYTES_MAX)?;
    let mut columns = SmallVec::fixed(env, plan.output.len())?;
    for column in plan.output.iter() {
        let name = names.add(plan.names.get(column.name))?;
        let position = lowering.query_position(column.column.0);
        let properties = at!(lowering.query_rows().columns(), position as usize);
        columns.push(OutputColumn {
            name,
            position,
            data_type: properties.data_type,
            nullable: properties.nullable,
        })?;
    }
    let Some(source) = lowering.source else { failed!() };
    let pipeline = Pipeline::with_dependencies(source, lowering.steps, lowering.dependencies);
    let sinks = lowering.sinks;
    let statement = plan.take_statement();
    Ok(PhysicalPlan { pipeline, sinks, names, columns, statement })
}

#[cfg(test)]
mod tests {
    use crate::plan::SortKey;
    use alloc::vec;
    use alloc::vec::Vec as StdVec;
    use core::cell::RefCell;

    use crate::row_batch::BATCH_ROWS_MAX;

    /// The nodes of `column <comparison> value`.
    fn compared(column: ColumnId, comparison: Comparison, value: i64) -> StdVec<ExprStep> {
        let column = ExprStep::new(ExprOp::Column, column, 0, 0);
        let value = ExprStep::new(ExprOp::Constant, 0, 0, value);
        [column, value, ExprStep::new(ExprOp::from(comparison), 0, 1, 0)].to_vec()
    }

    /// A filter of the expression of `nodes`, added to `plan`'s.
    fn filter<'c>(plan: &mut LogicalPlan<'c>, nodes: &[ExprStep]) -> DynOp<'c> {
        let env = Env::current();
        let condition = plan.exprs.add(nodes).unwrap();
        DynOp::new(env, FilterOp::new(env, &plan.exprs, condition).unwrap()).unwrap()
    }

    use super::*;
    use crate::buffer::Buffer;
    use crate::column::Bounds;
    use crate::column::{ColumnView, DataType, Forms};
    use crate::condition::Condition;
    use crate::context::ScanContext;
    use crate::env::Env;
    use crate::error::Error;
    use crate::expression::{ExprOp, ExprStep, Exprs};
    use crate::filter::Comparison;
    use crate::optimize::{Needed, choose_forms};
    use crate::output_properties::plan_nodes;
    use crate::output_properties::{DeriveContext, OutputProperties};
    use crate::plan::{ColumnId, DynOp, FilterOp, Op, PlanNode, ScanColumn, ScanOp};
    use crate::query::{Column, Named};
    use crate::row_batch::RowBatch;
    use crate::scannable::{DynScannable, Scannable, Summary};
    use crate::selection::{Kept, Selection};

    /// How `plan` runs, as it explains it.
    fn explained(plan: &PhysicalPlan<'_>) -> alloc::string::String {
        let mut out = alloc::string::String::new();
        plan.explain(&mut out).unwrap();
        out
    }

    /// Plans `plan`, then lowers it.
    fn lower_planned<'c>(plan: &mut LogicalPlan<'c>) -> Result<PhysicalPlan<'c>, LowerError> {
        let env = Env::current();
        let scoped = crate::allocator::ScopedAllocator::new(env);
        let planned = plan_nodes(&scoped, plan)?;
        lower(&scoped, env, plan, planned)
    }

    /// One batch of two rows: column `a` holds 1 and 2, `b` 10 and 20,
    /// declared sorted in the orders it holds.
    struct Ab(&'static [&'static [(u32, bool)]]);

    /// `Ab` sorted by `a` and then `b`.
    const AB: Ab = Ab(&[&[(0, false), (1, false)]]);

    impl Scannable for Ab {
        type State<'s>
            = bool
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn sorted_by(&self) -> &[&[(u32, bool)]] {
            self.0
        }

        fn column_count(&self) -> u32 {
            2
        }

        fn column_name(&self, column: u32) -> &str {
            ["a", "b"][column as usize]
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            _: &mut ScanContext,
            columns: &[(u32, Forms)],
            done: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let env = Env::current();
            if *done {
                return Ok(false);
            }
            batch.reset(2);
            for &(column, _) in columns {
                let mut values = Buffer::allocate(env, 16).unwrap();
                let first = [1, 10][column as usize];
                values.as_mut_slice::<i64>().copy_from_slice(&[first, first * 2]);
                assert!(
                    batch
                        .push_column(
                            env,
                            ColumnView::new(
                                &mut crate::context::EvalContext::new(env),
                                DataType::Int64,
                                values,
                                None
                            )
                            .unwrap()
                        )
                        .is_ok()
                );
            }
            *done = true;
            Ok(true)
        }
    }

    #[test]
    fn lowers_a_scan_with_its_output_in_order() {
        let env = Env::current();
        let table = DynScannable::new(env, AB).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let a = plan.add_column("a", DataType::Int64, true).unwrap();
        let b = plan.add_column("b", DataType::Int64, true).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let a_column = ScanColumn { column: 0, binding: a.column.0, forms: Forms::FLAT };
        let b_column = ScanColumn { column: 1, binding: b.column.0, forms: Forms::FLAT };
        assert!(columns.push(a_column).is_ok() && columns.push(b_column).is_ok());
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        plan.add_node(scan, &[]).unwrap();
        assert!(plan.output.push(b).is_ok() && plan.output.push(a).is_ok());

        let physical = lower_planned(&mut plan).unwrap();
        let names: StdVec<&str> = physical.columns().iter().map(|&c| physical.name(c)).collect();
        assert_eq!(names, ["b", "a"]);

        let query = Env::current();
        let mut memory = Array::empty(query);
        let mut execution = physical.start(query, &mut memory, &[]).unwrap();
        let mut batch = RowBatch::new();
        assert!(execution.next(&mut batch).unwrap());
        let rows: StdVec<&[i64]> =
            physical.columns().iter().map(|c| batch.column(c.position).int64s()).collect();
        assert_eq!(rows, [[10, 20], [1, 2]]);
        assert!(!execution.next(&mut batch).unwrap());
    }

    /// Keys to group by, and keys to sort by within groups, each with whether
    /// it descends.
    type Ask<'t> = (&'t [ColumnId], &'t [(ColumnId, bool)]);

    /// Records which of `asks` hold of its input's rows: each is keys to
    /// group by and keys to sort by within groups, by column, a sort key's
    /// with whether it descends.
    struct Knows<'t> {
        asks: &'t [Ask<'t>],
        known: &'t RefCell<StdVec<bool>>,
        sorted_by_b: &'t RefCell<usize>,
    }

    impl<'c> Op<'c> for Knows<'_> {
        fn derive<'p>(
            &self,
            c: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            let out = c.input(0).try_clone(c.scoped())?;
            for &(keys, sorted_by) in self.asks {
                let mut all_keys: StdVec<SortKey> = keys
                    .iter()
                    .map(|&column| SortKey { column, descending: false, nulls_first: true })
                    .collect();
                all_keys.extend(sorted_by.iter().map(|&(column, descending)| SortKey {
                    column,
                    descending,
                    nulls_first: !descending,
                }));
                self.known.borrow_mut().push(out.is_arranged(keys.len(), &all_keys));
            }
            *self.sorted_by_b.borrow_mut() = out.sorted_by(&[1]).len();
            Ok(out)
        }

        fn lower(
            &self,
            node: &PlanNode<'c>,
            lowering: &mut Lowering<'_, '_, 'c>,
        ) -> Result<(), LowerError> {
            lowering.lower_input(node, 0)
        }
    }

    /// Which of `asks` hold of `Ab`'s rows, scanning its columns `read`; and
    /// how many keys `b` alone sorts by.
    fn knows(read: &[u32], asks: &[Ask]) -> (StdVec<bool>, usize) {
        knows_of(AB, read, asks)
    }

    /// As `knows`, of `table`.
    fn knows_of(table: Ab, read: &[u32], asks: &[Ask]) -> (StdVec<bool>, usize) {
        let env = Env::current();
        let (known, sorted_by_b) = (RefCell::new(StdVec::new()), RefCell::new(0));
        let table = DynScannable::new(env, table).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let bindings = [
            plan.add_column("a", DataType::Int64, true).unwrap(),
            plan.add_column("b", DataType::Int64, true).unwrap(),
        ];
        let mut columns = SmallVec::fixed(env, read.len()).unwrap();
        for &column in read {
            let binding = bindings[column as usize];
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let scan = plan.add_node(scan, &[]).unwrap();
        let op = Knows { asks, known: &known, sorted_by_b: &sorted_by_b };
        let op = DynOp::new(env, op).unwrap();
        plan.add_node(op, &[scan]).unwrap();
        assert!(plan.output.push(bindings[read[0] as usize]).is_ok());
        lower_planned(&mut plan).unwrap();
        drop(plan);
        (known.into_inner(), sorted_by_b.into_inner())
    }

    #[test]
    fn knows_the_order_scans_say_rows_are_in() {
        // `Ab` is sorted by `a` and then `b`, so also grouped by `a`, and by
        // `a` and `b`, and sorted by `b` within groups of `a`; but not grouped
        // by `b`, nor sorted by `b` alone, nor descending.
        let asks: &[Ask] = &[
            (&[], &[]),
            (&[0], &[]),
            (&[0, 1], &[]),
            (&[1, 0], &[]),
            (&[0], &[(1, false)]),
            (&[], &[(0, false), (1, false)]),
            (&[1], &[]),
            (&[], &[(1, false)]),
            (&[], &[(0, true)]),
        ];
        let expected = [true, true, true, true, true, true, false, false, false];
        assert_eq!(knows(&[0, 1], asks), (expected.to_vec(), 0));
        // Without `a` read, nothing is known of `b`'s order.
        assert_eq!(knows(&[1], &asks[6..8]), ([false, false].to_vec(), 0));
        // Declared sorted by `b` alone too, it's known to be in both orders.
        let both = Ab(&[&[(0, false), (1, false)], &[(1, false)]]);
        assert_eq!(knows_of(both, &[0, 1], &asks[5..8]), ([true, true, true].to_vec(), 1));
    }

    /// The steps of `Ab` scanned, its rows counted by `groups` of its
    /// columns first, if given, then ordered by `keys`, by column, then
    /// limited to `(count, offset)` rows, if given.
    fn ordered(
        groups: Option<&[usize]>,
        keys: &[(usize, bool)],
        limit: Option<(u64, u64)>,
    ) -> alloc::string::String {
        let env = Env::current();
        let table = DynScannable::new(env, AB).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut bindings = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            bindings.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let mut input = plan.add_node(scan, &[]).unwrap();
        if let Some(groups) = groups {
            let binding = plan.add_column("n", DataType::Int64, true).unwrap();
            let agg =
                crate::aggregate::DynAggregate::new(env, crate::aggregate::tests::TestCount(true))
                    .unwrap();
            let info = agg.info();
            let function = plan.add_aggregate(env, agg).unwrap().unwrap();
            let aggregate = crate::aggregate::AggregateCall {
                function,
                info,
                input: None,
                distinct: false,
                binding: binding.column.0,
            };
            let aggregate = crate::aggregate::AggregateOp {
                keys: SmallVec::fixed_from(env, groups.iter().map(|&g| bindings[g].column.0))
                    .unwrap(),
                aggregates: SmallVec::fixed_from(env, [aggregate].into_iter()).unwrap(),
                from_summary: None,
            };
            let aggregate = DynOp::new(env, aggregate).unwrap();
            let children = [input];
            input = plan.add_node(aggregate, &children).unwrap();
        }
        let sort_keys = keys.iter().map(|&(key, descending)| SortKey {
            column: bindings[key].column.0,
            descending,
            nulls_first: !descending,
        });
        let order_by = crate::sort::OrderByOp {
            keys: SmallVec::fixed_from(env, sort_keys).unwrap(),
            publish: None,
        };
        let order_by = DynOp::new(env, order_by).unwrap();
        let children = [input];
        let ordered = plan.add_node(order_by, &children).unwrap();
        if let Some((count, offset)) = limit {
            let limit = DynOp::new(env, crate::limit::LimitOp::literal(count, offset)).unwrap();
            plan.add_node(limit, &[ordered]).unwrap();
        }
        assert!(plan.output.push(bindings[keys.first().map_or(0, |key| key.0)]).is_ok());
        explained(&lower_planned(&mut plan).unwrap())
    }

    #[test]
    fn sorts_only_rows_not_known_to_be_in_order() {
        // `Ab` is sorted by `a` and then `b`.
        assert_eq!(ordered(None, &[(0, false)], None), "Scan");
        assert_eq!(ordered(None, &[(0, false), (1, false)], None), "Scan");
        assert_eq!(ordered(None, &[(1, false)], None), "Scan | Sort / Served");
        assert_eq!(ordered(None, &[(0, true)], None), "Scan | Sort / Served");
        // Groups come out in the order first seen, so in `a`'s order.
        assert_eq!(ordered(Some(&[0]), &[(0, false)], None), "Scan | HashAggregate / Served");
        assert_eq!(
            ordered(Some(&[1]), &[(1, false)], None),
            "Scan | HashAggregate / Served | Sort / Served"
        );
    }

    #[test]
    fn keeps_only_the_first_rows_a_limit_reads() {
        assert_eq!(ordered(None, &[(1, false)], Some((10, 0))), "Scan | TopK / Served");
        assert_eq!(ordered(None, &[(1, false)], Some((10, 5))), "Scan | TopK / Served | Limit");
        // A TopK counts its rows in `u32`, so keeping more is a sort and a
        // LIMIT, which counts in `u64`.
        assert_eq!(
            ordered(None, &[(1, false)], Some((1 << 40, 0))),
            "Scan | Sort / Served | Limit"
        );
        // Rows already in order are only limited.
        assert_eq!(ordered(None, &[(0, false)], Some((10, 0))), "Scan | Limit");
        let grouped = ordered(Some(&[1]), &[(1, true)], Some((1, 0)));
        assert_eq!(grouped, "Scan | HashAggregate / Served | TopK / Served");
    }

    #[test]
    fn drops_a_sort_a_later_sort_makes_pointless() {
        let env = Env::current();
        let table = DynScannable::new(env, AB).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut ids = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            ids.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let mut node = plan.add_node(scan, &[]).unwrap();
        for (column, descending) in [(1, false), (0, true)] {
            let key =
                SortKey { column: ids[column].column.0, descending, nulls_first: !descending };
            let keys = SmallVec::fixed_from(env, [key].into_iter()).unwrap();
            let order_by = DynOp::new(env, crate::sort::OrderByOp { keys, publish: None }).unwrap();
            let children = [node];
            node = plan.add_node(order_by, &children).unwrap();
        }
        assert!(plan.output.push(ids[0]).is_ok());
        assert_eq!(explained(&lower_planned(&mut plan).unwrap()), "Scan | Sort / Served");
    }

    /// `Ab` scanned with `output` as the plan's output, and pruned.
    /// The first batch's rows, its columns, and its first column's values.
    fn pruned(output: &[usize]) -> (u32, usize, StdVec<i64>) {
        let env = Env::current();
        let table = DynScannable::new(env, AB).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut bindings = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            bindings.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        plan.add_node(scan, &[]).unwrap();
        for &i in output {
            assert!(plan.output.push(bindings[i]).is_ok());
        }
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();

        let physical = lower_planned(&mut plan).unwrap();
        let query = Env::current();
        let mut memory = Array::empty(query);
        let mut execution = physical.start(query, &mut memory, &[]).unwrap();
        let mut batch = RowBatch::new();
        assert!(execution.next(&mut batch).unwrap());
        let first =
            if batch.column_count() == 0 { StdVec::new() } else { batch.column(0).int64s().into() };
        (batch.row_count(), batch.column_count() as usize, first)
    }

    #[test]
    fn scans_only_needed_columns() {
        assert_eq!(pruned(&[1]), (2, 1, [10, 20].into()));
        assert_eq!(pruned(&[1, 0]), (2, 2, [1, 2].into()));
        // None: its batches still have their rows.
        assert_eq!(pruned(&[]), (2, 0, StdVec::new()));
    }

    /// What a scan is given to skip by: its conditions' columns, and its
    /// cutoff's column and whether descending.
    type SkippedBy = (StdVec<u32>, Option<u32>);

    /// One batch of four rows: `a` is 1, 2, null and 0, `b` 10, 20, 30 and
    /// null.
    struct Nullable;

    impl Scannable for Nullable {
        type State<'s>
            = bool
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            2
        }

        fn column_name(&self, column: u32) -> &str {
            ["a", "b"][column as usize]
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<bool, Error> {
            Ok(false)
        }

        fn next(
            &self,
            _: &mut ScanContext,
            columns: &[(u32, Forms)],
            done: &mut bool,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            let env = Env::current();
            if *done {
                return Ok(false);
            }
            batch.reset(4);
            for &(column, _) in columns {
                let cells =
                    [[Some(1), Some(2), None, Some(0)], [Some(10), Some(20), Some(30), None]];
                let mut values = Buffer::allocate(env, 32).unwrap();
                let mut validity = Buffer::allocate(env, 1).unwrap();
                for (row, cell) in cells[column as usize].iter().enumerate() {
                    values.as_mut_slice::<i64>()[row] = cell.unwrap_or(0);
                    validity.as_mut_slice::<u8>()[0] |= u8::from(cell.is_some()) << row;
                }
                let column = ColumnView::new(
                    &mut crate::context::EvalContext::new(env),
                    DataType::Int64,
                    values,
                    Some(validity),
                )
                .unwrap();
                assert!(batch.push_column(env, column).is_ok());
            }
            *done = true;
            Ok(true)
        }
    }

    /// `WHERE a > 1 OR b IS NULL`, with only `b` in the output, pruned: the
    /// rows kept, as whether `b` is null and its value, and how many columns
    /// batches have.
    #[test]
    fn filters_and_keeps_the_columns_it_reads() {
        let env = Env::current();
        let table = DynScannable::new(env, Nullable).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut bindings = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            bindings.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let scan = plan.add_node(scan, &[]).unwrap();
        let (a, b) = (bindings[0].column.0, bindings[1].column.0);
        let mut nodes = compared(a, Comparison::Greater, 1);
        nodes.push(ExprStep::new(ExprOp::Column, b, 0, 0));
        nodes.push(ExprStep::new(ExprOp::IsNull, 3, 0, 0));
        nodes.push(ExprStep::new(ExprOp::Or, 2, 4, 0));
        let filter = filter(&mut plan, &nodes);
        plan.add_node(filter, &[scan]).unwrap();
        assert!(plan.output.push(bindings[1]).is_ok());
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();

        let physical = lower_planned(&mut plan).unwrap();
        let query = Env::current();
        let mut memory = Array::empty(query);
        let mut execution = physical.start(query, &mut memory, &[]).unwrap();
        let mut batch = RowBatch::new();
        assert!(execution.next(&mut batch).unwrap());
        let b = batch.column(physical.columns()[0].position);
        let Kept::Select(rows) = batch.selection().kept() else { panic!("not narrowed") };
        let kept: StdVec<(bool, i64)> = rows
            .iter()
            .map(|&row| (b.is_null(u32::from(row)), b.int64s()[usize::from(row)]))
            .collect();
        // Row 1 has `a > 1`; row 3 has a null `b`.
        assert_eq!(kept, [(false, 20), (true, 0)]);
        // `a` is read by the filter, so it isn't pruned.
        assert_eq!(batch.column_count(), 2);
        assert!(!execution.next(&mut batch).unwrap());
    }

    /// As many columns as it holds, with no rows.
    struct Wide(u32);

    impl Scannable for Wide {
        type State<'s>
            = ()
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            self.0
        }

        fn column_name(&self, _: u32) -> &'static str {
            "c"
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<(), Error> {
            Ok(())
        }

        fn next(
            &self,
            _: &mut ScanContext,
            _: &[(u32, Forms)],
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<bool, Error> {
            Ok(false)
        }
    }

    #[test]
    fn lowers_wide_batches() {
        let env = Env::current();
        let table = DynScannable::new(env, Wide(100)).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 100).unwrap();
        for column in 0..100 {
            let binding = plan.add_column("c", DataType::Int64, true).unwrap();
            let scanned = ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT };
            assert!(columns.push(scanned).is_ok());
            assert!(plan.output.push(binding).is_ok());
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        plan.add_node(scan, &[]).unwrap();
        assert!(lower_planned(&mut plan).is_ok());
    }

    /// Three batches of four rows of `a`, `b` and `c`: row `r` of batch `n`
    /// holds `100 * k + 10 * n + r` in column `k`. Its columns can be lazy if
    /// `lazy`, with handles saying which column and batch; each load is noted
    /// in `loads`, as the column, the batch and the rows it read, and the
    /// columns of each scan's conditions in `conditions`. If `applies`, it
    /// says it applies conditions, but reads one row of 999s, which meets
    /// none.
    struct Counted<'a> {
        lazy: bool,
        loads: &'a RefCell<StdVec<(u8, u8, StdVec<u16>)>>,
        conditions: &'a RefCell<StdVec<SkippedBy>>,
    }

    impl Scannable for Counted<'_> {
        type State<'s>
            = u8
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;

        fn column_count(&self) -> u32 {
            3
        }

        fn column_name(&self, column: u32) -> &str {
            ["a", "b", "c"][column as usize]
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<u8, Error> {
            Ok(0)
        }

        fn next(
            &self,
            context: &mut ScanContext,
            columns: &[(u32, Forms)],
            batches: &mut u8,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            if *batches == 3 {
                return Ok(false);
            }
            batch.reset(4);
            for &(column, forms) in columns {
                let column = if forms.contains(Forms::LAZY) {
                    let handle = [u8::try_from(column).unwrap(), *batches];
                    ColumnView::lazy(context.eval(), DataType::Int64, &handle, 4).unwrap()
                } else {
                    let base = 100 * i64::from(column) + 10 * i64::from(*batches);
                    ColumnView::from_int64s(
                        context.eval(),
                        (0..4).map(|row: i32| Some(base + i64::from(row))),
                    )
                    .unwrap()
                };
                assert!(batch.push_column(context.env(), column).is_ok());
            }
            *batches += 1;
            Ok(true)
        }

        /// Notes them, and reads with `open`.
        fn open_within(
            &self,
            context: &mut ScanContext,
            columns: &[(u32, Forms)],
            conditions: &[Condition],
        ) -> Result<u8, Error> {
            let columns_hit =
                conditions.iter().filter(|c| c.dynamic().is_none()).map(Condition::column);
            let columns_hit = columns_hit.collect();
            let cutoff = conditions.iter().find_map(Condition::dynamic).map(|cutoff| cutoff.column);
            self.conditions.borrow_mut().push((columns_hit, cutoff));
            self.open(context, columns)
        }

        fn forms(&self, _: u32) -> Forms {
            if self.lazy { Forms::FLAT | Forms::LAZY } else { Forms::FLAT }
        }

        fn new_loader(&self, _: &mut ScanContext) -> Result<(), Error> {
            Ok(())
        }

        fn load(
            &self,
            context: &mut ScanContext,
            (): &mut (),
            lazy: &ColumnView,
            selection: &Selection,
            _: Forms,
        ) -> Result<ColumnView, Error> {
            let (handle, start) = lazy.handle();
            let (column, batch) = (handle[0], handle[1]);
            let rows: StdVec<u16> = match selection.kept() {
                Kept::Prefix => (0..4).collect(),
                Kept::None => StdVec::new(),
                Kept::Select(rows) => rows.into(),
            };
            let base = 100 * i64::from(column) + 10 * i64::from(batch) + i64::from(start);
            let values = (0..4).map(|row: i32| Some(base + i64::from(row)));
            self.loads.borrow_mut().push((column, batch, rows));
            Ok(ColumnView::from_int64s(context.eval(), values).unwrap())
        }
    }

    /// Runs `Counted` through `WHERE`s that each keep rows with a column
    /// less than or greater than a value, with `output` as the plan's output,
    /// optimized: the kept rows of the output, and how many rows there were.
    fn counted(
        table: &DynScannable,
        filters: &[(usize, Comparison, i64)],
        output: &[usize],
    ) -> (StdVec<StdVec<i64>>, u32) {
        let (kept, rows, _) = counted_steps(table, filters, output);
        (kept, rows)
    }

    /// As `counted`, and the pipeline's steps.
    fn counted_steps(
        table: &DynScannable,
        filters: &[(usize, Comparison, i64)],
        output: &[usize],
    ) -> (StdVec<StdVec<i64>>, u32, alloc::string::String) {
        let env = Env::current();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 3).unwrap();
        let mut bindings = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b"), (2, "c")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            bindings.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(table, columns)).unwrap();
        let mut node = plan.add_node(scan, &[]).unwrap();
        for &(column, comparison, value) in filters {
            let column = bindings[column].column.0;
            let filter = filter(&mut plan, &compared(column, comparison, value));
            let children = [node];
            node = plan.add_node(filter, &children).unwrap();
        }
        for &i in output {
            assert!(plan.output.push(bindings[i]).is_ok());
        }
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();

        let physical = lower_planned(&mut plan).unwrap();
        let query = Env::current();
        let mut memory = Array::empty(query);
        let mut execution = physical.start(query, &mut memory, &[]).unwrap();
        let mut batch = RowBatch::new();
        let (mut kept, mut rows) = (StdVec::new(), 0);
        while execution.next(&mut batch).unwrap() {
            rows += batch.row_count();
            let selected: StdVec<u16> = match batch.selection().kept() {
                Kept::Prefix => (0..4).collect(),
                Kept::None => StdVec::new(),
                Kept::Select(rows) => rows.into(),
            };
            for row in selected {
                let columns = physical.columns().iter().map(|c| batch.column(c.position));
                kept.push(columns.map(|column| column.int64s()[usize::from(row)]).collect());
            }
        }
        (kept, rows, explained(&physical))
    }

    #[test]
    fn loads_lazy_columns_where_read_for_the_rows_kept() {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table =
            DynScannable::new(env, Counted { lazy: true, loads: &loads, conditions: &conditions })
                .unwrap();
        // `a > 11` keeps rows 2 and 3 of batch 1, and batch 2; `b < 122` then
        // drops rows 2 and 3 of batch 2.
        let filters = [(0, Comparison::Greater, 11), (1, Comparison::Less, 122)];
        let (kept, _, steps) = counted_steps(&table, &filters, &[2, 0]);
        assert_eq!(kept, [[212, 12], [213, 13], [220, 20], [221, 21]]);
        assert_eq!(steps, "Scan | Filter | Materialize | Filter | Materialize");
        // `a` is read by the scan's parent, so it isn't lazy. `b` is loaded
        // for the second filter, and `c` for the output, only for the batches
        // and rows still kept.
        let b = [(1, 1, vec![2, 3]), (1, 2, vec![0, 1, 2, 3])];
        let c = [(2, 1, vec![2, 3]), (2, 2, vec![0, 1])];
        assert_eq!(*loads.borrow(), [b[0].clone(), c[0].clone(), b[1].clone(), c[1].clone()]);
    }

    #[test]
    fn never_loads_columns_nothing_reads() {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table =
            DynScannable::new(env, Counted { lazy: true, loads: &loads, conditions: &conditions })
                .unwrap();
        // With no output, a column is still scanned, for its rows.
        assert_eq!(counted(&table, &[], &[]), (vec![StdVec::new(); 12], 12));
        assert!(loads.borrow().is_empty());
    }

    #[test]
    fn pushes_conditions_down_to_scans() {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table = Counted { lazy: false, loads: &loads, conditions: &conditions };
        let table = DynScannable::new(env, table).unwrap();
        let filters =
            [(0, Comparison::Greater, 11), (1, Comparison::Less, 122), (0, Comparison::Less, 21)];
        // The filters still test them.
        assert_eq!(counted(&table, &filters, &[0]).0, [[12], [13], [20]]);
        // Each filter's, for the scan to apply: two on `a`, one on `b`.
        assert_eq!(*conditions.borrow(), [(vec![0, 0, 1], None)]);
        // Without filters there's nothing to push down.
        counted(&table, &[], &[0]);
        assert_eq!(conditions.borrow().len(), 1);
    }

    #[test]
    fn reads_eagerly_from_tables_that_cant_be_lazy() {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table =
            DynScannable::new(env, Counted { lazy: false, loads: &loads, conditions: &conditions })
                .unwrap();
        let filters = [(0, Comparison::Greater, 11), (1, Comparison::Less, 122)];
        let (kept, _) = counted(&table, &filters, &[2, 0]);
        assert_eq!(kept, [[212, 12], [213, 13], [220, 20], [221, 21]]);
        assert!(loads.borrow().is_empty());
    }

    /// What `Counted`'s scan is given to skip by, under `stages`, bottom up:
    /// a filter `a > 0`, `ORDER BY b DESC` or a `LIMIT` of their count.
    fn skipped_by(stages: &[Stage]) -> StdVec<SkippedBy> {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table = Counted { lazy: false, loads: &loads, conditions: &conditions };
        let table = DynScannable::new(env, table).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut ids = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            ids.push(binding.column.0);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let mut node = plan.add_node(scan, &[]).unwrap();
        for stage in stages {
            let op = match *stage {
                Stage::Filter => filter(&mut plan, &compared(ids[0], Comparison::Greater, 0)),
                Stage::OrderBy => {
                    let key = SortKey { column: ids[1], descending: true, nulls_first: false };
                    let keys = SmallVec::fixed_from(env, [key].into_iter()).unwrap();
                    DynOp::new(env, crate::sort::OrderByOp { keys, publish: None }).unwrap()
                }
                Stage::Limit(count) => {
                    DynOp::new(env, crate::limit::LimitOp::literal(count, 0)).unwrap()
                }
            };
            let children = [node];
            node = plan.add_node(op, &children).unwrap();
        }
        let a = Named { name: plan.names.add("a").unwrap(), column: Column(ids[0]) };
        assert!(plan.output.push(a).is_ok());
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();
        let physical = lower_planned(&mut plan).unwrap();
        let mut memory = crate::containers::Array::zeroed(env, 0).unwrap();
        let mut exec = physical.start(env, &mut memory, &[]).unwrap();
        let _ = exec.next(&mut RowBatch::new());
        drop(exec);
        drop(physical);
        drop(plan);
        conditions.borrow().clone()
    }

    /// A stage of `skipped_by`'s plans.
    enum Stage {
        Filter,
        OrderBy,
        Limit(u64),
    }

    #[test]
    fn tells_scans_the_cutoff_a_top_k_above_publishes() {
        use Stage::{Filter, Limit, OrderBy};
        // Filters only drop rows by their values, so rows past the cutoff
        // can be skipped below them too.
        let skipped = skipped_by(&[Filter, OrderBy, Limit(2)]);
        assert_eq!(skipped, [(vec![0], Some(1))]);
        // A filter written above the sort moves below it, so this plan is
        // the same as the first. A limit below the sort keeps the first rows
        // whatever their keys, so nothing can be skipped.
        assert_eq!(skipped_by(&[OrderBy, Filter, Limit(2)]), skipped);
        assert!(skipped_by(&[Limit(5), OrderBy, Limit(2)]).is_empty());
    }

    /// Three batches of 2,048 rows of `a`, each its row's number. Before each
    /// batch, it notes in `seen` the cutoff it's been told to read, if any.
    struct Ascending<'a> {
        slot: core::cell::Cell<Option<u32>>,
        seen: &'a RefCell<StdVec<Option<i64>>>,
    }

    impl Scannable for Ascending<'_> {
        type State<'s>
            = u32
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
            "a"
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<u32, Error> {
            Ok(0)
        }

        fn next(
            &self,
            context: &mut ScanContext,
            _: &[(u32, Forms)],
            batches: &mut u32,
            batch: &mut RowBatch,
        ) -> Result<bool, Error> {
            if *batches == 3 {
                return Ok(false);
            }
            let bound = self.slot.get().and_then(|slot| context.bound(slot));
            self.seen.borrow_mut().push(bound.map(|bound| bound.parts().1));
            batch.reset(BATCH_ROWS_MAX);
            let first = i64::from(*batches * BATCH_ROWS_MAX);
            let rows = (0..BATCH_ROWS_MAX).map(|row| Some(first + i64::from(row)));
            let column = ColumnView::from_int64s(context.eval(), rows).unwrap();
            assert!(batch.push_column(context.env(), column).is_ok());
            *batches += 1;
            Ok(true)
        }

        fn open_within(
            &self,
            context: &mut ScanContext,
            columns: &[(u32, Forms)],
            conditions: &[Condition],
        ) -> Result<u32, Error> {
            let cutoff = conditions.iter().find_map(Condition::dynamic);
            self.slot.set(cutoff.map(|cutoff| cutoff.slot));
            self.open(context, columns)
        }
    }

    #[test]
    fn publishes_a_top_k_cutoff_to_the_scan_below() {
        let env = Env::current();
        let seen = RefCell::new(StdVec::new());
        let table = Ascending { slot: core::cell::Cell::new(None), seen: &seen };
        let table = DynScannable::new(env, table).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let a = plan.add_column("a", DataType::Int64, false).unwrap();
        let read = ScanColumn { column: 0, binding: a.column.0, forms: Forms::FLAT };
        let columns = SmallVec::fixed_from(env, [read].into_iter()).unwrap();
        let scan = plan.add_node(DynOp::new(env, ScanOp::new(&table, columns)).unwrap(), &[]);
        let key = SortKey { column: a.column.0, descending: false, nulls_first: true };
        let keys = SmallVec::fixed_from(env, [key].into_iter()).unwrap();
        let children = [scan.unwrap()];
        let order_by = DynOp::new(env, crate::sort::OrderByOp { keys, publish: None }).unwrap();
        let children = [plan.add_node(order_by, &children).unwrap()];
        let limit = DynOp::new(env, crate::limit::LimitOp::literal(3, 0)).unwrap();
        plan.add_node(limit, &children).unwrap();
        assert!(plan.output.push(a).is_ok());
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();
        let physical = lower_planned(&mut plan).unwrap();
        let mut memory = Array::empty(env);
        let mut execution = physical.start(env, &mut memory, &[]).unwrap();
        let (mut batch, mut rows) = (RowBatch::new(), StdVec::new());
        while execution.next(&mut batch).unwrap() {
            let (selection, column) = (batch.selection(), batch.column(0));
            let kept = (0..selection.len()).map(|i| selection.kept().row(i) as usize);
            rows.extend(kept.map(|row| column.int64s()[row]));
        }
        drop(execution);
        assert_eq!(rows, [0, 1, 2]);
        // Once it holds two batches, the `TopK` publishes its third row.
        assert_eq!(*seen.borrow(), [None, None, Some(2)]);
    }

    /// A table of one column, `a`, of 7 rows from -3 to 9, which it says
    /// only through `summary`, if `knows`: it has no rows to read.
    struct Summarized {
        knows: bool,
    }

    impl Scannable for Summarized {
        type State<'s>
            = ()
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
            "a"
        }

        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }

        fn open(&self, _: &mut ScanContext, _: &[(u32, Forms)]) -> Result<(), Error> {
            Ok(())
        }

        fn next(
            &self,
            _: &mut ScanContext,
            _: &[(u32, Forms)],
            (): &mut (),
            _: &mut RowBatch,
        ) -> Result<bool, Error> {
            Ok(false)
        }

        fn summary(&self, column: Option<u32>) -> Option<Summary> {
            let bounds = column.map(|_| Bounds { min: -3, max: 9 });
            self.knows.then_some(Summary { rows: 7, bounds })
        }
    }

    /// `COUNT(*)`, `MIN(a)` and `MAX(a)` of `Summarized`, optimized: the
    /// pipeline's steps and its one row, or none.
    fn summarized(knows: bool) -> (alloc::string::String, StdVec<i64>) {
        use crate::aggregate::tests::{TestCount, TestSummary};
        use crate::aggregate::{AggregateCall, AggregateOp, SummaryValue};
        let env = Env::current();
        let table = DynScannable::new(env, Summarized { knows }).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let a = plan.add_column("a", DataType::Int64, true).unwrap();
        let columns = [ScanColumn { column: 0, binding: a.column.0, forms: Forms::FLAT }];
        let columns = SmallVec::fixed_from(env, columns.into_iter()).unwrap();
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let scan = plan.add_node(scan, &[]).unwrap();
        let mut aggregates = StdVec::new();
        let functions = [
            (crate::aggregate::DynAggregate::new(env, TestCount(true)).unwrap(), None),
            (
                crate::aggregate::DynAggregate::new(env, TestSummary(SummaryValue::Min)).unwrap(),
                Some(a.column.0),
            ),
            (
                crate::aggregate::DynAggregate::new(env, TestSummary(SummaryValue::Max)).unwrap(),
                Some(a.column.0),
            ),
        ];
        for (agg, input) in functions {
            let info = agg.info();
            let function = plan.add_aggregate(env, agg).unwrap().unwrap();
            let binding = plan.add_column("x", DataType::Int64, true).unwrap();
            aggregates.push(AggregateCall {
                function,
                info,
                input,
                distinct: false,
                binding: binding.column.0,
            });
            assert!(plan.output.push(binding).is_ok());
        }
        let aggregate = AggregateOp {
            keys: SmallVec::fixed(env, 0).unwrap(),
            aggregates: SmallVec::fixed_from(env, aggregates.into_iter()).unwrap(),
            from_summary: None,
        };
        let aggregate = DynOp::new(env, aggregate).unwrap();
        plan.add_node(aggregate, &[scan]).unwrap();
        let scoped = crate::allocator::ScopedAllocator::new(env);
        crate::optimize::optimize(&scoped, env, &mut plan).unwrap();
        let physical = lower_planned(&mut plan).unwrap();
        let query = Env::current();
        let mut memory = Array::empty(query);
        let mut execution = physical.start(query, &mut memory, &[]).unwrap();
        let mut batch = RowBatch::new();
        let mut row = StdVec::new();
        if execution.next(&mut batch).unwrap() {
            row = physical.columns().iter().map(|c| batch.column(c.position).int64s()[0]).collect();
        }
        (explained(&physical), row)
    }

    #[test]
    fn answers_aggregates_from_what_a_table_knows_without_reading_it() {
        let (steps, row) = summarized(true);
        assert_eq!(steps, "Values");
        assert_eq!(row, [7, -3, 9]);
        // Without a summary, it's scanned, and with no rows, has a row of
        // zero and nulls.
        assert_eq!(summarized(false).0, "Scan | HashAggregate / Served");
    }

    /// Reads one column, taking it in `accepts`; it's never lowered.
    struct Reads {
        column: ColumnId,
        accepts: Forms,
    }

    impl<'c> Op<'c> for Reads {
        fn reads(&self, reads: &mut Needed) {
            reads.need(self.column);
        }

        fn accepts(&self, _: &Exprs, column: ColumnId, _: DataType) -> Forms {
            if column == self.column { self.accepts } else { Forms::FLAT }
        }

        fn derive<'p>(
            &self,
            _: &mut DeriveContext<'p, '_, 'c>,
        ) -> Result<OutputProperties<'p>, LowerError> {
            failed!()
        }

        fn lower(&self, _: &PlanNode<'c>, _: &mut Lowering<'_, '_, 'c>) -> Result<(), LowerError> {
            failed!()
        }
    }

    /// How many nodes a plan has once its forms are chosen: a scan of
    /// `Counted`, a filter on `a`, and ops reading `b`, each in its forms of
    /// `accepts`, in turn.
    fn nodes_with(accepts: &[Forms]) -> usize {
        let env = Env::current();
        let (loads, conditions) = (RefCell::new(StdVec::new()), RefCell::new(StdVec::new()));
        let table =
            DynScannable::new(env, Counted { lazy: true, loads: &loads, conditions: &conditions })
                .unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut columns = SmallVec::fixed(env, 2).unwrap();
        let mut bindings = StdVec::new();
        for (column, name) in [(0, "a"), (1, "b")] {
            let binding = plan.add_column(name, DataType::Int64, true).unwrap();
            assert!(
                columns
                    .push(ScanColumn { column, binding: binding.column.0, forms: Forms::FLAT })
                    .is_ok()
            );
            bindings.push(binding);
        }
        let scan = DynOp::new(env, ScanOp::new(&table, columns)).unwrap();
        let scan = plan.add_node(scan, &[]).unwrap();
        let filter = filter(&mut plan, &compared(bindings[0].column.0, Comparison::Greater, 0));
        let mut below = plan.add_node(filter, &[scan]).unwrap();
        for &accepts in accepts {
            let reads = DynOp::new(env, Reads { column: bindings[1].column.0, accepts }).unwrap();
            let children = [below];
            below = plan.add_node(reads, &children).unwrap();
        }
        let scoped = crate::allocator::ScopedAllocator::new(env);
        choose_forms(&scoped, env, &mut plan).unwrap();
        plan.nodes.len()
    }

    #[test]
    fn loads_lazy_columns_only_for_readers_that_dont_take_them_lazy() {
        // `b` passes the filter before it's read, so it's made lazy: loaded
        // below a reader that takes it flat, by one more node, and handed as
        // it is to one that takes it lazy.
        assert_eq!(nodes_with(&[Forms::FLAT]), 4);
        assert_eq!(nodes_with(&[Forms::LAZY]), 3);
        // Every reader gets the column as the first does, so it's loaded
        // for the first if a later one doesn't take it lazy.
        assert_eq!(nodes_with(&[Forms::LAZY, Forms::FLAT]), 5);
        assert_eq!(nodes_with(&[Forms::LAZY, Forms::LAZY]), 4);
    }
}
