//! `LogicalPlan`: what a query does, as Perfetto's: a tree of operations over
//! columns named by id, independent of how batches lay them out. Frontends
//! build one; `plan_nodes` plans it, asking each operation what it needs of
//! its inputs and what it outputs, then `lower` turns it into a pipeline,
//! asking each to lower itself, so extensions can add operations.

use core::marker::PhantomData;

use crate::aggregate::DynAggregate;
use crate::allocator::AllocError;
use crate::column::{DataType, Forms};
use crate::condition::{CONDITIONS_MAX, Condition};
use crate::containers::{BitSlice, InlineVec, SMALL_VEC_MAX, SmallVec};
use crate::env::Env;
use crate::erase::{Erased, OpTable, Opaque, ValueRef};
use crate::error::Error;
use crate::estimate::{Estimate, RowEstimate};
use crate::expression::{Expr, ExprOp, Exprs, columns_of, conjuncts, mark_expr_columns};
use crate::function::DynFunction;
use crate::join::JoinOp;
use crate::lower::{LowerError, Lowering};
use crate::names::Names;
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{ARRANGEMENT_KEYS_MAX, DeriveContext, InputNeeds, OutputProperties};
use crate::predicate::{Filter, tested_forms};
use crate::query::Named;
use crate::scannable::{DynScannable, Key, Summary};
use crate::statement::Statement;
use crate::step::{DynTransform, Step};
use crate::string_pool::Id;
use crate::window::DynWindowFunction;

/// The most nodes a plan can have.
pub const PLAN_NODES_MAX: usize = 1 << 16;
/// The most bytes a plan's names take.
pub const PLAN_NAME_BYTES_MAX: usize = SMALL_VEC_MAX;

/// Stable within a plan. Lowering gives each a position in batches.
pub type ColumnId = u32;

pub type PlanNodeId = u32;

/// A key rows are sorted by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SortKey {
    pub column: ColumnId,
    pub descending: bool,
    pub nulls_first: bool,
}

pub struct ColumnSchema {
    /// What type its values are.
    pub data_type: DataType,
    /// Whether it can hold a null.
    pub nullable: bool,
}

/// An operation in a plan that reads what it borrows for `'c`, and knows how
/// to lower itself.
pub trait Op<'c> {
    /// Drops the columns this makes that aren't in `needed`, and marks the
    /// ones it reads. By default, it drops none, and marks what `reads` does.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.reads(needed);
        Pruned::Keep
    }

    /// Marks the columns whose values this reads. By default, all of them.
    fn reads(&self, reads: &mut Needed) {
        reads.need_all();
    }

    /// Checks each column this reads is among its inputs', in `scope`, and
    /// adds the columns its rows have to it. By default, it reads none, and
    /// its rows have all of its inputs' columns.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for input in 0..scope.inputs.len() {
            scope.pass(input);
        }
        Ok(())
    }

    /// Of the columns this reads, the forms it takes `column` in. By default,
    /// flat only. Accept a form only where it gains, not just where it can be
    /// read: a dictionary pays where testing an entry costs much more than
    /// looking a row's entry up, as comparing strings, hashing into a group
    /// or adding to a set do, and not where it costs about as much, as
    /// comparing an integer does (ClickBench's integer filters were 11-63%
    /// slower through dictionaries). `data_type` is `column`'s type.
    fn accepts(&self, exprs: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        let _ = (exprs, column, data_type);
        Forms::FLAT
    }

    /// Whether this op hands `column` on to the ops above it, as a filter
    /// does. False for an aggregate's keys, which come out one row per
    /// group. When false, ops above don't affect which forms, such as
    /// dictionary, the column can be loaded in. True by default.
    fn passes_through(&self, column: ColumnId) -> bool {
        let _ = column;
        true
    }

    /// Tells this, if it makes `column`, the forms the plan allows it in,
    /// and returns those of them it will make it in. By default, flat only.
    fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
        let _ = (column, allowed);
        Forms::FLAT
    }

    /// If this passes on its child's rows as they are but for leaving some
    /// out, as a filter does: a copy of the part of its condition that reads
    /// only `column`, for what makes the rows to skip by. By default, it
    /// passes on other rows, so nothing below can use its condition.
    fn give_condition(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        column: ColumnId,
    ) -> Result<Given, AllocError> {
        let _ = (exprs, env, column);
        Ok(Given::Stop)
    }

    /// Which input, if any, a condition from above on `column` can be
    /// applied to instead, with the same result. For example, a condition on
    /// a column one side of a join makes can be applied to that side. By
    /// default, none.
    fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        let _ = column;
        None
    }

    /// For an op that drops rows by a condition, as a filter does: splits off
    /// the parts of the condition that `below`, its child, can apply to one
    /// of its inputs instead (see `moves_condition`), returning them as new
    /// filters, one per input, and keeping the rest. By default, nothing is
    /// split off.
    fn split_below(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        below: &DynOp<'c>,
    ) -> Result<Moved<'c>, AllocError> {
        let _ = (exprs, env, below);
        Ok(Moved::none())
    }

    /// Whether this makes `column` and takes conditions on it. By default,
    /// no.
    fn takes_condition(&self, column: ColumnId) -> bool {
        let _ = column;
        false
    }

    /// Takes `condition`, from an op above, on the rows it makes of
    /// `column`: pushdown. Only called if `takes_condition` says so.
    fn take_condition(
        &mut self,
        exprs: &Exprs,
        literals: Option<&crate::string_pool::StringPool>,
        env: &Env,
        column: ColumnId,
        condition: Conjuncts,
    ) -> Result<(), AllocError> {
        let _ = (exprs, literals, env, column, condition);
        failed!()
    }

    /// The op that loads `columns`, which this makes lazy, each in one of
    /// the forms given with it, to put above it. Only called for columns
    /// `allow` said it would make lazy.
    fn materialize(
        &self,
        env: &Env,
        columns: SmallVec<(ColumnId, Forms)>,
    ) -> Result<DynOp<'c>, AllocError> {
        let _ = (env, columns);
        failed!()
    }

    /// What's known of the rows this makes without reading them, and of
    /// `column`'s values if given, as `Scannable::summary`. By default,
    /// nothing.
    fn summary(&self, column: Option<ColumnId>) -> Option<Summary> {
        let _ = column;
        None
    }

    /// Whether this now makes its rows from what `child`, its one child,
    /// says of its own in `summary`, without reading them. By default, it
    /// can't.
    fn use_summary(&mut self, env: &Env, child: &DynOp<'c>) -> Result<bool, AllocError> {
        let _ = (env, child);
        Ok(false)
    }

    /// The estimate of the rows this will make, worked out from its inputs'
    /// estimates, or `None` for the default. The default is at most as many
    /// rows as the first input, with that input's keys that this passes
    /// through, none of them a sequence any more, since this may drop rows.
    fn estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        let _ = (exprs, inputs);
        None
    }

    /// Takes `slot` to publish a `Bound` in, as it runs, on a column of one
    /// of its inputs that its rows outside of can't change what it outputs,
    /// if it has one that `bounded` says can be: as a sort a `LIMIT` reads
    /// the first rows of does on its first key, once it holds enough rows.
    /// Returns which input, and the column. By default, it has none.
    fn give_bound(
        &mut self,
        exprs: &Exprs,
        slot: u32,
        bounded: Bounded<'_>,
    ) -> Option<(u32, ColumnId)> {
        let _ = (exprs, slot, bounded);
        None
    }

    /// This, if it's a join: what the join planner reorders. By default,
    /// it isn't.
    fn as_join(&self) -> Option<&JoinOp> {
        None
    }

    /// This, if it's a shared CTE reader.
    fn as_read_cte(&self) -> Option<&crate::cte::ReadCteOp> {
        None
    }

    /// Whether it can leave columns it makes unread until rows are kept, as
    /// a scan of Parquet does: then dropping rows early saves reading them.
    /// By default, it can't.
    fn defers(&self) -> bool {
        false
    }

    /// This, if it's a filter. By default, it isn't.
    fn as_filter(&self) -> Option<&FilterOp> {
        None
    }

    /// Makes the choices that depend on its inputs' estimates, such as which
    /// side of a join to build. By default, there are none.
    fn choose(&mut self, exprs: &Exprs, inputs: &[Estimate]) {
        let _ = (exprs, inputs);
    }

    /// What this needs of the rows of input `input`. By default, nothing.
    fn needs(&self, input: u32) -> InputNeeds<'_> {
        let _ = input;
        InputNeeds::NONE
    }

    /// What is known of this node's output, given its inputs' needs are met.
    fn derive<'p>(
        &self,
        derive: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError>;

    /// Adds what runs `node`, which holds this, to `lowering`: first its
    /// inputs, through `Lowering::lower_input`, then the source or steps that
    /// make what `derive` said. It decides nothing about row order.
    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError>;
}

/// The filters split off an op's condition, one for each input of the op
/// below, and whether nothing of the condition is left.
pub struct Moved<'c> {
    pub filters: [Option<DynOp<'c>>; 2],
    pub emptied: bool,
}

impl<'c> Moved<'c> {
    /// Nothing split off.
    pub fn none() -> Moved<'c> {
        Moved { filters: [None, None], emptied: false }
    }
}

/// What an op gives up of its condition on a column.
pub enum Given {
    /// It passes on other rows than its child's: nothing below can apply a
    /// condition of it, or of anything above it.
    Stop,
    /// It passes on its child's rows: a copy of the part of its condition
    /// that reads only the column, if any, and any above may give theirs
    /// too.
    Passed(Option<Conjuncts>),
}

/// The parts of a condition, all of which must be true: the top-level
/// conjuncts of an expression, or of several.
pub type Conjuncts = SmallVec<Expr>;

/// An `Op` of any type that lives for `'c`, owned in memory from an
/// `Env`, and the functions that know its type.
pub type DynOp<'c> = Erased<'c, OpTable<'c, Opaque>>;

/// Whether a column can be bounded, as `Op::give_bound` asks.
pub(crate) type Bounded<'b> = &'b dyn Fn(ColumnId) -> bool;

/// Holds `T`'s table.
struct Functions<'c, T>(PhantomData<(&'c (), T)>);

impl<'c, T: Op<'c> + 'c> Functions<'c, T> {
    const TABLE: OpTable<'c, T> = OpTable {
        prune: |mut op, needed| op.prune(needed),
        reads: |op, reads| op.reads(reads),
        scope: |op, scope| op.scope(scope),
        accepts: |op, exprs, column, data_type| op.accepts(exprs, column, data_type),
        passes_through: |op, column| op.passes_through(column),
        allow: |mut op, column, allowed| op.allow(column, allowed),
        give_condition: |mut op, exprs, env, column| op.give_condition(exprs, env, column),
        takes_condition: |op, column| op.takes_condition(column),
        take_condition: |mut op, exprs, literals, env, column, condition| {
            op.take_condition(exprs, literals, env, column, condition)
        },
        materialize: |op, env, columns| op.materialize(env, columns),
        summary: |op, column| op.summary(column),
        use_summary: |mut op, env, child| op.use_summary(env, child),
        moves_condition: |op, column| op.moves_condition(column),
        split_below: |mut op, exprs, env, below| op.split_below(exprs, env, below),
        estimate: |op, exprs, inputs| op.estimate(exprs, inputs),
        choose: |mut op, exprs, inputs| op.choose(exprs, inputs),
        as_join: |op| ValueRef::get(op).as_join(),
        as_read_cte: |op| ValueRef::get(op).as_read_cte(),
        defers: |op| op.defers(),
        as_filter: |op| ValueRef::get(op).as_filter(),
        give_bound: |mut op, exprs, slot, bounded| op.give_bound(exprs, slot, bounded),
        needs: |op, input| ValueRef::get(op).needs(input),
        derive: |op, derive| op.derive(derive),
        lower: |op, node, lowering| op.lower(node, lowering),
    };
}

impl<'c> DynOp<'c> {
    pub fn new<T: Op<'c> + 'c>(env: &Env, op: T) -> Result<DynOp<'c>, AllocError> {
        Erased::with_table(env, op, &Functions::<'c, T>::TABLE)
    }

    /// The op's estimate, or the default estimate if it gives none.
    pub(crate) fn estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Estimate {
        if let Some(estimate) = self.op_estimate(exprs, inputs) {
            return estimate;
        }
        let Some(input) = inputs.first() else { return Estimate::of(RowEstimate::UNKNOWN) };
        let mut out = Estimate::of(input.rows);
        for &(column, key) in input.known_keys() {
            if self.passes_through(column) {
                out.add_key(column, key.min(Key::Unique));
            }
        }
        out
    }
}

/// An operation, and the nodes whose rows it reads.
pub struct PlanNode<'c> {
    pub op: DynOp<'c>,
    pub(crate) children: Children,
}

/// The most nodes a node reads, as a join does.
pub const CHILDREN_MAX: usize = 2;

/// The nodes a node reads, in order.
pub type Children = InlineVec<PlanNodeId, CHILDREN_MAX>;

/// The columns of a node's inputs' rows, and of its own, as its op says
/// while a plan's scopes are checked.
pub struct Scope<'s> {
    /// The plan's expressions, whose columns ops read.
    exprs: &'s Exprs,
    /// Each input's columns, a bit for each of the plan's.
    pub(crate) inputs: &'s [&'s BitSlice],
    /// The node's columns.
    out: &'s mut BitSlice,
}

impl<'s> Scope<'s> {
    pub(crate) fn new(
        exprs: &'s Exprs,
        inputs: &'s [&'s BitSlice],
        out: &'s mut BitSlice,
    ) -> Scope<'s> {
        Scope { exprs, inputs, out }
    }

    /// Checks `column` is among input `input`'s columns.
    pub fn read(&self, input: usize, column: ColumnId) -> Result<(), Error> {
        let has = self.inputs.get(input).is_some_and(|columns| has(columns, column));
        if has { Ok(()) } else { Err(Error::NotInScope) }
    }

    /// Checks each column `expr` reads is among any input's columns.
    pub fn read_expr(&self, expr: Expr) -> Result<(), Error> {
        let mut all = true;
        // From its root, as its nodes may hold other expressions too.
        columns_of(self.exprs.nodes(expr), expr.root, &mut |column| {
            all &= self.inputs.iter().any(|columns| has(columns, column));
        });
        if all { Ok(()) } else { Err(Error::NotInScope) }
    }

    /// Gives the node's rows each of input `input`'s columns.
    pub fn pass(&mut self, input: usize) {
        self.out.or_with(at!(self.inputs, input));
    }

    /// Gives the node's rows `column`.
    pub fn make(&mut self, column: ColumnId) {
        self.out.set(column as usize);
    }
}

/// Whether `columns` has `column`, which may be past their bits: a column
/// added after they were.
pub(crate) fn has(columns: &BitSlice, column: ColumnId) -> bool {
    let column = column as usize;
    columns.words().get(column / 64).is_some_and(|word| word >> (column % 64) & 1 != 0)
}

/// A shared CTE subplan materialized once and read by one or more `ReadCteOp`s.
pub struct SharedCte {
    /// Root node of the CTE subplan.
    pub root: PlanNodeId,
    /// Output columns of the CTE, `None` once pruned because no reader uses them.
    pub columns: SmallVec<Option<ColumnId>>,
    /// Whether any `ReadCteOp` references this CTE (updated by `prune_columns`).
    pub used: bool,
}

/// Borrows what it reads, such as a catalog's tables, for `'c`.
pub struct LogicalPlan<'c> {
    /// The columns' names.
    pub names: Names,
    /// Indexed by `ColumnId`.
    pub columns: SmallVec<ColumnSchema>,
    /// Indexed by `PlanNodeId`.
    pub nodes: SmallVec<PlanNode<'c>>,
    /// The node whose rows are the plan's rows.
    pub root: PlanNodeId,
    /// Shared CTE subplans materialized once and read by `ReadCteOp` leaves.
    pub ctes: SmallVec<SharedCte>,
    /// The columns of the result, in order.
    pub output: SmallVec<Named>,
    /// The nodes of its expressions.
    pub exprs: Exprs,
    /// What its runs read through their context, such as its literals.
    pub(crate) statement: Statement,
}

impl<'c> LogicalPlan<'c> {
    pub fn new(env: &Env) -> Result<LogicalPlan<'c>, AllocError> {
        Ok(LogicalPlan {
            names: Names::new(env, PLAN_NAME_BYTES_MAX)?,
            columns: SmallVec::new(env, SMALL_VEC_MAX)?,
            nodes: SmallVec::new(env, PLAN_NODES_MAX)?,
            root: 0,
            ctes: SmallVec::new(env, PLAN_NODES_MAX)?,
            output: SmallVec::new(env, SMALL_VEC_MAX)?,
            exprs: Exprs::new(env)?,
            statement: Statement::default(),
        })
    }

    /// Replaces `old` with `new` wherever `old` is the plan root or a CTE root.
    pub(crate) fn replace_root(&mut self, old: PlanNodeId, new: PlanNodeId) {
        if self.root == old {
            self.root = new;
        }
        for cte in self.ctes.iter_mut() {
            if cte.root == old {
                cte.root = new;
            }
        }
    }

    /// Adds `literal` to its literals, allocating from `env`, which
    /// must outlive the plan, and returns its id there.
    pub fn add_literal(&mut self, env: &Env, literal: &[u8]) -> Result<Id, AllocError> {
        self.statement.add_literal(env, literal)
    }

    /// Binds `function` to it, allocating from `env`, which must
    /// outlive the plan, and returns its id, or `None` if it has the most it
    /// can.
    pub fn add_function(
        &mut self,
        env: &Env,
        function: DynFunction,
    ) -> Result<Option<u32>, AllocError> {
        self.statement.add_function(env, function)
    }

    /// Binds `aggregate` to it, allocating from `env`, and returns its id, or
    /// `None` if it has the most it can.
    pub fn add_aggregate(
        &mut self,
        env: &Env,
        aggregate: DynAggregate,
    ) -> Result<Option<u32>, AllocError> {
        self.statement.add_aggregate(env, aggregate)
    }

    /// Binds `window` to it, allocating from `env`, and returns its id, or
    /// `None` if it has the most it can.
    pub fn add_window(
        &mut self,
        env: &Env,
        window: DynWindowFunction,
    ) -> Result<Option<u32>, AllocError> {
        self.statement.add_window(env, window)
    }

    /// Declares a parameter of `data_type`, allocating from `env`, and
    /// returns its slot, or `None` if it has the most it can.
    pub fn add_param(&mut self, env: &Env, data_type: DataType) -> Result<Option<u32>, AllocError> {
        self.statement.add_param(env, data_type)
    }

    /// The declared parameters' types, by slot.
    pub fn params(&self) -> &[DataType] {
        self.statement.params()
    }

    /// Allocates a computed scalar slot index, or `None` if `PARAMS_MAX` is reached.
    pub(crate) fn add_scalar(&mut self) -> Option<u32> {
        self.statement.add_scalar()
    }

    /// Total scalar slots allocated on this plan's statement so far.
    pub(crate) fn param_slots(&self) -> usize {
        self.statement.param_slots()
    }

    /// Records the total scalar slots needed by this plan's statement.
    pub(crate) fn set_param_slots(&mut self, slots: u32) {
        self.statement.set_param_slots(slots);
    }

    /// What its runs read, which lowering gives the physical plan.
    pub(crate) fn take_statement(&mut self) -> Statement {
        core::mem::take(&mut self.statement)
    }

    /// A new column, and a copy of `name`, which it can be output as.
    #[cfg(test)]
    pub fn add_column(
        &mut self,
        name: &str,
        data_type: DataType,
        nullable: bool,
    ) -> Result<Named, AllocError> {
        let name = self.names.add(name)?;
        let column = crate::query::Column(self.add_unnamed_column(data_type, nullable)?);
        Ok(Named { name, column })
    }

    /// A new column, which has a name only if it's output.
    #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
    pub fn add_unnamed_column(
        &mut self,
        data_type: DataType,
        nullable: bool,
    ) -> Result<ColumnId, AllocError> {
        let id = self.columns.len() as ColumnId;
        self.columns.push(ColumnSchema { data_type, nullable })?;
        Ok(id)
    }

    /// Adds a node and makes it the root, which holds while a plan is built
    /// bottom up: each node added is the topmost so far.
    #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
    pub fn add_node(
        &mut self,
        op: DynOp<'c>,
        children: &[PlanNodeId],
    ) -> Result<PlanNodeId, AllocError> {
        let id = self.nodes.len() as PlanNodeId;
        self.nodes.push(PlanNode { op, children: Children::from_slice(children)? })?;
        self.root = id;
        Ok(id)
    }

    /// The id of `node`, one of this plan's nodes.
    pub fn id_of(&self, node: &PlanNode<'c>) -> PlanNodeId {
        let offset = core::ptr::from_ref(node).addr() - self.nodes.as_ptr().addr();
        let id = offset / size_of::<PlanNode<'c>>();
        check!(id < self.nodes.len());
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_NODES_MAX`")]
        let id = id as PlanNodeId;
        id
    }
}

/// Reads the rows of a scannable, binding the columns in `columns`, maybe
/// skipping some failing `conditions`.
pub struct ScanOp<'c> {
    /// What it reads.
    scannable: &'c DynScannable<'c>,
    /// The scannable's columns it reads, and what each is bound to.
    columns: SmallVec<ScanColumn>,
    /// Conditions the plan pushed down from filters above, if any, which the
    /// scannable may use to skip: the filters still test every row.
    conditions: core::cell::Cell<Option<SmallVec<Condition>>>,
    has_conditions: bool,
    /// Whether `columns` are in the order of their bindings, as a builder's
    /// are.
    sorted: bool,
}

impl<'c> ScanOp<'c> {
    pub fn new(scannable: &'c DynScannable<'c>, columns: SmallVec<ScanColumn>) -> ScanOp<'c> {
        let sorted = columns.windows(2).all(|pair| at!(pair, 0).binding < at!(pair, 1).binding);
        ScanOp {
            scannable,
            columns,
            conditions: core::cell::Cell::new(None),
            has_conditions: false,
            sorted,
        }
    }

    /// Where the column bound to `column` is among those it reads: by
    /// halving, if they're in order.
    fn find(&self, column: ColumnId) -> Option<usize> {
        if self.sorted {
            self.columns.binary_search_by_key(&column, |c| c.binding).ok()
        } else {
            self.columns.iter().position(|c| c.binding == column)
        }
    }
}

/// A column a scan reads, and what it's bound to in the plan.
#[derive(Clone, Copy)]
pub struct ScanColumn {
    /// Which of the scannable's columns.
    pub column: u32,
    /// What it's bound to.
    pub binding: ColumnId,
    /// The forms it's read in, which the plan chooses.
    pub forms: Forms,
}

impl<'c> Op<'c> for ScanOp<'c> {
    /// Makes the columns it binds.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for column in self.columns.iter() {
            scope.make(column.binding);
        }
        Ok(())
    }

    /// Keeps the needed columns, and at least one: a batch with no columns
    /// has no rows.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.columns.retain(|column| needed.is_needed(column.binding));
        Pruned::Keep
    }

    /// Reads none: it makes them.
    fn reads(&self, _: &mut Needed) {}

    fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
        let found = self.find(column).map(|at| at_mut!(self.columns, at));
        // Chosen once: a column chosen already is loaded already.
        let Some(scanned) = found.filter(|scanned| scanned.forms == Forms::FLAT) else {
            return Forms::FLAT;
        };
        scanned.forms = allowed & self.scannable.forms(scanned.column);
        scanned.forms
    }

    fn defers(&self) -> bool {
        let lazy = |column: &ScanColumn| self.scannable.forms(column.column).contains(Forms::LAZY);
        self.columns.iter().any(lazy)
    }

    /// Those on its columns.
    fn takes_condition(&self, column: ColumnId) -> bool {
        self.find(column).is_some()
    }

    fn take_condition(
        &mut self,
        exprs: &Exprs,
        literals: Option<&crate::string_pool::StringPool>,
        env: &Env,
        column: ColumnId,
        condition: Conjuncts,
    ) -> Result<(), AllocError> {
        let Some(scanned) = self.find(column).map(|at| at!(self.columns, at)) else {
            failed!();
        };
        let data_type = self.scannable.column_type(scanned.column);
        for &conjunct in condition.iter() {
            let nodes = exprs.nodes(conjunct);
            let listed = exprs.values();
            let Some(condition) =
                Condition::new(scanned.column, data_type, nodes, conjunct.root, listed, literals)
            else {
                continue;
            };
            let conditions = match self.conditions.get_mut() {
                Some(conditions) => conditions,
                None => self.conditions.get_mut().insert(SmallVec::new(env, CONDITIONS_MAX)?),
            };
            conditions.push(condition).map_err(|_| AllocError)?;
            self.has_conditions = true;
        }
        Ok(())
    }

    fn materialize(
        &self,
        env: &Env,
        columns: SmallVec<(ColumnId, Forms)>,
    ) -> Result<DynOp<'c>, AllocError> {
        DynOp::new(env, MaterializeOp { scannable: self.scannable, columns })
    }

    /// Its scannable's.
    fn summary(&self, column: Option<ColumnId>) -> Option<Summary> {
        let scanned = match column {
            Some(column) => Some(at!(self.columns, self.find(column)?).column),
            None => None,
        };
        self.scannable.summary(scanned)
    }

    /// The table's row count, which of the columns read are keys, and the
    /// bounds of those it knows the bounds of. If the scan took pushed-down
    /// conditions, it may skip rows, so no key is known to be a sequence. It
    /// doesn't reduce its row count for those conditions: the filters they
    /// were copied from already do.
    fn estimate(&self, _: &Exprs, _: &[Estimate]) -> Option<Estimate> {
        let summary = self.scannable.summary(None);
        let rows = summary.and_then(|summary| u64::try_from(summary.rows).ok());
        let mut out = Estimate::of(rows.map_or(RowEstimate::UNKNOWN, RowEstimate::exactly));
        for scanned in self.columns.iter() {
            out.add_key(scanned.binding, self.scannable.column_key(scanned.column));
            let summary = self.scannable.summary(Some(scanned.column));
            if let Some(bounds) = summary.and_then(|summary| summary.bounds) {
                out.add_bounds(scanned.binding, bounds);
            }
        }
        if self.has_conditions {
            out.demote_ids();
        }
        Some(out)
    }

    /// Its columns, in order, and each order the scannable says its rows
    /// are in, as far as the columns it sorts by are read: a sort by one
    /// that isn't says nothing of the order by those after it.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = OutputProperties::none(c.scoped())?;
        for column in self.columns.iter() {
            out.push_column(c.column_of(column.binding))?;
        }
        out.scan = Some(c.node());
        let read = |&(column, descending): &(u32, bool)| {
            let read = self.columns.iter().find(|read| read.column == column);
            read.map(|read| SortKey { column: read.binding, descending, nulls_first: !descending })
        };
        for order in self.scannable.sorted_by() {
            let mut sorted = [SortKey { column: 0, descending: false, nulls_first: false };
                ARRANGEMENT_KEYS_MAX];
            let mut len = 0;
            for (slot, key) in sorted.iter_mut().zip(order.iter().map_while(read)) {
                (*slot, len) = (key, len + 1);
            }
            if len > 0 {
                out.arrangements.push(&[], at!(sorted, ..len));
            }
        }
        Ok(out)
    }

    fn lower(
        &self,
        _: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        let read = self.columns.iter().map(|column| (column.column, column.forms));
        let conditions = match self.conditions.take() {
            Some(conditions) => conditions,
            None => SmallVec::fixed(lowering.env(), 0)?,
        };
        let source = self.scannable.scan(lowering.env(), read, conditions)?;
        lowering.set_source(source);
        Ok(())
    }
}

/// Loads `columns` of its one child's batches, which a scan of `scannable`
/// made lazy, for the rows each keeps, each in one of the forms with it.
pub struct MaterializeOp<'c> {
    scannable: &'c DynScannable<'c>,
    columns: SmallVec<(ColumnId, Forms)>,
}

impl<'c> Op<'c> for MaterializeOp<'c> {
    /// Keeps loading the needed columns, if any.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.columns.retain(|&(column, _)| needed.is_needed(column));
        if self.columns.is_empty() { Pruned::Child(0) } else { Pruned::Keep }
    }

    /// Reads none: it loads them.
    fn reads(&self, _: &mut Needed) {}

    /// Its input's: it loads columns where they are.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        Ok(c.input(0).try_clone(c.scoped())?)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)?;
        let positions = self.columns.iter().map(|&(column, _)| lowering.query_position(column));
        let positions = SmallVec::fixed_from(lowering.env(), positions)?;
        let forms = self.columns.iter().map(|&(_, forms)| forms);
        let forms = SmallVec::fixed_from(lowering.env(), forms)?;
        let transform = self.scannable.materialize(lowering.env(), positions, forms)?;
        lowering.add_operator(Step::Transform(transform))
    }
}

/// Keeps the rows of its one child that each of `conjuncts` is true for, as
/// `WHERE` does: neither false nor null. Their columns are `ColumnId`s.
pub struct FilterOp {
    pub conjuncts: Conjuncts,
}

impl FilterOp {
    /// Whether it tests only bounds, which drop nothing until a step
    /// publishes them.
    pub(crate) fn only_bounds(&self, exprs: &Exprs) -> bool {
        let bounded = |c: Expr| at!(exprs.nodes(c), c.root as usize).op == ExprOp::Bounded;
        self.conjuncts.iter().all(|&c| bounded(c))
    }

    /// The filter of `condition`, of `exprs`: its top-level conjuncts.
    pub fn new(env: &Env, exprs: &Exprs, condition: Expr) -> Result<FilterOp, AllocError> {
        Ok(FilterOp { conjuncts: conjuncts_of(env, exprs, condition)? })
    }
}

/// The top-level conjuncts of `condition`, of `exprs`: what its `AND`s join.
pub fn conjuncts_of(env: &Env, exprs: &Exprs, condition: Expr) -> Result<Conjuncts, AllocError> {
    let mut count = 0;
    conjuncts(exprs.nodes(condition), condition.root, &mut |_| count += 1);
    let mut parts = SmallVec::fixed(env, count)?;
    conjuncts(exprs.nodes(condition), condition.root, &mut |root| {
        parts.extend_within(core::iter::once(Expr { root, ..condition }));
    });
    Ok(parts)
}

/// The conjuncts of `conjuncts` that `keep` is true for, or `None` if none.
/// Out of line: each caller's `keep` differs, and inlining one copy each
/// costs more than calling it.
#[inline(never)]
fn kept(
    env: &Env,
    conjuncts: &[Expr],
    keep: &dyn Fn(Expr) -> bool,
) -> Result<Option<Conjuncts>, AllocError> {
    let count = conjuncts.iter().filter(|&&conjunct| keep(conjunct)).count();
    if count == 0 {
        return Ok(None);
    }
    let kept = conjuncts.iter().copied().filter(|&conjunct| keep(conjunct));
    let mut parts = SmallVec::fixed(env, count)?;
    parts.extend_within(kept);
    Ok(Some(parts))
}

impl<'c> Op<'c> for FilterOp {
    fn as_filter(&self) -> Option<&FilterOp> {
        Some(self)
    }

    /// One left with no conditions does nothing.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.reads(needed);
        if self.conjuncts.is_empty() { Pruned::Child(0) } else { Pruned::Keep }
    }

    /// Its conditions' columns.
    fn reads(&self, reads: &mut Needed) {
        for &conjunct in self.conjuncts.iter() {
            mark_expr_columns(conjunct, reads);
        }
    }

    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for &conjunct in self.conjuncts.iter() {
            scope.read_expr(conjunct)?;
        }
        scope.pass(0);
        Ok(())
    }

    /// Constants, which it tests once, and dictionaries and sequences where
    /// its tests gain from them: see `tested_forms` and `Op::accepts`.
    fn accepts(&self, exprs: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        tested_forms(exprs, &self.conjuncts, column, data_type == DataType::String)
    }

    /// Splits off the conjuncts that `below` can apply to an input instead:
    /// those whose columns are all in one of its inputs.
    fn split_below(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        below: &DynOp<'c>,
    ) -> Result<Moved<'c>, AllocError> {
        // Where `conjunct` goes: 0 to stay, or 1 more than the input all its
        // columns are in.
        let part = |conjunct: Expr| {
            // `None` before any column, then the input all are in, if one.
            let mut place = None;
            columns_of(exprs.nodes(conjunct), conjunct.root, &mut |column| {
                let input = below.moves_condition(column).filter(|&input| input < 2);
                place = Some(match place {
                    Some(placed) if placed != input => None,
                    _ => input,
                });
            });
            match place {
                Some(Some(input)) => 1 + input,
                _ => 0,
            }
        };
        // Each conjunct's place, found once.
        let mut places = SmallVec::fixed(env, self.conjuncts.len())?;
        places.extend_within(self.conjuncts.iter().map(|&conjunct| part(conjunct)));
        let place = |conjunct: Expr| {
            let at = self.conjuncts.iter().position(|&c| c == conjunct).unwrap_or(0);
            *at!(places, at)
        };
        let moves = |to| kept(env, &self.conjuncts, &|conjunct| place(conjunct) == to);
        let (first, second) = (moves(1)?, moves(2)?);
        if first.is_none() && second.is_none() {
            return Ok(Moved::none());
        }
        let stay = moves(0)?;
        let filter = |part: Option<Conjuncts>| {
            part.map(|conjuncts| DynOp::new(env, FilterOp { conjuncts })).transpose()
        };
        let filters = [filter(first)?, filter(second)?];
        let emptied = stay.is_none();
        if let Some(stay) = stay {
            self.conjuncts = stay;
        }
        Ok(Moved { filters, emptied })
    }

    /// Its conjuncts that read only `column`.
    fn give_condition(
        &mut self,
        exprs: &Exprs,
        env: &Env,
        column: ColumnId,
    ) -> Result<Given, AllocError> {
        let reads_only = |conjunct: Expr| {
            let (mut read, mut other) = (false, false);
            columns_of(exprs.nodes(conjunct), conjunct.root, &mut |read_column| {
                read |= read_column == column;
                other |= read_column != column;
            });
            read && !other
        };
        Ok(Given::Passed(kept(env, &self.conjuncts, &reads_only)?))
    }

    /// Its input's estimate, less the rows its conjuncts are expected to
    /// drop: for a column of known bounds compared with an integer, the
    /// share of its bounds the comparison keeps; for the rest, by the rules
    /// Perfetto's dataframe planner uses for its filters.
    fn estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        let mut out = *inputs.first()?;
        out.demote_ids();
        let mut summary = crate::constraints::Summary::new();
        for &conjunct in self.conjuncts.iter() {
            crate::constraints::summarize_one(
                exprs.nodes(conjunct),
                exprs.values(),
                conjunct.root,
                None,
                &mut summary,
            );
            crate::constraints::apply_estimate(&summary, &mut out);
        }
        Some(out)
    }

    /// Its input's, less some rows.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = c.input(0).try_clone(c.scoped())?;
        out.drop_rows();
        Ok(out)
    }

    /// A filter of its conjuncts.
    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 1);
        lowering.lower_input(node, 0)?;
        let (env, exprs, values) = (lowering.env(), lowering.exprs(), lowering.expr_values());
        let rows = lowering.query_rows();
        let filter = Filter::new(env, exprs, values, rows, &self.conjuncts)?;
        lowering.depends_on_expr(filter.steps(), false)?;
        lowering.add_operator(Step::Transform(DynTransform::new(env, filter)?))
    }
}
