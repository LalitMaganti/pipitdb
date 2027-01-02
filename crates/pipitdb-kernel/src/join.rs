//! `JoinOp`: a join of its two children on any condition. The build side,
//! the child planning chooses, runs as a pipeline of its own and is held
//! whole first.
//! Without keys the condition requires equal on both sides, it's tested on
//! every pair of rows: a nested loop. With them, the build side is hashed by
//! them, and only the pairs of equal keys are tested. With one integer key,
//! unique and of values close enough, a key's build row is found by its
//! value, as a perfect hash finds it: from an array, or with no array if
//! each key is its row's number above the first, as a table's ids are.

use crate::algorithms::ordered::float_key;
use crate::algorithms::radix_sort::{Scratch, sort_words};
use crate::allocator::{AllocError, ScopedAllocator};
use crate::column::{ColumnView, DataType, Form, Forms};
use crate::condition::Bound;
use crate::containers::{Array, BitSlice, Bitmap, RankBitmap, SMALL_VEC_MAX, SmallVec};
use crate::context::Context;
use crate::error::Error;
use crate::estimate::Estimate;
use crate::expression::{
    ComputeState, Expr, ExprOp, ExprStep, Exprs, columns_of, constant, mark_expr_columns,
};
use crate::group_table::{GroupTable, NONE};
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Arrangements, Column, DeriveContext, OutputProperties};
use crate::plan::{Bounded, ColumnId, Conjuncts, Given, Op, PlanNode, Scope};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};

use crate::env::Env;
use crate::filter::{self, Range};
use crate::pipeline::{SinkId, with_built};
use crate::predicate::Filter;
use crate::row_store::{GatheredRow, RowStore};
use crate::scannable::Key;
use crate::selection::{Kept, Selection};
use crate::step::{DynOperator, Operator, Progress, Sink, Step, Transform};

/// Which probe rows a join outputs, and with what.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JoinKind {
    /// Each pair of rows the condition is true for.
    Inner,
    /// As `Inner`, and each probe row it's true for with no build row, with
    /// nulls for the build side's columns.
    Left,
    /// Each probe row, once, with its first child's columns and a column of
    /// whether a row of its second pairs with it, as `x IN (query)` is:
    /// true if one does; else null if its key is null or a build row's is,
    /// with any build rows; else false. It outputs none of its second
    /// child's columns, and its condition is one key, or none.
    Mark,
    /// Each probe row that matches at least one build row, emitted once with
    /// only its first child's columns.
    Semi,
    /// Each probe row that matches no build row, emitted once with only its
    /// first child's columns.
    Anti,
    /// Each pair of rows whose condition is true, plus unmatched rows from
    /// either side with nulls for the other side's columns.
    Full,
}

impl JoinKind {
    /// Whether this join emits any columns from its second child.
    const fn outputs_build(self) -> bool {
        matches!(self, JoinKind::Inner | JoinKind::Left | JoinKind::Full)
    }

    /// Whether each probe row is evaluated for existence only (at most once,
    /// emitting no paired rows during probing).
    const fn single_match(self) -> bool {
        matches!(self, JoinKind::Mark | JoinKind::Semi | JoinKind::Anti)
    }
}

/// Outputs the probe side's columns, then the build side's it outputs.
pub struct JoinOp {
    /// Which rows it outputs.
    kind: JoinKind,
    /// Which pairs of rows are joined: those every one of these conditions,
    /// an `Int64`, is true for, not 0 or null. With none, every pair: a
    /// cross join.
    conjuncts: Conjuncts,
    /// Each child's columns, and a bit for each it outputs, which pruning
    /// clears: planning finds which child a column comes from by them all.
    /// Only those it outputs need fit in a batch.
    columns: [SmallVec<ColumnId>; 2],
    outputs: [Bitmap; 2],
    /// A bit for each build column it outputs, by its place among them,
    /// that all that read it take as a dictionary: the first of strings it
    /// outputs as a dictionary of its distinct strings.
    dictionaries: u64,
    /// Which child is the build side: the second, unless planning chooses
    /// the first.
    build: u32,
    /// For a mark join, the column it makes.
    mark: Option<ColumnId>,
    /// The slot its build side publishes its one integer key's `Bound` in,
    /// for the probe side's scan, if planning gave it one.
    publish: Option<u32>,
    /// The build side's column of that key.
    published: ColumnId,
    /// Whether the chosen build side is estimated to be filtered (or has
    /// unknown row bounds), making a runtime probe bound worthwhile.
    selective_build: bool,
}

impl JoinOp {
    /// A join of `kind` on `condition`, outputting `columns` of each child.
    pub fn new(
        env: &Env,
        kind: JoinKind,
        conjuncts: Conjuncts,
        columns: [SmallVec<ColumnId>; 2],
    ) -> Result<JoinOp, AllocError> {
        // A mark join outputs none of its second child's.
        let all = |columns: &SmallVec<ColumnId>, output: bool| {
            let mut outputs = Bitmap::new(env, columns.len())?;
            for i in (0..columns.len()).filter(|_| output) {
                outputs.set(i);
            }
            Ok::<_, AllocError>(outputs)
        };
        let outputs = [all(at!(columns, 0), true)?, all(at!(columns, 1), kind.outputs_build())?];
        Ok(JoinOp {
            kind,
            conjuncts,
            columns,
            outputs,
            dictionaries: 0,
            build: 1,
            mark: None,
            publish: None,
            published: 0,
            selective_build: true,
        })
    }

    /// As it is, making `mark`, a mark join's column.
    pub(crate) fn with_mark(mut self, mark: Option<ColumnId>) -> JoinOp {
        self.mark = mark;
        self
    }

    /// The column it says whether each row matches in, if it's a mark join.
    pub(crate) fn mark(&self) -> Option<ColumnId> {
        self.mark
    }

    /// The semi join that outputs the rows this mark or semi join matches, of
    /// a first child with columns `first`.
    pub(crate) fn semi(&self, env: &Env, first: &[ColumnId]) -> Result<JoinOp, AllocError> {
        let second = at!(self.columns, 1);
        let columns = [SmallVec::from_slice(env, first)?, SmallVec::from_slice(env, second)?];
        let conjuncts = SmallVec::from_slice(env, &self.conjuncts)?;
        JoinOp::new(env, JoinKind::Semi, conjuncts, columns)
    }

    /// As it is, on `conjuncts` instead, reading `keys` too, a column of each
    /// child, which it outputs if `outputs`.
    pub(crate) fn with_keys(
        &self,
        env: &Env,
        conjuncts: &[Expr],
        keys: &[[ColumnId; 2]],
        outputs: bool,
    ) -> Result<JoinOp, AllocError> {
        let mut columns = [SmallVec::new(env, SMALL_VEC_MAX)?, SmallVec::new(env, SMALL_VEC_MAX)?];
        for (side, columns) in columns.iter_mut().enumerate() {
            columns.extend_from_slice(at!(self.columns, side))?;
            for &key in keys.iter().map(|keys| at!(keys, side)) {
                if !columns.contains(&key) {
                    columns.push(key)?;
                }
            }
        }
        let conjuncts = SmallVec::from_slice(env, conjuncts)?;
        let mut join = JoinOp::new(env, self.kind, conjuncts, columns)?.with_mark(self.mark);
        (join.build, join.selective_build) = (self.build, self.selective_build);
        for (side, all) in join.outputs.iter_mut().enumerate() {
            let old = at!(self.outputs, side);
            let count = at!(self.columns, side).len();
            for i in 0..at!(join.columns, side).len() {
                let key =
                    || keys.iter().any(|keys| at!(keys, side) == at!(at!(join.columns, side), i));
                if !(i < count && old.get(i) || outputs && key()) {
                    all.clear(i);
                }
            }
        }
        Ok(join)
    }

    pub(crate) fn kind(&self) -> JoinKind {
        self.kind
    }

    pub(crate) fn conjuncts(&self) -> &[Expr] {
        &self.conjuncts
    }

    /// Child `child`'s columns, all of them.
    pub(crate) fn all_columns(&self, child: usize) -> &[ColumnId] {
        at!(self.columns, child)
    }

    fn probe(&self) -> u32 {
        1 - self.build
    }

    /// The build side's columns it outputs.
    /// Which child `column`, of one, is from.
    pub(crate) fn child_of(&self, column: ColumnId) -> u32 {
        if self.is_build_column(column) { self.build } else { self.probe() }
    }

    /// Whether it outputs the probe rows no build row matched: a full join,
    /// or a left join that builds its second child.
    fn keeps_probe(&self) -> bool {
        self.kind == JoinKind::Full || (self.kind == JoinKind::Left && self.build == 1)
    }

    /// Whether it outputs the build rows no probe row matched: a full join,
    /// or a left join that builds its first child.
    fn keeps_build(&self) -> bool {
        self.kind == JoinKind::Full || (self.kind == JoinKind::Left && self.build == 0)
    }

    /// The build side's columns it outputs.
    fn build_columns<'p>(
        &self,
        scoped: &'p crate::allocator::ScopedAllocator<'_>,
    ) -> Result<&'p mut SmallVec<ColumnId>, LowerError> {
        let outputs = at!(self.outputs, self.build as usize);
        let out = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
        for (i, &column) in at!(self.columns, self.build as usize).iter().enumerate() {
            if outputs.get(i) {
                out.push(column)?;
            }
        }
        Ok(out)
    }

    fn is_build_column(&self, column: ColumnId) -> bool {
        at!(self.columns, self.build as usize).iter().any(|&c| c == column)
    }

    /// The best key either side has among the equalities at the top of its
    /// condition: what decides which side to build.
    fn side_keys(&self, exprs: &Exprs, inputs: &[Estimate]) -> [Key; 2] {
        let mut keys = [Key::None; 2];
        for &conjunct in self.conjuncts.iter() {
            let Some(columns) = equality(exprs.nodes(conjunct)) else { continue };
            for (side, key) in keys.iter_mut().enumerate() {
                for column in columns {
                    if at!(self.columns, side).iter().any(|&c| c == column) {
                        *key = (*key).max(at!(inputs, side).key(column));
                    }
                }
            }
        }
        keys
    }

    /// The build columns, then if `tested`, the other columns of `build` the
    /// condition reads: what it holds of each build row.
    fn held<'p>(
        scoped: &'p crate::allocator::ScopedAllocator<'_>,
        exprs: &Exprs,
        build: &OutputProperties<'_>,
        outputs: &[ColumnId],
        tested: &[Expr],
    ) -> Result<&'p mut SmallVec<ColumnId>, LowerError> {
        let held = SmallVec::new_in(scoped, SMALL_VEC_MAX)?;
        let mut failed = Ok(());
        let mut add = |column| {
            let new = build.position_of(column).is_some() && !held.contains(&column);
            if new && failed.is_ok() {
                failed = held.push(column);
            }
        };
        for &column in outputs {
            add(column);
        }
        for &condition in tested {
            columns_of(exprs.nodes(condition), condition.root, &mut add);
        }
        failed?;
        Ok(held)
    }

    /// `probe`'s columns, then the `held` columns of `build`: a pair's.
    fn pairs<'p>(
        &self,
        scoped: &'p crate::allocator::ScopedAllocator<'_>,
        probe: &OutputProperties<'_>,
        build: &OutputProperties<'_>,
        held: &[ColumnId],
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut pairs = probe.try_clone(scoped)?;
        for &id in held {
            let nullable = self.keeps_probe() || build.nullable_of(id);
            pairs.push_column(Column { id, data_type: build.type_of(id), nullable })?;
        }
        Ok(pairs)
    }
}

impl<'c> Op<'c> for JoinOp {
    /// An inner join's probe side's key, if it has one, an integer: no row
    /// outside the build side's keys pairs with one.
    fn give_bound(
        &mut self,
        exprs: &Exprs,
        slot: u32,
        bounded: Bounded<'_>,
    ) -> Option<(u32, ColumnId)> {
        if !matches!(self.kind, JoinKind::Inner | JoinKind::Semi) || !self.selective_build {
            return None;
        }
        let probe = self.probe();
        let side = |column| at!(self.columns, probe as usize).contains(&column);
        // Each key alone rules out rows: the first of numbers is used.
        let (key, other) = self.conjuncts.iter().find_map(|&conjunct| {
            let [a, b] = equality(exprs.nodes(conjunct))?;
            let (key, other) = if side(a) { (a, b) } else { (b, a) };
            (side(key) && !side(other) && bounded(key) && bounded(other)).then_some((key, other))
        })?;
        self.publish = Some(slot);
        self.published = other;
        Some((probe, key))
    }

    fn as_join(&self) -> Option<&JoinOp> {
        Some(self)
    }

    /// Keeps the columns needed above.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        for (columns, outputs) in self.columns.iter().zip(&mut self.outputs) {
            for (i, &column) in columns.iter().enumerate() {
                if !needed.is_needed(column) {
                    outputs.clear(i);
                }
            }
        }
        self.reads(needed);
        Pruned::Keep
    }

    /// Its condition's columns, and the build columns, which it copies.
    /// Each side's columns it lists.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        for &condition in self.conjuncts.iter() {
            scope.read_expr(condition)?;
        }
        for (side, (columns, outputs)) in self.columns.iter().zip(&self.outputs).enumerate() {
            for (i, &column) in columns.iter().enumerate() {
                scope.read(side, column)?;
                if outputs.get(i) {
                    scope.make(column);
                }
            }
        }
        if let Some(mark) = self.mark {
            scope.make(mark);
        }
        Ok(())
    }

    fn reads(&self, reads: &mut Needed) {
        for &condition in self.conjuncts.iter() {
            mark_expr_columns(condition, reads);
        }
        for (columns, outputs) in self.columns.iter().zip(&self.outputs) {
            for (i, &column) in columns.iter().enumerate() {
                if outputs.get(i) {
                    reads.need(column);
                }
            }
        }
    }

    /// An integer key's sequences, as a table's ids come: a build side's it
    /// holds no hash table for. A string key's dictionaries and constants,
    /// as its entries are each interned once, rather than each row's. A
    /// string build column's dictionaries and constants, as one it outputs as
    /// a dictionary interns each entry once. Every other column flat.
    fn accepts(&self, exprs: &Exprs, column: ColumnId, data_type: DataType) -> Forms {
        let key = self.conjuncts.iter().any(|&conjunct| {
            equality(exprs.nodes(conjunct)).is_some_and(|columns| columns.contains(&column))
        });
        let string = data_type == DataType::String;
        let tested = self.conjuncts.iter().any(|&conjunct| {
            exprs.nodes(conjunct).iter().any(|n| n.op == ExprOp::Column && n.a == column)
        });
        if !tested && !self.is_build_column(column) {
            // It hands a probe column on without reading it.
            return Forms::ANY;
        }
        if string && (key || self.is_build_column(column)) {
            Forms::FLAT | Forms::DICTIONARY | Forms::CONSTANT
        } else if key {
            Forms::FLAT | Forms::SEQUENCE
        } else {
            Forms::FLAT
        }
    }

    /// Dictionaries of the build columns it outputs, where allowed.
    fn allow(&mut self, column: ColumnId, allowed: Forms) -> Forms {
        let (columns, outputs) =
            (at!(self.columns, self.build as usize), at!(self.outputs, self.build as usize));
        if !allowed.contains(Forms::DICTIONARY) {
            return Forms::FLAT;
        }
        let Some(i) = columns.iter().position(|&c| c == column) else { return Forms::FLAT };
        let place = (0..i).filter(|&i| outputs.get(i)).count();
        // A row store drops only its first 63 columns.
        if place >= 63 || !outputs.get(i) {
            return Forms::FLAT;
        }
        self.dictionaries |= 1 << place;
        Forms::FLAT | Forms::DICTIONARY
    }

    /// A condition on a child's column can be applied to that child, except
    /// for a full join's either side or a left join's second: the join outputs
    /// unmatched rows from the preserved side regardless.
    fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        if self.mark == Some(column) || self.kind == JoinKind::Full {
            return None;
        }
        let child = self.child_of(column);
        (self.kind == JoinKind::Inner || child == 0).then_some(child)
    }

    /// Builds a side whose key is an id, as it's never hashed; otherwise the
    /// side whose hash table is smaller by planning's estimates: its rows,
    /// each a word for every column it outputs and one for its entry. Of
    /// sides of one size, one whose key is unique, as each probe row then
    /// has one build row. A left join that builds its first child outputs
    /// its unmatched rows at the end.
    fn choose(&mut self, exprs: &Exprs, inputs: &[Estimate]) {
        let &[first, second] = inputs else { failed!() };
        // Mark, semi, and anti joins only build their second child.
        if self.kind.single_match() {
            let build = at!(inputs, 1);
            self.selective_build =
                build.rows.max == u64::MAX || build.rows.estimated < build.rows.max;
            return;
        }
        let keys = self.side_keys(exprs, inputs);
        let rank = |side: usize, input: &Estimate| {
            let key = *at!(keys, side);
            let outputs = at!(self.outputs, side).count_ones();
            let bytes = input.rows.estimated.saturating_mul(u64::from(outputs) + 1);
            (key == Key::Id, u64::MAX - bytes, key)
        };
        // As written if nothing tells them apart.
        self.build = u32::from(rank(0, &first) <= rank(1, &second));
        let build = at!(inputs, self.build as usize);
        self.selective_build = build.rows.max == u64::MAX || build.rows.estimated < build.rows.max;
    }

    /// As many rows as the probe side, narrowed by any inner-join build key's
    /// known bounds and unique-key selectivity.
    fn estimate(&self, exprs: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        let probe = at!(inputs, self.probe() as usize);
        let build = at!(inputs, self.build as usize);
        let mut out = probe.after_filters();
        out.demote_ids();
        if matches!(self.kind, JoinKind::Inner | JoinKind::Semi) {
            for &conjunct in self.conjuncts.iter() {
                let Some([a, b]) = equality(exprs.nodes(conjunct)) else { continue };
                let (pk, bk) = if at!(self.columns, self.probe() as usize).contains(&a) {
                    (a, b)
                } else {
                    (b, a)
                };
                let bounds = build.bounds_of(bk);
                if let Some(bounds) = bounds {
                    out.keep_within(pk, bounds.min, bounds.max);
                }
                if build.rows.max != u64::MAX && build.rows.estimated < build.rows.max {
                    let b_dom = bounds.map_or(build.rows.max, |b| b.count().min(build.rows.max));
                    let dom = probe.span(pk).map_or(b_dom, |p| p.min(b_dom)).max(1);
                    out.scale(build.rows.estimated, dom);
                }
            }
        }
        Some(out)
    }

    /// The probe side's columns, as they are, even those pruned: its batches
    /// still hold them. The build side's it outputs are copies, and a column
    /// of neither side's it doesn't output.
    fn passes_through(&self, column: ColumnId) -> bool {
        at!(self.columns, self.probe() as usize).contains(&column)
    }

    /// Nothing of its own. A condition above only drops rows it would
    /// output, but for one on a left join's build column: skipping build
    /// rows by it could leave a probe row with none, whose nulls it may be
    /// true for.
    fn give_condition(
        &mut self,
        _: &Exprs,
        _: &Env,
        column: ColumnId,
    ) -> Result<Given, AllocError> {
        if self.kind == JoinKind::Full
            || self.kind != JoinKind::Inner && self.child_of(column) == 1
            || self.mark == Some(column)
        {
            return Ok(Given::Stop);
        }
        Ok(Given::Passed(None))
    }

    /// The probe side's columns, less some rows, then the build columns of
    /// an inner or left join, whose rows come out by build row, in no order.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let (probe, build) = (self.probe(), self.build);
        let scoped = c.scoped();
        let mut out = c.input(probe).try_clone(scoped)?;
        if self.keeps_build() {
            out.make_nullable();
        }
        let outputs = self.build_columns(scoped)?;
        let mut out = self.pairs(scoped, &out, c.input(build), outputs)?;
        if let Some(id) = self.mark {
            out.push_column(Column { id, data_type: DataType::Int64, nullable: true })?;
        }
        out.arrangements = Arrangements::NONE;
        out.drop_rows();
        out.scan = None;
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        check!(node.children.len() == 2);
        let (scoped, env) = (lowering.scoped(), lowering.env());
        let (build, rows) = lowering.lower_side(node, self.build)?;
        lowering.lower_input(node, self.probe())?;
        let probe = lowering.query_rows();
        let exprs = lowering.exprs();
        // The conjuncts it hashes by need no test once their keys are found
        // equal; the rest are tested as a filter tests them.
        let tested = SmallVec::fixed_in(scoped, self.conjuncts.len())?;
        let keys = Self::keys(exprs, probe, rows, &self.conjuncts, tested);
        let outputs = self.build_columns(scoped)?;
        let held = Self::held(scoped, exprs, rows, outputs, tested)?;
        let ranges = Self::ranges(exprs, probe, rows, held, tested);
        let mut condition = None;
        if !tested.is_empty() {
            let pairs = self.pairs(scoped, probe, rows, held)?;
            condition = Some(Filter::new(env, exprs, lowering.expr_values(), &pairs, tested)?);
        }
        let position = |&column: &ColumnId| {
            let Some(position) = rows.position_of(column) else { failed!() };
            position
        };
        let build_columns = SmallVec::fixed_from(env, held.iter().map(position))?;
        let build_types = SmallVec::fixed_from(env, outputs.iter().map(|&c| rows.type_of(c)))?;
        let mut strings = SmallVec::new(env, SMALL_VEC_MAX)?;
        for (at, &data_type) in (0..).zip(build_types.iter()) {
            let string = data_type == DataType::String;
            if string && at < 63 && self.dictionaries >> at & 1 != 0 {
                strings.push(at)?;
            }
        }
        let (held, outputs) = (held.len(), outputs.len());
        let mut probe_types = SmallVec::fixed(env, probe.column_count() as usize)?;
        if self.keeps_build() {
            probe_types.extend_within(probe.types());
        }
        let publish = self.publish;
        let published = keys.as_ref().and_then(|keys| {
            let at = rows.position_of(self.published)?;
            at!(keys.build, ..keys.count).iter().position(|&key| key == at)
        });
        let published = published.unwrap_or(0);
        let once = self.kind.single_match() && condition.is_none();
        let hash =
            HashBuild { once, build_columns, held, keys, ranges, strings, publish, published };
        let build = lowering.add_sink(build, hash)?;
        if let Some(slot) = self.publish {
            lowering.publishes(slot, build)?;
        }
        if let Some(condition) = &condition {
            lowering.depends_on_expr(condition.steps(), true)?;
        }
        let join = Join {
            kind: self.kind,
            build,
            held,
            build_types,
            outputs,
            condition,
            keys,
            ranges,
            keeps_build: self.keeps_build(),
            probe_types,
        };
        lowering.depends_on_start(build)?;
        lowering.add_operator(Step::Operator(DynOperator::new(env, join)?))
    }
}

impl JoinOp {
    /// The keys to hash the build side by, if any of `conjuncts` requires a
    /// probe column equal to a build column of a type a hash table keys; and
    /// in `tested`, the rest of them. A row with a null key, equal to none,
    /// is paired with none.
    fn keys(
        exprs: &Exprs,
        probe: &OutputProperties<'_>,
        build: &OutputProperties<'_>,
        conjuncts: &[Expr],
        tested: &mut SmallVec<Expr>,
    ) -> Option<Keys> {
        let mut keys = Keys {
            probe: [0; JOIN_KEYS_MAX],
            build: [0; JOIN_KEYS_MAX],
            count: 0,
            strings: 0,
            floats: 0,
        };
        for &conjunct in conjuncts {
            let key = equality(exprs.nodes(conjunct)).and_then(|[a, b]| {
                let (p, q) = if probe.position_of(a).is_some() { (a, b) } else { (b, a) };
                let (at, index) = (probe.position_of(p)?, build.position_of(q)?);
                let data_type = probe.type_of(p);
                let hashed = data_type == build.type_of(q);
                (hashed && keys.count < JOIN_KEYS_MAX).then_some((at, index, data_type))
            });
            let Some((at, index, data_type)) = key else {
                tested.extend_within(core::iter::once(conjunct));
                continue;
            };
            keys.strings |= u64::from(data_type == DataType::String) << keys.count;
            keys.floats |= u64::from(data_type == DataType::Float64) << keys.count;
            *at_mut!(keys.probe, keys.count) = at;
            *at_mut!(keys.build, keys.count) = index;
            keys.count += 1;
        }
        (keys.count > 0).then_some(keys)
    }
}

impl JoinOp {
    /// What `tested` bounds a build row's numbers by: the first comparison of
    /// each direction of a probe column with one of `held`.
    fn ranges(
        exprs: &Exprs,
        probe: &OutputProperties<'_>,
        build: &OutputProperties<'_>,
        held: &[ColumnId],
        tested: &[Expr],
    ) -> Ranges {
        let mut ranges = Ranges::default();
        for &conjunct in tested {
            let nodes = exprs.nodes(conjunct);
            let root = at!(nodes, conjunct.root as usize);
            let (less, strict) = match root.op {
                ExprOp::Lt => (true, true),
                ExprOp::Le => (true, false),
                ExprOp::Gt => (false, true),
                ExprOp::Ge => (false, false),
                _ => continue,
            };
            let (a, b) = (at!(nodes, root.a as usize), at!(nodes, root.b as usize));
            if a.op != ExprOp::Column || b.op != ExprOp::Column {
                continue;
            }
            // As `build < probe`, whichever way round it's written.
            let (ours, theirs, at_most) = match probe.position_of(a.a) {
                Some(at) => (at, b.a, !less),
                None => (probe.position_of(b.a).unwrap_or(u32::MAX), a.a, less),
            };
            let Some(place) = held.iter().position(|&column| column == theirs) else { continue };
            let data_type = build.type_of(theirs);
            let same = probe.types().nth(ours as usize) == Some(data_type);
            if data_type == DataType::String || !same {
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's columns")]
            let build = place as u32;
            let side = RangeSide { probe: ours, build, strict };
            let slot = if at_most { &mut ranges.at_most } else { &mut ranges.at_least };
            slot.get_or_insert(side);
        }
        ranges
    }
}

/// How many build rows of each key, on average, are worth putting in order to
/// find those within a range. Fewer are tried one by one.
const RANGE_ROWS_MIN: usize = 16;

/// What a join's condition bounds a build row's numbers by, besides its keys.
#[derive(Clone, Copy, Default)]
struct Ranges {
    /// A build column at most a probe column.
    at_most: Option<RangeSide>,
    /// A build column at least a probe column.
    at_least: Option<RangeSide>,
}

impl Ranges {
    fn any(self) -> bool {
        self.at_most.is_some() || self.at_least.is_some()
    }
}

#[derive(Clone, Copy)]
struct RangeSide {
    /// Where the probe column is in its batches.
    probe: u32,
    /// Which held build column it bounds.
    build: u32,
    /// Whether they can't be equal.
    strict: bool,
}

/// The build rows in order of a number their condition bounds, for each
/// probe row to find those within its bounds without trying the rest.
struct RangeIndex {
    /// Build rows by group of keys, then by the number bounded above, or if
    /// none is, that bounded below. Those with a null number match nothing,
    /// so are left out.
    order: SmallVec<u32>,
    /// That number of each of `order`.
    numbers: SmallVec<i64>,
    /// Where each group starts in `order`, then its length.
    starts: SmallVec<u32>,
    /// If both are bounded, the number bounded below of each of `order`, at
    /// the leaves of a tree whose every other node is the greatest below it:
    /// node `n`'s children are `2n` and `2n + 1`, and the root is 1.
    greatest: Array<i64>,
}

impl RangeIndex {
    /// The first place from `from` to `end` whose number bounded below is at
    /// least `bound`, or `NONE`.
    fn next(&self, from: u32, end: u32, bound: i64) -> u32 {
        if from >= end {
            return NONE;
        }
        if self.greatest.is_empty() {
            return from;
        }
        let leaves = self.greatest.len() / 2;
        let mut node = leaves + from as usize;
        while *at!(self.greatest, node) < bound {
            // On to what follows it, as the widest node that starts there.
            node += 1;
            if node.is_power_of_two() {
                return NONE;
            }
            node >>= node.trailing_zeros();
        }
        while node < leaves {
            node *= 2;
            node += usize::from(*at!(self.greatest, node) < bound);
        }
        #[expect(clippy::cast_possible_truncation, reason = "a build row's number")]
        let place = (node - leaves) as u32;
        if place < end { place } else { NONE }
    }

    /// The places in `order` group `group`'s rows are.
    fn group(&self, group: u32) -> (u32, u32) {
        (*at!(self.starts, group as usize), *at!(self.starts, group as usize + 1))
    }
}

/// The columns `nodes`, a conjunct, requires equal, if it's an equality of
/// two columns.
pub(crate) fn equality(nodes: &[ExprStep]) -> Option<[ColumnId; 2]> {
    let root = nodes.last()?;
    let column = |i: u32| nodes.get(i as usize).filter(|n| n.op == ExprOp::Column).map(|n| n.a);
    (root.op == ExprOp::Eq).then_some([column(root.a)?, column(root.b)?])
}

/// The most keys a join hashes by. Equalities past them are tested, as the
/// rest of its condition is. Finding groups holds as many columns on the
/// stack each batch, so it's no more than joins need: some get more keys
/// than written, as the planner adds the equalities between relations.
const JOIN_KEYS_MAX: usize = 16;

/// The columns a join hashes its build side by, which its condition
/// requires equal on both sides.
#[derive(Clone, Copy)]
struct Keys {
    /// Where each of the first `count` is in the probe side's batches.
    probe: [u32; JOIN_KEYS_MAX],
    /// Where each is in the build side's batches.
    build: [u32; JOIN_KEYS_MAX],
    /// How many there are.
    count: usize,
    /// A bit for each key that's a string.
    strings: u64,
    /// A bit for each key that's a double.
    floats: u64,
}

/// Tests its condition on each input batch's rows paired with build rows,
/// a round at a time, outputting the pairs it's true for. Without keys, a
/// round pairs every row with one build row, in turn. With keys, it pairs
/// each row with its next build row of the same keys, found by hashing. Its
/// `HashBuild` is built on the first input: an empty probe side never reads
/// the build side.
struct Join {
    /// Which rows it outputs.
    kind: JoinKind,
    /// What holds the build side.
    build: SinkId<HashBuild>,
    /// How many build columns it holds.
    held: usize,
    /// The types of the build columns it holds.
    build_types: SmallVec<DataType>,
    /// How many of the build columns it holds it outputs.
    outputs: usize,
    /// Tests the condition on a round's pairs.
    condition: Option<Filter>,
    /// The keys it hashes by, if any.
    keys: Option<Keys>,
    /// What else its condition bounds a build row by.
    ranges: Ranges,
    /// Whether it outputs the build rows no probe row matched, at the end,
    /// with nulls of `probe_types` for the probe side's columns.
    keeps_build: bool,
    /// The types of the probe side's columns.
    probe_types: SmallVec<DataType>,
}

/// Holds every row of a join's build side, and with keys, finds each one's
/// group in a hash table, for the join to probe.
struct HashBuild {
    /// Whether all that matters is which keys have a build row, not which
    /// rows or how many: then a key that repeats is kept once.
    once: bool,
    /// Where the first `held` build columns are in the build side's
    /// batches: those the join outputs, then those only its condition reads.
    build_columns: SmallVec<u32>,
    /// How many build columns it holds.
    held: usize,
    /// The keys it hashes by, if any.
    keys: Option<Keys>,
    /// What else its join's condition bounds a build row by.
    ranges: Ranges,
    /// The build columns, by their places, of strings it can hold as
    /// dictionaries, for the join to output as such.
    strings: SmallVec<u32>,
    /// The slot it publishes an integer key's `Bound` in, if any.
    publish: Option<u32>,
    /// Which of its keys that is.
    published: usize,
}

/// What a run of a `HashBuild`'s pipeline builds.
struct Building {
    /// The build side so far, until it's combined.
    built: Option<Built>,
    /// Each batch's groups, as hashing finds them: up to a batch of `u32`s,
    /// zeroed as they're first needed.
    groups: SmallVec<u32>,
}

/// What draining the build side makes.
struct Built {
    /// The build columns of every build row, in order.
    rows: RowStore,
    /// How many build rows there are.
    count: u32,
    /// With keys, each build row's group of keys, which holds its last build
    /// row plus one.
    table: Option<GroupTable>,
    /// With keys, each build row's one before it of its group, or `NONE`.
    before: SmallVec<u32>,
    /// With keys, whether any group has more than one build row.
    repeats: bool,
    /// With keys, whether a build row's key is null.
    nulls: bool,
    /// With one integer key, unique, of values close enough, how to find
    /// a key's build row by its value, in place of `table`.
    direct: Option<Direct>,
    /// With one integer key, the first build row's key while each build
    /// row's has been its number above it, as a table's ids are: then none
    /// is hashed, as `direct` finds them all.
    sequence: Sequence,
    /// With one integer key, while `sequence` is `Held`, each build row's
    /// key: hashed only if `direct` can't find their rows.
    keys: SmallVec<i64>,
    /// The build columns of strings held as dictionaries, rather than in
    /// `rows`.
    strings: SmallVec<Strings>,
    /// How to find the rows within a probe row's bounds, if its condition has
    /// any, and a group of keys can have more than one.
    ranges: Option<RangeIndex>,
}

/// A build column of strings held as a dictionary of its distinct strings:
/// the join outputs it as one, so what reads it does each string's work
/// once, rather than each row's.
struct Strings {
    /// Its place among the build columns.
    at: u32,
    /// Numbers each distinct string, its entry.
    table: GroupTable,
    /// Each build row's entry.
    entries: SmallVec<u32>,
    /// A zeroed column of integers, a batch long, that the row store holds
    /// in its place.
    filler: ColumnView,
    /// Its distinct strings, by entry, once built.
    dictionary: Option<ColumnView>,
}

impl Strings {
    #[inline(never)]
    fn new(context: &mut Context, at: u32) -> Result<Strings, Error> {
        let env = context.env();
        let mut zeros = context.values::<i64>(BATCH_ROWS_MAX as usize)?;
        zeros.fill(0);
        Ok(Strings {
            at,
            table: GroupTable::new(env, 1, 1, 0, 0)?,
            entries: SmallVec::new(env, 1 << 31)?,
            filler: ColumnView::new(context.eval(), DataType::Int64, zeros.finish(), None)?,
            dictionary: None,
        })
    }

    /// Appends the rows `selection` keeps of `column`. Out of line, as it's
    /// smaller.
    #[inline(never)]
    fn append(
        &mut self,
        context: &mut Context,
        column: &ColumnView,
        selection: &Selection,
    ) -> Result<(), Error> {
        let start = self.entries.len();
        self.entries.extend_zeroed(selection.len() as usize)?;
        let entries = at_mut!(self.entries, start..);
        self.table.find_or_create(context, &[column], selection.indices(), entries)
    }

    /// Its dictionary, a row for each of `rows`, build rows, of which those
    /// `selection` keeps are read: the rest take the first entry, as they may
    /// be past the last build row.
    fn gather(
        &self,
        context: &mut Context,
        rows: &[u32],
        selection: &Selection,
    ) -> Result<ColumnView, Error> {
        let Some(dictionary) = &self.dictionary else { failed!() };
        let mut indices = context.indices::<u32>(rows.len())?;
        let kept = selection.len() as usize;
        if let Kept::Prefix = selection.kept() {
            indices.extend_gathered(&self.entries, at!(rows, ..kept));
            indices.fill(0);
        } else {
            indices.fill(0);
            let out = indices.written_mut();
            for &row in selection.indices() {
                let row = usize::from(row);
                *at_mut!(out, row) = *at!(self.entries, *at!(rows, row) as usize);
            }
        }
        Ok(ColumnView::dictionary(context.eval(), dictionary, indices.finish())?)
    }
}

/// What probing keeps, from one input batch to the next.
struct Probing {
    /// Whether it's read the build side, once built.
    read_build: bool,
    /// Whether the input batch has had its first round.
    started: bool,
    /// Without keys, the build row of the next round; with keys, how many
    /// rounds there have been.
    next: u32,
    /// With keys, each input row's build row of the next round, or `NONE`.
    next_of: Array<u32>,
    /// A bit for each row of the batch being joined, set once a build row
    /// matched it.
    matched: [u64; BATCH_ROWS_MAX as usize / 64],
    /// For an inner or left join, a null column of each build column's
    /// type, a batch long: an unmatched row's.
    nulls: SmallVec<ColumnView>,
    /// Each input row's build row in this round, for `gather`: always a
    /// build row's number, as every row is gathered.
    paired: Array<u32>,
    /// What testing the condition keeps.
    condition: Option<ComputeState>,
    /// When it keeps the build rows, a bit for each, set once a probe row
    /// matched it.
    build_matched: Bitmap,
    /// When it keeps the build rows, the next it hasn't looked at for
    /// output at the end.
    unmatched: u32,
    /// When it keeps the build rows, a null column of each probe column's
    /// type, a batch long.
    probe_nulls: SmallVec<ColumnView>,
    /// The build columns gathered for a round's rows.
    gathered: RowBatch<'static>,
    /// With a `RangeIndex`, where each input row's rows in it end, `next_of`
    /// being the place of its next, and what bounds them from below.
    bounds: SmallVec<(u32, i64)>,
}

/// Writes to `groups` the group in `table` of the keys at `positions` of
/// each kept row of `batch`, by its place among them, or `NONE` if a key is
/// null, as a null is equal to none. Out of line, as both sides take it.
#[inline(never)]
fn find_groups(
    context: &mut Context,
    table: &mut GroupTable,
    batch: &RowBatch,
    positions: &[u32],
    groups: &mut [u32],
) -> Result<(), Error> {
    let mut columns = [batch.column(0); JOIN_KEYS_MAX];
    for (column, &position) in columns.iter_mut().zip(positions) {
        *column = batch.column(position);
    }
    let columns = at!(columns, ..positions.len());
    let selection = batch.selection();
    table.find_or_create(context, columns, selection.indices(), groups)?;
    // A sequence, as an integer key can be, has no nulls.
    let nulls = |column: &&ColumnView| {
        !column.is_in(Forms::SEQUENCE) && column.values().validity().is_some()
    };
    if columns.iter().any(nulls) {
        for (i, group) in groups.iter_mut().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's")]
            let row = selection.kept().row(i as u32);
            if columns.iter().any(|column| column.is_null(row)) {
                *group = NONE;
            }
        }
    }
    Ok(())
}

/// A null column of each of `types`, a batch long.
fn null_columns(context: &mut Context, types: &[DataType]) -> Result<SmallVec<ColumnView>, Error> {
    let mut nulls = SmallVec::fixed(context.env(), types.len())?;
    for &data_type in types {
        let step = ExprStep { data_type, ..ExprStep::new(ExprOp::Null, 0, 0, 0) };
        let Some(null) = constant(context, &step)? else { failed!() };
        nulls.push(null)?;
    }
    Ok(nulls)
}

/// Group `group`'s last build row, which its payload holds plus one, or
/// `NONE`.
fn last_of(table: &GroupTable, group: u32) -> u32 {
    u32::try_from(table.payload(group)).map_or(NONE, |last| last.wrapping_sub(1))
}

impl HashBuild {
    /// Whether it joins on one integer key.
    fn one_integer(&self) -> bool {
        self.keys.as_ref().is_some_and(|keys| keys.count == 1 && keys.strings | keys.floats == 0)
    }

    /// Finds the groups of `batch`'s keys, its rows numbered from `first`,
    /// in the hash table, working in `next_of`: unless its one integer key
    /// continues a sequence, which needs none.
    fn hash(
        &self,
        context: &mut Context,
        built: &mut Built,
        next_of: &mut SmallVec<u32>,
        keys: &Keys,
        batch: &RowBatch,
        first: u32,
    ) -> Result<(), Error> {
        let selection = batch.selection();
        let key = batch.column(*at!(keys.build, 0));
        if let (Some(start), true) =
            (consecutive(key, selection.len(), built.sequence), selection.is_prefix())
        {
            let follows = match built.sequence {
                Sequence::Empty => Some(start),
                Sequence::From(min) => {
                    (min.checked_add(i64::from(first)) == Some(start)).then_some(min)
                }
                Sequence::Held | Sequence::Broken => None,
            };
            if let Some(min) = follows {
                built.sequence = Sequence::From(min);
                return Ok(());
            }
        }
        match built.sequence {
            // The rows before, held as a sequence, are held as keys now.
            Sequence::From(min) => {
                built.keys.extend_zeroed(first as usize)?;
                for (key, row) in built.keys.iter_mut().zip(0..) {
                    *key = min.wrapping_add(row);
                }
                built.sequence = Sequence::Held;
            }
            Sequence::Empty => built.sequence = Sequence::Held,
            Sequence::Held | Sequence::Broken => {}
        }
        if built.sequence == Sequence::Held {
            if hold(&mut built.keys, key, selection, self.once)? {
                return Ok(());
            }
            // The rows before are hashed now, and the rest as they come.
            self.hash_held(context, built)?;
            built.sequence = Sequence::Broken;
        }
        let Some(table) = &mut built.table else { failed!() };
        let len = selection.len() as usize;
        if next_of.len() < len {
            next_of.extend_zeroed(len - next_of.len())?;
        }
        let groups = at_mut!(next_of, ..len);
        find_groups(context, table, batch, at!(keys.build, ..keys.count), groups)?;
        built.nulls |= groups.contains(&NONE);
        if self.once {
            mark_found(table, groups, first);
            return Ok(());
        }
        chain(table, &mut built.before, &mut built.repeats, groups, first)
    }

    /// Hashes the keys `built` holds, a batch at a time, and frees them.
    fn hash_held(&self, context: &mut Context, built: &mut Built) -> Result<(), Error> {
        let Built { table: Some(table), keys, before, repeats, .. } = built else { failed!() };
        let batch = BATCH_ROWS_MAX as usize;
        let mut groups = SmallVec::new(context.env(), batch)?;
        groups.extend_zeroed(keys.len().min(batch))?;
        for (held, first) in keys.chunks(batch).zip((0..).step_by(batch)) {
            let mut values = context.values::<i64>(held.len())?;
            values.extend_from_slice(held);
            let column = ColumnView::new(context.eval(), DataType::Int64, values.finish(), None)?;
            let groups = at_mut!(groups, ..held.len());
            table.find_or_create(context, &[&column], &[], groups)?;
            if self.once {
                mark_found(table, groups, first);
            } else {
                chain(table, before, repeats, groups, first)?;
            }
        }
        keys.free();
        Ok(())
    }
}

/// Adds the kept rows of `column`, a join's one integer key, to `keys`,
/// unless one is null or they're too far apart for `Direct`: then adds
/// none, and returns false. `once` leaves out those the same as the one
/// before.
fn hold(
    keys: &mut SmallVec<i64>,
    column: &ColumnView,
    selection: &Selection,
    once: bool,
) -> Result<bool, Error> {
    let kept = selection.kept();
    let rows = (0..selection.len()).map(|i| kept.row(i));
    // A sequence's values are its rows' numbers above its first.
    let (first, values) = if let Form::Sequence(first) = column.form() {
        (Some(first), &[][..])
    } else {
        check!(column.is_in(Forms::FLAT));
        if column.validity().is_some() && rows.clone().any(|row| column.is_null(row)) {
            return Ok(false);
        }
        (None, column.int64s())
    };
    let start = keys.len();
    keys.extend_zeroed(selection.len() as usize)?;
    for (key, row) in at_mut!(keys, start..).iter_mut().zip(rows) {
        *key = match first {
            Some(first) => first.wrapping_add(i64::from(row)),
            None => *at!(values, row as usize),
        };
    }
    let bounds = |(min, max): (i64, i64), &key: &i64| (key.min(min), key.max(max));
    let (min, max) = at!(keys, start..).iter().fold((i64::MAX, i64::MIN), bounds);
    if max.wrapping_sub(min).cast_unsigned() > u32::MAX.into() {
        keys.truncate(start);
        return Ok(false);
    }
    if once {
        // Keys that repeat mostly follow one another: the rest are harmless.
        let len = keys.len();
        let unchecked = start.max(1);
        let mut end = unchecked;
        for i in unchecked..len {
            let key = *at!(keys, i);
            let repeats = key == *at!(keys, end - 1);
            *at_mut!(keys, end) = key;
            end += usize::from(!repeats);
        }
        keys.truncate(end.min(len));
    }
    Ok(true)
}

/// Gives each of `groups` a build row, from `first` on.
fn mark_found(table: &mut GroupTable, groups: &[u32], first: u32) {
    for (row, &group) in (first..).zip(groups).filter(|&(_, &group)| group != NONE) {
        table.set_payload(group, i64::from(row) + 1);
    }
}

/// Chains build rows `first` on, of groups `groups` of `table`: each one's
/// last before it of its group to `before`, and it as its group's last.
fn chain(
    table: &mut GroupTable,
    before: &mut SmallVec<u32>,
    repeats: &mut bool,
    groups: &[u32],
    first: u32,
) -> Result<(), Error> {
    for (row, &group) in (first..).zip(groups) {
        if group == NONE {
            before.push(NONE)?;
            continue;
        }
        let last = last_of(table, group);
        *repeats |= last != NONE;
        before.push(last)?;
        table.set_payload(group, i64::from(row) + 1);
    }
    Ok(())
}

impl HashBuild {
    /// Publishes the values of key `k` of `table` in `slot`, if their range is
    /// narrow enough, and returns their bounds.
    #[inline(never)]
    fn publish_key(
        context: &mut Context,
        table: &GroupTable,
        k: usize,
        slot: u32,
    ) -> Result<Option<(i64, i64)>, Error> {
        let (mut min, mut max) = (i64::MAX, i64::MIN);
        table.each_key(k, |key| (min, max) = (min.min(key), max.max(key)));
        if min > max {
            return Ok(None);
        }
        let span = max.wrapping_sub(min).cast_unsigned();
        if span <= KEYS_SPAN_MAX {
            let mut bits = crate::context::KeyBitset::new(context.env(), min, max)?;
            table.each_key(k, |key| bits.insert(key));
            context.set_bitset(slot, bits)?;
        }
        Ok(Some((min, max)))
    }
}

/// The widest range of keys published one by one, a bit each: 512 KB.
const KEYS_SPAN_MAX: u64 = (1 << 22) - 1;

impl Sink for HashBuild {
    const NAME: &'static str = "HashBuild";
    type State = Option<Built>;
    type Local = Building;

    fn new_state(&self, _: &mut Context) -> Result<Option<Built>, Error> {
        Ok(None)
    }

    fn new_local(&self, context: &mut Context) -> Result<Building, Error> {
        let env = context.env();
        // A word a group after its keys, for its last build row.
        let table = match &self.keys {
            Some(keys) => Some(GroupTable::new(env, keys.count, keys.strings, 0, 1)?),
            None => None,
        };
        let rows = RowStore::new(env)?;
        let built = Built {
            rows,
            count: 0,
            table,
            before: SmallVec::new(env, 1 << 31)?,
            repeats: false,
            nulls: false,
            direct: None,
            sequence: if self.one_integer() { Sequence::Empty } else { Sequence::Broken },
            keys: SmallVec::new(env, 1 << 31)?,
            strings: SmallVec::new(env, SMALL_VEC_MAX)?,
            ranges: None,
        };
        let groups = SmallVec::new(env, BATCH_ROWS_MAX as usize)?;
        Ok(Building { built: Some(built), groups })
    }

    fn consume(
        &self,
        context: &mut Context,
        building: &mut Building,
        batch: &RowBatch,
    ) -> Result<(), Error> {
        let Some(built) = &mut building.built else { failed!() };
        let selection = batch.selection();
        let first = built.count;
        built.count = built.count.checked_add(selection.len()).ok_or(Error::OutOfMemory)?;
        if selection.is_empty() {
            return Ok(());
        }
        if let Some(keys) = &self.keys {
            self.hash(context, built, &mut building.groups, keys, batch, first)?;
        }
        let build_columns = at!(self.build_columns, ..self.held);
        if build_columns.is_empty() {
            return Ok(());
        }
        if first == 0 {
            // The first always, and others only if they come as dictionaries,
            // so are known to repeat.
            for (k, &at) in self.strings.iter().enumerate() {
                let form = batch.column(*at!(build_columns, at as usize)).form();
                if k == 0 || !matches!(form, Form::Flat) {
                    built.rows.drop_column(context, at, DataType::String)?;
                    built.strings.push(Strings::new(context, at)?)?;
                }
            }
        }
        // The row store holds a filler in place of the strings.
        let mut filler = None;
        let mut fillers = 0_u64;
        for strings in built.strings.iter_mut() {
            let at = strings.at as usize;
            fillers |= 1 << at;
            strings.append(context, batch.column(*at!(build_columns, at)), selection)?;
            filler = Some(strings.filler.slice(0, batch.row_count()));
        }
        let held = |i: usize| i < 63 && fillers >> i & 1 != 0;
        let column = |(i, &c): (usize, &u32)| match &filler {
            Some(filler) if held(i) => filler,
            _ => batch.column(c),
        };
        let mut columns = RowBatch::new();
        columns.reset(batch.row_count());
        // Borrowed only where the batch borrows them too: the row store holds
        // borrowed columns by sharing them, which for a scan's would keep its
        // pages for the few rows a filter left.
        let mut all_borrowed = true;
        for (i, &c) in build_columns.iter().enumerate() {
            let col = column((i, &c));
            all_borrowed &= matches!(col.form(), Form::Flat) && (held(i) || batch.is_borrowed(c));
            let flat = col.in_forms(context.eval(), Forms::FLAT)?.into_owned();
            columns.push_column(context.env(), flat)?;
        }
        if all_borrowed {
            columns.mark_all_borrowed();
        }
        columns.selection_mut().clone_from(selection);
        built.rows.append(context.eval(), &columns)
    }

    /// Takes what the one run built.
    fn combine(
        &self,
        _: &mut Context,
        state: &mut Option<Built>,
        building: &mut Building,
    ) -> Result<(), Error> {
        check!(state.is_none());
        *state = building.built.take();
        Ok(())
    }

    fn finalize(&self, context: &mut Context, state: &mut Option<Built>) -> Result<(), Error> {
        let Some(built) = state else { failed!() };
        // One integer key, each in one build row, is found by its value.
        // Its least and greatest bound the probe side's, where the keys are
        // known: none pairs outside them, nor a null.
        let mut bound = None;
        let mut direct = None;
        match built.sequence {
            Sequence::From(min) => {
                direct = Some(Direct::sequence(min, built.count));
                let max = min.saturating_add(i64::from(built.count.saturating_sub(1)));
                bound = Some((min, max));
            }
            Sequence::Held => {
                let fold = |(lo, hi): (i64, i64), &key: &i64| (lo.min(key), hi.max(key));
                let (min, max) = built.keys.iter().fold((i64::MAX, i64::MIN), fold);
                bound = Some((min, max));
                if let Some(slot) = self.publish
                    && !built.keys.is_empty()
                {
                    let span = max.wrapping_sub(min).cast_unsigned();
                    // Publish an exact bitset when keys are sparse enough that
                    // min/max alone would miss >75% of rejections.
                    if span <= KEYS_SPAN_MAX && span > (built.keys.len() as u64) * 4 {
                        let bs = crate::context::KeyBitset::from_keys(
                            context.env(),
                            &built.keys,
                            min,
                            max,
                        )?;
                        context.set_bitset(slot, bs)?;
                    }
                }
                direct = Direct::of(context.env(), &built.keys, (min, max), self.once)?;
                if direct.is_none() {
                    self.hash_held(context, built)?;
                }
                built.keys.free();
            }
            Sequence::Empty | Sequence::Broken => {}
        }
        if bound.is_none()
            && let (Some(slot), Some(table)) = (self.publish, &built.table)
            && let Some(keys) = &self.keys
            && (keys.strings | keys.floats) >> self.published & 1 == 0
        {
            bound = Self::publish_key(context, table, self.published, slot)?;
        }
        check!(built.direct.is_none());
        built.direct = direct;
        if let Some(slot) = self.publish {
            let bound = match bound {
                Some((min, max)) if min <= max => Some(Bound::between(min, max, false)),
                // An empty build stops the probe at the join, which a bound
                // dropping every row first would hide from it.
                _ => None,
            };
            context.reserve_bound(slot)?;
            context.set_bound(slot, bound);
        }
        if built.direct.is_some() {
            built.table = None;
        }
        if let Some(table) = &mut built.table {
            table.freeze();
        }
        for strings in built.strings.iter_mut() {
            let entries = strings.table.len();
            strings.dictionary = Some(strings.table.write_keys(context, 0, 0..entries)?);
        }
        built.rows.flush(context.eval())?;
        let groups = built.table.as_ref().map_or(1, GroupTable::len);
        let many = built.count as usize / RANGE_ROWS_MIN >= groups;
        if self.ranges.any() && built.direct.is_none() && many {
            built.ranges = Some(self.index_ranges(context, built)?);
        }
        Ok(())
    }
}

impl HashBuild {
    /// Each build row's held column `column`, a number, in the order they
    /// compare in, adding those that are null to `nulls`.
    fn numbers(
        context: &mut Context,
        built: &mut Built,
        column: u32,
        nulls: &mut Bitmap,
    ) -> Result<SmallVec<i64>, Error> {
        let mut numbers = SmallVec::new(context.env(), 1 << 31)?;
        for first in (0..built.count).step_by(BATCH_ROWS_MAX as usize) {
            let count = (built.count - first).min(BATCH_ROWS_MAX);
            let row = |i| GatheredRow::Primary(first + i);
            let values = built.rows.gather_column(context.eval(), column, None, count, &row)?;
            let double = values.data_type() == DataType::Float64;
            for (row, &word) in (0..).zip(values.values().words()) {
                numbers.push(number(word, double))?;
                if values.is_null(row) {
                    nulls.set((first + row) as usize);
                }
            }
        }
        Ok(numbers)
    }

    #[inline(never)]
    fn index_ranges(&self, context: &mut Context, built: &mut Built) -> Result<RangeIndex, Error> {
        let env = context.env();
        let Ranges { at_most, at_least } = self.ranges;
        let Some(by) = at_most.or(at_least) else { failed!() };
        let mut nulls = Bitmap::new(env, built.count as usize)?;
        let by = Self::numbers(context, built, by.build, &mut nulls)?;
        let least = match (at_most, at_least) {
            (Some(_), Some(least)) => Some(Self::numbers(context, built, least.build, &mut nulls)?),
            _ => None,
        };
        let env = context.env();
        let groups = built.table.as_ref().map_or(1, GroupTable::len);
        let count = built.count as usize;
        let scoped = &ScopedAllocator::new(env);
        // A row with a null key is in none.
        let none = if built.table.is_some() { NONE } else { 0 };
        let group_of = scoped.slice_fill(count, none)?;
        for group in 0..built.table.as_ref().map_or(0, GroupTable::len) {
            let Some(table) = &built.table else { failed!() };
            #[expect(clippy::cast_possible_truncation, reason = "below `GROUPS_MAX`")]
            let group = group as u32;
            let mut row = last_of(table, group);
            while row != NONE {
                *at_mut!(group_of, row as usize) = group;
                row = *at!(built.before, row as usize);
            }
        }
        let mut order = SmallVec::fixed(env, count)?;
        let joins = |&row: &u32| !nulls.get(row as usize) && *at!(group_of, row as usize) != NONE;
        order.extend_within((0..built.count).filter(joins));
        order_rows(scoped, &mut order, &by, group_of)?;
        let mut starts = SmallVec::fixed(env, groups + 1)?;
        let mut start = 0;
        for group in 0..=groups {
            #[expect(clippy::cast_possible_truncation, reason = "at most a build row each")]
            starts.push(start as u32)?;
            while order
                .get(start)
                .is_some_and(|&row| *at!(group_of, row as usize) as usize == group)
            {
                start += 1;
            }
        }
        let numbers = SmallVec::fixed_from(env, order.iter().map(|&row| *at!(by, row as usize)))?;
        let mut greatest = Array::empty(env);
        if let Some(least) = least {
            let leaves = order.len().next_power_of_two();
            greatest = Array::zeroed(env, 2 * leaves)?;
            greatest.fill(i64::MIN);
            for (i, &row) in order.iter().enumerate() {
                *at_mut!(greatest, leaves + i) = *at!(least, row as usize);
            }
            for node in (1..leaves).rev() {
                *at_mut!(greatest, node) =
                    (*at!(greatest, 2 * node)).max(*at!(greatest, 2 * node + 1));
            }
        }
        Ok(RangeIndex { order, numbers, starts, greatest })
    }
}

/// Puts `order`, build rows in order, by `group_of` each, then `number_of`
/// each, then themselves: half a number at a time from the low end, then the
/// groups, each keeping the order before among those it ties.
fn order_rows(
    scoped: &ScopedAllocator<'_>,
    order: &mut [u32],
    number_of: &[i64],
    group_of: &[u32],
) -> Result<(), AllocError> {
    let (words, before) =
        (scoped.slice_zeroed::<u64>(order.len())?, scoped.slice_zeroed(order.len())?);
    let mut scratch = Scratch::new(scoped, order.len())?;
    for pass in 0..3 {
        #[expect(clippy::cast_possible_truncation, reason = "takes half at a time")]
        let digit = |row: u32| {
            let number = (*at!(number_of, row as usize) ^ i64::MIN).cast_unsigned();
            match pass {
                0 => number as u32,
                1 => (number >> 32) as u32,
                _ => *at!(group_of, row as usize),
            }
        };
        for ((place, word), &row) in (0..).zip(words.iter_mut()).zip(order.iter()) {
            *word = u64::from(digit(row)) << 32 | place;
        }
        if words.is_sorted() {
            continue;
        }
        sort_words(words, &mut scratch);
        before.copy_from_slice(order);
        for (row, &word) in order.iter_mut().zip(words.iter()) {
            #[expect(clippy::cast_possible_truncation, reason = "takes the low half")]
            let place = word as u32;
            *row = *at!(before, place as usize);
        }
    }
    Ok(())
}

/// A number's place in the order comparisons compare them in.
fn number(word: i64, double: bool) -> i64 {
    if double { float_key(f64::from_bits(word.cast_unsigned())) } else { word }
}

impl Built {
    /// The held build columns of `rows`, build rows, as `RowStore::gather`
    /// gives them: that of strings as a dictionary. Out of line, as the
    /// joins share it.
    #[inline(never)]
    fn gather(
        &mut self,
        context: &mut Context,
        out: &mut RowBatch,
        rows: &[u32],
        selection: &Selection,
    ) -> Result<u32, Error> {
        let strings = &self.strings;
        let mut given = |context: &mut Context, c: u32| {
            let Some(strings) = strings.iter().find(|strings| strings.at == c) else { failed!() };
            strings.gather(context, rows, selection)
        };
        self.rows.gather(context, out, (rows, selection), 0, Some(&mut given))
    }
}

/// Retains only rows whose bit in `matched` is unset.
#[inline(never)]
fn retain_unmatched(selection: &mut Selection, matched: &[u64]) {
    selection.retain(|row| !BitSlice::of(matched).get(usize::from(row)));
}

impl Join {
    /// Whether it outputs no row: no probe row can be joined, nor is output
    /// without one.
    fn outputs_nothing(&self, built: &Built) -> bool {
        built.count == 0
            && !self.keeps_probe()
            && !matches!(self.kind, JoinKind::Mark | JoinKind::Anti)
    }

    /// Whether it outputs the probe rows no build row matched.
    fn keeps_probe(&self) -> bool {
        self.kind == JoinKind::Full || (self.kind == JoinKind::Left && !self.keeps_build)
    }

    /// Starts joining `input`: no row matched, and with keys, each row's
    /// first build row of its keys.
    fn start(
        &self,
        context: &mut Context,
        built: &mut Built,
        probing: &mut Probing,
        input: &RowBatch,
    ) -> Result<(), Error> {
        probing.started = true;
        probing.next = 0;
        probing.matched.fill(0);
        let selection = input.selection();
        let Some(keys) = &self.keys else {
            if let Some(index) = &built.ranges {
                self.start_ranges(index, probing, input, &|_, _| 0);
            }
            return Ok(());
        };
        // `next_round` finds them by their keys' values.
        if built.direct.is_some() {
            return Ok(());
        }
        let Some(table) = &mut built.table else { failed!() };
        // Each kept row's group, by its place among them, then its first
        // build row, by its number: from the last, as a row's number is at
        // least its place, so no group is written over before it's read.
        let next_of = &mut *probing.next_of;
        let groups = at_mut!(next_of, ..selection.len() as usize);
        find_groups(context, table, input, at!(keys.probe, ..keys.count), groups)?;
        if let Some(index) = &built.ranges {
            self.start_ranges(index, probing, input, &|i, next_of| *at!(next_of, i as usize));
            return Ok(());
        }
        for i in (0..selection.len()).rev() {
            let (group, row) = (*at!(next_of, i as usize), selection.kept().row(i));
            let last = if group == NONE { NONE } else { last_of(table, group) };
            *at_mut!(next_of, row as usize) = last;
        }
        Ok(())
    }

    /// Finds the places in `index` of each row of `input`, given the group of
    /// each by its place among those kept.
    #[inline(never)]
    fn start_ranges(
        &self,
        index: &RangeIndex,
        probing: &mut Probing,
        input: &RowBatch,
        group: &dyn Fn(u32, &[u32]) -> u32,
    ) {
        let selection = input.selection();
        probing.bounds.clear();
        probing.bounds.extend_within(core::iter::repeat_n((0, 0), BATCH_ROWS_MAX as usize));
        // `row`'s number of one side, as the greatest or least it allows.
        let limit = |side: RangeSide, row: u32, most: bool| {
            let column = input.column(side.probe);
            let word = *at!(column.values().words(), row as usize);
            let number = number(word, column.data_type() == DataType::Float64);
            let step = i64::from(side.strict);
            let limit = if most { number.checked_sub(step) } else { number.checked_add(step) };
            limit.filter(|_| !column.is_null(row))
        };
        let Ranges { at_most, at_least } = self.ranges;
        for i in (0..selection.len()).rev() {
            let (group, row) = (group(i, &probing.next_of), selection.kept().row(i));
            let found = (group != NONE).then(|| index.group(group)).and_then(|(start, end)| {
                let numbers = at!(index.numbers, start as usize..end as usize);
                #[expect(clippy::cast_possible_truncation, reason = "a build row's number")]
                let split = |below: &dyn Fn(i64) -> bool| {
                    start + numbers.partition_point(|&number| below(number)) as u32
                };
                let least = match at_least {
                    Some(side) => limit(side, row, false)?,
                    None => i64::MIN,
                };
                Some(match at_most {
                    Some(side) => {
                        let most = limit(side, row, true)?;
                        let end = split(&|number| number <= most);
                        (index.next(start, end, least), end, least)
                    }
                    None => (split(&|number| number < least), end, least),
                })
            });
            let (next, end, least) = found.unwrap_or((NONE, 0, 0));
            *at_mut!(probing.next_of, row as usize) = if next < end { next } else { NONE };
            *at_mut!(probing.bounds, row as usize) = (end, least);
        }
    }

    /// Narrows `pairs`, a copy of the input batch, to its rows with a build
    /// row this round, writing each one's to `paired`, and readies the next
    /// round. Returns `None` if none has one, else whether any has a build
    /// row after this round's.
    fn next_round(
        &self,
        built: &Built,
        probing: &mut Probing,
        pairs: &mut RowBatch,
    ) -> Option<bool> {
        if let Some(index) = &built.ranges {
            let Probing { paired, next_of, bounds, .. } = probing;
            let mut more = false;
            pairs.selection_mut().retain(|row| {
                let row = usize::from(row);
                let place = *at!(next_of, row);
                if place == NONE {
                    return false;
                }
                let (end, least) = *at!(bounds, row);
                let next = index.next(place + 1, end, least);
                *at_mut!(paired, row) = *at!(index.order, place as usize);
                *at_mut!(next_of, row) = next;
                more |= next != NONE;
                true
            });
            return (!pairs.selection().is_empty()).then_some(more);
        }
        if self.keys.is_none() {
            if probing.next == built.count {
                return None;
            }
            at_mut!(probing.paired, ..pairs.row_count() as usize).fill(probing.next);
            probing.next += 1;
            return (!pairs.selection().is_empty()).then_some(probing.next < built.count);
        }
        if let (Some(direct), Some(keys)) = (&built.direct, &self.keys) {
            // One round: each row's build row found by its key's value.
            if probing.next > 0 {
                return None;
            }
            probing.next = 1;
            let paired = at_mut!(probing.paired, ..pairs.row_count() as usize);
            direct.pair(*at!(keys.probe, 0), paired, pairs);
            return (!pairs.selection().is_empty()).then_some(false);
        }
        let (paired, next_of, before) = (&mut probing.paired, &mut probing.next_of, &built.before);
        if !built.repeats {
            // One round, the first: a row without a build row takes the
            // first's, as every row is gathered.
            if probing.next > 0 {
                return None;
            }
            probing.next = 1;
            pairs.selection_mut().retain(|row| {
                let build_row = *at!(next_of, usize::from(row));
                *at_mut!(paired, usize::from(row)) = if build_row == NONE { 0 } else { build_row };
                build_row != NONE
            });
            return (!pairs.selection().is_empty()).then_some(false);
        }
        // Rows left out keep the build rows they had, which every row has,
        // as they're gathered too.
        let mut more = false;
        pairs.selection_mut().retain(|row| {
            let build_row = *at!(next_of, usize::from(row));
            if build_row == NONE {
                return false;
            }
            let next = *at!(before, build_row as usize);
            *at_mut!(paired, usize::from(row)) = build_row;
            *at_mut!(next_of, usize::from(row)) = next;
            more |= next != NONE;
            true
        });
        (!pairs.selection().is_empty()).then_some(more)
    }

    /// Adds to `pairs` the build columns of each row's build row this
    /// round, and keeps the rows the condition is true for.
    fn pair(
        &self,
        context: &mut Context,
        built: &mut Built,
        probing: &mut Probing,
        pairs: &mut RowBatch,
    ) -> Result<(), Error> {
        #[expect(clippy::cast_possible_truncation, reason = "at most a batch's columns")]
        let outputs = pairs.column_count() + self.outputs as u32;
        if self.held > 0 {
            let paired = at!(probing.paired, ..pairs.row_count() as usize);
            let gathered = &mut probing.gathered;
            built.gather(context, gathered, paired, pairs.selection())?;
            for c in 0..gathered.column_count() {
                pairs.push_column(context.env(), gathered.column(c).clone())?;
            }
            gathered.reset(0);
        }
        if let (Some(condition), Some(state)) = (&self.condition, &mut probing.condition) {
            condition.process(context, state, pairs)?;
        }
        // Only the condition read the columns after the output's.
        while pairs.column_count() > outputs {
            pairs.pop_column();
        }
        Ok(())
    }

    /// Outputs the input's rows of this kind once every round is done: a
    /// left join's unmatched rows, and an inner join's none.
    fn finish_input(
        &self,
        context: &mut Context,
        built: &Built,
        probing: &mut Probing,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<(), Error> {
        probing.started = false;
        if self.kind.single_match() {
            output.copy_from(context.env(), input)?;
            match self.kind {
                JoinKind::Mark => {
                    let mark = self.mark(context, built, probing, input)?;
                    output.push_column(context.env(), mark)?;
                }
                JoinKind::Semi => {
                    output
                        .selection_mut()
                        .retain(|row| BitSlice::of(&probing.matched).get(usize::from(row)));
                }
                JoinKind::Anti => retain_unmatched(output.selection_mut(), &probing.matched),
                _ => failed!(),
            }
            return Ok(());
        }
        if !self.keeps_probe() {
            output.reset(0);
            return Ok(());
        }
        output.copy_from(context.env(), input)?;
        retain_unmatched(output.selection_mut(), &probing.matched);
        for null in probing.nulls.iter() {
            let null = null.slice(0, input.row_count());
            output.push_column(context.env(), null)?;
        }
        Ok(())
    }

    /// A mark join's column for `input`'s rows: 1 for each that matched;
    /// else, if there are build rows, null for each whose key, its one, is
    /// null, or for all if a build row's is; else 0.
    fn mark(
        &self,
        context: &mut Context,
        built: &Built,
        probing: &Probing,
        input: &RowBatch,
    ) -> Result<ColumnView, Error> {
        // Its null reads its key's, so it tests nothing else.
        check!(self.condition.is_none());
        let rows = input.row_count();
        let matched = BitSlice::of(&probing.matched);
        let key = self.keys.as_ref().map(|keys| input.column(*at!(keys.probe, 0)));
        let mut values = context.values::<i64>(rows as usize)?;
        let mut validity = context.small::<u8>(BitSlice::<u8>::words_for(rows as usize))?;
        validity.fill(0);
        let known = BitSlice::of_mut(validity.written_mut());
        let mut unknown = false;
        values.extend((0..rows).map(|row| {
            let found = matched.get(row as usize);
            let null = key.is_some_and(|key| key.is_null(row));
            let is_known = found || built.count == 0 || !built.nulls && !null;
            unknown |= !is_known;
            known.set_if(row as usize, is_known);
            i64::from(found)
        }));
        let validity = unknown.then(|| validity.finish());
        Ok(ColumnView::new(context.eval(), DataType::Int64, values.finish(), validity)?)
    }
}

impl Join {
    /// First-time build initialization, kept cold so `with_build` stays small.
    #[cold]
    #[inline(never)]
    fn init_build(
        &self,
        context: &mut Context,
        built: &Built,
        probing: &mut Probing,
    ) -> Result<(), Error> {
        probing.read_build = true;
        if self.keeps_build {
            probing.build_matched = Bitmap::new(context.env(), built.count as usize)?;
        }
        Ok(())
    }

    /// Calls `f` with the build side, built the first time, and `probing`,
    /// which the first time readies for the build side's rows.
    fn with_build<R>(
        &self,
        context: &mut Context,
        probing: &mut Probing,
        f: impl FnOnce(&mut Context, &mut Built, &mut Probing) -> Result<R, Error>,
    ) -> Result<R, Error> {
        with_built(context, self.build, |context, _, built| {
            let Some(built) = built else { failed!() };
            if !probing.read_build {
                self.init_build(context, built, probing)?;
            }
            f(context, built, probing)
        })?
    }
}

impl Operator for Join {
    const NAME: &'static str = "Join";
    type State = Probing;

    fn new_state(&self, context: &mut Context) -> Result<Probing, Error> {
        let env = context.env();
        let next_of = Array::zeroed(env, BATCH_ROWS_MAX as usize)?;
        let paired = Array::zeroed(env, BATCH_ROWS_MAX as usize)?;
        let nulls = null_columns(context, at!(self.build_types, ..self.outputs))?;
        let probe_nulls = null_columns(context, &self.probe_types)?;
        let condition = match &self.condition {
            Some(condition) => Some(condition.new_state(context)?),
            None => None,
        };
        Ok(Probing {
            read_build: false,
            started: false,
            next: 0,
            // Not arrays, which would be copied into place on each run.
            next_of,
            matched: [0; BATCH_ROWS_MAX as usize / 64],
            nulls,
            paired,
            condition,
            build_matched: Bitmap::new(env, 0)?,
            unmatched: 0,
            probe_nulls,
            gathered: RowBatch::new(),
            bounds: if self.ranges.any() {
                SmallVec::fixed(env, BATCH_ROWS_MAX as usize)?
            } else {
                SmallVec::none(env)
            },
        })
    }

    /// Builds its build side, before reading any probe row.
    fn start(&self, context: &mut Context, probing: &mut Probing) -> Result<Progress, Error> {
        self.with_build(context, probing, |_, built, _| {
            Ok(if self.outputs_nothing(built) { Progress::Done } else { Progress::NeedInput })
        })
    }

    fn execute(
        &self,
        context: &mut Context,
        probing: &mut Probing,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        self.with_build(context, probing, |context, built, probing| {
            self.probe(context, built, probing, input, output)
        })
    }

    /// Outputs the build rows no probe row matched, if it keeps them, with
    /// nulls for the probe side's columns, a batch at a time.
    fn finish(
        &self,
        context: &mut Context,
        probing: &mut Probing,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        if !self.keeps_build {
            return Ok(Progress::NeedInput);
        }
        self.with_build(context, probing, |context, built, probing| {
            self.unmatched(context, built, probing, output)
        })
    }
}

impl Join {
    /// Joins `input` with the build side, as `execute`.
    fn probe(
        &self,
        context: &mut Context,
        built: &mut Built,
        probing: &mut Probing,
        input: &RowBatch,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        let single = self.kind.single_match();
        if !probing.started {
            self.start(context, built, probing, input)?;
        }
        loop {
            output.copy_from(context.env(), input)?;
            // Single-match joins output no pairs: a row is done once it has one.
            if single {
                retain_unmatched(output.selection_mut(), &probing.matched);
            }
            let Some(more) = self.next_round(built, probing, output) else { break };
            self.pair(context, built, probing, output)?;
            let selection = output.selection();
            // Only left and single-match joins output rows by whether they matched.
            for i in (0..selection.len()).filter(|_| self.keeps_probe() || single) {
                let kept = selection.kept().row(i);
                BitSlice::of_mut(&mut probing.matched).set(kept as usize);
            }
            for i in (0..selection.len()).filter(|_| self.keeps_build) {
                let build_row = *at!(probing.paired, selection.kept().row(i) as usize);
                probing.build_matched.set(build_row as usize);
            }
            if selection.is_empty() || single {
                continue;
            }
            // A join that doesn't keep probe rows has nothing to add once no
            // row has a build row left: as when each has one, N:1.
            if !self.keeps_probe() && !more {
                probing.started = false;
                return Ok(Progress::NeedInput);
            }
            return Ok(Progress::MoreOutput);
        }
        self.finish_input(context, built, probing, input, output)?;
        Ok(Progress::NeedInput)
    }

    /// The build rows no probe row matched, a batch at a time, as `finish`.
    fn unmatched(
        &self,
        context: &mut Context,
        built: &mut Built,
        probing: &mut Probing,
        output: &mut RowBatch,
    ) -> Result<Progress, Error> {
        let mut count = 0;
        while probing.unmatched < built.count && count < BATCH_ROWS_MAX {
            let row = probing.unmatched;
            probing.unmatched += 1;
            if !probing.build_matched.get(row as usize) {
                *at_mut!(probing.paired, count as usize) = row;
                count += 1;
            }
        }
        if count == 0 {
            return Ok(Progress::NeedInput);
        }
        output.reset(count);
        for null in probing.probe_nulls.iter() {
            output.push_column(context.env(), null.slice(0, count))?;
        }
        let gathered = &mut probing.gathered;
        let paired = at!(probing.paired, ..count as usize);
        built.gather(context, gathered, paired, &Selection::all(count))?;
        for c in 0..self.outputs {
            #[expect(clippy::cast_possible_truncation, reason = "at most a batch's columns")]
            let column = gathered.column(c as u32).clone();
            output.push_column(context.env(), column)?;
        }
        gathered.reset(0);
        let more = probing.unmatched < built.count;
        Ok(if more { Progress::MoreOutput } else { Progress::NeedInput })
    }
}

struct KeySet {
    /// The keys it may have.
    range: Range,
    /// Which keys within `range` it has, by their number above its start,
    /// unless it has all of them.
    present: Option<RankBitmap>,
}

impl KeySet {
    /// Every key in `range`.
    fn all(range: Range) -> KeySet {
        KeySet { range, present: None }
    }

    /// The set of `keys`, whose least and greatest values are `min` and `max`,
    /// if their span is at most `span_max`, so a bit can be held for each key
    /// within it. If `distinct`, no key repeats, so when there are as many
    /// keys as the span holds, none is missing.
    fn of(
        env: &Env,
        keys: &[i64],
        (min, max): (i64, i64),
        span_max: u64,
        distinct: bool,
    ) -> Result<Option<KeySet>, AllocError> {
        let span = max.wrapping_sub(min).cast_unsigned();
        if keys.is_empty() || span > span_max.min(u32::MAX.into()) {
            return Ok(None);
        }
        let range = Range { lo: min, span };
        if distinct && span < keys.len() as u64 {
            return Ok(Some(KeySet::all(range)));
        }
        #[expect(clippy::cast_possible_truncation, reason = "a span in 32 bits")]
        let present = RankBitmap::new(
            env,
            span as usize + 1,
            keys.iter().map(|&key| key.wrapping_sub(min).cast_unsigned() as usize),
        )?;
        // No key within the range is missing: the range says it all.
        let all = u64::from(present.count()) == span + 1;
        Ok(Some(KeySet { range, present: (!all).then_some(present) }))
    }

    /// The range of keys it may have.
    fn range(&self) -> Range {
        self.range
    }

    /// Which keys within its range it has, by their number above its start,
    /// unless it has all of them.
    fn present(&self) -> Option<&RankBitmap> {
        self.present.as_ref()
    }

    /// How far above the range's start `key`, one of its keys, is.
    fn above(&self, key: i64) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "within a span of 32 bits")]
        let above = key.wrapping_sub(self.range.lo).cast_unsigned() as u32;
        above
    }

    /// How many of its keys come before the one `above` the range's start,
    /// which it has: the key's place among them.
    fn rank(&self, above: u32) -> u32 {
        self.present.as_ref().map_or(above, |present| present.rank(above as usize))
    }
}

/// How far apart the keys can be for `Direct` to find build rows by them:
/// 256 keys a build row, so its bitmap takes at most 48 bytes a row.
const KEYS_PER_ROW: u64 = 256;

/// Finds the build row of a key by its value, as a perfect hash does: by
/// how far it is above the smallest key.
struct Direct {
    /// The keys that have a build row.
    keys: KeySet,
    /// The build rows in order of key, each at its key's place among them,
    /// as in DuckDB's perfect hash join. None if each key's build row is its
    /// number above the smallest, as a table's ids' are.
    rows: Option<Array<u32>>,
}

impl Direct {
    /// For `count` build rows whose keys are each their number above the
    /// first, `min`, as a table's ids are.
    fn sequence(min: i64, count: u32) -> Direct {
        let keys = KeySet::all(Range { lo: min, span: u64::from(count - 1) });
        Direct { keys, rows: None }
    }

    /// For build rows of keys `keys`, one integer each, with bounds `(min, max)`,
    /// if they're close enough and none repeats, unless `once`, when any of a
    /// key's rows will do.
    fn of(
        env: &Env,
        keys: &[i64],
        bounds: (i64, i64),
        once: bool,
    ) -> Result<Option<Direct>, AllocError> {
        let len = keys.len() as u64;
        // Keys that repeat are found below, so taken not to.
        let Some(set) = KeySet::of(env, keys, bounds, len * KEYS_PER_ROW, !once)? else {
            return Ok(None);
        };
        // Each build row its key's number above the first.
        if keys.iter().enumerate().all(|(row, &key)| row == set.above(key) as usize) {
            return Ok(Some(Direct { keys: set, rows: None }));
        }
        let mut rows = Array::zeroed(env, keys.len())?;
        rows.fill(NONE);
        for (row, &key) in (0..).zip(keys) {
            let found = at_mut!(rows, set.rank(set.above(key)) as usize);
            // A key that repeats.
            if *found != NONE && !once {
                return Ok(None);
            }
            *found = row;
        }
        Ok(Some(Direct { keys: set, rows: Some(rows) }))
    }

    /// Narrows `pairs` to its rows whose key, at `key`, has a build row,
    /// writing each one's to `paired`.
    fn pair(&self, key: u32, paired: &mut [u32], pairs: &mut RowBatch) {
        let key = pairs.column(key).clone();
        let Range { lo, span } = self.keys.range();
        filter::keep_within(&key, self.keys.range(), pairs.selection_mut());
        // Each row's place above the smallest key, in one loop that
        // vectorizes: 0 for one outside the range, which isn't kept. A bound
        // of 32 bits, so the loop works in 32 bits.
        #[expect(clippy::cast_possible_truncation, reason = "a span in 32 bits")]
        let keys = span as u32 + 1;
        let above_of = |value: i64| {
            let above = value.wrapping_sub(lo).cast_unsigned();
            #[expect(clippy::cast_possible_truncation, reason = "below `keys`")]
            let above = if above < u64::from(keys) { above as u32 } else { 0 };
            above
        };
        // A sequence's values are its rows' numbers above its first.
        if let Form::Sequence(first) = key.form() {
            for (paired, row) in paired.iter_mut().zip(0..) {
                *paired = above_of(first.wrapping_add(row));
            }
        } else {
            check!(key.is_in(Forms::FLAT));
            for (paired, &value) in paired.iter_mut().zip(key.int64s()) {
                *paired = above_of(value);
            }
        }
        let Some(rows) = self.rows.as_deref() else { return };
        let Some(present) = self.keys.present() else {
            // Every key within the range has a build row, at its place.
            for paired in paired.iter_mut() {
                *paired = *at!(rows, *paired as usize);
            }
            return;
        };
        // Most rows often have no build row, so those go before the rest's
        // rows are found.
        pairs.selection_mut().retain_bits_at(paired, present.words());
        let selection = pairs.selection();
        for i in 0..selection.len() {
            let paired = at_mut!(paired, selection.kept().row(i) as usize);
            *paired = *at!(rows, present.rank(*paired as usize) as usize);
        }
    }
}

/// Whether a join's build rows' keys have each been their number above the
/// first's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sequence {
    /// No build row yet.
    Empty,
    /// So far, from this first key.
    From(i64),
    /// Not, but each build row's key is held, in `Built::keys`.
    Held,
    /// Not, or not one integer key: each build row is hashed.
    Broken,
}

/// The first of `key`'s first `count` values if each is one above the one
/// before, as a table's ids are, flat or as a sequence, and `sequence` isn't
/// broken already.
fn consecutive(key: &ColumnView, count: u32, sequence: Sequence) -> Option<i64> {
    match key.form() {
        _ if matches!(sequence, Sequence::Held | Sequence::Broken) => None,
        Form::Sequence(start) => Some(start),
        Form::Flat if key.validity().is_none() => {
            let values = at!(key.int64s(), ..count as usize);
            let start = *values.first()?;
            let mut expected = start;
            let mut all = true;
            for &value in values {
                all &= value == expected;
                expected = expected.wrapping_add(1);
            }
            all.then_some(start)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::estimate::RowEstimate;
    use crate::expression::ExprStep;

    /// The steps of `a = b`, of columns `a` and `b`.
    fn equal(a: ColumnId, b: ColumnId) -> [ExprStep; 3] {
        let column = |id| ExprStep::new(ExprOp::Column, id, 0, 0);
        [column(a), column(b), ExprStep::new(ExprOp::Eq, 0, 1, 0)]
    }

    /// The child a join of `kind` on `a = b` builds, given its children's
    /// rows and keys.
    fn built(kind: JoinKind, first: (u64, Key), second: (u64, Key)) -> u32 {
        let mut exprs = Exprs::new(Env::current()).unwrap();
        let nodes = equal(0, 1);
        let condition = Some(exprs.add(&nodes).unwrap());
        let estimate = |(rows, key): (u64, Key), column| {
            let mut estimate = Estimate::of(RowEstimate::exactly(rows));
            estimate.add_key(column, key);
            estimate
        };
        let one = |column| SmallVec::fixed_from(Env::current(), [column].into_iter()).unwrap();
        let conjuncts = SmallVec::fixed_from(Env::current(), condition.into_iter()).unwrap();
        let mut join = JoinOp::new(Env::current(), kind, conjuncts, [one(0), one(1)]).unwrap();
        join.choose(&exprs, &[estimate(first, 0), estimate(second, 1)]);
        join.build
    }

    #[test]
    fn builds_by_keys_nothing_above_reads() {
        // Joined on 0 = 1, of which only 2 and 3 are read above: pruned,
        // the join still knows its first side's key is an id.
        let mut exprs = Exprs::new(Env::current()).unwrap();
        let nodes = equal(0, 1);
        let condition = exprs.add(&nodes).unwrap();
        let conjuncts = SmallVec::fixed_from(Env::current(), [condition].into_iter()).unwrap();
        let two = |a, b| SmallVec::fixed_from(Env::current(), [a, b].into_iter()).unwrap();
        let mut join =
            JoinOp::new(Env::current(), JoinKind::Inner, conjuncts, [two(0, 2), two(1, 3)])
                .unwrap();
        let scoped = crate::allocator::ScopedAllocator::new(Env::current());
        let mut needed = Needed::none(&scoped, 4, &exprs).unwrap();
        needed.need(2);
        needed.need(3);
        join.prune(&mut needed);
        let mut first = Estimate::of(RowEstimate::exactly(1_000_000));
        first.add_key(0, Key::Id);
        join.choose(&exprs, &[first, Estimate::of(RowEstimate::exactly(10))]);
        assert_eq!(join.build, 0);
    }

    #[test]
    fn has_sides_wider_than_a_batch_until_pruned() {
        let env = Env::current();
        let wide = SmallVec::fixed_from(env, 0..100).unwrap();
        let narrow = SmallVec::fixed_from(env, [100].into_iter()).unwrap();
        let none = SmallVec::fixed(env, 0).unwrap();
        let mut join = JoinOp::new(env, JoinKind::Inner, none, [wide, narrow]).unwrap();
        let exprs = Exprs::new(env).unwrap();
        let scoped = crate::allocator::ScopedAllocator::new(env);
        let mut needed = Needed::none(&scoped, 101, &exprs).unwrap();
        needed.need(99);
        join.prune(&mut needed);
        let mut reads = Needed::none(&scoped, 101, &exprs).unwrap();
        join.reads(&mut reads);
        assert!(reads.is_needed(99) && !reads.is_needed(0) && !reads.is_needed(100));
    }

    /// A column of neither side, which a side's maker made but nothing kept,
    /// isn't passed through, or a load of it goes above the join, which
    /// doesn't output it. A probe column pruned is, as its batches still hold
    /// it, so what holds them all must load it.
    #[test]
    fn passes_through_its_probe_columns_only() {
        let env = Env::current();
        let one = |column| SmallVec::fixed_from(env, [column].into_iter()).unwrap();
        let none = SmallVec::fixed(env, 0).unwrap();
        let mut join = JoinOp::new(env, JoinKind::Inner, none, [one(1), one(2)]).unwrap();
        let exprs = Exprs::new(env).unwrap();
        assert!(join.passes_through(1) && !join.passes_through(2) && !join.passes_through(0));
        let scoped = crate::allocator::ScopedAllocator::new(env);
        let mut needed = Needed::none(&scoped, 3, &exprs).unwrap();
        needed.need(2);
        join.prune(&mut needed);
        assert!(join.passes_through(1));
    }

    #[test]
    fn builds_an_id_then_the_smaller_side_then_a_unique_key() {
        let (few, many) = (10, 1_000_000);
        for kind in [JoinKind::Inner, JoinKind::Left] {
            // An id, even if bigger, then fewer rows, then a unique key.
            assert_eq!(built(kind, (many, Key::Id), (few, Key::Unique)), 0);
            assert_eq!(built(kind, (many, Key::Unique), (few, Key::None)), 1);
            assert_eq!(built(kind, (few, Key::None), (many, Key::Unique)), 0);
            assert_eq!(built(kind, (few, Key::None), (few, Key::Unique)), 1);
            assert_eq!(built(kind, (many, Key::None), (few, Key::None)), 1);
            // As written when nothing tells them apart.
            assert_eq!(built(kind, (few, Key::Id), (few, Key::Id)), 1);
        }
    }
}
