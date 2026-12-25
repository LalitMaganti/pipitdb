//! `Filter`: a condition on a batch's rows, such as `WHERE`'s, which
//! narrows its selection to the rows the condition is true for.
//!
//! A condition is a typed program, as an expression is. Each test in it can
//! narrow a selection to the rows it's true for, or to those it's false for.
//! A null row is neither, as in SQL, so `NOT` swaps the two and every test
//! keeps SQL's three-valued logic without building booleans. What isn't a
//! test is computed, only once narrowing reaches it.

use crate::allocator::AllocError;
use crate::buffer::Buffer;
use crate::column::DataType;
use crate::column::{ColumnView, Form, Forms};
use crate::containers::{SmallVec, SpillVec};
use crate::context::Context;
use crate::env::Env;
use crate::error::Error;
use crate::expression::{
    ComputeState, EXPR_NODES_MAX, Expr, ExprOp, ExprProgram, ExprStep, Exprs, Prepared, listed,
    prepare, run, type_conjuncts,
};
use crate::filter::{self, Comparison, EntryTest};
use crate::flat_hash_map::FlatHashMap;
use crate::lower::LowerError;
use crate::murmur_hash;
use crate::output_properties::OutputProperties;
use crate::plan::ColumnId;
use crate::row_batch::RowBatch;
use crate::selection::Selection;
use crate::step::Transform;
use crate::string_pool::{Id, StringPool};

/// The most nodes a predicate can have.
pub const PREDICATE_NODES_MAX: usize = EXPR_NODES_MAX;

/// How many steps' roles and depths a filter finds in place.
const STEPS_INLINE: usize = 16;

/// An `IN` list of more than `filter::IN_SCAN_MAX` values, kept in a hash
/// map, as Perfetto keeps one, and made once for each run of a query, as
/// Perfetto casts a list. Integers and strings share one map type, so its
/// code is compiled once.
pub type Set = FlatHashMap<filter::Listed, ()>;

/// Narrows each batch's selection to the rows its condition is true for.
pub struct Filter {
    /// The condition, its root the last step, reading columns by their
    /// position in batches.
    pub program: ExprProgram,
}

impl Filter {
    /// The filter of `conjuncts`, of `exprs`, all true, of rows `rows`.
    pub fn new(
        env: &Env,
        exprs: &Exprs,
        values: Option<&Buffer>,
        rows: &OutputProperties,
        conjuncts: &[Expr],
    ) -> Result<Filter, LowerError> {
        // Typed when the query was built.
        match type_conjuncts(env, rows, exprs, conjuncts, values.cloned()) {
            Ok(program) => Ok(Filter { program }),
            Err(Error::OutOfMemory) => Err(LowerError::OutOfMemory),
            Err(_) => failed!(),
        }
    }
}

/// A step narrowing reaches, as a test or an `AND`, `OR` or `NOT`.
const NARROWED: u8 = 1;
/// A step narrowing computes, as a test reads it, or what it reads does.
const COMPUTED: u8 = 2;

impl Filter {
    /// Dynamic `Bound` slots tested by this filter's program.
    #[cfg(feature = "wait")]
    pub(crate) fn bound_slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.program.steps.iter().filter_map(|step| (step.op == ExprOp::Bounded).then_some(step.b))
    }
}

impl Transform for Filter {
    const NAME: &'static str = "Filter";
    type State = ComputeState;

    fn new_state(&self, context: &mut Context) -> Result<ComputeState, Error> {
        let (env, steps) = (context.env(), &self.program.steps);
        // Each step's depth, wanted true and wanted false: how many
        // selections narrowing holds at once for it, at most. An `And` wanted
        // true, or an `Or` wanted false, narrows in place; the other way, it
        // holds one while its operands run, for the rows left.
        let mut held = SpillVec::<([u32; 2], u8), STEPS_INLINE>::filled(
            env,
            4 * EXPR_NODES_MAX,
            steps.len(),
            ([0; 2], 0),
        )?;
        let found: &mut [([u32; 2], u8)] = &mut held;
        for (i, step) in steps.iter().enumerate() {
            let depth = |operand: u32| at!(found, operand as usize).0;
            at_mut!(found, i).0 = match step.op {
                ExprOp::And | ExprOp::Or => {
                    let [a, b] = [depth(step.a), depth(step.b)];
                    let [wanted_true, wanted_false] = [a[0].max(b[0]), a[1].max(b[1])];
                    if step.op == ExprOp::And {
                        [wanted_true, wanted_false + 1]
                    } else {
                        [wanted_true + 1, wanted_false]
                    }
                }
                ExprOp::Not => {
                    let [true_, false_] = depth(step.a);
                    [false_, true_]
                }
                _ => [0, 0],
            };
        }
        let Some(&([depth, _], _)) = found.last() else { failed!() };
        context.reserve_selections(depth as usize)?;
        let eager = mark_roles(steps, found);
        let mut prepared = SmallVec::fixed(env, steps.len())?;
        for (i, (step, &(_, role))) in steps.iter().zip(found.iter()).enumerate() {
            let mut made = prepare(context, &self.program, step, role & COMPUTED != 0)?;
            #[expect(clippy::cast_possible_truncation, reason = "at most `4 * EXPR_NODES_MAX`")]
            if role & NARROWED != 0 {
                made.tests = tested(steps, i as u32);
            }
            prepared.push(made)?;
        }
        // Registers only if it computes any.
        let computes = found.iter().any(|&(_, role)| role & COMPUTED != 0);
        let registers =
            SmallVec::fixed_from(env, (0..steps.len() * usize::from(computes)).map(|_| None))?;
        Ok(ComputeState { prepared, registers, eager })
    }

    fn process(
        &self,
        context: &mut Context,
        state: &mut ComputeState,
        batch: &mut RowBatch,
    ) -> Result<(), Error> {
        let (columns, selection) = batch.columns_and_selection();
        let program = &self.program;
        let computed = state.eager;
        if computed > 0 {
            let (prepared, registers) = (&mut state.prepared, &mut state.registers);
            run(context, program, prepared, registers, columns, selection, 0..computed)?;
        }
        let mut scratch = context.take_selections();
        let mut narrowing = Narrowing { context, program, state, columns, computed };
        #[expect(clippy::cast_possible_truncation, reason = "at most `4 * EXPR_NODES_MAX`")]
        let root = program.steps.len() as u32 - 1;
        let held = scratch.as_deref_mut().unwrap_or_default();
        let narrowed = narrowing.narrow(held, root, true, selection);
        context.give_selections(scratch);
        narrowed
    }
}

/// Marks each step of `found` with its role, from the root, as its users
/// come after it, and gives how many steps to compute before narrowing.
fn mark_roles(steps: &[ExprStep], found: &mut [([u32; 2], u8)]) -> usize {
    at_mut!(found, steps.len() - 1).1 = NARROWED;
    let mut eager = 0;
    for (i, step) in steps.iter().enumerate().rev() {
        #[expect(clippy::cast_possible_truncation, reason = "at most `4 * EXPR_NODES_MAX`")]
        let i = i as u32;
        let mut mark = |found: &mut [([u32; 2], u8)], operand: u32, role: u8| {
            let had = &mut at_mut!(found, operand as usize).1;
            if role & *had & COMPUTED != 0 {
                eager = eager.max(operand as usize + 1);
            }
            *had |= role;
        };
        let logic = matches!(step.op, ExprOp::And | ExprOp::Or | ExprOp::Not);
        if at!(found, i as usize).1 & NARROWED != 0 {
            let read = tested(steps, i).unwrap_or(i);
            if logic {
                mark(found, step.a, NARROWED);
                if step.op != ExprOp::Not {
                    mark(found, step.b, NARROWED);
                }
            } else if at!(steps, read as usize).op != ExprOp::Column {
                // A batch's column is tested as it is.
                mark(found, read, COMPUTED);
            }
        }
        if at!(found, i as usize).1 & COMPUTED != 0 {
            for (first, count) in step.operands() {
                for operand in first..first + count {
                    mark(found, operand, COMPUTED);
                }
            }
        }
    }
    eager
}

/// The step test `step` of `steps` reads, if it's one narrowing makes rather
/// than computes: an `IN`, a `LIKE` or a null test of a step, or a
/// comparison of a step with a constant. A double compared by its key is
/// its column, compared by its keys.
fn tested(steps: &[ExprStep], step: u32) -> Option<u32> {
    let test = at!(steps, step as usize);
    let constant = |i: u32| at!(steps, i as usize).op == ExprOp::Constant;
    let comparison = test.op.comparison().is_some();
    let read = match test.op {
        ExprOp::In | ExprOp::Like | ExprOp::IsNull | ExprOp::IsNotNull | ExprOp::Bounded => test.a,
        _ if comparison && constant(test.b) => test.a,
        _ if comparison && constant(test.a) => test.b,
        _ => return None,
    };
    let operand = at!(steps, read as usize);
    let keyed = operand.op == ExprOp::Key && at!(steps, operand.a as usize).op == ExprOp::Column;
    Some(if comparison && keyed { operand.a } else { read })
}

/// What a filter narrows a batch's selection with.
struct Narrowing<'b, 'c> {
    /// What computing allocates from, and the statement's literals.
    context: &'b mut Context<'c>,
    /// The condition.
    program: &'b ExprProgram,
    /// What each step keeps, and computed for this batch.
    state: &'b mut ComputeState,
    /// The batch's columns.
    columns: &'b [ColumnView],
    /// How many of the steps it has computed for this batch.
    computed: usize,
}

impl Narrowing<'_, '_> {
    /// Narrows `selection` to the rows step `step` is `want` for. A step that
    /// needs a selection takes the first of `scratch`, and its operands work
    /// in the rest.
    fn narrow(
        &mut self,
        scratch: &mut [Selection],
        step: u32,
        want: bool,
        selection: &mut Selection,
    ) -> Result<(), Error> {
        let test = *at!(self.program.steps, step as usize);
        match test.op {
            ExprOp::Not => self.narrow(scratch, test.a, !want, selection)?,
            // True for both, or false for both: each narrows the other's rows.
            ExprOp::And if want => self.both(scratch, test.a, test.b, true, selection)?,
            ExprOp::Or if !want => self.both(scratch, test.a, test.b, false, selection)?,
            // False for either, or true for either: the rows `a` is `want` for,
            // and those `b` is, tested among the rest only if `a` kept most.
            ExprOp::And | ExprOp::Or => {
                let Some((kept, scratch)) = scratch.split_first_mut() else {
                    failed!();
                };
                kept.clone_from(selection);
                self.narrow(scratch, test.a, want, kept)?;
                if kept.len() > selection.len() / 2 {
                    selection.subtract(kept);
                }
                self.narrow(scratch, test.b, want, selection)?;
                selection.union(kept);
            }
            _ => self.leaf(step, want, selection)?,
        }
        Ok(())
    }

    fn both(
        &mut self,
        scratch: &mut [Selection],
        a: u32,
        b: u32,
        want: bool,
        selection: &mut Selection,
    ) -> Result<(), Error> {
        let (mut a, mut b) = (a, b);
        loop {
            self.narrow(scratch, a, want, selection)?;
            // The rest of a chain, such as a filter's conjuncts, in a loop
            // rather than recursing.
            let next = at!(self.program.steps, b as usize);
            match next.op {
                ExprOp::And if want => (a, b) = (next.a, next.b),
                ExprOp::Or if !want => (a, b) = (next.a, next.b),
                _ => return self.narrow(scratch, b, want, selection),
            }
        }
    }

    /// Narrows `selection` to the rows step `step`, which isn't an `AND`,
    /// `OR` or `NOT`, is `want` for: by its test if it's one, else where its
    /// value isn't null or 0, as SQL takes a condition. A step it reads that
    /// isn't a batch's column is computed first, for every row.
    fn leaf(&mut self, step: u32, want: bool, selection: &mut Selection) -> Result<(), Error> {
        let program = self.program;
        let test = at!(self.state.prepared, step as usize).tests;
        let read = test.unwrap_or(step) as usize;
        let operand = at!(program.steps, read);
        let column = if operand.op == ExprOp::Column {
            at!(self.columns, operand.a as usize)
        } else {
            if read >= self.computed {
                let (prepared, registers) = (&mut self.state.prepared, &mut self.state.registers);
                let steps = self.computed..read + 1;
                run(self.context, program, prepared, registers, self.columns, selection, steps)?;
                self.computed = read + 1;
            }
            let Some(register) = at!(self.state.registers, read) else { failed!() };
            register
        };
        if test.is_none() {
            let comparison = if want { Comparison::NotEqual } else { Comparison::Equal };
            filter::compare(column, comparison, 0, selection);
            return Ok(());
        }
        let test = at!(program.steps, step as usize);
        // A bound's publisher is built once a batch is tested by it, not
        // before, so a query that reads no rows builds none.
        if test.op == ExprOp::Bounded && !selection.is_empty() {
            self.context.await_bound(test.b)?;
        }
        let prepared = at_mut!(self.state.prepared, step as usize);
        Ok(self::test(self.context, program, prepared, test, column, want, selection)?)
    }
}

/// Narrows `selection` to the rows of `column` that `step`, a test of
/// `program`, is `want` for: an `IN`, a `LIKE`, a null test, or a comparison
/// with a constant. A dictionary's entries are each tested once, and the
/// rows kept by their entry's; `prepared` keeps them, and the list's set.
pub(crate) fn test(
    context: &Context,
    program: &ExprProgram,
    prepared: &mut Prepared,
    step: &ExprStep,
    column: &ColumnView,
    want: bool,
    selection: &mut Selection,
) -> Result<(), AllocError> {
    let (env, literals) = (context.env(), context.literals());
    let dictionary = || matches!(column.form(), Form::Dictionary(_));
    match step.op {
        ExprOp::IsNull | ExprOp::IsNotNull => {
            let nulls = want == (step.op == ExprOp::IsNull);
            if !dictionary() {
                filter::is_null(column, nulls, selection);
                return Ok(());
            }
            keep_entries(env, prepared, column, nulls, EntryTest::Null, selection)
        }
        ExprOp::Like => {
            let pattern = literal(literals, i64::from(step.b));
            if let Some(needle) = crate::like::contained(pattern) {
                let bytes = column.values().strings().bytes();
                let contains = crate::like::Contains::new(bytes, needle);
                let holds = |cell: &[u8]| contains.within(cell) == want;
                return strings(env, prepared, column, want, &holds, selection);
            }
            let like = crate::like::matcher(pattern);
            let holds = |cell: &[u8]| like(cell, pattern) == want;
            strings(env, prepared, column, want, &holds, selection)
        }
        ExprOp::In if column.data_type() == DataType::String => {
            in_strings(env, literals, program, prepared, step, column, want, selection)
        }
        ExprOp::Bounded => {
            // Only planning makes it, a conjunct of its own.
            check!(want);
            if let Some(bound) = context.bound(step.b)
                && bound.worth_testing(column.bounds())
            {
                bound.keep(column, selection);
            }
            Ok(())
        }
        ExprOp::In => {
            let values = listed(program, prepared.keys.as_ref(), step);
            filter::is_in(column, values, prepared.set.as_ref(), want, selection);
            Ok(())
        }
        _ => {
            let Some(comparison) = step.op.comparison() else { failed!() };
            // A constant on the left is as one on the right the other way.
            let right = at!(program.steps, step.b as usize);
            let (comparison, constant) = if right.op == ExprOp::Constant {
                (comparison, right)
            } else {
                (comparison.flipped(), at!(program.steps, step.a as usize))
            };
            let comparison = if want { comparison } else { comparison.negated() };
            if constant.data_type != DataType::String {
                filter::compare(column, comparison, constant.int_value, selection);
                return Ok(());
            }
            let string = literal(literals, i64::from(constant.a));
            if !dictionary() {
                filter::compare_string(column, comparison, string, selection);
                return Ok(());
            }
            let test = EntryTest::Compare(comparison, string);
            keep_entries(env, prepared, column, want, test, selection)
        }
    }
}

/// Narrows `selection` to the rows `step`, `column IN (...)` of the strings
/// whose ids are its values, is `want` for, as `test` does.
#[expect(clippy::too_many_arguments, reason = "`test`'s, passed on")]
fn in_strings(
    env: &Env,
    literals: Option<&StringPool>,
    program: &ExprProgram,
    prepared: &mut Prepared,
    step: &ExprStep,
    column: &ColumnView,
    want: bool,
    selection: &mut Selection,
) -> Result<(), AllocError> {
    let values = listed(program, None, step);
    let string = move |id: i64| literal(literals, id);
    let scanned = |cell: &[u8]| values.iter().any(|&packed| string(packed) == cell);
    let found = |set: &Set, cell: &[u8]| {
        let equal = |held: &filter::Listed| string(held.value) == cell;
        set.find_by(murmur_hash::bytes(cell), equal).is_some()
    };
    let looked_up;
    let listed: &dyn Fn(&[u8]) -> bool = match &prepared.set {
        Some(set) => {
            looked_up = move |cell: &[u8]| found(set, cell);
            &looked_up
        }
        None => &scanned,
    };
    let holds = |cell: &[u8]| listed(cell) == want;
    if !matches!(column.form(), Form::Dictionary(_)) {
        filter::keep_strings(column, &holds, selection);
        return Ok(());
    }
    let entries = prepared.entries.find(env, column, want, EntryTest::String(&holds))?;
    filter::keep_entries(column, entries, selection);
    Ok(())
}

/// Narrows `selection` to the rows of `column`, a string column, whose string
/// `holds` is true for, as a test wanted `want`.
fn strings(
    env: &Env,
    prepared: &mut Prepared,
    column: &ColumnView,
    want: bool,
    holds: &dyn Fn(&[u8]) -> bool,
    selection: &mut Selection,
) -> Result<(), AllocError> {
    if !matches!(column.form(), Form::Dictionary(_)) {
        filter::keep_strings(column, holds, selection);
        return Ok(());
    }
    keep_entries(env, prepared, column, want, EntryTest::String(holds), selection)
}

/// Narrows `selection` to the rows of `column`, a dictionary, whose entry
/// passes a test, wanted `want`, as `Entries::find` tests it.
fn keep_entries(
    env: &Env,
    prepared: &mut Prepared,
    column: &ColumnView,
    want: bool,
    test: EntryTest<'_>,
    selection: &mut Selection,
) -> Result<(), AllocError> {
    let entries = prepared.entries.find(env, column, want, test)?;
    filter::keep_entries(column, entries, selection);
    Ok(())
}

/// The literal whose id in `literals` is `id`, which must be one.
pub(crate) fn literal(literals: Option<&StringPool>, id: i64) -> &[u8] {
    let Ok(id) = u32::try_from(id) else { failed!() };
    let Some(string) = literals.and_then(|literals| literals.get(Id::raw(id))) else { failed!() };
    string
}

/// The forms a filter of `conjuncts` takes `column` in: dictionaries if it
/// only compares the column with strings, whose entries it tests once each;
/// sequences if only with integers, whose rows it keeps by their numbers; and
/// any form if it only tests it for null, which reads neither.
pub fn tested_forms(exprs: &Exprs, conjuncts: &[Expr], column: ColumnId) -> Forms {
    // `None` before any test but for null, then the kind, if one.
    let mut found = None;
    let mut nulls = false;
    let mut test = |tested| {
        found = Some(match found {
            Some(before) if before != tested => None,
            _ => tested,
        });
    };
    for &conjunct in conjuncts {
        let nodes = exprs.nodes(conjunct);
        let reads = |i: u32| {
            let node = at!(nodes, i as usize);
            node.op == ExprOp::Column && node.a == column
        };
        let constant = |i: u32| {
            let node = at!(nodes, i as usize);
            (node.op == ExprOp::Constant).then_some(node.data_type)
        };
        // A condition that's the column itself tests it as an integer.
        if reads(conjunct.root) {
            test(Some(DataType::Int64));
        }
        for node in nodes {
            for (first, count) in node.operands() {
                for read in (first..first + count).filter(|&read| reads(read)) {
                    test(match node.op {
                        ExprOp::IsNull | ExprOp::IsNotNull => {
                            nulls = true;
                            continue;
                        }
                        ExprOp::And | ExprOp::Or | ExprOp::Not => Some(DataType::Int64),
                        ExprOp::Eq
                        | ExprOp::Ne
                        | ExprOp::Lt
                        | ExprOp::Le
                        | ExprOp::Gt
                        | ExprOp::Ge => constant(if read == node.a { node.b } else { node.a }),
                        ExprOp::Like => Some(DataType::String),
                        ExprOp::In => Some(node.data_type),
                        _ => None,
                    });
                }
            }
        }
    }
    match found {
        None if nulls => Forms::FLAT | Forms::CONSTANT | Forms::DICTIONARY | Forms::SEQUENCE,
        Some(Some(DataType::String)) => Forms::FLAT | Forms::CONSTANT | Forms::DICTIONARY,
        Some(Some(DataType::Int64)) => Forms::FLAT | Forms::CONSTANT | Forms::SEQUENCE,
        _ => Forms::FLAT | Forms::CONSTANT,
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec as StdVec;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::{DataType, Forms};
    use crate::context::Context;
    use crate::expression::ExprBuilder;
    use crate::output_properties::Column;
    use crate::selection::Kept;
    use crate::statement::Statement;

    /// `a` and `b`, with `None` for null.
    const A: [Option<i64>; 6] = [Some(1), None, Some(3), None, Some(5), Some(3)];
    const B: [Option<i64>; 6] = [None, Some(2), None, Some(4), Some(5), Some(1)];

    fn column_of(cells: &[Option<i64>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        ColumnView::from_int64s(context, cells.iter().copied()).unwrap()
    }

    /// A condition's nodes, as a plan holds them, added one at a time: each
    /// call returns where its node is.
    struct Plan(ExprBuilder);

    impl Plan {
        fn new() -> Plan {
            Plan(ExprBuilder::new(Env::current()).unwrap())
        }

        fn push(&mut self, op: ExprOp, data_type: DataType, a: u32, b: u32) -> u32 {
            let node = ExprStep { op, data_type, a, b, c: 0, int_value: 0, double_value: 0.0 };
            self.0.push(node).unwrap()
        }

        fn column(&mut self, column: u32) -> u32 {
            self.push(ExprOp::Column, DataType::Int64, column, 0)
        }

        fn int(&mut self, value: i64) -> u32 {
            ExprBuilder::push(&mut self.0, ExprStep::new(ExprOp::Constant, 0, 0, value)).unwrap()
        }

        fn double(&mut self, value: f64) -> u32 {
            let mut node = ExprStep::new(ExprOp::Constant, 0, 0, 0);
            (node.data_type, node.double_value) = (DataType::Float64, value);
            self.0.push(node).unwrap()
        }

        /// The `c` values from value `b` of the plan's, listed.
        fn listed(&mut self, operand: u32, kind: DataType, start: u32, len: u32) -> u32 {
            let mut node = ExprStep::new(ExprOp::In, operand, start, 0);
            (node.data_type, node.c) = (kind, len);
            self.0.push(node).unwrap()
        }
    }

    /// The rows of each of `batches` a filter of `conjuncts`, each a plan's
    /// nodes, keeps, one filter's state kept between them. Column `i` is
    /// each batch's `i`th, and the plan's `IN` lists are of `values`.
    fn kept_batches(
        conjuncts: &[&Plan],
        values: &[i64],
        statement: Option<&Statement>,
        batches: &[&[ColumnView]],
    ) -> StdVec<StdVec<u16>> {
        let mut exprs = Exprs::new(Env::current()).unwrap();
        let conjuncts: StdVec<Expr> =
            conjuncts.iter().map(|plan| exprs.add(plan.0.nodes()).unwrap()).collect();
        for &value in values {
            exprs.add_value(value).unwrap();
        }
        run(&exprs, &conjuncts, statement, batches)
    }

    /// As `kept_batches`, for `conjuncts` of `exprs`.
    fn run(
        exprs: &Exprs,
        conjuncts: &[Expr],
        statement: Option<&Statement>,
        batches: &[&[ColumnView]],
    ) -> StdVec<StdVec<u16>> {
        let (env, values) = (Env::current(), exprs.values());
        let mut rows = OutputProperties::none(env);
        for (id, column) in (0..).zip(batches[0].iter()) {
            let data_type = column.data_type();
            rows.push_column(Column { id, data_type, nullable: true }).unwrap();
        }
        let mut listed = None;
        if !values.is_empty() {
            let buffer = listed.insert(Buffer::allocate(env, values.len() * 8).unwrap());
            buffer.as_mut_slice::<i64>().copy_from_slice(values);
        }
        let filter = Filter::new(env, exprs, listed.as_ref(), &rows, conjuncts).unwrap();
        let mut context = Context::new(env, statement);
        let mut state = filter.new_state(&mut context).unwrap();
        let mut kept = StdVec::new();
        for columns in batches {
            let mut batch = RowBatch::new();
            batch.reset(columns[0].row_count());
            for column in *columns {
                assert!(batch.push_column(env, column.clone()).is_ok());
            }
            filter.process(&mut context, &mut state, &mut batch).unwrap();
            let selection = batch.selection();
            kept.push(match selection.kept() {
                Kept::Prefix => (0..u16::try_from(selection.len()).unwrap()).collect(),
                Kept::None => StdVec::new(),
                Kept::Select(rows) => rows.to_vec(),
            });
        }
        kept
    }

    /// The rows of `a` and `b` a filter of `conjuncts` keeps.
    fn kept(conjuncts: &[&Plan]) -> StdVec<u16> {
        kept_batches(conjuncts, &[], None, &[&[column_of(&A), column_of(&B)]]).remove(0)
    }

    /// A condition to evaluate both ways: by a filter, and by hand.
    enum Condition {
        Greater(u32, i64),
        IsNull(u32),
        And(&'static Condition, &'static Condition),
        Or(&'static Condition, &'static Condition),
        Not(&'static Condition),
    }

    /// SQL's three-valued logic, row by row: `None` is null.
    fn reference(condition: &Condition, row: usize) -> Option<bool> {
        let cell = |column: u32| if column == 0 { A[row] } else { B[row] };
        match *condition {
            Condition::Greater(column, value) => cell(column).map(|cell| cell > value),
            Condition::IsNull(column) => Some(cell(column).is_none()),
            Condition::And(a, b) => match (reference(a, row), reference(b, row)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Condition::Or(a, b) => match (reference(a, row), reference(b, row)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            Condition::Not(a) => reference(a, row).map(|value| !value),
        }
    }

    /// `condition`'s nodes, added to `plan`, returning its root.
    fn add(plan: &mut Plan, condition: &Condition) -> u32 {
        let int = DataType::Int64;
        match *condition {
            Condition::Greater(column, value) => {
                let (column, value) = (plan.column(column), plan.int(value));
                plan.push(ExprOp::Gt, int, column, value)
            }
            Condition::IsNull(column) => {
                let column = plan.column(column);
                plan.push(ExprOp::IsNull, int, column, 0)
            }
            Condition::And(a, b) | Condition::Or(a, b) => {
                let (a, b) = (add(plan, a), add(plan, b));
                let op =
                    if matches!(condition, Condition::And(..)) { ExprOp::And } else { ExprOp::Or };
                plan.push(op, int, a, b)
            }
            Condition::Not(a) => {
                let a = add(plan, a);
                plan.push(ExprOp::Not, int, a, 0)
            }
        }
    }

    fn plan_of(condition: &Condition) -> Plan {
        let mut plan = Plan::new();
        add(&mut plan, condition);
        plan
    }

    #[test]
    fn keeps_what_sql_does_with_nulls() {
        const A2: Condition = Condition::Greater(0, 2);
        const B2: Condition = Condition::Greater(1, 2);
        const BOTH: Condition = Condition::And(&A2, &B2);
        const EITHER: Condition = Condition::Or(&A2, &B2);
        const NULL_OR_B: Condition = Condition::Or(&Condition::IsNull(0), &B2);
        let conditions: [&Condition; 9] = [
            &A2,
            &Condition::Not(&A2),
            &BOTH,
            &EITHER,
            &Condition::Not(&BOTH),
            &Condition::Not(&EITHER),
            &NULL_OR_B,
            &Condition::Not(&NULL_OR_B),
            &Condition::Not(&Condition::Not(&Condition::And(&EITHER, &Condition::Not(&BOTH)))),
        ];
        // A scratch selection for each `OR` wanted true, or `AND` wanted
        // false, nested in another: an `AND` wanted true narrows in place.
        let depth = |condition: &Condition| {
            let env = Env::current();
            let mut exprs = Exprs::new(env).unwrap();
            let conjunct = exprs.add(plan_of(condition).0.nodes()).unwrap();
            let mut rows = OutputProperties::none(env);
            for id in 0..2 {
                let int = DataType::Int64;
                rows.push_column(Column { id, data_type: int, nullable: true }).unwrap();
            }
            let filter = Filter::new(env, &exprs, None, &rows, &[conjunct]).unwrap();
            let mut context = Context::new(env, None);
            filter.new_state(&mut context).unwrap();
            context.take_selections().map_or(0, |selections| selections.len())
        };
        assert_eq!([&A2, &BOTH, &EITHER, conditions[4], conditions[8]].map(depth), [0, 0, 1, 1, 1]);
        for condition in conditions {
            let expected: StdVec<u16> =
                (0..6).filter(|&row| reference(condition, row.into()) == Some(true)).collect();
            assert_eq!(kept(&[&plan_of(condition)]), expected);
        }
        // Conjuncts, each true.
        let (a2, null_or_b) = (plan_of(&A2), plan_of(&NULL_OR_B));
        assert_eq!(kept(&[&a2, &null_or_b]), [4]);
    }

    #[test]
    fn tests_what_a_filter_gives_a_column() {
        use crate::plan::{FilterOp, Given, Op};
        const A2: Condition = Condition::Greater(0, 2);
        const A4_OR_NULL: Condition =
            Condition::Or(&Condition::Greater(0, 4), &Condition::IsNull(0));
        const EITHER: Condition = Condition::Or(&A2, &Condition::Greater(1, 2));
        // `(a > 2 AND b IS NULL) AND (a > 4 OR a IS NULL)
        // AND (a > 2 OR b > 2)`.
        const ALL: Condition = Condition::And(
            &Condition::And(&Condition::And(&A2, &Condition::IsNull(1)), &A4_OR_NULL),
            &EITHER,
        );
        let env = Env::current();
        let mut exprs = Exprs::new(env).unwrap();
        let mut given = |condition: &Condition, column| {
            let condition = exprs.add(plan_of(condition).0.nodes()).unwrap();
            let mut filter = FilterOp::new(env, &exprs, condition).unwrap();
            let given = filter.give_condition(&exprs, env, column).unwrap();
            let Given::Passed(condition) = given else {
                panic!("a filter passes on its child's rows")
            };
            let batch: &[ColumnView] = &[column_of(&A), column_of(&B)];
            condition.map(|condition| run(&exprs, &condition, None, &[batch]).remove(0))
        };
        assert_eq!(given(&ALL, 0), Some(kept(&[&plan_of(&Condition::And(&A2, &A4_OR_NULL))])));
        // None reads only a column it doesn't read.
        assert_eq!(given(&ALL, 2), None);
        // One conjunct on the column is all of it.
        assert_eq!(given(&A4_OR_NULL, 0), Some(kept(&[&plan_of(&A4_OR_NULL)])));
    }

    /// Found by review: a computed step two tests read is computed for every
    /// row the filter's given, so the second never reads a value that
    /// wrapped. Here `m = b * 2^62` is first computed for the rows
    /// where `a = 3`, which don't overflow, then read where `b` is 2, where
    /// `m` wraps to the least integer.
    #[test]
    #[should_panic(expected = "Overflow")]
    fn never_reads_a_computed_value_that_wrapped() {
        let int = DataType::Int64;
        let mut plan = Plan::new();
        let (a, b, big) = (plan.column(0), plan.column(1), plan.int(1 << 62));
        let m = plan.push(ExprOp::Mul, int, b, big);
        let three = plan.int(3);
        let is_three = plan.push(ExprOp::Eq, int, a, three);
        let five = plan.int(5);
        let above = plan.push(ExprOp::Gt, int, m, five);
        let both = plan.push(ExprOp::And, int, is_three, above);
        let zero = plan.int(0);
        let below = plan.push(ExprOp::Lt, int, m, zero);
        plan.push(ExprOp::Or, int, both, below);
        kept(&[&plan]);
    }

    #[test]
    fn computes_what_it_cannot_test() {
        let int = DataType::Int64;
        // `a + b > 5`, `(a + b) IS NULL`, `b < a`, `a` and `NOT a - 3`.
        let mut sum = Plan::new();
        let (a, b) = (sum.column(0), sum.column(1));
        let added = sum.push(ExprOp::Add, int, a, b);
        let mut null = Plan::new();
        let (a, b) = (null.column(0), null.column(1));
        let added_null = null.push(ExprOp::Add, int, a, b);
        null.push(ExprOp::IsNull, int, added_null, 0);
        let five = sum.int(5);
        sum.push(ExprOp::Gt, int, added, five);
        let mut less = Plan::new();
        let (a, b) = (less.column(0), less.column(1));
        less.push(ExprOp::Lt, int, b, a);
        let mut bare = Plan::new();
        bare.column(0);
        let mut not = Plan::new();
        let (a, three) = (not.column(0), not.int(3));
        let minus = not.push(ExprOp::Sub, int, a, three);
        not.push(ExprOp::Not, int, minus, 0);
        assert_eq!(kept(&[&sum]), [4]);
        assert_eq!(kept(&[&null]), [0, 1, 2, 3]);
        assert_eq!(kept(&[&less]), [5]);
        assert_eq!(kept(&[&bare]), [0, 2, 4, 5]);
        assert_eq!(kept(&[&not]), [2, 5]);
        // A test, then what it computes for the rows left.
        assert_eq!(kept(&[&plan_of(&Condition::Greater(1, 1)), &null]), [1, 3]);
    }

    /// Doubles are compared by their keys: below zero, -0 equal to 0, and NaN
    /// above every number.
    #[test]
    fn compares_doubles_by_their_keys() {
        let env = Env::current();
        let cells = [-3.0, -1.5, -0.0, 0.5, f64::NAN, f64::INFINITY];
        let mut values = Buffer::allocate(env, 48).unwrap();
        values.as_mut_slice::<f64>().copy_from_slice(&cells);
        let double = DataType::Float64;
        let doubles = ColumnView::new(&mut Context::new(env, None), double, values, None).unwrap();
        let kept = |op: ExprOp, constant: &dyn Fn(&mut Plan) -> u32, left: bool| {
            let mut plan = Plan::new();
            let (d, constant) = (plan.column(0), constant(&mut plan));
            let (a, b) = if left { (constant, d) } else { (d, constant) };
            plan.push(op, DataType::Int64, a, b);
            kept_batches(&[&plan], &[], None, &[core::slice::from_ref(&doubles)]).remove(0)
        };
        assert_eq!(kept(ExprOp::Gt, &|plan| plan.double(-2.0), false), [1, 2, 3, 4, 5]);
        assert_eq!(kept(ExprOp::Lt, &|plan| plan.int(0), false), [0, 1]);
        assert_eq!(kept(ExprOp::Eq, &|plan| plan.int(0), false), [2]);
        assert_eq!(kept(ExprOp::Lt, &|plan| plan.double(-1.5), true), [2, 3, 4, 5]);
        assert_eq!(kept(ExprOp::Ge, &|plan| plan.double(f64::INFINITY), false), [4, 5]);
        // A double's `IN` list, of integers taken as doubles.
        let mut listed = Plan::new();
        let d = listed.column(0);
        listed.listed(d, DataType::Int64, 0, 2);
        let kept = kept_batches(&[&listed], &[-3, 0], None, &[core::slice::from_ref(&doubles)]);
        assert_eq!(kept, [[0, 2]]);
    }

    #[test]
    fn keeps_rows_in_a_list() {
        // `a IN (3, 5)`, `b IN (2)`, and either.
        let values: StdVec<i64> = [3, 5, 2, 7, 9, 11].into_iter().chain(100..120).collect();
        let int = DataType::Int64;
        let kept = |first: (u32, u32, u32), second: Option<(u32, u32, u32)>, not: bool| {
            let mut plan = Plan::new();
            let mut add = |(column, start, len): (u32, u32, u32)| {
                let column = plan.column(column);
                plan.listed(column, int, start, len)
            };
            let first = add(first);
            let second = second.map(add);
            let root = match second {
                Some(second) => plan.push(ExprOp::Or, int, first, second),
                None => first,
            };
            if not {
                plan.push(ExprOp::Not, int, root, 0);
            }
            let batch: &[ColumnView] = &[column_of(&A), column_of(&B)];
            kept_batches(&[&plan], &values, None, &[batch]).remove(0)
        };
        assert_eq!(kept((0, 0, 2), None, false), [2, 4, 5]);
        // A list of more than four values.
        assert_eq!(kept((0, 0, 6), None, true), [0]);
        // One of more than `IN_SCAN_MAX` values, looked up in a set.
        assert_eq!(kept((0, 0, 26), None, false), [2, 4, 5]);
        assert_eq!(kept((0, 0, 26), None, true), [0]);
        // A null is in no list, and not out of one either.
        assert_eq!(kept((0, 0, 2), None, true), [0]);
        assert_eq!(kept((0, 0, 2), Some((1, 2, 1)), false), [1, 2, 4, 5]);
    }

    /// `values` as a string column, `None` null.
    fn strings(values: &[Option<&str>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        let value = |i: usize| values[i].map(str::as_bytes);
        ColumnView::from_strings(context, values.len(), value).unwrap()
    }

    /// `values` with `indices` into them, as a dictionary column.
    fn indexed(values: &ColumnView, indices: &[u32]) -> ColumnView {
        let env = Env::current();
        let mut buffer = Buffer::allocate(env, indices.len() * 4).unwrap();
        buffer.as_mut_slice::<u32>().copy_from_slice(indices);
        ColumnView::dictionary(&mut Context::new(env, None), values, buffer).unwrap()
    }

    /// `x <op> 'b'`, or `NOT` that, of column 0, `b` being literal `b`.
    fn compare_b(op: ExprOp, b: Id, not: bool) -> Plan {
        let mut plan = Plan::new();
        let x = plan.column(0);
        let string = plan.push(ExprOp::Constant, DataType::String, b.raw_id(), 0);
        let compared = plan.push(op, DataType::Int64, x, string);
        if not {
            plan.push(ExprOp::Not, DataType::Int64, compared, 0);
        }
        plan
    }

    #[test]
    fn filters_string_dictionaries_as_their_strings() {
        let env = Env::current();
        let mut statement = Statement::default();
        let mut literal = |string: &[u8]| statement.add_literal(env, string).unwrap();
        let (b, underscore) = (literal(b"b"), literal(b"_"));
        // `'b'` and `'c'` then 20 strings of two bytes, and `'b'` again.
        let listed: StdVec<i64> = [b"b".to_vec(), b"c".to_vec()]
            .into_iter()
            .chain((0..20).map(|i| [b'x', i].to_vec()))
            .chain([b"b".to_vec()])
            .map(|string| i64::from(literal(&string).raw_id()))
            .collect();
        // Entries out of order, one null, used in any order.
        let entries = strings(&[Some("c"), None, Some("a"), Some("b"), Some("")]);
        // Three groups of eight rows, and three after them.
        let indices = [[3, 1, 0, 2, 4, 3, 0, 1].as_slice(); 3].concat();
        let indices = [indices.as_slice(), &[2, 3, 0]].concat();
        let dictionary = indexed(&entries, &indices);
        let mut flat = dictionary.clone();
        flat.make_in(&mut Context::new(env, None), Forms::FLAT).unwrap();
        let both = |plan: &Plan| {
            let batches: [&[ColumnView]; 2] =
                [core::slice::from_ref(&flat), core::slice::from_ref(&dictionary)];
            let mut kept = kept_batches(&[plan], &listed, Some(&statement), &batches);
            assert_eq!(kept[0], kept[1]);
            kept.remove(0)
        };
        for op in [ExprOp::Eq, ExprOp::Ne, ExprOp::Lt, ExprOp::Le, ExprOp::Gt, ExprOp::Ge] {
            for not in [false, true] {
                both(&compare_b(op, b, not));
            }
        }
        let rows_of = |kept: &[u32]| -> StdVec<u16> {
            (0..).zip(&indices).filter(|(_, e)| kept.contains(e)).map(|(row, _)| row).collect()
        };
        let int = DataType::Int64;
        let test = |op: ExprOp, b: u32, c: u32, not: bool| {
            let mut plan = Plan::new();
            let x = plan.column(0);
            let mut node = ExprStep::new(op, x, b, 0);
            (node.data_type, node.c) = (DataType::String, c);
            let tested = plan.0.push(node).unwrap();
            if not {
                plan.push(ExprOp::Not, int, tested, 0);
            }
            both(&plan)
        };
        // `x LIKE '_'` keeps entries 0, 2 and 3, and `NOT x LIKE '_'` entry 4:
        // neither keeps the null, entry 1.
        assert_eq!(test(ExprOp::Like, underscore.raw_id(), 0, false), rows_of(&[0, 2, 3]));
        assert_eq!(test(ExprOp::Like, underscore.raw_id(), 0, true), rows_of(&[4]));
        // `x IS NULL` keeps entry 1, and `x IS NOT NULL` the others.
        assert_eq!(test(ExprOp::IsNull, 0, 0, false), rows_of(&[1]));
        assert_eq!(test(ExprOp::IsNotNull, 0, 0, false), rows_of(&[0, 2, 3, 4]));
        // `x IN ('b', 'c')` keeps entries 0 and 3, and `NOT` that entries 2 and
        // 4, whether the list is scanned, or long enough for a set.
        for len in [2, 23] {
            assert_eq!(test(ExprOp::In, 0, len, false), rows_of(&[0, 3]));
            assert_eq!(test(ExprOp::In, 0, len, true), rows_of(&[2, 4]));
        }
    }

    #[test]
    fn keeps_a_dictionarys_entries_while_batches_share_it() {
        let env = Env::current();
        let mut statement = Statement::default();
        let b = statement.add_literal(env, b"b").unwrap();
        let values = strings(&[Some("a"), Some("c"), None, Some("d")]);
        let first = indexed(&values, &[0, 1, 2, 3]);
        let second = indexed(&values, &[3, 3, 0, 1]);
        // Another chunk's batch: its dictionary is its own.
        let other = indexed(&strings(&[Some("z"), Some("b")]), &[1, 0, 0, 1]);
        assert!(first.shares_values(&second) && !first.shares_values(&other));
        let batches = [&first, &second, &other, &first].map(core::slice::from_ref);
        let plan = compare_b(ExprOp::Gt, b, false);
        let kept = kept_batches(&[&plan], &[], Some(&statement), &batches);
        assert_eq!(kept, [&[1, 3][..], &[0, 1, 3], &[1, 2], &[1, 3]]);
        // When no entry or every entry matches, rows needn't be read.
        let all = indexed(&strings(&[Some("a"), Some("c")]), &[1, 0, 1]);
        let kept = |op| {
            kept_batches(
                &[&compare_b(op, b, false)],
                &[],
                Some(&statement),
                &[core::slice::from_ref(&all)],
            )
        };
        assert_eq!(kept(ExprOp::Eq), [[0_u16; 0]]);
        assert_eq!(kept(ExprOp::Ne), [[0, 1, 2]]);
    }

    #[test]
    fn takes_dictionaries_only_of_columns_it_compares_with_strings() {
        let env = Env::current();
        let step = |op, data_type, a, b| ExprStep {
            op,
            data_type,
            a,
            b,
            c: 0,
            int_value: 1,
            double_value: 0.0,
        };
        let (int, string) = (DataType::Int64, DataType::String);
        // `s = 'b' AND n = 1 AND (t = 'b' AND t IS NULL)`, of columns 0 to 2.
        let nodes = [
            step(ExprOp::Column, int, 0, 0),
            step(ExprOp::Constant, string, 0, 0),
            step(ExprOp::Eq, int, 0, 1),
            step(ExprOp::Column, int, 1, 0),
            step(ExprOp::Constant, int, 0, 0),
            step(ExprOp::Eq, int, 3, 4),
            step(ExprOp::Column, int, 2, 0),
            step(ExprOp::Constant, string, 0, 0),
            step(ExprOp::Eq, int, 6, 7),
            step(ExprOp::Column, int, 2, 0),
            step(ExprOp::IsNull, int, 9, 0),
            step(ExprOp::And, int, 8, 10),
            step(ExprOp::And, int, 2, 5),
            step(ExprOp::And, int, 12, 11),
        ];
        let mut exprs = Exprs::new(env).unwrap();
        let expr = exprs.add(&nodes).unwrap();
        // A string column, an integer one, one also tested for nulls, which
        // doesn't count, and one it doesn't read.
        let forms: StdVec<_> = (0..4).map(|column| tested_forms(&exprs, &[expr], column)).collect();
        let (strings, ints) = (Forms::DICTIONARY | Forms::CONSTANT, Forms::SEQUENCE);
        assert!(forms.iter().map(|&forms| forms.contains(strings)).eq([true, false, true, false]));
        assert!(forms.iter().map(|&forms| forms.contains(ints)).eq([false, true, false, false]));
    }
}
