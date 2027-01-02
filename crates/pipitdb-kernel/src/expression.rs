//! Expressions over a row's columns, as Perfetto's: `Expr`, as a plan holds
//! one; `ComputeOp`, the op that adds columns computed by them; and
//! `Compute`, the transform that runs it.

use crate::containers::{BitSlice, SmallVec, SpillVec};
use core::ops::BitOr;

use crate::algorithms::murmur_hash;
use crate::algorithms::ordered::float_key;
use crate::allocator::AllocError;
use crate::buffer::{Buffer, Primitive, Unwritten};
use crate::column::{ColumnView, DataType, Form, Forms, Validity};
use crate::containers::FlatHashMap;
use crate::context::{Context, EvalContext};
use crate::env::Env;
use crate::error::{Error, TypeError};
use crate::estimate::Estimate;
use crate::filter::{Comparison, Entries, IN_SCAN_MAX, Listed};
use crate::lower::{LowerError, Lowering};
use crate::optimize::{Needed, Pruned};
use crate::output_properties::{Column, DeriveContext, OutputProperties};
use crate::plan::{ColumnId, Op, PlanNode, Scope};
use crate::predicate::{Set, literal};
use crate::row_batch::{BATCH_ROWS_MAX, RowBatch};
use crate::selection::Selection;
use crate::step::{DynSource, DynTransform, Step, Transform, Values};
use crate::string_pool::Id;

/// What a step of an `ExprProgram` computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExprOp {
    /// Reads batch column `a`.
    Column,
    /// A constant: `int_value` or `double_value` by type, or for a string,
    /// the string whose id in the statement's literals is `a`.
    Constant,
    /// A null of its type.
    Null,
    /// A bound scalar: reads parameter slot `a` from the run's `Context`.
    Bound,
    /// Int64 to Float64.
    ToDouble,
    /// Float64 to the Int64 `float_key` gives it, which doubles are
    /// compared and tested by.
    Key,
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`.
    Div,
    /// `a % b`. Of Int64s only.
    Mod,
    /// `a = b`, of one type, as an Int64 0 or 1: null if either is null, as
    /// are the other comparisons.
    Eq,
    /// `a != b`.
    Ne,
    /// `a < b`. Strings are ordered by their bytes.
    Lt,
    /// `a <= b`.
    Le,
    /// `a > b`.
    Gt,
    /// `a >= b`.
    Ge,
    /// Whether the string `a` matches the `LIKE` pattern whose id in the
    /// statement's literals is `b`, as 0 or 1: null if `a` is.
    Like,
    /// Whether `a` is null, as 0 or 1, never null.
    IsNull,
    /// Whether `a` isn't null, as 0 or 1, never null.
    IsNotNull,
    /// Whether `a` is one of the `c` values from value `b` of the
    /// expression's values, as 0 or 1: null if `a` is. They're integers,
    /// the keys `float_key` gives doubles, or for a string `a`, ids of
    /// strings in the statement's literals; in an `Expr`, its type says
    /// which. In a program, a double `a` is its `Key`, and `int_value` is 1
    /// if integers are listed, to be taken as doubles' keys.
    In,
    /// `a AND b`, of integers true where they aren't 0, as 0 or 1: null
    /// only where it's unknown, as SQL's is: `NULL AND 0` is 0.
    And,
    /// `a OR b`: `NULL OR 1` is 1.
    Or,
    /// `NOT a`.
    Not,
    /// A branch of the `Case` after it: its condition `a`, or `PRESENT` to
    /// take the rows where its value isn't null, as `coalesce`'s do, and its
    /// value `b`. Computes nothing itself.
    When,
    /// For each row, the value of the first of the `b` `When`s from step `a`
    /// whose condition isn't null or zero, else `c`.
    Case,
    /// An argument of the `Call` after it: its value `a`, of the type the
    /// function takes. Computes nothing itself.
    Argument,
    /// The statement's function `c`, called with the `b` `Argument`s from
    /// step `a`.
    Call,
    /// Whether `a`, a number, is within the `Bound` a step publishes in the
    /// run's `Context`, in slot `b`, as 0 or 1: 1 until one is published.
    /// Only a filter tests it.
    Bounded,
    /// Converts `a` to the `CastTarget` encoded in `b`.
    #[cfg(feature = "cast")]
    Cast,
}

impl ExprOp {
    /// The comparison it makes, if it's one.
    pub fn comparison(self) -> Option<Comparison> {
        Some(match self {
            ExprOp::Eq => Comparison::Equal,
            ExprOp::Ne => Comparison::NotEqual,
            ExprOp::Lt => Comparison::Less,
            ExprOp::Le => Comparison::LessEqual,
            ExprOp::Gt => Comparison::Greater,
            ExprOp::Ge => Comparison::GreaterEqual,
            _ => return None,
        })
    }
}

impl From<Comparison> for ExprOp {
    fn from(comparison: Comparison) -> ExprOp {
        match comparison {
            Comparison::Equal => ExprOp::Eq,
            Comparison::NotEqual => ExprOp::Ne,
            Comparison::Less => ExprOp::Lt,
            Comparison::LessEqual => ExprOp::Le,
            Comparison::Greater => ExprOp::Gt,
            Comparison::GreaterEqual => ExprOp::Ge,
        }
    }
}

/// A `When`'s condition for the rows where its value isn't null.
pub const PRESENT: u32 = u32::MAX;

/// One step of an `ExprProgram`. Step `i` computes register `i` from the
/// batch or from earlier registers.
#[derive(Clone, Copy)]
pub struct ExprStep {
    /// What it computes.
    pub op: ExprOp,
    /// The type of the value it computes.
    pub data_type: DataType,
    /// The first register it reads, or for `Column` the batch column.
    pub a: u32,
    /// The second register it reads.
    pub b: u32,
    /// The third register it reads, for `Case`, or a `Call`'s function.
    pub c: u32,
    /// A `Constant`'s value, if it's an Int64.
    pub int_value: i64,
    /// A `Constant`'s value, if it's a Float64.
    pub double_value: f64,
}

/// A typed expression, flattened so that each step reads only steps before
/// it. The last step is the result.
///
/// Every step is typed when the plan is built, so evaluating one dispatches
/// on its op and type once per batch, then runs one loop over every row of
/// the batch. Steps of one string column that comes as a dictionary run once
/// for each of its entries instead. A row the batch no longer keeps costs no more to compute than
/// to skip, and computing it keeps the loop free of branches. Only the rows
/// kept count for failures.
///
/// Any null operand gives null. Division or remainder by zero gives null, as
/// in SQLite. An integer overflow, which SQLite would answer with a double,
/// fails the run, at a row the batch keeps. Which steps run for which rows
/// is unspecified, so one in a branch of a `Case` may fail for a row that
/// doesn't take it.
pub struct ExprProgram {
    /// Its steps, each reading only steps before it.
    pub steps: SmallVec<ExprStep>,
    /// Its `In` lists' values, if it has any.
    pub values: Option<Buffer>,
}

/// Adds one column to each batch for each program. Programs read only the
/// columns the batch came with, which mustn't be lazy, and the batch must
/// have room for a column more for each.
pub struct Compute {
    pub programs: SmallVec<ExprProgram>,
}

/// What a run of a `Compute`, or of a `Filter`, keeps between batches.
pub struct ComputeState {
    /// By program, then step, what's made for the step once per run, all
    /// in one list.
    pub(crate) prepared: SmallVec<Prepared>,
    /// By step, what each computed for the program last run.
    pub(crate) registers: SmallVec<Option<ColumnView>>,
    /// How many of a filter's steps it computes for every row before
    /// narrowing: up to the last that two tests read, so neither reads a
    /// value computed for rows it wasn't checked at.
    pub(crate) eager: usize,
}

/// What a run makes for a step once, rather than for each batch.
#[derive(Default)]
pub(crate) struct Prepared {
    /// Whether the run computes it, rather than a filter testing it.
    pub(crate) computes: bool,
    /// The step a filter's test of it reads, if a filter tests it.
    pub(crate) tests: Option<u32>,
    /// A computed constant step's value at every row a batch can have.
    constant: Option<ColumnView>,
    /// An `In` step's integers, as the keys of the doubles they equal, if
    /// it tests a double.
    pub(crate) keys: Option<Buffer>,
    /// An `In` step's values, if more than `IN_SCAN_MAX`, in a set.
    pub(crate) set: Option<Set>,
    /// The entries of a dictionary its test found.
    pub(crate) entries: Entries,
    /// The one column it reads, a string's, if it reads no other.
    source: Option<u32>,
    /// What it's for, in computing what reads that column alone.
    role: Role,
    /// What reads it, of `SAME` and `OTHER`.
    readers: u8,
    /// A root's values by entry of the dictionary its source last was.
    by_entry: Option<ByEntry>,
}

/// A computed step's part in what's computed of one string column.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Role {
    #[default]
    None,
    /// It reads no column at all.
    Fixed,
    /// Only steps of its source read it.
    Inner,
    /// As `Inner`, and they're all known by entry, so nothing reads it.
    Skipped,
    /// It's computed of its source alone, and what reads it, if anything, reads
    /// something else too.
    Root,
}

/// A step of the same source reads it.
const SAME: u8 = 1;
/// Any other step reads it.
const OTHER: u8 = 2;

/// A step's values by entry of a dictionary.
struct ByEntry {
    dictionary: ColumnView,
    /// How many rows of the dictionary have been kept so far.
    rows: u64,
    values: EntryValues,
}

enum EntryValues {
    /// Not worth computing until there are as many rows as entries.
    Waiting,
    Known(ColumnView),
    /// An entry fails, though maybe no row kept has it.
    Fail,
}

/// Finds which of `steps` are computed from one string column alone, so can be
/// computed once for each entry when the column is a dictionary.
pub(crate) fn find_sources(steps: &[ExprStep], prepared: &mut [Prepared]) {
    for (i, step) in steps.iter().enumerate() {
        let (mut source, mut one) = match step.op {
            ExprOp::Column => (Some(step.a), step.data_type == DataType::String),
            op => (None, op != ExprOp::Bounded),
        };
        for operand in step.operands().into_iter().flat_map(|(first, n)| first..first + n) {
            let read = at!(prepared, operand as usize);
            if read.role != Role::Fixed {
                one &= read.source.is_some() && (source.is_none() || source == read.source);
                source = read.source;
            }
        }
        let own = at_mut!(prepared, i);
        own.role = if one && source.is_none() { Role::Fixed } else { Role::None };
        own.source = source.filter(|_| one);
    }
    for (i, step) in steps.iter().enumerate().rev() {
        let own = at_mut!(prepared, i);
        let (source, computes, readers) = (own.source, own.computes, own.readers);
        // A part of a call or a choice has no value: the whole reads what it
        // does.
        let part = matches!(step.op, ExprOp::When | ExprOp::Argument);
        if source.is_some() && readers == SAME {
            own.role = Role::Inner;
        } else if source.is_some() && computes && !part && step.op != ExprOp::Column {
            own.role = Role::Root;
        }
        for operand in step.operands().into_iter().flat_map(|(first, n)| first..first + n) {
            let read = at_mut!(prepared, operand as usize);
            let same = computes && source.is_some() && source == read.source;
            read.readers |= match (same, part) {
                (true, true) => readers,
                (true, false) => SAME,
                (false, _) => OTHER,
            };
        }
    }
}

/// Computes each root whose source is a dictionary for each of its entries,
/// once as many rows as it has entries have been kept.
#[inline(never)]
fn compute_entries(
    context: &mut Context,
    program: &ExprProgram,
    prepared: &mut [Prepared],
    registers: &mut [Option<ColumnView>],
    columns: &[ColumnView],
    selection: &Selection,
) -> Result<(), Error> {
    let mut changed = false;
    for i in 0..program.steps.len() {
        let Prepared { role: Role::Root, source: Some(source), by_entry, .. } =
            at_mut!(prepared, i)
        else {
            continue;
        };
        let column = at!(columns, *source as usize);
        if !matches!(column.form(), Form::Dictionary(_)) {
            changed |= by_entry.take().is_some();
            continue;
        }
        if !by_entry.as_ref().is_some_and(|known| known.dictionary.shares_values(column)) {
            let (dictionary, values) = (column.clone(), EntryValues::Waiting);
            *by_entry = Some(ByEntry { dictionary, rows: 0, values });
            changed = true;
        }
        let Some(known) = by_entry else { failed!() };
        known.rows += u64::from(selection.len());
        let waiting = matches!(known.values, EntryValues::Waiting);
        if !waiting || known.rows < u64::from(column.values().len()) {
            continue;
        }
        let values = match entry_values(context, program, prepared, registers, column, i) {
            Ok(values) => EntryValues::Known(values),
            Err(Error::OutOfMemory) => return Err(Error::OutOfMemory),
            Err(_) => EntryValues::Fail,
        };
        let Some(known) = &mut at_mut!(prepared, i).by_entry else { failed!() };
        known.values = values;
        changed = true;
    }
    if changed {
        for i in 0..program.steps.len() {
            let Prepared { role: Role::Inner | Role::Skipped, source, .. } = *at!(prepared, i)
            else {
                continue;
            };
            let known = |root: &Prepared| {
                matches!(root.by_entry, Some(ByEntry { values: EntryValues::Known(_), .. }))
            };
            let of_source = |other: &&Prepared| other.role == Role::Root && other.source == source;
            let skipped = prepared.iter().filter(of_source).all(known);
            at_mut!(prepared, i).role = if skipped { Role::Skipped } else { Role::Inner };
        }
    }
    Ok(())
}

/// Root `root`'s value for each entry of `column`, its source, a dictionary.
fn entry_values(
    context: &mut Context,
    program: &ExprProgram,
    prepared: &mut [Prepared],
    registers: &mut [Option<ColumnView>],
    column: &ColumnView,
    root: usize,
) -> Result<ColumnView, Error> {
    let count = column.values().len();
    let source = at!(prepared, root).source;
    let mut parts = SmallVec::new(context.env(), ENTRY_PARTS_MAX)?;
    for from in (0..count).step_by(BATCH_ROWS_MAX as usize) {
        let to = count.min(from + BATCH_ROWS_MAX);
        let entries = column.entries(context.eval(), from..to)?;
        let all = Selection::all(to - from);
        for i in 0..=root {
            let step = at!(prepared, i);
            if step.computes && (step.role == Role::Fixed || step.source == source) {
                run_step(context, program, prepared, registers, &|_| &entries, &all, i)?;
            }
        }
        let Some(part) = at_mut!(registers, root).take() else { failed!() };
        parts.push(part)?;
    }
    match parts.pop() {
        Some(part) if parts.is_empty() => Ok(part),
        Some(part) => {
            parts.push(part)?;
            joined(context, &parts, count)
        }
        None => failed!(),
    }
}

/// How many batches of entries a dictionary can have.
const ENTRY_PARTS_MAX: usize = 1 << 21;

/// `parts`, each of a batch's rows but the last, one after another.
fn joined(context: &mut Context, parts: &[ColumnView], count: u32) -> Result<ColumnView, Error> {
    let data_type = at!(parts, 0).data_type();
    let mut validity = context.bytes::<u8>(BitSlice::<u8>::words_for(count as usize))?;
    validity.fill(0);
    for (first, part) in (0..).step_by(BATCH_ROWS_MAX as usize).zip(parts) {
        for row in 0..part.row_count() {
            let valid = !part.is_null(row);
            BitSlice::of_mut(validity.written_mut()).set_if(first + row as usize, valid);
        }
    }
    let validity = Some(validity.finish());
    if data_type == DataType::String {
        // A null's is a string too, if one never read.
        let string = |i: usize| {
            let part = at!(parts, i / BATCH_ROWS_MAX as usize);
            part.string_values().get(i % BATCH_ROWS_MAX as usize)
        };
        let built = crate::column::string_buffers(context.eval(), count as usize, &string)?;
        return Ok(ColumnView::built_strings(context.eval(), built, validity)?);
    }
    let mut words = context.bytes::<i64>(count as usize)?;
    for part in parts {
        words.extend_from_slice(part.values().words());
    }
    Ok(ColumnView::new(context.eval(), data_type, words.finish(), validity)?)
}

impl Compute {
    /// Builds a `Compute` transform from pre-typed `programs`.
    pub(crate) fn from_programs(programs: SmallVec<ExprProgram>) -> Compute {
        Compute { programs }
    }

    /// Returns the starting step offset into `ComputeState::prepared` for each
    /// program in `self.programs`.
    pub(crate) fn program_offsets(&self, env: &Env) -> Result<SmallVec<usize>, AllocError> {
        let mut offsets = SmallVec::fixed(env, self.programs.len())?;
        let mut start = 0;
        for program in self.programs.iter() {
            offsets.push(start)?;
            start += program.steps.len();
        }
        Ok(offsets)
    }

    /// Evaluates program `index` (whose prepared steps start at `start`) with
    /// no input columns over `selection`, returning its output column.
    pub(crate) fn eval_at(
        &self,
        context: &mut Context,
        state: &mut ComputeState,
        index: usize,
        start: usize,
        selection: &Selection,
    ) -> Result<ColumnView, Error> {
        let program = at!(self.programs, index);
        let len = program.steps.len();
        let prepared = at_mut!(state.prepared, start..start + len);
        let registers = &mut state.registers;
        run(context, program, prepared, registers, &[], selection, 0..len)?;
        let Some(Some(result)) = registers.get_mut(len.wrapping_sub(1)).map(Option::take) else {
            failed!()
        };
        Ok(result)
    }
}

impl Transform for Compute {
    const NAME: &'static str = "Compute";
    type State = ComputeState;

    fn new_state(&self, context: &mut Context) -> Result<ComputeState, Error> {
        let env = context.env();
        let (mut steps, mut steps_max) = (0, 0);
        for program in self.programs.iter() {
            steps += program.steps.len();
            steps_max = steps_max.max(program.steps.len());
        }
        let mut prepared = SmallVec::fixed(env, steps)?;
        for program in self.programs.iter() {
            for step in program.steps.iter() {
                prepared.push(prepare(context, program, step, true)?)?;
            }
        }
        let mut start = 0;
        for program in self.programs.iter() {
            let len = program.steps.len();
            find_sources(&program.steps, at_mut!(prepared, start..start + len));
            start += len;
        }
        let registers = SmallVec::fixed_from(env, (0..steps_max).map(|_| None))?;
        Ok(ComputeState { prepared, registers, eager: 0 })
    }

    fn process(
        &self,
        context: &mut Context,
        state: &mut ComputeState,
        batch: &mut RowBatch,
    ) -> Result<(), Error> {
        let mut start = 0;
        for program in self.programs.iter() {
            let len = program.steps.len();
            let prepared = at_mut!(state.prepared, start..start + len);
            let (columns, selection) = batch.columns_and_selection();
            let registers = &mut state.registers;
            run(context, program, prepared, registers, columns, selection, 0..len)?;
            let Some(Some(result)) = registers.get_mut(len.wrapping_sub(1)).map(Option::take)
            else {
                failed!()
            };
            start += len;
            batch.push_column(context.env(), result)?;
        }
        Ok(())
    }
}

/// What a run makes for `step`, one of `program`'s, once: its constant if
/// it `computes` it, and its `In` list's set and keys.
pub(crate) fn prepare(
    context: &mut Context,
    program: &ExprProgram,
    step: &ExprStep,
    computes: bool,
) -> Result<Prepared, AllocError> {
    let constant = if computes { constant(context, step)? } else { None };
    let mut keys = None;
    let mut set = None;
    if step.op == ExprOp::In {
        let env = context.env();
        let len = step.c as usize;
        if step.int_value != 0 {
            // Each integer listed as the key of the double it equals.
            let mut buf = Buffer::allocate(env, len * 8)?;
            for (key, &value) in
                buf.as_mut_slice::<i64>().iter_mut().zip(listed(program, None, step))
            {
                #[expect(clippy::cast_precision_loss, reason = "as a comparison widens it")]
                let double = value as f64;
                *key = float_key(double);
            }
            keys = Some(buf);
        }
        if len > IN_SCAN_MAX {
            let strings = at!(program.steps, step.a as usize).data_type == DataType::String;
            let mut map = FlatHashMap::for_len(env, len)?;
            // A value listed twice is put in twice, which is harmless.
            for &value in listed(program, keys.as_ref(), step) {
                let hash = if strings {
                    murmur_hash::bytes(literal(context.literals(), value))
                } else {
                    murmur_hash::mix(value.cast_unsigned())
                };
                map.insert(env, Listed { hash, value }, ())?;
            }
            set = Some(map);
        }
    }
    Ok(Prepared { computes, constant, keys, set, ..Prepared::default() })
}

/// The values of `step`'s `IN` list, one of `program`'s, or its `keys`.
pub(crate) fn listed<'p>(
    program: &'p ExprProgram,
    keys: Option<&'p Buffer>,
    step: &ExprStep,
) -> &'p [i64] {
    if let Some(keys) = keys {
        return keys.as_slice();
    }
    let Some(values) = &program.values else { failed!() };
    at!(values.as_slice::<i64>(), step.b as usize..(step.b + step.c) as usize)
}

/// `step`'s value at every row a batch can have, if it's a constant.
pub(crate) fn constant(
    context: &mut Context,
    step: &ExprStep,
) -> Result<Option<ColumnView>, AllocError> {
    if !matches!(step.op, ExprOp::Constant | ExprOp::Null) {
        return Ok(None);
    }
    let valid = step.op == ExprOp::Constant;
    let word = match step.data_type {
        DataType::Float64 => step.double_value.to_bits().cast_signed(),
        DataType::String => i64::from(step.a),
        DataType::Int64 => step.int_value,
    };
    Ok(Some(repeated_scalar(context, step.data_type, valid, word, false)?))
}

/// Returns a `Bound` step's value sliced to `rows`, lazily materializing it
/// from `context` on first use.
fn bound_slice(
    context: &mut Context,
    cache: &mut Option<ColumnView>,
    step: &ExprStep,
    rows: u32,
) -> Result<ColumnView, AllocError> {
    if cache.is_none() {
        let slot_index = if step.b != 0 { context.scalar_slot(step.a) } else { step.a };
        let slot = context.param(slot_index);
        *cache = Some(repeated_scalar(context, step.data_type, slot.valid, slot.word, true)?);
    }
    let Some(constant) = cache else { failed!() };
    Ok(constant.slice(0, rows))
}

/// Materializes `BATCH_ROWS_MAX` copies of one scalar (or null) value.
#[inline(never)]
fn repeated_scalar(
    context: &mut Context,
    data_type: DataType,
    valid: bool,
    word: i64,
    string_from_pool: bool,
) -> Result<ColumnView, AllocError> {
    let rows = BATCH_ROWS_MAX as usize;
    let mut validity = None;
    if !valid {
        let mut none = context.small::<u8>(rows / 8)?;
        none.fill(0);
        validity = Some(none.finish());
    }
    if data_type == DataType::String {
        #[expect(clippy::cast_possible_truncation, reason = "StringPool Id is u32")]
        let id = valid.then_some(Id::raw(word.cast_unsigned() as u32));
        let bytes = context.string_bytes(string_from_pool, id)?;
        return ColumnView::repeated_string_bytes(context.eval(), rows, bytes, validity);
    }
    let mut values = context.values::<i64>(rows)?;
    values.fill(if valid { word } else { 0 });
    ColumnView::new(context.eval(), data_type, values.finish(), validity)
}

/// Widens an `Int64` column (in any form) to a flat `Float64` column, or
/// converts a `Float64` column to its sortable `Int64` key when `key` is set.
#[inline(never)]
pub(crate) fn widen_int64(
    context: &mut Context,
    col: &ColumnView,
    key: bool,
) -> Result<ColumnView, Error> {
    let mut flat = col.clone();
    flat.make_in(context.eval(), Forms::FLAT)?;
    let rows = flat.row_count();
    let mut values = context.values::<i64>(rows as usize)?;
    values.extend(flat.values().words().iter().map(|&x| {
        if key {
            return float_key(f64::from_bits(x.cast_unsigned()));
        }
        #[expect(clippy::cast_precision_loss, reason = "as SQLite converts")]
        let x = x as f64;
        x.to_bits().cast_signed()
    }));
    let validity = flat.valid_rows(context.eval(), &[], rows as usize)?;
    let data_type = if key { DataType::Int64 } else { DataType::Float64 };
    Ok(ColumnView::new(context.eval(), data_type, values.finish(), validity)?)
}

/// Computes `program`'s steps `steps` that `prepared` says it computes,
/// into `registers`, for a batch of `columns`, of which `selection` keeps
/// the rows that can fail. Out of line, as filters run it too.
#[inline(never)]
pub(crate) fn run(
    context: &mut Context,
    program: &ExprProgram,
    prepared: &mut [Prepared],
    registers: &mut [Option<ColumnView>],
    columns: &[ColumnView],
    selection: &Selection,
    steps: core::ops::Range<usize>,
) -> Result<(), Error> {
    if steps.start == 0 {
        compute_entries(context, program, prepared, registers, columns, selection)?;
    }
    for i in steps {
        let Prepared { computes: true, role, source, by_entry, .. } = at!(prepared, i) else {
            continue;
        };
        if *role == Role::Skipped {
            continue;
        }
        if let (Some(source), Some(ByEntry { values: EntryValues::Known(values), .. })) =
            (source, by_entry)
        {
            let column = at!(columns, *source as usize);
            let mut value = column.with_entries(context.eval(), values)?;
            value.make_in(context.eval(), Forms::FLAT)?;
            *at_mut!(registers, i) = Some(value);
            continue;
        }
        run_step(
            context,
            program,
            prepared,
            registers,
            &|c| at!(columns, c as usize),
            selection,
            i,
        )?;
    }
    Ok(())
}

/// Computes step `i`, as `run` does.
fn run_step<'b>(
    context: &mut Context,
    program: &ExprProgram,
    prepared: &mut [Prepared],
    registers: &mut [Option<ColumnView>],
    columns: &dyn Fn(u32) -> &'b ColumnView,
    selection: &Selection,
    i: usize,
) -> Result<(), Error> {
    let rows = selection.rows();
    let step = at!(program.steps, i);
    let value = match step.op {
        ExprOp::Column => {
            // Flat, as a filter takes a column it tests in other forms too.
            let column = columns(step.a);
            check!(column.data_type() == step.data_type);
            column.in_forms(context.eval(), Forms::FLAT)?.into_owned()
        }
        ExprOp::Constant | ExprOp::Null => {
            let Some(constant) = &at!(prepared, i).constant else { failed!() };
            constant.slice(0, rows)
        }
        ExprOp::Bound => bound_slice(context, &mut at_mut!(prepared, i).constant, step, rows)?,
        ExprOp::In | ExprOp::Like => test(context, program, at_mut!(prepared, i), step, registers)?,
        ExprOp::ToDouble | ExprOp::Key => {
            widen_int64(context, register(registers, step.a), step.op == ExprOp::Key)?
        }
        ExprOp::Add | ExprOp::Sub | ExprOp::Mul | ExprOp::Div | ExprOp::Mod => {
            arithmetic(context, step, registers, selection)?
        }
        #[cfg(feature = "cast")]
        ExprOp::Cast => crate::cast::eval(
            context,
            register(registers, step.a),
            crate::cast::CastTarget::from_u32(step.b),
            selection,
        )?,
        ExprOp::Eq | ExprOp::Ne | ExprOp::Lt | ExprOp::Le | ExprOp::Gt | ExprOp::Ge => {
            compare(context, step, registers)?
        }
        ExprOp::IsNull | ExprOp::IsNotNull => null_test(context, step, registers)?,
        ExprOp::And | ExprOp::Or | ExprOp::Not => logic(context, step, registers)?,
        ExprOp::When | ExprOp::Argument => {
            *at_mut!(registers, i) = None;
            return Ok(());
        }
        // Only tested, by a filter.
        ExprOp::Bounded => failed!(),
        ExprOp::Case => {
            let whens = at!(program.steps, step.a as usize..(step.a + step.b) as usize);
            let branch = |k: usize| {
                let when = at!(whens, k);
                let condition = (when.a != PRESENT).then(|| register(registers, when.a));
                (condition, register(registers, when.b))
            };
            pick(context, whens.len(), &branch, register(registers, step.c))?
        }
        ExprOp::Call => call(context, program, step, registers, selection, rows)?,
    };
    *at_mut!(registers, i) = Some(value);
    Ok(())
}

/// How many arguments a call holds in place: more than most functions take.
const ARGUMENTS_INLINE: usize = 8;

/// Calls `step`'s function with its arguments' registers.
#[inline(never)]
fn call(
    context: &mut Context,
    program: &ExprProgram,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
    selection: &Selection,
    rows: u32,
) -> Result<ColumnView, Error> {
    let (first, count) = (step.a as usize, step.b as usize);
    check!(count > 0);
    let mut arguments = SpillVec::<_, ARGUMENTS_INLINE>::new(context.env(), EXPR_NODES_MAX);
    for argument in at!(program.steps, first..first + count) {
        arguments.push(register(registers, argument.a))?;
    }
    let result = context.function(step.c).run(context.eval(), selection, &arguments)?;
    check!(result.data_type() == step.data_type && result.row_count() == rows);
    Ok(result)
}

/// The value register `index` holds.
fn register(registers: &[Option<ColumnView>], index: u32) -> &ColumnView {
    let Some(register) = at!(registers, index as usize) else { failed!() };
    register
}

/// Computes `step`, which reads two registers. Fails if an integer result
/// doesn't fit at a row the batch keeps.
fn arithmetic(
    context: &mut Context,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
    selection: &Selection,
) -> Result<ColumnView, Error> {
    let (a, b) = (register(registers, step.a), register(registers, step.b));
    let rows = a.row_count() as usize;
    let doubles = step.data_type == DataType::Float64;
    let division = matches!(step.op, ExprOp::Div | ExprOp::Mod);
    let divisor = division.then(|| (b.values().words(), doubles));
    let validity = validity(context, a, Some(b), divisor)?;
    let mut values = context.values::<i64>(rows)?;
    let (x, y) = (a.values().words(), b.values().words());
    let all_fit = if doubles {
        double_arithmetic(step.op, x, y, &mut values);
        true
    } else {
        int_arithmetic(step.op, x, y, &mut values)
    };
    let out = ColumnView::new(context.eval(), step.data_type, values.finish(), validity)?;
    if !all_fit && kept_row_fails(step.op, (x, y), &out, selection) {
        return Err(Error::Overflow);
    }
    Ok(out)
}

/// Computes `op` for every row, returning whether each result fit.
fn int_arithmetic(op: ExprOp, x: &[i64], y: &[i64], o: &mut Unwritten<i64>) -> bool {
    // A zero divisor gives null, so any value will do for its row.
    let nonzero = |b: i64| b | i64::from(b == 0);
    match op {
        // Overflow is found from the signs, which, unlike the CPU's flag,
        // vectorizes.
        ExprOp::Add => {
            each(x, y, o, |a, b| {
                let c = a.wrapping_add(b);
                (c, (a ^ c) & (b ^ c))
            }) >= 0
        }
        ExprOp::Sub => {
            each(x, y, o, |a, b| {
                let c = a.wrapping_sub(b);
                (c, (a ^ b) & (a ^ c))
            }) >= 0
        }
        ExprOp::Mul => {
            each(x, y, o, |a, b| {
                let (c, overflowed) = a.overflowing_mul(b);
                (c, -i64::from(overflowed))
            }) >= 0
        }
        ExprOp::Div => !each(x, y, o, |a, b| a.overflowing_div(nonzero(b))),
        ExprOp::Mod => !each(x, y, o, |a, b| (a.wrapping_rem(nonzero(b)), false)),
        _ => failed!(),
    }
}

/// As `int_arithmetic`, for doubles, given and written as their bits.
fn double_arithmetic(op: ExprOp, x: &[i64], y: &[i64], o: &mut Unwritten<i64>) {
    let d = |bits: i64| f64::from_bits(bits.cast_unsigned());
    let bits = |value: f64| (value.to_bits().cast_signed(), false);
    match op {
        ExprOp::Add => each(x, y, o, |a, b| bits(d(a) + d(b))),
        ExprOp::Sub => each(x, y, o, |a, b| bits(d(a) - d(b))),
        ExprOp::Mul => each(x, y, o, |a, b| bits(d(a) * d(b))),
        ExprOp::Div => each(x, y, o, |a, b| bits(d(a) / d(b))),
        _ => failed!(),
    };
}

/// Computes the comparison `step`, as `Eq`, `Ne`, `Lt` or `Le`, so that there
/// are fewer copies of the loops: `a > b` is `b < a`, and `a >= b` is `b <= a`.
#[inline(never)]
fn compare(
    context: &mut Context,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
) -> Result<ColumnView, AllocError> {
    let swap = matches!(step.op, ExprOp::Gt | ExprOp::Ge);
    let (a, b) = if swap { (step.b, step.a) } else { (step.a, step.b) };
    let (a, b) = (register(registers, a), register(registers, b));
    let op = match step.op {
        ExprOp::Gt => ExprOp::Lt,
        ExprOp::Ge => ExprOp::Le,
        op => op,
    };
    let rows = a.row_count() as usize;
    let validity = validity(context, a, Some(b), None)?;
    let mut values = context.values::<i64>(rows)?;
    // Doubles are compared by their `Key`s.
    if a.data_type() == DataType::String {
        compare_strings(op, a, b, &mut values);
    } else {
        compare_numbers(op, a.int64s(), b.int64s(), &mut values);
    }
    ColumnView::new(context.eval(), DataType::Int64, values.finish(), validity)
}

/// `x op y` at every row, as 0 or 1, for `op` `Eq`, `Ne`, `Lt` or `Le`.
fn compare_numbers(op: ExprOp, x: &[i64], y: &[i64], o: &mut Unwritten<i64>) {
    match op {
        ExprOp::Eq => compare_each(x, y, o, |a, b| a == b),
        ExprOp::Ne => compare_each(x, y, o, |a, b| a != b),
        ExprOp::Lt => compare_each(x, y, o, |a, b| a < b),
        _ => compare_each(x, y, o, |a, b| a <= b),
    }
}

/// The loop for each comparison and type, kept to the comparison itself.
#[inline(never)]
fn compare_each<T: Copy>(x: &[T], y: &[T], o: &mut Unwritten<i64>, f: impl Fn(T, T) -> bool) {
    o.extend_zip(x, y, |x, y| i64::from(f(x, y)));
}

/// As `compare_numbers`, for strings, by their bytes, at the rows where
/// neither is null. Every row is compared, a null's too, as a null's view is
/// of its column's bytes, an empty string's. Equality compares lengths
/// first, so most unequal strings' bytes aren't read.
fn compare_strings(op: ExprOp, a: &ColumnView, b: &ColumnView, o: &mut Unwritten<i64>) {
    let Some(comparison) = op.comparison() else { failed!() };
    let (left, right) = (a.string_values(), b.string_values());
    let equal = matches!(comparison, Comparison::Equal | Comparison::NotEqual);
    o.extend((0..o.capacity()).map(|row| {
        let (ours, theirs) = (left.get(row), right.get(row));
        let holds = if equal {
            (ours == theirs) == (comparison == Comparison::Equal)
        } else {
            comparison.holds(ours.cmp(theirs))
        };
        i64::from(holds)
    }));
}

/// Whether each row of `step`'s register is null, or isn't, as 0 or 1.
#[inline(never)]
fn null_test(
    context: &mut Context,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
) -> Result<ColumnView, AllocError> {
    let a = register(registers, step.a);
    let rows = a.row_count() as usize;
    let mut values = context.values::<i64>(rows)?;
    present(a.validity(), step.op == ExprOp::IsNull, &mut values);
    ColumnView::new(context.eval(), DataType::Int64, values.finish(), None)
}

/// Whether `step`'s test, `IN` or `LIKE`, is true of its operand at every
/// row, as 0 or 1: null where the operand is. Tested as a filter tests it.
#[inline(never)]
fn test(
    context: &mut Context,
    program: &ExprProgram,
    prepared: &mut Prepared,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
) -> Result<ColumnView, AllocError> {
    let a = register(registers, step.a);
    let rows = a.row_count();
    let mut listed = Selection::all(rows);
    crate::predicate::test(context, program, prepared, step, a, true, &mut listed)?;
    let mut values = context.values::<i64>(rows as usize)?;
    values.fill(0);
    let out = values.written_mut();
    for i in 0..listed.len() {
        *at_mut!(out, listed.kept().row(i) as usize) = 1;
    }
    let validity = validity(context, a, None, None)?;
    ColumnView::new(context.eval(), DataType::Int64, values.finish(), validity)
}

/// `step`'s `AND`, `OR` or `NOT` at every row, as 0 or 1, or null where
/// it's unknown.
#[inline(never)]
fn logic(
    context: &mut Context,
    step: &ExprStep,
    registers: &[Option<ColumnView>],
) -> Result<ColumnView, AllocError> {
    let a = register(registers, step.a);
    let b = (step.op != ExprOp::Not).then(|| register(registers, step.b));
    let rows = a.row_count();
    let truth = |column: &ColumnView, row: u32| {
        (!column.is_null(row)).then(|| *at!(column.int64s(), row as usize) != 0)
    };
    let mut values = context.values::<i64>(rows as usize)?;
    let mut validity = context.small::<u8>(BitSlice::<u8>::words_for(rows as usize))?;
    validity.fill(0);
    let known = BitSlice::of_mut(validity.written_mut());
    let mut unknown = false;
    values.extend((0..rows).map(|row| {
        let (x, y) = (truth(a, row), b.map(|b| truth(b, row)));
        let value = match (step.op, y) {
            (ExprOp::And, Some(y)) if x == Some(false) || y == Some(false) => Some(false),
            (ExprOp::Or, Some(y)) if x == Some(true) || y == Some(true) => Some(true),
            (ExprOp::And | ExprOp::Or, Some(y)) => x.and(y),
            _ => x.map(|x| !x),
        };
        unknown |= value.is_none();
        known.set_if(row as usize, value.is_some());
        i64::from(value == Some(true))
    }));
    let validity = unknown.then(|| validity.finish());
    ColumnView::new(context.eval(), DataType::Int64, values.finish(), validity)
}

/// The branch `k` of a choice: its condition, or `None` to take the rows
/// where its value isn't null, and its value.
type Branch<'r> = dyn Fn(usize) -> (Option<&'r ColumnView>, &'r ColumnView) + 'r;

/// Each row's value from the first of `branches` branches that takes it,
/// else from `otherwise`: a `Case`'s. Going through them
/// from the last, each overwrites the rows it takes, through a mask of 0s
/// and 1s so the loops vectorize, and the first wins; strings keep which
/// branch each row took, then copy the chosen ones' bytes once. Validity is
/// worked out a word at a time.
#[inline(never)]
fn pick<'r>(
    context: &mut Context,
    branches: usize,
    branch: &Branch<'r>,
    otherwise: &'r ColumnView,
) -> Result<ColumnView, AllocError> {
    let rows = otherwise.row_count() as usize;
    let strings = otherwise.data_type() == DataType::String;
    let otherwise_validity = otherwise.validity();
    let mut nullable = otherwise_validity.is_some();
    // Each row's value, or for strings the branch it took, the `ELSE` last.
    let mut out = context.values::<i64>(rows)?;
    if strings {
        #[expect(clippy::cast_possible_wrap, reason = "a step's branches")]
        out.fill(branches as i64);
    } else {
        out.extend_from_slice(at!(otherwise.values().words(), ..rows));
    }
    // Each row's presence, a bit each.
    let mut present_out = [0_u64; BATCH_ROWS_MAX as usize / 64];
    let present_out = at_mut!(present_out, ..BitSlice::<u64>::words_for(rows));
    for (i, bits) in present_out.iter_mut().enumerate() {
        *bits = word(otherwise_validity, i * 64, (rows - i * 64).min(64));
    }
    for k in (0..branches).rev() {
        let (condition, value) = branch(k);
        let value_validity = value.validity();
        nullable |= value_validity.is_some();
        let tested = condition.map_or(value_validity, ColumnView::validity);
        let cond_ints = condition.map(ColumnView::int64s);
        #[expect(clippy::cast_possible_wrap, reason = "a step's branches")]
        let x = if strings { &[k as i64][..] } else { value.values().words() };
        // 64 rows at a time: the bits of the rows it takes, then its values
        // and presence where they're set.
        for ((i, o), bits) in out.written_mut().chunks_mut(64).enumerate().zip(&mut *present_out) {
            let (at, count) = (i * 64, o.len());
            let mut take = word(tested, at, count);
            if let Some(cond) = cond_ints {
                let values = at!(cond, at..at + count);
                take &= values.iter().enumerate().fold(0, |b, (j, &c)| b | u64::from(c != 0) << j);
            }
            blend_bits(x, at, take, o);
            *bits = take & word(value_validity, at, count) | !take & *bits;
        }
    }
    let validity = if nullable { Some(pack_words(context, rows, present_out)?) } else { None };
    let out = out.finish();
    if !strings {
        return ColumnView::new(context.eval(), otherwise.data_type(), out, validity);
    }
    let column = |k: usize| if k < branches { branch(k).1 } else { otherwise };
    choose_strings(context, &column, out.as_slice(), validity)
}

/// Writes 1 for each of `o`'s rows `validity` has present, else 0, or the
/// opposite if `null`.
#[inline(never)]
fn present(validity: Option<Validity>, null: bool, o: &mut Unwritten<i64>) {
    let (flip, rows) = (u64::from(null), o.capacity());
    for at in (0..rows).step_by(64) {
        let count = (rows - at).min(64);
        let bits = word(validity, at, count);
        o.extend((0..count).map(|k| (bits >> k & 1 ^ flip).cast_signed()));
    }
}

/// Sets each of `o`'s rows, from row `at` of `x`, to `x`'s where its bit of
/// `take` is set, keeping it elsewhere. `x` of one value is that value at
/// every row.
#[inline(never)]
fn blend_bits(x: &[i64], at: usize, take: u64, o: &mut [i64]) {
    let mask = |j: usize| -((take >> j & 1).cast_signed());
    if let [x] = *x {
        for (j, o) in o.iter_mut().enumerate() {
            *o ^= (x ^ *o) & mask(j);
        }
        return;
    }
    let x = at!(x, at..at + o.len());
    for (j, (o, &x)) in o.iter_mut().zip(x).enumerate() {
        *o ^= (x ^ *o) & mask(j);
    }
}

/// Writes `word`'s bytes to `buffer`, as many as there's room for: a
/// validity's last word can be past its rows.
#[inline(never)]
fn push_word(buffer: &mut Unwritten<u8>, word: u64) {
    let room = buffer.capacity() - buffer.written().len();
    let bytes = word.to_le_bytes();
    buffer.extend_from_slice(at!(bytes, ..room.min(8)));
}

/// A validity of `rows` rows from `words`, a bit each.
fn pack_words(context: &mut Context, rows: usize, words: &[u64]) -> Result<Buffer, AllocError> {
    let mut buffer = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
    for word in words {
        push_word(&mut buffer, *word);
    }
    Ok(buffer.finish())
}

/// The strings of a choice, row `r` from `column(which[r])`: the chosen
/// ones' bytes, copied into one buffer. A null is left empty.
fn choose_strings<'r>(
    context: &mut Context,
    column: &dyn Fn(usize) -> &'r ColumnView,
    which: &[i64],
    validity: Option<Buffer>,
) -> Result<ColumnView, AllocError> {
    let rows = which.len();
    let chosen = |row: usize| {
        let Ok(k) = usize::try_from(*at!(which, row)) else { failed!() };
        let column = column(k);
        #[expect(clippy::cast_possible_truncation, reason = "a batch's rows")]
        let null = column.is_null(row as u32);
        if null { &[][..] } else { column.string_values().get(row) }
    };
    let built = crate::column::string_buffers(context.eval(), rows, &chosen)?;
    ColumnView::built_strings(context.eval(), built, validity)
}

/// The loop for each operation and type, kept to the arithmetic itself so
/// that each copy is small. `f` gives each row's value and whether it
/// overflowed, as a bool or a word's sign: returns them or'd together, so
/// that's checked once at the end rather than at each row.
#[inline(never)]
fn each<T: Primitive, F: Copy + Default + BitOr<Output = F>>(
    x: &[T],
    y: &[T],
    o: &mut Unwritten<T>,
    f: impl Fn(T, T) -> (T, F),
) -> F {
    let mut overflows = F::default();
    o.extend_zip(x, y, |x, y| {
        let (value, overflow) = f(x, y);
        overflows = overflows | overflow;
        value
    });
    overflows
}

/// Whether `op` overflows at some row `selection` keeps where `out` isn't
/// null. The loops compute every row, so this only runs once one of them
/// has overflowed somewhere.
#[inline(never)]
fn kept_row_fails(
    op: ExprOp,
    (x, y): (&[i64], &[i64]),
    out: &ColumnView,
    selection: &Selection,
) -> bool {
    let kept = selection.kept();
    (0..selection.len()).map(|i| kept.row(i)).any(|row| {
        let (a, b) = (*at!(x, row as usize), *at!(y, row as usize));
        !out.is_null(row) && overflows(op, a, b)
    })
}

/// Whether `a op b` overflows, as `int_arithmetic` finds it: a zero divisor
/// gives null, not an overflow.
fn overflows(op: ExprOp, a: i64, b: i64) -> bool {
    match op {
        ExprOp::Add => a.checked_add(b).is_none(),
        ExprOp::Sub => a.checked_sub(b).is_none(),
        ExprOp::Mul => a.checked_mul(b).is_none(),
        ExprOp::Div => b != 0 && a.checked_div(b).is_none(),
        _ => false,
    }
}

/// Which rows of a step reading `a`, and `b` if any, aren't null: those where
/// each isn't, and for a division, where `divisor`, the divisor's words and
/// whether they're doubles' bits, isn't zero. `None` if that's every row.
#[inline(never)]
fn validity(
    context: &mut Context,
    a: &ColumnView,
    b: Option<&ColumnView>,
    divisor: Option<(&[i64], bool)>,
) -> Result<Option<Buffer>, AllocError> {
    let rows = a.row_count() as usize;
    let (a, b) = (a.validity(), b.and_then(ColumnView::validity));
    if a.is_none() && b.is_none() && divisor.is_none() {
        return Ok(None);
    }
    let len = BitSlice::<u8>::words_for(rows);
    let mut buffer = context.small::<u8>(len)?;
    let aligned = |validity: Option<Validity>| validity.is_none_or(|v| v.bits().1 == 0);
    if divisor.is_none() && aligned(a) && aligned(b) {
        // Nearly always: only a scan's later batches start mid-byte. The
        // bits past the last row are never read.
        match (a.map(|a| at!(a.bits().0, ..len)), b.map(|b| at!(b.bits().0, ..len))) {
            (Some(x), Some(y)) => buffer.extend(x.iter().zip(y).map(|(&x, &y)| x & y)),
            (Some(only), None) | (None, Some(only)) => buffer.extend_from_slice(only),
            (None, None) => failed!(),
        }
        return Ok(Some(buffer.finish()));
    }
    for at in (0..rows).step_by(64) {
        let count = (rows - at).min(64);
        push_word(
            &mut buffer,
            word(a, at, count) & word(b, at, count) & nonzero(divisor, at, count),
        );
    }
    Ok(Some(buffer.finish()))
}

/// Which rows of `columns`, of one batch, are null in none of them, or
/// `None` if none can be: a function's result's, null where an argument is.
pub fn validity_of(
    context: &mut EvalContext,
    columns: &[&ColumnView],
) -> Result<Option<Buffer>, AllocError> {
    let Some(first) = columns.first() else { failed!() };
    if columns.iter().all(|column| column.validity().is_none()) {
        return Ok(None);
    }
    let rows = first.row_count() as usize;
    let mut buffer = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
    for at in (0..rows).step_by(64) {
        let count = (rows - at).min(64);
        push_word(
            &mut buffer,
            columns.iter().fold(!0, |w, column| w & word(column.validity(), at, count)),
        );
    }
    Ok(Some(buffer.finish()))
}

/// Which of the `count` rows from `at`, a multiple of 64, aren't null, as
/// the bits of a word.
#[inline(never)]
fn word(validity: Option<Validity>, at: usize, count: usize) -> u64 {
    let Some(validity) = validity else { return u64::MAX };
    let (bits, shift) = validity.bits();
    if count == 64 {
        // The rows past the first eight bytes' are in the next, which covers
        // them.
        let mut low = [0; 8];
        low.copy_from_slice(at!(bits, at / 8..at / 8 + 8));
        let low = u64::from_le_bytes(low);
        let high = if shift == 0 { 0 } else { *at!(bits, at / 8 + 8) };
        #[expect(clippy::cast_possible_truncation, reason = "64 bits")]
        let word = ((u128::from(low) | u128::from(high) << 64) >> shift) as u64;
        return word;
    }
    (0..count).fold(0, |word, k| {
        let bit = shift as usize + at + k;
        word | u64::from(BitSlice::of(bits).get(bit)) << k
    })
}

/// Which of the `count` divisors from `at` aren't zero, as the bits of a
/// word: all if there are none. A double is zero if every bit but its sign
/// is.
fn nonzero(divisor: Option<(&[i64], bool)>, at: usize, count: usize) -> u64 {
    let Some((words, doubles)) = divisor else { return u64::MAX };
    let words = at!(words, at..at + count);
    words
        .iter()
        .enumerate()
        .fold(0, |nonzero, (k, &word)| nonzero | u64::from(word << u32::from(doubles) != 0) << k)
}

/// The most nodes an `Expr` has: more than other engines' default limits on
/// a whole query, such as 50,000.
pub const EXPR_NODES_MAX: usize = 1 << 16;

/// A scalar expression over the columns of a row, as a plan holds it: column
/// references, literals, NULL and arithmetic. Its nodes are in its plan's
/// `Exprs`, from `start`, its root `root` further on, so a part of it, such
/// as a conjunct, is the same `start` with another root.
///
/// It has the shape of an `ExprProgram`: nodes in post-order, each reading
/// only nodes before it, the last being the result. A `Column` node's `a` is
/// a `ColumnId` rather than a batch position, and only a `Constant`'s
/// `data_type` means anything, and an `Argument`'s or a `Call`'s, which are
/// the types its function was bound with: the rest are typed when the plan
/// is lowered. A string `Constant`'s `a` is its id in the statement's
/// literals.
///
/// Only expressions whose meaning is the same as SQLite's are accepted.
/// Arithmetic on strings is an error, and an integer overflow fails the query
/// where SQLite would answer with a double.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Expr {
    pub start: u32,
    pub root: u32,
}

/// The most nodes of all of a plan's expressions.
pub const PLAN_EXPR_NODES_MAX: usize = 1 << 20;

/// The most values of all of a plan's `IN` lists.
pub const PLAN_EXPR_VALUES_MAX: usize = 1 << 20;

/// An expression's nodes, added one at a time, each reading only those
/// before it: the last is its root. Each method that adds a node returns
/// where it is, and is out of line, as building runs once a query. Ones
/// set aside, to build another meanwhile, are kept below it.
pub struct ExprBuilder {
    nodes: SmallVec<ExprStep>,
    start: usize,
}

impl ExprBuilder {
    pub fn new(env: &Env) -> Result<ExprBuilder, AllocError> {
        Ok(ExprBuilder { nodes: SmallVec::new(env, EXPR_NODES_MAX)?, start: 0 })
    }

    /// Sets the expression being built aside, returning where it starts.
    pub fn set_aside(&mut self) -> usize {
        core::mem::replace(&mut self.start, self.nodes.len())
    }

    /// Goes on building the expression set aside that starts at `start`,
    /// dropping any built since, as by one that failed.
    pub fn take_back(&mut self, start: usize) {
        self.nodes.truncate(self.start);
        self.start = start;
    }

    /// Adds `node`. Fails if there are `EXPR_NODES_MAX` already.
    pub fn push(&mut self, node: ExprStep) -> Result<u32, AllocError> {
        self.nodes.push(node)?;
        Ok(self.last())
    }

    pub fn last(&self) -> u32 {
        #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
        let last = (self.nodes.len() - self.start) as u32 - 1;
        last
    }

    /// Whether another node would be one too many.
    pub fn is_full(&self) -> bool {
        self.nodes.len() == EXPR_NODES_MAX
    }

    /// Takes every node of the expression being built off.
    pub fn clear(&mut self) {
        self.nodes.truncate(self.start);
    }

    pub fn nodes(&self) -> &[ExprStep] {
        at!(self.nodes, self.start..)
    }
}

/// The nodes of a plan's expressions, each one's together, and the values
/// of their `IN` lists, which an `In` node's `b` counts from the first of.
pub struct Exprs {
    nodes: SmallVec<ExprStep>,
    values: SmallVec<i64>,
}

impl Exprs {
    pub fn new(env: &Env) -> Result<Exprs, AllocError> {
        let values = SmallVec::new(env, PLAN_EXPR_VALUES_MAX)?;
        Ok(Exprs { nodes: SmallVec::new(env, PLAN_EXPR_NODES_MAX)?, values })
    }

    /// Adds the expression of `nodes`, which read only each other, the last
    /// its root.
    #[inline(never)]
    pub fn add(&mut self, nodes: &[ExprStep]) -> Result<Expr, AllocError> {
        check!(!nodes.is_empty() && nodes.len() <= EXPR_NODES_MAX);
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_EXPR_NODES_MAX`")]
        let start = self.nodes.len() as u32;
        self.nodes.extend_from_slice(nodes)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
        let root = nodes.len() as u32 - 1;
        Ok(Expr { start, root })
    }

    /// Adds a value of an `IN` list, and returns where it is.
    /// The values from `start` on, to change.
    pub(crate) fn values_from(&mut self, start: u32) -> &mut [i64] {
        at_mut!(self.values, start as usize..)
    }

    pub fn add_value(&mut self, value: i64) -> Result<u32, AllocError> {
        #[expect(clippy::cast_possible_truncation, reason = "at most `PLAN_EXPR_VALUES_MAX`")]
        let at = self.values.len() as u32;
        self.values.push(value)?;
        Ok(at)
    }

    /// `expr`'s nodes, from its start to its root, the last.
    pub fn nodes(&self, expr: Expr) -> &[ExprStep] {
        at!(self.nodes, expr.start as usize..=(expr.start + expr.root) as usize)
    }

    /// The values of the `IN` lists.
    pub fn values(&self) -> &[i64] {
        &self.values
    }
}

/// How an op whose operands are typed alike is typed.
#[derive(Clone, Copy)]
struct Rule {
    /// The error if an operand is a string, then if one is a double.
    errors: [Option<TypeError>; 2],
    /// Whether a NULL operand makes it NULL.
    null_is_null: bool,
    /// Whether it's an integer, rather than of its operands' type.
    integer: bool,
}

const OP_COUNT: usize = ExprOp::Bounded as usize + 1;

/// By op, how it's typed, if by a `Rule`.
static RULES: [Option<Rule>; OP_COUNT] = rules();

const fn rules() -> [Option<Rule>; OP_COUNT] {
    let arithmetic =
        Rule { errors: [Some(TypeError::Numbers), None], null_is_null: true, integer: false };
    let logic =
        Rule { errors: [Some(TypeError::Condition), None], null_is_null: false, integer: true };
    let test = Rule { errors: [None, None], null_is_null: false, integer: true };
    let mut rules = [None; OP_COUNT];
    rules[ExprOp::Add as usize] = Some(arithmetic);
    rules[ExprOp::Sub as usize] = Some(arithmetic);
    rules[ExprOp::Mul as usize] = Some(arithmetic);
    rules[ExprOp::Div as usize] = Some(arithmetic);
    rules[ExprOp::Mod as usize] =
        Some(Rule { errors: [Some(TypeError::Numbers), Some(TypeError::Integers)], ..arithmetic });
    rules[ExprOp::And as usize] = Some(logic);
    rules[ExprOp::Or as usize] = Some(logic);
    rules[ExprOp::Not as usize] = Some(logic);
    rules[ExprOp::IsNull as usize] = Some(test);
    rules[ExprOp::IsNotNull as usize] = Some(test);
    rules[ExprOp::Bounded as usize] = Some(test);
    rules
}

/// A step of no value, reading registers `a` and `b`.
const fn step(op: ExprOp, data_type: DataType, a: u32, b: u32) -> ExprStep {
    ExprStep { op, data_type, a, b, c: 0, int_value: 0, double_value: 0.0 }
}

/// Types an expression's nodes in order and, given the rows it reads,
/// appends the steps computing them to a program. Without them it only
/// checks, as compiling does.
struct Typer<'t> {
    /// What its lists, longer than it holds in place, come from.
    env: &'t Env,
    /// Each column's type.
    type_of: &'t dyn Fn(ColumnId) -> DataType,
    /// The rows the program reads, and its steps so far, if building one.
    build: Option<(&'t OutputProperties<'t>, &'t mut SmallVec<ExprStep>)>,
    /// By node, its type, the register holding it, and whether the root
    /// reads it. A bare NULL has no type of its own: it takes the type of
    /// whatever it meets.
    nodes: &'t mut [Typed],
}

/// A node's type, the register holding it, and whether the root reads it,
/// as `Typer` finds them.
type Typed = (Option<DataType>, u32, bool);

impl Typer<'_> {
    /// The type of the expression's result.
    #[inline(never)]
    fn run(&mut self, nodes: &[ExprStep]) -> Result<Option<DataType>, Error> {
        check!(!nodes.is_empty() && nodes.len() <= EXPR_NODES_MAX);
        // Only what the root reads: the nodes before it can be others'.
        mark_reached(nodes, self.nodes);
        for (i, node) in nodes.iter().enumerate() {
            if at!(self.nodes, i).2 {
                let (data_type, register) = self.type_node(nodes, node)?;
                *at_mut!(self.nodes, i) = (data_type, register, true);
            }
        }
        Ok(at!(self.nodes, nodes.len() - 1).0)
    }

    /// The register holding node `i` as `data_type`: a null of that type for
    /// a bare NULL, an integer widened for a double.
    #[inline(never)]
    fn materialize(&mut self, i: u32, data_type: DataType) -> Result<u32, Error> {
        let (node_type, register, _) = *at!(self.nodes, i as usize);
        match node_type {
            None => self.emit(ExprOp::Null, data_type, 0, 0),
            Some(DataType::Int64) if data_type == DataType::Float64 => {
                self.emit(ExprOp::ToDouble, data_type, register, 0)
            }
            Some(_) => Ok(register),
        }
    }

    /// Appends a plain step with `op`, `data_type`, `a`, `b`, `c`. Out of line
    /// so call sites pass scalars instead of building a 48-byte `ExprStep`.
    #[inline(never)]
    fn emit_c(
        &mut self,
        op: ExprOp,
        data_type: DataType,
        a: u32,
        b: u32,
        c: u32,
    ) -> Result<u32, Error> {
        let mut s = step(op, data_type, a, b);
        s.c = c;
        self.add(s)
    }

    /// Appends a plain step with `op`, `data_type`, `a`, `b`.
    #[inline]
    fn emit(&mut self, op: ExprOp, data_type: DataType, a: u32, b: u32) -> Result<u32, Error> {
        self.emit_c(op, data_type, a, b, 0)
    }

    /// Appends `step`, if building, and returns its register. Out of line:
    /// typing adds steps from many places.
    #[inline(never)]
    fn add(&mut self, step: ExprStep) -> Result<u32, Error> {
        let Some((_, steps)) = &mut self.build else { return Ok(0) };
        steps.push(step)?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `4 * EXPR_NODES_MAX`")]
        Ok(steps.len() as u32 - 1)
    }

    /// `node`, one of `nodes`, its type, and the register holding it.
    fn type_node(
        &mut self,
        nodes: &[ExprStep],
        node: &ExprStep,
    ) -> Result<(Option<DataType>, u32), Error> {
        match node.op {
            ExprOp::Column => {
                let data_type = (self.type_of)(node.a);
                let col = match &self.build {
                    Some((rows, _)) => {
                        let Some(position) = rows.position_of(node.a) else { failed!() };
                        position
                    }
                    None => node.a,
                };
                Ok((Some(data_type), self.emit(ExprOp::Column, data_type, col, 0)?))
            }
            ExprOp::Constant | ExprOp::Bound => Ok((Some(node.data_type), self.add(*node)?)),
            // Its `Case` types a `When`.
            ExprOp::Null | ExprOp::When => Ok((None, 0)),
            ExprOp::Argument | ExprOp::Call => self.type_call(node),
            #[cfg(feature = "cast")]
            ExprOp::Cast => {
                let target = crate::cast::CastTarget::from_u32(node.b);
                let (src_type, src_reg, _) = *at!(self.nodes, node.a as usize);
                let Some(src_type) = src_type else {
                    return Ok((
                        Some(target.data_type()),
                        self.emit(ExprOp::Null, target.data_type(), 0, 0)?,
                    ));
                };
                if src_type == target.data_type() && target != crate::cast::CastTarget::Bool {
                    return Ok((Some(src_type), src_reg));
                }
                let input = self.materialize(node.a, src_type)?;
                Ok((
                    Some(target.data_type()),
                    self.emit(ExprOp::Cast, target.data_type(), input, node.b)?,
                ))
            }
            ExprOp::ToDouble | ExprOp::Key => failed!(),
            ExprOp::Eq | ExprOp::Ne | ExprOp::Lt | ExprOp::Le | ExprOp::Gt | ExprOp::Ge => {
                self.type_comparison(nodes, node)
            }
            ExprOp::Like => {
                let (a_type, a, _) = *at!(self.nodes, node.a as usize);
                match a_type {
                    // `NULL LIKE p` is NULL.
                    None => Ok((None, 0)),
                    Some(DataType::String) => Ok((
                        Some(DataType::Int64),
                        self.emit(ExprOp::Like, DataType::Int64, a, node.b)?,
                    )),
                    Some(_) => Err(Error::WrongType(TypeError::Strings)),
                }
            }
            ExprOp::Case => self.type_case(nodes, node),
            ExprOp::In => self.type_in(node),
            ExprOp::Add
            | ExprOp::Sub
            | ExprOp::Mul
            | ExprOp::Div
            | ExprOp::Mod
            | ExprOp::And
            | ExprOp::Or
            | ExprOp::Not
            | ExprOp::IsNull
            | ExprOp::IsNotNull
            | ExprOp::Bounded => self.type_by_rule(node),
        }
    }

    /// Types `node` by its op's `Rule`: its operands, which are of one
    /// type, a double where any is, or an integer if all are NULL.
    fn type_by_rule(&mut self, node: &ExprStep) -> Result<(Option<DataType>, u32), Error> {
        let Some(rule) = *at!(RULES, node.op as usize) else { failed!() };
        let [(a, _), (b, b_len)] = node.operands();
        let both = [a, b];
        let operands = at!(both, ..=b_len as usize);
        let mut types = 0_u8;
        let mut null = false;
        for &operand in operands {
            match at!(self.nodes, operand as usize).0 {
                Some(data_type) => types |= 1 << data_type as u8,
                None => null = true,
            }
        }
        for (data_type, error) in [DataType::String, DataType::Float64].into_iter().zip(rule.errors)
        {
            if types >> data_type as u8 & 1 != 0
                && let Some(error) = error
            {
                return Err(Error::WrongType(error));
            }
        }
        if null && rule.null_is_null {
            return Ok((None, 0));
        }
        let data_type = match types {
            _ if types >> DataType::Float64 as u8 & 1 != 0 => DataType::Float64,
            _ if types >> DataType::String as u8 & 1 != 0 => DataType::String,
            _ => DataType::Int64,
        };
        let mut registers = [0; 2];
        for (register, &operand) in registers.iter_mut().zip(operands) {
            *register = match node.op {
                ExprOp::And | ExprOp::Or | ExprOp::Not => self.condition(operand)?,
                _ => self.materialize(operand, data_type)?,
            };
        }
        let result = if rule.integer { DataType::Int64 } else { data_type };
        // One operand's `b` is its own, such as a bound's slot.
        let [a, b] = registers;
        let b = if b_len == 0 { node.b } else { b };
        Ok((Some(result), self.emit(node.op, result, a, b)?))
    }

    /// Types `node`, an `In`, whose operand must be of its list's kind:
    /// numbers, or strings. A double is tested by its key, and integers met
    /// with a double are widened, as a comparison widens them.
    fn type_in(&mut self, node: &ExprStep) -> Result<(Option<DataType>, u32), Error> {
        let (a_type, mut a, _) = *at!(self.nodes, node.a as usize);
        // `NULL IN (...)` is NULL.
        let Some(a_type) = a_type else { return Ok((None, 0)) };
        let string = |data_type| data_type == DataType::String;
        if string(a_type) != string(node.data_type) {
            return Err(Error::WrongType(TypeError::Kinds));
        }
        let keyed = a_type == DataType::Float64 || node.data_type == DataType::Float64;
        if keyed {
            let double = self.materialize(node.a, DataType::Float64)?;
            a = self.emit(ExprOp::Key, DataType::Int64, double, 0)?;
        }
        let mut test = step(ExprOp::In, DataType::Int64, a, node.b);
        (test.c, test.int_value) = (node.c, i64::from(keyed && node.data_type == DataType::Int64));
        Ok((Some(DataType::Int64), self.add(test)?))
    }

    /// Types `node`, a `Case` of the `When`s from node `a`, one of `nodes`:
    /// its values and `ELSE` of one type, `NULL` going with any, and its
    /// conditions numbers.
    fn type_case(
        &mut self,
        nodes: &[ExprStep],
        node: &ExprStep,
    ) -> Result<(Option<DataType>, u32), Error> {
        let whens = at!(nodes, node.a as usize..(node.a + node.b) as usize);
        check!(!whens.is_empty() && whens.iter().all(|when| when.op == ExprOp::When));
        let at = |i: u32| *at!(self.nodes, i as usize);
        for when in whens {
            if when.a != PRESENT && at(when.a).0 == Some(DataType::String) {
                return Err(Error::WrongType(TypeError::Condition));
            }
        }
        let types = whens.iter().map(|when| at(when.b).0).chain([at(node.c).0]);
        let Some(data_type) = one_type(types)? else { return Ok((None, 0)) };
        // Each branch's condition and value, then its `When`s together, as
        // the `Case` reads them.
        let mut branches = SmallVec::<(u32, u32)>::fixed(self.env, whens.len())?;
        for when in whens {
            let condition = if when.a == PRESENT { PRESENT } else { self.condition(when.a)? };
            branches.push((condition, self.materialize(when.b, data_type)?))?;
        }
        let otherwise = self.materialize(node.c, data_type)?;
        let mut first = None;
        for &(condition, value) in branches.iter() {
            let when = self.emit(ExprOp::When, data_type, condition, value)?;
            first.get_or_insert(when);
        }
        Ok((
            Some(data_type),
            self.emit_c(ExprOp::Case, data_type, first.unwrap_or(0), node.b, otherwise)?,
        ))
    }

    /// Types `node`, an `Argument`, which must be of the type its function
    /// takes, or an integer for a double, or `NULL`; or a `Call` of the
    /// `Argument`s from node `a`, which it adds the steps of together.
    fn type_call(&mut self, node: &ExprStep) -> Result<(Option<DataType>, u32), Error> {
        let (a, b) = (node.a as usize, node.b as usize);
        if node.op == ExprOp::Argument {
            let takes = |data_type| data_type == node.data_type;
            match at!(self.nodes, a).0 {
                Some(DataType::Int64) if takes(DataType::Float64) => {}
                Some(data_type) if !takes(data_type) => {
                    return Err(Error::WrongType(TypeError::Arguments));
                }
                _ => {}
            }
            return Ok((Some(node.data_type), self.materialize(node.a, node.data_type)?));
        }
        let mut first = None;
        for k in a..a + b {
            let (Some(data_type), register, _) = *at!(self.nodes, k) else { failed!() };
            first.get_or_insert(self.emit(ExprOp::Argument, data_type, register, 0)?);
        }
        Ok((
            Some(node.data_type),
            self.emit_c(ExprOp::Call, node.data_type, first.unwrap_or(0), node.b, node.c)?,
        ))
    }

    /// The register holding node `i` as an Int64 condition: a double is true
    /// unless it's zero.
    #[inline(never)]
    fn condition(&mut self, i: u32) -> Result<u32, Error> {
        let (data_type, register, _) = *at!(self.nodes, i as usize);
        if data_type != Some(DataType::Float64) {
            return self.materialize(i, DataType::Int64);
        }
        // 0's key is 0.
        let key = self.emit(ExprOp::Key, DataType::Int64, register, 0)?;
        let zero = self.emit(ExprOp::Constant, DataType::Int64, 0, 0)?;
        self.emit(ExprOp::Ne, DataType::Int64, key, zero)
    }

    /// Types the comparison `node`, one of `nodes`, which is an Int64.
    fn type_comparison(
        &mut self,
        nodes: &[ExprStep],
        node: &ExprStep,
    ) -> Result<(Option<DataType>, u32), Error> {
        let (a_type, b_type) =
            (at!(self.nodes, node.a as usize).0, at!(self.nodes, node.b as usize).0);
        let string = |data_type| data_type == Some(DataType::String);
        if a_type.is_some() && b_type.is_some() && string(a_type) != string(b_type) {
            return Err(Error::WrongType(TypeError::Kinds));
        }
        // A comparison with NULL is NULL.
        let (Some(a_type), Some(b_type)) = (a_type, b_type) else { return Ok((None, 0)) };
        let (mut a, mut b) =
            (at!(self.nodes, node.a as usize).1, at!(self.nodes, node.b as usize).1);
        if a_type == DataType::Float64 || b_type == DataType::Float64 {
            // Doubles are compared by their keys, an integer taken as a double,
            // as arithmetic takes it.
            (a, b) = (self.key(nodes, node.a)?, self.key(nodes, node.b)?);
        }
        Ok((Some(DataType::Int64), self.emit(node.op, DataType::Int64, a, b)?))
    }

    /// The register holding the key `float_key` gives node `i`, one of
    /// `nodes`, a number, as a double: a literal's found now, as a filter
    /// compares it, and an integer's an error if it isn't exact.
    fn key(&mut self, nodes: &[ExprStep], i: u32) -> Result<u32, Error> {
        let literal = at!(nodes, i as usize);
        if literal.op != ExprOp::Constant {
            let double = self.materialize(i, DataType::Float64)?;
            return self.emit(ExprOp::Key, DataType::Int64, double, 0);
        }
        let mut double = literal.double_value;
        if literal.data_type == DataType::Int64 {
            let value = literal.int_value;
            #[expect(clippy::cast_precision_loss, reason = "checked to be exact")]
            let widened = value as f64;
            #[expect(clippy::cast_possible_truncation, reason = "a check, not a use")]
            if widened as i128 != i128::from(value) {
                return Err(Error::WrongType(TypeError::Inexact));
            }
            double = widened;
        }
        let mut constant = step(ExprOp::Constant, DataType::Int64, 0, 0);
        constant.int_value = float_key(double);
        self.add(constant)
    }
}

/// The one type of `types`, `None` for NULL going with any: `None` if all are,
/// a double if integers and doubles mix, as in arithmetic, and an error if a
/// string meets a number.
fn one_type(types: impl Iterator<Item = Option<DataType>>) -> Result<Option<DataType>, Error> {
    let mut one = None;
    for data_type in types.flatten() {
        one = Some(match one {
            None => data_type,
            Some(one) if one == data_type => one,
            Some(DataType::String) => return Err(Error::WrongType(TypeError::Choices)),
            Some(_) if data_type == DataType::String => {
                return Err(Error::WrongType(TypeError::Choices));
            }
            Some(_) => DataType::Float64,
        });
    }
    Ok(one)
}

/// The type `expr` computes, given each column's type, as compiling checks
/// it.
/// Whether `expr` can compute a null, given whether each column it reads
/// can hold one: it can if one can, or if it divides by what may be zero,
/// anything but a constant that isn't, or has a `NULL`.
pub fn expr_can_be_null(nodes: &[ExprStep], nullable_of: &dyn Fn(ColumnId) -> bool) -> bool {
    // A null test never is, whatever it tests.
    if nodes.last().is_some_and(|node| matches!(node.op, ExprOp::IsNull | ExprOp::IsNotNull)) {
        return false;
    }
    #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
    let root = nodes.len() as u32 - 1;
    makes_null(nodes, root, nullable_of)
}

/// Whether `node` of `nodes`, or any it reads, can be null.
fn makes_null(nodes: &[ExprStep], node: u32, nullable_of: &dyn Fn(ColumnId) -> bool) -> bool {
    let step = at!(nodes, node as usize);
    let nonzero = |node: &ExprStep| {
        node.op == ExprOp::Constant && (node.int_value != 0 || node.double_value != 0.0)
    };
    let itself = match step.op {
        ExprOp::Column => nullable_of(step.a),
        ExprOp::Div | ExprOp::Mod => nodes.get(step.b as usize).is_none_or(|b| !nonzero(b)),
        ExprOp::Null | ExprOp::Bound => true,
        _ => false,
    };
    let operands =
        |(first, count)| (first..first + count).any(|n| makes_null(nodes, n, nullable_of));
    itself || step.operands().into_iter().any(operands)
}

/// Types `nodes` and, given the rows they read and the steps so far, adds
/// the steps computing the last: as a condition if `condition`. Returns its
/// type and the register holding it. Shared, so both callers make and free
/// the table of what it finds in one place.
#[inline(never)]
fn type_nodes(
    env: &Env,
    type_of: &dyn Fn(ColumnId) -> DataType,
    build: Option<(&OutputProperties<'_>, &mut SmallVec<ExprStep>)>,
    nodes: &[ExprStep],
    condition: bool,
) -> Result<(DataType, u32), Error> {
    let mut found = SmallVec::fixed_from(env, core::iter::repeat_n((None, 0, false), nodes.len()))?;
    let building = build.is_some();
    let mut typer = Typer { env, type_of, build, nodes: &mut found };
    // A result which is only ever NULL is a column of Int64 nulls.
    let data_type = typer.run(nodes)?.unwrap_or(DataType::Int64);
    if !building {
        return Ok((data_type, 0));
    }
    #[expect(clippy::cast_possible_truncation, reason = "at most `EXPR_NODES_MAX`")]
    let root = nodes.len() as u32 - 1;
    let register =
        if condition { typer.condition(root)? } else { typer.materialize(root, data_type)? };
    Ok((data_type, register))
}

pub fn check_expr_type(
    env: &Env,
    nodes: &[ExprStep],
    type_of: &dyn Fn(ColumnId) -> DataType,
) -> Result<DataType, Error> {
    Ok(type_nodes(env, type_of, None, nodes, false)?.0)
}

impl ExprStep {
    /// A node of `op`, an `Int64`, reading nodes `a` and `b`, or of value
    /// `int_value`.
    pub const fn new(op: ExprOp, a: u32, b: u32, int_value: i64) -> ExprStep {
        ExprStep { op, data_type: DataType::Int64, a, b, c: 0, int_value, double_value: 0.0 }
    }

    /// The nodes this reads, as `a`, `b` and `c` say by its op: the first
    /// of a run, and how many, or one.
    pub(crate) fn operands(&self) -> [(u32, u32); 2] {
        // 0 = none, 1 = unary(a), 2 = binary(a, b), 3 = when, 4 = case, 5 = call
        const N: usize = OP_COUNT + cfg!(feature = "cast") as usize;
        const fn table() -> [u8; N] {
            let mut t = [0; N];
            t[ExprOp::ToDouble as usize] = 1;
            t[ExprOp::Key as usize] = 1;
            t[ExprOp::Like as usize] = 1;
            t[ExprOp::IsNull as usize] = 1;
            t[ExprOp::IsNotNull as usize] = 1;
            t[ExprOp::Not as usize] = 1;
            t[ExprOp::In as usize] = 1;
            t[ExprOp::Argument as usize] = 1;
            t[ExprOp::Bounded as usize] = 1;
            #[cfg(feature = "cast")]
            {
                t[ExprOp::Cast as usize] = 1;
            }
            t[ExprOp::Add as usize] = 2;
            t[ExprOp::Sub as usize] = 2;
            t[ExprOp::Mul as usize] = 2;
            t[ExprOp::Div as usize] = 2;
            t[ExprOp::Mod as usize] = 2;
            t[ExprOp::Eq as usize] = 2;
            t[ExprOp::Ne as usize] = 2;
            t[ExprOp::Lt as usize] = 2;
            t[ExprOp::Le as usize] = 2;
            t[ExprOp::Gt as usize] = 2;
            t[ExprOp::Ge as usize] = 2;
            t[ExprOp::And as usize] = 2;
            t[ExprOp::Or as usize] = 2;
            t[ExprOp::When as usize] = 3;
            t[ExprOp::Case as usize] = 4;
            t[ExprOp::Call as usize] = 5;
            t
        }
        static KINDS: [u8; N] = table();
        let none = (0, 0);
        match *at!(KINDS, self.op as usize) {
            1 => [(self.a, 1), none],
            3 if self.a == PRESENT => [(self.b, 1), none],
            2 | 3 => [(self.a, 1), (self.b, 1)],
            4 => [(self.a, self.b), (self.c, 1)],
            5 => [(self.a, self.b), none],
            _ => [none, none],
        }
    }
}

/// Flags in `found` the nodes the last of `nodes` reads, and it: from the
/// last back, as a node's operands come before it.
fn mark_reached(nodes: &[ExprStep], found: &mut [Typed]) {
    at_mut!(found, nodes.len() - 1).2 = true;
    for (i, node) in nodes.iter().enumerate().rev() {
        if at!(found, i).2 {
            for (start, len) in node.operands() {
                for typed in at_mut!(found, start as usize..(start + len) as usize) {
                    typed.2 = true;
                }
            }
        }
    }
}

/// Node `node`'s top-level conjuncts, the parts of its `AND`s, of `nodes`:
/// each passed to `each`.
pub fn conjuncts(nodes: &[ExprStep], node: u32, each: &mut dyn FnMut(u32)) {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::And {
        conjuncts(nodes, step.a, each);
        conjuncts(nodes, step.b, each);
    } else {
        each(node);
    }
}

/// Passes each column node `node` of `nodes` reads to `each`, maybe more
/// than once.
pub fn columns_of(nodes: &[ExprStep], node: u32, each: &mut dyn FnMut(ColumnId)) {
    let step = at!(nodes, node as usize);
    if step.op == ExprOp::Column {
        return each(step.a);
    }
    for (first, count) in step.operands() {
        for operand in first..first + count {
            columns_of(nodes, operand, each);
        }
    }
}

/// Marks the columns `expr` reads.
pub fn mark_expr_columns(expr: Expr, needed: &mut Needed<'_>) {
    let nodes = needed.exprs().nodes(expr);
    columns_of(nodes, expr.root, &mut |column| needed.need(column));
}

/// The program computing the expression of `nodes`, the last its root, with
/// columns at their positions in `rows`, and its `IN` lists of `values`. As a
/// `condition`, its result is an integer: a double is true unless it's 0.
pub fn type_expr(
    env: &Env,
    rows: &OutputProperties<'_>,
    nodes: &[ExprStep],
    values: Option<Buffer>,
    condition: bool,
) -> Result<ExprProgram, Error> {
    // Each node takes at most three steps, and a NULL result one more.
    let mut steps = SmallVec::new(env, 4 * EXPR_NODES_MAX)?;
    let type_of = |column| rows.type_of(column);
    let (_, register) = type_nodes(env, &type_of, Some((rows, &mut steps)), nodes, condition)?;
    // Unlike Perfetto's, no column is only ever NULL, so the last node's step
    // is the last.
    check!(register as usize == steps.len() - 1);
    Ok(ExprProgram { steps, values })
}

/// The program testing `conjuncts`, of `exprs`, all true, with columns at
/// their positions in `rows`, and its `IN` lists of `values`: each as a
/// condition, in order, then `And`s joining them from the right, so a filter
/// narrows by them in order.
pub fn type_conjuncts(
    env: &Env,
    rows: &OutputProperties<'_>,
    exprs: &Exprs,
    conjuncts: &[Expr],
    values: Option<Buffer>,
) -> Result<ExprProgram, Error> {
    let mut steps = SmallVec::new(env, 4 * EXPR_NODES_MAX)?;
    let mut roots = SmallVec::fixed(env, conjuncts.len())?;
    let type_of = |column| rows.type_of(column);
    for &conjunct in conjuncts {
        let build = Some((rows, &mut steps));
        roots.push(type_nodes(env, &type_of, build, exprs.nodes(conjunct), true)?.1)?;
    }
    let Some((&last, rest)) = roots.split_last() else { failed!() };
    let mut root = last;
    for &conjunct in rest.iter().rev() {
        steps.push(step(ExprOp::And, DataType::Int64, conjunct, root))?;
        #[expect(clippy::cast_possible_truncation, reason = "at most `4 * EXPR_NODES_MAX`")]
        let at = steps.len() as u32 - 1;
        root = at;
    }
    Ok(ExprProgram { steps, values })
}

/// A column a `ComputeOp` adds.
pub struct ComputeItem {
    /// The column.
    pub output: ColumnId,
    /// What computes its values.
    pub expr: Expr,
}

/// Adds columns computed from the rows of its one child: what `SELECT`,
/// `EXTEND` and `SET` add for an item which is more than a column. Those
/// stages add it, so it has no syntax of its own.
pub struct ComputeOp {
    pub items: SmallVec<ComputeItem>,
}

/// An error typing the expression of `column`, as lowering reports it.
pub(crate) fn lower_error(error: Error, column: ColumnId) -> LowerError {
    match error {
        Error::OutOfMemory => LowerError::OutOfMemory,
        _ => LowerError::WrongType(column),
    }
}

impl<'c> Op<'c> for ComputeOp {
    /// A string's dictionary, whose entries a step may be computed for.
    fn accepts(&self, _: &Exprs, _: ColumnId, data_type: DataType) -> Forms {
        if data_type == DataType::String { Forms::FLAT | Forms::DICTIONARY } else { Forms::FLAT }
    }

    /// A condition on a column it doesn't compute can be applied to its
    /// input: it neither drops nor adds rows.
    fn moves_condition(&self, column: ColumnId) -> Option<u32> {
        (!self.items.iter().any(|item| item.output == column)).then_some(0)
    }

    /// The same as its input's: it keeps every row, in order.
    fn estimate(&self, _: &Exprs, inputs: &[Estimate]) -> Option<Estimate> {
        Some(inputs.first().map_or_else(
            || Estimate::of(crate::estimate::RowEstimate::UNKNOWN),
            |input| input.after_filters(),
        ))
    }

    /// Drops the items whose columns aren't needed, and itself with the
    /// last of them.
    fn prune(&mut self, needed: &mut Needed) -> Pruned {
        self.items.retain(|item| needed.is_needed(item.output));
        if self.items.is_empty() {
            return Pruned::Child(0);
        }
        self.reads(needed);
        Pruned::Keep
    }

    /// Its expressions' columns.
    fn reads(&self, reads: &mut Needed) {
        for item in self.items.iter() {
            mark_expr_columns(item.expr, reads);
        }
    }

    /// Its input's columns, then its items'.
    fn scope(&self, scope: &mut Scope<'_>) -> Result<(), Error> {
        if !scope.inputs.is_empty() {
            scope.pass(0);
        }
        for item in self.items.iter() {
            scope.read_expr(item.expr)?;
            scope.make(item.output);
        }
        Ok(())
    }

    /// Its input's, with each item's column after them, of the type it was
    /// built with.
    fn derive<'p>(
        &self,
        c: &mut DeriveContext<'p, '_, 'c>,
    ) -> Result<OutputProperties<'p>, LowerError> {
        let mut out = if c.input_count() == 0 {
            OutputProperties::none(c.scoped())?
        } else {
            c.input(0).try_clone(c.scoped())?
        };
        let exprs = c.exprs();
        for item in self.items.iter() {
            let nodes = exprs.nodes(item.expr);
            let data_type = c.column_of(item.output).data_type;
            let nullable = expr_can_be_null(nodes, &|column| c.input(0).nullable_of(column));
            out.push_column(Column { id: item.output, data_type, nullable })?;
        }
        Ok(out)
    }

    fn lower(
        &self,
        node: &PlanNode<'c>,
        lowering: &mut Lowering<'_, '_, 'c>,
    ) -> Result<(), LowerError> {
        let env = lowering.env();
        if node.children.is_empty() {
            let values = SmallVec::fixed(env, 0)?;
            lowering.set_source(DynSource::new(env, Values { values })?);
        } else {
            check!(node.children.len() == 1);
            lowering.lower_input(node, 0)?;
        }
        let mut programs = SmallVec::fixed(env, self.items.len())?;
        for item in self.items.iter() {
            let (nodes, values) = (lowering.exprs().nodes(item.expr), lowering.expr_values());
            let program = type_expr(env, lowering.query_rows(), nodes, values.cloned(), false)
                .map_err(|error| lower_error(error, item.output))?;
            lowering.depends_on_expr(&program.steps, false)?;
            programs.push(program)?;
        }
        let compute = DynTransform::new(env, Compute { programs })?;
        lowering.add_operator(Step::Transform(compute))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec as StdVec;

    use super::*;

    use crate::env::Env;

    /// A batch's `n`, with a null.
    const N: [Option<i64>; 5] = [Some(10), Some(20), None, Some(40), Some(50)];
    /// A batch's `u`, with zeros.
    const U: [Option<i64>; 5] = [Some(1), Some(0), Some(3), Some(0), Some(5)];

    fn column(cells: &[Option<i64>]) -> ColumnView {
        let context = &mut Context::new(Env::current(), None);
        ColumnView::from_int64s(context.eval(), cells.iter().copied()).unwrap()
    }

    fn batch(columns: &[ColumnView]) -> RowBatch<'static> {
        let mut batch = RowBatch::new();
        batch.reset(columns[0].row_count());
        for column in columns {
            assert!(batch.push_column(Env::current(), column.clone()).is_ok());
        }
        batch
    }

    /// Builds a program a step at a time; each call returns the step's
    /// register.
    struct Builder(StdVec<ExprStep>);

    impl Builder {
        fn push(&mut self, op: ExprOp, data_type: DataType, a: u32, b: u32) -> u32 {
            let step = ExprStep { op, data_type, a, b, c: 0, int_value: 0, double_value: 0.0 };
            self.0.push(step);
            u32::try_from(self.0.len() - 1).unwrap()
        }

        fn int(&mut self, value: i64) -> u32 {
            let at = self.push(ExprOp::Constant, DataType::Int64, 0, 0);
            self.0[at as usize].int_value = value;
            at
        }

        fn double(&mut self, value: f64) -> u32 {
            let at = self.push(ExprOp::Constant, DataType::Float64, 0, 0);
            self.0[at as usize].double_value = value;
            at
        }

        fn program(self) -> ExprProgram {
            ExprProgram {
                steps: SmallVec::fixed_from(Env::current(), self.0.into_iter()).unwrap(),
                values: None,
            }
        }
    }

    fn compute(programs: impl ExactSizeIterator<Item = ExprProgram>) -> Compute {
        Compute { programs: SmallVec::fixed_from(Env::current(), programs).unwrap() }
    }

    /// `program`'s column of `batch`, at its kept rows, as words, or the
    /// run's error.
    fn process(program: Builder, mut batch: RowBatch) -> Result<StdVec<Option<i64>>, Error> {
        let compute = compute([program.program()].into_iter());
        let mut context = Context::new(Env::current(), None);
        let mut state = compute.new_state(&mut context)?;
        compute.process(&mut context, &mut state, &mut batch)?;
        let column = batch.column(batch.column_count() - 1);
        let words = column.values().words();
        let kept = batch.selection().kept();
        let rows = (0..batch.selection().len()).map(|i| kept.row(i));
        Ok(rows.map(|row| (!column.is_null(row)).then(|| words[row as usize])).collect())
    }

    fn run(program: Builder, batch: RowBatch) -> StdVec<Option<i64>> {
        process(program, batch).unwrap()
    }

    fn doubles(cells: StdVec<Option<i64>>) -> StdVec<Option<f64>> {
        cells
            .into_iter()
            .map(|cell| cell.map(|word| f64::from_bits(word.cast_unsigned())))
            .collect()
    }

    const INT: DataType = DataType::Int64;

    #[test]
    fn arithmetic_propagates_nulls() {
        let mut b = Builder(StdVec::new());
        let (n, u, two) =
            (b.push(ExprOp::Column, INT, 0, 0), b.push(ExprOp::Column, INT, 1, 0), b.int(2));
        let doubled = b.push(ExprOp::Mul, INT, n, two);
        b.push(ExprOp::Add, INT, doubled, u);
        let cells = run(b, batch(&[column(&N), column(&U)]));
        assert_eq!(cells, [Some(21), Some(40), None, Some(80), Some(105)]);
    }

    /// Both sides' nulls, each starting on a byte, as most batches' do.
    #[test]
    fn nulls_on_both_sides() {
        let mut b = Builder(StdVec::new());
        let (n, m) = (b.push(ExprOp::Column, INT, 0, 0), b.push(ExprOp::Column, INT, 1, 0));
        b.push(ExprOp::Add, INT, n, m);
        let m = column(&[None, Some(1), Some(2), Some(3), None]);
        assert_eq!(run(b, batch(&[column(&N), m])), [None, Some(21), None, Some(43), None]);
    }

    #[test]
    fn division_by_zero_is_null() {
        let mut b = Builder(StdVec::new());
        let (n, u) = (b.push(ExprOp::Column, INT, 0, 0), b.push(ExprOp::Column, INT, 1, 0));
        b.push(ExprOp::Div, INT, n, u);
        let cells = run(b, batch(&[column(&N), column(&U)]));
        assert_eq!(cells, [Some(10), None, None, None, Some(10)]);

        let mut m = Builder(StdVec::new());
        let (n, u) = (m.push(ExprOp::Column, INT, 0, 0), m.push(ExprOp::Column, INT, 1, 0));
        m.push(ExprOp::Mod, INT, n, u);
        let cells = run(m, batch(&[column(&N), column(&U)]));
        assert_eq!(cells, [Some(0), None, None, None, Some(0)]);
    }

    #[test]
    fn overflow_fails() {
        let mut b = Builder(StdVec::new());
        let (n, max) = (b.push(ExprOp::Column, INT, 0, 0), b.int(i64::MAX));
        b.push(ExprOp::Add, INT, n, max);
        assert_eq!(process(b, batch(&[column(&N)])), Err(Error::Overflow));

        let mut d = Builder(StdVec::new());
        let (min, minus_one) = (d.int(i64::MIN), d.int(-1));
        d.push(ExprOp::Div, INT, min, minus_one);
        assert_eq!(process(d, batch(&[column(&N)])), Err(Error::Overflow));
    }

    /// The null row holds a value which would overflow, but has no value to
    /// overflow.
    #[test]
    fn null_rows_do_not_overflow() {
        let mut b = Builder(StdVec::new());
        let (n, one) = (b.push(ExprOp::Column, INT, 0, 0), b.int(1));
        b.push(ExprOp::Add, INT, n, one);
        let cells = run(b, batch(&[column(&N)]));
        assert_eq!(cells, [Some(11), Some(21), None, Some(41), Some(51)]);
    }

    #[test]
    fn null_constant() {
        let mut b = Builder(StdVec::new());
        let (n, null) = (b.push(ExprOp::Column, INT, 0, 0), b.push(ExprOp::Null, INT, 0, 0));
        b.push(ExprOp::Add, INT, n, null);
        assert_eq!(run(b, batch(&[column(&N)])), [None; 5]);
    }

    #[test]
    fn doubles_divide_by_zero_to_null() {
        let float = DataType::Float64;
        let mut b = Builder(StdVec::new());
        let n = b.push(ExprOp::Column, INT, 0, 0);
        let (n, quarter) = (b.push(ExprOp::ToDouble, float, n, 0), b.double(0.25));
        b.push(ExprOp::Mul, float, n, quarter);
        let cells = doubles(run(b, batch(&[column(&N)])));
        assert_eq!(cells, [Some(2.5), Some(5.0), None, Some(10.0), Some(12.5)]);

        let mut z = Builder(StdVec::new());
        let u = z.push(ExprOp::Column, INT, 0, 0);
        let (u, zero) = (z.push(ExprOp::ToDouble, float, u, 0), z.double(-0.0));
        z.push(ExprOp::Div, float, u, zero);
        assert_eq!(doubles(run(z, batch(&[column(&U)]))), [None; 5]);
    }

    /// Doubles compare by their keys as filters compare them: NaN equals NaN
    /// and is above every other number, and -0 is 0.
    #[test]
    fn doubles_compare_as_filters_do() {
        let (float, nan, inf) = (DataType::Float64, f64::NAN, f64::INFINITY);
        let cases = [
            (ExprOp::Eq, nan, nan, 1),
            (ExprOp::Lt, inf, nan, 1),
            (ExprOp::Lt, nan, inf, 0),
            (ExprOp::Eq, -0.0, 0.0, 1),
            (ExprOp::Lt, -0.0, 0.0, 0),
        ];
        for (op, x, y, expected) in cases {
            let mut b = Builder(StdVec::new());
            let one = b.push(ExprOp::Column, INT, 0, 0);
            let (one, x_value) = (b.push(ExprOp::ToDouble, float, one, 0), b.double(x));
            let x_column = b.push(ExprOp::Mul, float, one, x_value);
            let y_value = b.double(y);
            let (x_key, y_key) =
                (b.push(ExprOp::Key, INT, x_column, 0), b.push(ExprOp::Key, INT, y_value, 0));
            b.push(op, INT, x_key, y_key);
            assert_eq!(run(b, batch(&[column(&[Some(1)])])), [Some(expected)], "{x} {op:?} {y}");
        }
    }

    /// Every row is computed, but only the rows kept can fail, and are
    /// returned.
    #[test]
    fn dropped_rows_do_not_overflow() {
        let mut b = Builder(StdVec::new());
        let (n, two) = (b.push(ExprOp::Column, INT, 0, 0), b.int(2));
        b.push(ExprOp::Mul, INT, n, two);
        let mut batch = batch(&[column(&[Some(10), Some(i64::MAX), Some(20), Some(40)])]);
        batch.selection_mut().retain(|row| row != 1);
        assert_eq!(run(b, batch), [Some(20), Some(40), Some(80)]);
    }

    /// Columns which start mid-byte of their validity, as a scan's later
    /// batches do, over more than a byte of rows.
    #[test]
    fn windowed_batch() {
        let cells: StdVec<Option<i64>> = (0..30).map(|i| (i % 3 != 0).then_some(i)).collect();
        let window = |column: ColumnView| column.slice(3, 20);
        let mut b = Builder(StdVec::new());
        let (n, m) = (b.push(ExprOp::Column, INT, 0, 0), b.push(ExprOp::Column, INT, 1, 0));
        b.push(ExprOp::Sub, INT, n, m);
        let (n, m) = (window(column(&cells)), window(column(&cells[1..])));
        let expected: StdVec<Option<i64>> =
            (3..23).map(|i| (i % 3 != 0 && (i + 1) % 3 != 0).then_some(-1)).collect();
        assert_eq!(run(b, batch(&[n, m])), expected);
    }

    /// Each comparison, as 0 or 1, null where either side is.
    #[test]
    fn comparisons() {
        let cases = [
            (ExprOp::Eq, [0, 1, 0, 0]),
            (ExprOp::Ne, [1, 0, 1, 1]),
            (ExprOp::Lt, [1, 0, 0, 0]),
            (ExprOp::Le, [1, 1, 0, 0]),
            (ExprOp::Gt, [0, 0, 1, 1]),
            (ExprOp::Ge, [0, 1, 1, 1]),
        ];
        for (op, [first, second, fourth, fifth]) in cases {
            let mut b = Builder(StdVec::new());
            let (n, twenty) = (b.push(ExprOp::Column, INT, 0, 0), b.int(20));
            b.push(op, INT, n, twenty);
            let expected = [Some(first), Some(second), None, Some(fourth), Some(fifth)];
            assert_eq!(run(b, batch(&[column(&N)])), expected, "{op:?}");
        }
    }

    /// `coalesce`, a `PRESENT` branch, fills nulls from its second argument,
    /// and `CASE` takes each row from its first branch whose condition is
    /// true, else its `ELSE`.
    #[test]
    fn choices() {
        let mut c = Builder(StdVec::new());
        let (n, u) = (c.push(ExprOp::Column, INT, 0, 0), c.push(ExprOp::Column, INT, 1, 0));
        let when = c.push(ExprOp::When, INT, PRESENT, n);
        let at = c.push(ExprOp::Case, INT, when, 1);
        c.0[at as usize].c = u;
        let cells = run(c, batch(&[column(&N), column(&U)]));
        assert_eq!(cells, [Some(10), Some(20), Some(3), Some(40), Some(50)]);

        // `CASE WHEN u THEN n ELSE u END`, then with a second branch,
        // `WHEN n THEN 7`, for the rows the first doesn't take.
        for (second, expected) in [(false, [10, 0, -1, 0, 50]), (true, [10, 7, -1, 7, 50])] {
            let mut i = Builder(StdVec::new());
            let (n, u) = (i.push(ExprOp::Column, INT, 0, 0), i.push(ExprOp::Column, INT, 1, 0));
            let seven = i.int(7);
            let first = i.push(ExprOp::When, INT, u, n);
            if second {
                i.push(ExprOp::When, INT, n, seven);
            }
            let at = i.push(ExprOp::Case, INT, first, 1 + u32::from(second));
            i.0[at as usize].c = u;
            let cells = run(i, batch(&[column(&N), column(&U)]));
            let expected = expected.map(|cell| (cell >= 0).then_some(cell));
            assert_eq!(cells, expected, "{second}");
        }
    }

    /// Whether each row is null, or isn't, as 0 or 1, never null.
    #[test]
    fn null_tests() {
        for (op, expected) in
            [(ExprOp::IsNull, [0, 0, 1, 0, 0]), (ExprOp::IsNotNull, [1, 1, 0, 1, 1])]
        {
            let mut b = Builder(StdVec::new());
            let n = b.push(ExprOp::Column, INT, 0, 0);
            b.push(op, INT, n, 0);
            assert_eq!(run(b, batch(&[column(&N)])), expected.map(Some), "{op:?}");
        }
    }

    /// A string constant is every row's, read from the statement's literals,
    /// and a string null none.
    #[test]
    fn string_constants() {
        let mut statement = crate::statement::Statement::default();
        let hi = statement.add_literal(Env::current(), b"hi").unwrap();
        let string = DataType::String;
        let mut context = Context::new(Env::current(), Some(&statement));
        for (op, expected) in [(ExprOp::Constant, Some(&b"hi"[..])), (ExprOp::Null, None)] {
            let mut b = Builder(StdVec::new());
            b.push(op, string, hi.raw_id(), 0);
            let compute = compute([b.program()].into_iter());
            let mut state = compute.new_state(&mut context).unwrap();
            let mut batch = batch(&[column(&N)]);
            compute.process(&mut context, &mut state, &mut batch).unwrap();
            let column = batch.column(1);
            for row in 0..5 {
                let cell = (!column.is_null(row)).then(|| column.string_values().get(row as usize));
                assert_eq!(cell, expected);
            }
        }
    }

    /// Each program reads the batch as it came, and adds its column.
    #[test]
    fn adds_a_column_for_each_program() {
        let mut first = Builder(StdVec::new());
        let n = first.push(ExprOp::Column, INT, 0, 0);
        first.push(ExprOp::Add, INT, n, n);
        let mut second = Builder(StdVec::new());
        second.push(ExprOp::Column, INT, 0, 0);
        let compute = compute([first.program(), second.program()].into_iter());
        let mut context = Context::new(Env::current(), None);
        let mut state = compute.new_state(&mut context).unwrap();
        let mut batch = batch(&[column(&U)]);
        for _ in 0..2 {
            batch.reset(5);
            assert!(batch.push_column(context.env(), column(&U)).is_ok());
            compute.process(&mut context, &mut state, &mut batch).unwrap();
        }
        assert_eq!(batch.column_count(), 3);
        assert_eq!(batch.column(1).int64s(), [2, 0, 6, 0, 10]);
        assert_eq!(batch.column(2).int64s(), [1, 0, 3, 0, 5]);
    }
}
