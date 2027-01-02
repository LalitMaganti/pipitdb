//! Built-in aggregate functions: `COUNT`, `SUM`, `AVG`, `MIN`, and `MAX`.

use core::cmp::Ordering;

use pipit_kernel::batch::{
    ColumnView, DataType, EvalContext, Form, Kept, Selection, StringsBuilder,
};
use pipit_kernel::containers::{BitSlice, SmallVec};
use pipit_kernel::function::{Aggregate, AggregateInfo, DynAggregate, SummaryValue};
use pipit_kernel::memory::{AllocError, Env};
use pipit_kernel::{Error, at, at_mut, failed};
use pipit_syntax::registry::AggregateRule;

/// The built-in aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`).
pub const AGGREGATE_FUNCTIONS: &[AggregateRule] = &[
    AggregateRule { name: "count", bind: |env, input| bind_agg(env, Some(Count::new(input))) },
    AggregateRule { name: "sum", bind: |env, input| bind_agg(env, input.and_then(Sum::new)) },
    AggregateRule { name: "min", bind: |env, input| bind_agg(env, input.map(Min::new)) },
    AggregateRule { name: "max", bind: |env, input| bind_agg(env, input.map(Max::new)) },
    AggregateRule { name: "avg", bind: |env, input| bind_agg(env, input.and_then(Avg::new)) },
];

fn bind_agg(env: &Env, agg: Option<BuiltinAggregate>) -> Result<Option<DynAggregate>, AllocError> {
    let Some(agg) = agg else { return Ok(None) };
    Ok(Some(DynAggregate::new(env, agg)?))
}

/// Maximum number of groups a built-in aggregate state can hold.
const GROUPS_MAX: usize = 1 << 28;

/// Maximum number of string bytes a `MIN`/`MAX` string state can hold.
const STRING_BYTES_MAX: usize = 1 << 30;

/// Sentinel length in `[offset, len]` meaning a group has seen no non-null
/// string.
const NO_STRING: u32 = u32::MAX;

/// All bits set if `flag`, 0 otherwise.
#[inline]
fn mask(flag: bool) -> i64 {
    -i64::from(flag)
}

/// Maps IEEE-754 `f64` bits to a signed integer whose order matches `f64`'s
/// total order (`-0.0 == 0.0` and all `NaN`s equal above `+inf`).
#[inline]
fn float_to_key(bits: i64) -> i64 {
    let f = f64::from_bits(bits.cast_unsigned());
    let bits = if f.is_nan() {
        f64::NAN.to_bits().cast_signed()
    } else if f == 0.0 {
        0_i64
    } else {
        bits
    };
    let sign = bits >> 63;
    bits ^ (sign & i64::MAX)
}

/// Inverse of `float_to_key`.
#[inline]
fn key_to_float(key: i64) -> i64 {
    let sign = key >> 63;
    key ^ (sign & i64::MAX)
}

/// Sums kept non-null `Int64` values in `col` into `i128` without overflowing
/// within a batch, returning `(sum, valid_count)`.
#[inline(never)]
fn sum_int_batch(col: &ColumnView, selection: &Selection) -> (i128, i64) {
    let words = col.int64s();
    let kept = selection.kept();
    let len = selection.len();
    let has_nulls = col.has_nulls();
    let (mut high, mut low) = (0_i64, 0_u64);
    let mut count = 0_i64;
    if !has_nulls {
        let mut add = |value: i64| {
            high += value >> 32;
            low += value.cast_unsigned() & 0xffff_ffff;
        };
        // A loop for each form of selection, so that every row's value is
        // all the first one reads, and it vectorizes.
        match kept {
            Kept::None => {}
            Kept::Prefix => {
                for &value in at!(words, ..len as usize) {
                    add(value);
                }
            }
            Kept::Select(rows) => {
                for &row in rows {
                    add(*at!(words, usize::from(row)));
                }
            }
        }
        return ((i128::from(high) << 32) + i128::from(low), i64::from(len));
    }
    for i in 0..len {
        let row = kept.row(i);
        let ok = !col.is_null(row);
        count += i64::from(ok);
        let value = *at!(words, row as usize) & mask(ok);
        high += value >> 32;
        low += value.cast_unsigned() & 0xffff_ffff;
    }
    ((i128::from(high) << 32) + i128::from(low), count)
}

/// Builds a nullable numeric `ColumnView` of `output` for `groups`, calling
/// `value_for(group)` for each group.
#[inline(never)]
fn finish_words(
    context: &mut EvalContext,
    output: DataType,
    groups: &[u32],
    value_for: &mut dyn FnMut(u32) -> Option<i64>,
) -> Result<ColumnView, Error> {
    let rows = groups.len();
    let mut out = context.values::<i64>(rows)?;
    let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
    valid.fill(0);
    let mut nulls = false;
    let bits = BitSlice::of_mut(valid.written_mut());
    for (i, &g) in groups.iter().enumerate() {
        if let Some(v) = value_for(g) {
            out.push(v);
            bits.set(i);
        } else {
            out.push(0);
            nulls = true;
        }
    }
    let validity = nulls.then(|| valid.finish());
    Ok(ColumnView::new(context, output, out.finish(), validity)?)
}

/// Ensures `vec` has at least `need` zeroed `i64` entries.
#[inline(never)]
fn ensure_i64(vec: &mut SmallVec<i64>, need: usize) -> Result<(), AllocError> {
    if vec.len() < need {
        vec.extend_zeroed(need - vec.len())?;
    }
    Ok(())
}

// =============================================================================
// COUNT
// =============================================================================

/// `COUNT(x)`: how many of a group's values aren't null. Or `COUNT(*)`: how
/// many rows the group has.
pub struct Count;

impl Count {
    /// `COUNT(x)` of a column of type `input`, or `COUNT(*)` if `input` is
    /// `None`.
    #[expect(clippy::new_ret_no_self, reason = "built-in aggregates share `BuiltinAggregate`")]
    pub fn new(input: Option<DataType>) -> BuiltinAggregate {
        BuiltinAggregate(AggregateKind::Count { rows: input.is_none() })
    }
}

fn update_count(
    rows: bool,
    counts: &mut SmallVec<i64>,
    group_count: u32,
    groups: Option<&[u32]>,
    selection: &Selection,
    arguments: &[&ColumnView],
) -> Result<(), Error> {
    let len = selection.len();
    let col = if rows {
        None
    } else {
        let Some(&col) = arguments.first() else { failed!() };
        col.has_nulls().then_some(col)
    };
    let kept = selection.kept();
    ensure_i64(counts, group_count as usize)?;
    let counts: &mut [i64] = counts;
    match (groups, col) {
        (None, None) => *at_mut!(counts, 0) += i64::from(len),
        (Some(groups), None) => {
            for &g in groups {
                *at_mut!(counts, g as usize) += 1;
            }
        }
        (groups, Some(col)) => {
            for i in 0..len {
                let g = groups.map_or(0, |gs| *at!(gs, i as usize) as usize);
                *at_mut!(counts, g) += i64::from(!col.is_null(kept.row(i)));
            }
        }
    }
    Ok(())
}

// =============================================================================
// SUM and AVG
// =============================================================================

fn update_float_sum(
    pairs: &mut SmallVec<i64>,
    group_count: u32,
    groups: Option<&[u32]>,
    selection: &Selection,
    col: &ColumnView,
) -> Result<(), Error> {
    let len = selection.len();
    ensure_i64(pairs, group_count as usize * 2)?;
    let values = col.float64s();
    let has_nulls = col.has_nulls();
    let kept = selection.kept();
    let (pairs, _) = pairs.as_chunks_mut::<2>();
    if let Some(groups) = groups
        && !has_nulls
    {
        match kept {
            Kept::Prefix => {
                for (&g, &val) in groups.iter().zip(at!(values, ..groups.len())) {
                    let slot = at_mut!(pairs, g as usize);
                    slot[0] =
                        (f64::from_bits(slot[0].cast_unsigned()) + val).to_bits().cast_signed();
                    slot[1] += 1;
                }
                return Ok(());
            }
            Kept::Select(indices) => {
                for (&g, &row) in groups.iter().zip(indices) {
                    let slot = at_mut!(pairs, g as usize);
                    let val = *at!(values, row as usize);
                    slot[0] =
                        (f64::from_bits(slot[0].cast_unsigned()) + val).to_bits().cast_signed();
                    slot[1] += 1;
                }
                return Ok(());
            }
            Kept::None => failed!(),
        }
    }
    for i in 0..len {
        let row = kept.row(i);
        if !has_nulls || !col.is_null(row) {
            let g = groups.map_or(0, |gs| *at!(gs, i as usize) as usize);
            let slot = at_mut!(pairs, g);
            let cur = f64::from_bits(slot[0].cast_unsigned());
            slot[0] = (cur + *at!(values, row as usize)).to_bits().cast_signed();
            slot[1] += 1;
        }
    }
    Ok(())
}

/// `SUM(x)`: the sum of a group's values that aren't null, or null if it has
/// none.
pub struct Sum;

impl Sum {
    /// `SUM(x)` of a column of type `input`, or `None` for strings, which
    /// can't be summed.
    #[expect(clippy::new_ret_no_self, reason = "built-in aggregates share `BuiltinAggregate`")]
    pub fn new(input: DataType) -> Option<BuiltinAggregate> {
        BuiltinAggregate::summation(input, false)
    }
}

/// `AVG(x)`: the mean of a group's values that aren't null, as a double, or
/// null if it has none.
pub struct Avg;

impl Avg {
    /// `AVG(x)` of a column of type `input`, or `None` for strings, which
    /// can't be averaged.
    #[expect(clippy::new_ret_no_self, reason = "built-in aggregates share `BuiltinAggregate`")]
    pub fn new(input: DataType) -> Option<BuiltinAggregate> {
        BuiltinAggregate::summation(input, true)
    }
}

fn update_int_sum(
    pairs: &mut SmallVec<i64>,
    group_count: u32,
    groups: Option<&[u32]>,
    selection: &Selection,
    col: &ColumnView,
) -> Result<(), Error> {
    ensure_i64(pairs, group_count as usize * 2)?;
    let pairs: &mut [i64] = pairs;
    let Some(groups) = groups else {
        let (batch_sum, count) = sum_int_batch(col, selection);
        let Ok(batch_sum) = i64::try_from(batch_sum) else {
            return Err(Error::Overflow);
        };
        let (added, overflow) = at!(pairs, 0).overflowing_add(batch_sum);
        if overflow {
            return Err(Error::Overflow);
        }
        *at_mut!(pairs, 0) = added;
        *at_mut!(pairs, 1) |= i64::from(count != 0);
        return Ok(());
    };
    let words = col.int64s();
    let has_nulls = col.has_nulls();
    let kept = selection.kept();
    let (pairs, _) = pairs.as_chunks_mut::<2>();
    let mut overflow = false;
    if !has_nulls {
        match kept {
            Kept::Prefix => {
                for (&g, &val) in groups.iter().zip(at!(words, ..groups.len())) {
                    let slot = at_mut!(pairs, g as usize);
                    let (s, o) = slot[0].overflowing_add(val);
                    slot[0] = s;
                    slot[1] = 1;
                    overflow |= o;
                }
            }
            Kept::Select(indices) => {
                for (&g, &row) in groups.iter().zip(indices) {
                    let slot = at_mut!(pairs, g as usize);
                    let (s, o) = slot[0].overflowing_add(*at!(words, row as usize));
                    slot[0] = s;
                    slot[1] = 1;
                    overflow |= o;
                }
            }
            Kept::None => failed!(),
        }
        return if overflow { Err(Error::Overflow) } else { Ok(()) };
    }
    for (i, &g) in groups.iter().enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "within batch")]
        let row = kept.row(i as u32);
        let ok = !col.is_null(row);
        let slot = at_mut!(pairs, g as usize);
        let (s, o) = slot[0].overflowing_add(*at!(words, row as usize) & mask(ok));
        slot[0] = s;
        slot[1] |= i64::from(ok);
        overflow |= o;
    }
    if overflow { Err(Error::Overflow) } else { Ok(()) }
}

fn update_int_avg(
    triples: &mut SmallVec<i64>,
    group_count: u32,
    groups: Option<&[u32]>,
    selection: &Selection,
    col: &ColumnView,
) -> Result<(), Error> {
    ensure_i64(triples, group_count as usize * 3)?;
    let (triples, _) = triples.as_chunks_mut::<3>();
    let Some(groups) = groups else {
        let (batch_sum, count) = sum_int_batch(col, selection);
        let slot = at_mut!(triples, 0);
        let cur = i128::from(slot[1]) << 64 | i128::from(slot[0].cast_unsigned());
        let next = cur + batch_sum;
        #[expect(clippy::cast_possible_truncation, reason = "split in two")]
        {
            slot[0] = next as i64;
            slot[1] = (next >> 64) as i64;
        }
        slot[2] += count;
        return Ok(());
    };
    let words = col.int64s();
    let has_nulls = col.has_nulls();
    let kept = selection.kept();
    for (i, &g) in groups.iter().enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "within batch")]
        let row = kept.row(i as u32);
        let ok = !has_nulls || !col.is_null(row);
        let slot = at_mut!(triples, g as usize);
        let cur = i128::from(slot[1]) << 64 | i128::from(slot[0].cast_unsigned());
        let next = cur + i128::from(*at!(words, row as usize) & mask(ok));
        #[expect(clippy::cast_possible_truncation, reason = "split in two")]
        {
            slot[0] = next as i64;
            slot[1] = (next >> 64) as i64;
        }
        slot[2] += i64::from(ok);
    }
    Ok(())
}

// =============================================================================
// MIN and MAX
// =============================================================================

/// `MIN(x)`: the least of a group's values that aren't null, or null if it has
/// none.
pub struct Min;

impl Min {
    /// `MIN(x)` of a column of type `input`.
    #[expect(clippy::new_ret_no_self, reason = "built-in aggregates share `BuiltinAggregate`")]
    pub fn new(input: DataType) -> BuiltinAggregate {
        BuiltinAggregate(AggregateKind::Extreme(Extreme { input, max: false }))
    }
}

/// `MAX(x)`: the greatest of a group's values that aren't null, or null if it
/// has none.
pub struct Max;

impl Max {
    /// `MAX(x)` of a column of type `input`.
    #[expect(clippy::new_ret_no_self, reason = "built-in aggregates share `BuiltinAggregate`")]
    pub fn new(input: DataType) -> BuiltinAggregate {
        BuiltinAggregate(AggregateKind::Extreme(Extreme { input, max: true }))
    }
}

/// `MIN` or `MAX`, of any type.
#[derive(Clone, Copy)]
struct Extreme {
    /// The type of its values.
    input: DataType,
    /// Whether it's `MAX`.
    max: bool,
}

impl Extreme {
    fn flip(self) -> u64 {
        if self.max { 1 << 63 } else { !(1 << 63) }
    }

    #[inline]
    fn decode(self, state: u64) -> i64 {
        let key = (state ^ self.flip()).cast_signed();
        if self.input == DataType::Float64 { key_to_float(key) } else { key }
    }

    #[inline]
    fn beats(self, candidate: &[u8], current: &[u8]) -> bool {
        let wanted = if self.max { Ordering::Greater } else { Ordering::Less };
        candidate.cmp(current) == wanted
    }

    fn store_string(
        self,
        bytes: &mut SmallVec<u8>,
        ranges: &mut SmallVec<u32>,
        group: usize,
        candidate: &[u8],
    ) -> Result<(), Error> {
        let base = group * 2;
        let (off, cur_len) = (*at!(ranges, base), *at!(ranges, base + 1));
        let better = cur_len == NO_STRING
            || self.beats(candidate, at!(bytes, off as usize..off as usize + cur_len as usize));
        if better {
            let Ok(new_off) = u32::try_from(bytes.len()) else {
                return Err(Error::OutOfMemory);
            };
            let Ok(new_len) = u32::try_from(candidate.len()) else {
                return Err(Error::OutOfMemory);
            };
            bytes.extend_from_slice(candidate)?;
            *at_mut!(ranges, base) = new_off;
            *at_mut!(ranges, base + 1) = new_len;
        }
        Ok(())
    }

    #[inline(never)]
    fn update_strings(
        self,
        bytes: &mut SmallVec<u8>,
        ranges: &mut SmallVec<u32>,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        col: &ColumnView,
    ) -> Result<(), Error> {
        let len = selection.len();
        let strings = col.values().strings();
        let form = col.form();
        let has_nulls = col.has_nulls();
        let kept = selection.kept();
        let string_at = |row: u32| -> &[u8] {
            let idx = match form {
                Form::Flat => row as usize,
                Form::Constant => 0,
                Form::Dictionary(indices) => *at!(indices, row as usize) as usize,
                Form::Sequence(_) => failed!(),
            };
            strings.get(idx)
        };
        let need = group_count as usize * 2;
        while ranges.len() < need {
            ranges.push(0)?;
            ranges.push(NO_STRING)?;
        }
        for i in 0..len {
            let row = kept.row(i);
            if !has_nulls || !col.is_null(row) {
                let g = groups.map_or(0, |gs| *at!(gs, i as usize) as usize);
                self.store_string(bytes, ranges, g, string_at(row))?;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn update_numeric(
        self,
        pairs: &mut SmallVec<i64>,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        col: &ColumnView,
    ) -> Result<(), Error> {
        ensure_i64(pairs, group_count as usize * 2)?;
        let len = selection.len();
        let has_nulls = col.has_nulls();
        let kept = selection.kept();
        let flip = self.flip();
        let (ints, floats) = if self.input == DataType::Float64 {
            (&[][..], col.float64s())
        } else {
            (col.int64s(), &[][..])
        };
        let (pairs, _) = pairs.as_chunks_mut::<2>();
        for i in 0..len {
            let row = kept.row(i);
            let ok = !has_nulls || !col.is_null(row);
            let key = if self.input == DataType::Float64 {
                float_to_key(at!(floats, row as usize).to_bits().cast_signed())
            } else {
                *at!(ints, row as usize)
            };
            let encoded = (key.cast_unsigned() ^ flip) & mask(ok).cast_unsigned();
            let g = groups.map_or(0, |gs| *at!(gs, i as usize) as usize);
            let slot = at_mut!(pairs, g);
            slot[0] = slot[0].cast_unsigned().max(encoded).cast_signed();
            slot[1] |= i64::from(ok);
        }
        Ok(())
    }
}

/// Shared implementation of `COUNT`, `SUM`, `AVG`, `MIN`, and `MAX`.
#[derive(Clone, Copy)]
pub struct BuiltinAggregate(AggregateKind);

#[derive(Clone, Copy)]
enum AggregateKind {
    Count { rows: bool },
    Summation { double: bool, mean: bool },
    Extreme(Extreme),
}

impl BuiltinAggregate {
    fn summation(input: DataType, mean: bool) -> Option<BuiltinAggregate> {
        match input {
            DataType::Int64 => {
                Some(BuiltinAggregate(AggregateKind::Summation { double: false, mean }))
            }
            DataType::Float64 => {
                Some(BuiltinAggregate(AggregateKind::Summation { double: true, mean }))
            }
            DataType::String => None,
        }
    }
}

pub enum BuiltinAggregateState {
    Words(SmallVec<i64>),
    Strings { bytes: SmallVec<u8>, ranges: SmallVec<u32> },
}

fn finish_strings(
    context: &mut EvalContext,
    bytes: &[u8],
    ranges: &[u32],
    groups: &[u32],
) -> Result<ColumnView, Error> {
    let rows = groups.len();
    let range_of = |g: u32| -> Option<(usize, usize)> {
        let base = g as usize * 2;
        let len = ranges.get(base + 1).copied()?;
        (len != NO_STRING).then(|| (*at!(ranges, base) as usize, len as usize))
    };
    let mut total_bytes = 4_usize;
    for &g in groups {
        if let Some((_, len)) = range_of(g) {
            total_bytes += 4 + len;
        }
    }
    let mut builder = StringsBuilder::new(context, rows, total_bytes)?;
    let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
    valid.fill(0);
    let mut nulls = false;
    let bits = BitSlice::of_mut(valid.written_mut());
    for (i, &g) in groups.iter().enumerate() {
        if let Some((off, len)) = range_of(g) {
            builder.push(at!(bytes, off..off + len));
            bits.set(i);
        } else {
            builder.push_empty();
            nulls = true;
        }
    }
    let validity = nulls.then(|| valid.finish());
    Ok(builder.finish(context, validity)?)
}

impl BuiltinAggregate {
    /// Adds the state of a group, `before`, to the next one's, `words`.
    #[inline]
    fn add(self, before: &[i64], words: &mut [i64]) -> Result<(), Error> {
        let (&[a, seen, ..], [b, now, ..]) = (before, &mut *words) else {
            *at_mut!(words, 0) += *at!(before, 0);
            return Ok(());
        };
        match self.0 {
            AggregateKind::Count { .. } => failed!(),
            AggregateKind::Summation { double: true, .. } => {
                let sum = f64::from_bits(a.cast_unsigned()) + f64::from_bits(b.cast_unsigned());
                *b = sum.to_bits().cast_signed();
                *now += seen;
            }
            AggregateKind::Summation { double: false, mean: false } => {
                *b = b.checked_add(a).ok_or(Error::Overflow)?;
                *now |= seen;
            }
            AggregateKind::Summation { double: false, mean: true } => {
                let wide =
                    |low: i64, high: i64| i128::from(high) << 64 | i128::from(low.cast_unsigned());
                let next = wide(a, seen) + wide(*b, *now);
                #[expect(clippy::cast_possible_truncation, reason = "split in two")]
                {
                    *b = next as i64;
                    *now = (next >> 64) as i64;
                }
                *at_mut!(words, 2) += *at!(before, 2);
            }
            AggregateKind::Extreme(_) => {
                *b = b.cast_unsigned().max(a.cast_unsigned()).cast_signed();
                *now |= seen;
            }
        }
        Ok(())
    }

    /// How many words a group's state is.
    fn width(self) -> usize {
        match self.0 {
            AggregateKind::Count { .. } => 1,
            AggregateKind::Summation { double: false, mean: true } => 3,
            _ => 2,
        }
    }
}

impl Aggregate for BuiltinAggregate {
    type State = BuiltinAggregateState;

    fn info(&self) -> AggregateInfo {
        match self.0 {
            AggregateKind::Count { rows } => AggregateInfo {
                output: DataType::Int64,
                nullable: false,
                ignores_distinct: false,
                from_summary: rows.then_some(SummaryValue::Rows),
            },
            AggregateKind::Summation { double, mean } => AggregateInfo {
                output: if double || mean { DataType::Float64 } else { DataType::Int64 },
                nullable: true,
                ignores_distinct: false,
                from_summary: None,
            },
            AggregateKind::Extreme(e) => AggregateInfo {
                output: e.input,
                nullable: true,
                ignores_distinct: true,
                from_summary: Some(if e.max { SummaryValue::Max } else { SummaryValue::Min }),
            },
        }
    }

    fn open(&self, env: &Env) -> Result<BuiltinAggregateState, AllocError> {
        if matches!(self.0, AggregateKind::Extreme(e) if e.input == DataType::String) {
            Ok(BuiltinAggregateState::Strings {
                bytes: SmallVec::new(env, STRING_BYTES_MAX)?,
                ranges: SmallVec::new(env, GROUPS_MAX * 2)?,
            })
        } else {
            Ok(BuiltinAggregateState::Words(SmallVec::new(env, GROUPS_MAX * 4)?))
        }
    }

    fn update(
        &self,
        _: &mut EvalContext,
        state: &mut BuiltinAggregateState,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        arguments: &[&ColumnView],
    ) -> Result<(), Error> {
        if selection.is_empty() {
            return Ok(());
        }
        match state {
            BuiltinAggregateState::Strings { bytes, ranges } => {
                let AggregateKind::Extreme(e) = self.0 else { failed!() };
                let Some(&col) = arguments.first() else { failed!() };
                e.update_strings(bytes, ranges, group_count, groups, selection, col)
            }
            BuiltinAggregateState::Words(words) => match self.0 {
                AggregateKind::Count { rows } => {
                    update_count(rows, words, group_count, groups, selection, arguments)
                }
                AggregateKind::Summation { double, mean } => {
                    let Some(&col) = arguments.first() else { failed!() };
                    if double {
                        update_float_sum(words, group_count, groups, selection, col)
                    } else if mean {
                        update_int_avg(words, group_count, groups, selection, col)
                    } else {
                        update_int_sum(words, group_count, groups, selection, col)
                    }
                }
                AggregateKind::Extreme(e) => {
                    let Some(&col) = arguments.first() else { failed!() };
                    e.update_numeric(words, group_count, groups, selection, col)
                }
            },
        }
    }

    fn accumulate(
        &self,
        state: &mut BuiltinAggregateState,
        group_count: u32,
        starts: &[u32],
    ) -> Result<(), Error> {
        let mut starts = starts.iter().copied().peekable();
        let groups = (0..group_count).filter(|&group| starts.next_if_eq(&group).is_none());
        match state {
            BuiltinAggregateState::Words(words) => {
                let width = self.width();
                ensure_i64(words, group_count as usize * width)?;
                for group in groups {
                    let (before, rest) =
                        at_mut!(words, (group as usize - 1) * width..).split_at_mut(width);
                    self.add(before, at_mut!(rest, ..width))?;
                }
            }
            BuiltinAggregateState::Strings { bytes, ranges } => {
                let AggregateKind::Extreme(e) = self.0 else { failed!() };
                for group in groups {
                    let (before, at) = (group as usize * 2 - 2, group as usize * 2);
                    let [off, len, now_off, now_len] =
                        [before, before + 1, at, at + 1].map(|i| *at!(ranges, i));
                    let text =
                        |off: u32, len: u32| at!(bytes, off as usize..off as usize + len as usize);
                    if len != NO_STRING
                        && (now_len == NO_STRING || e.beats(text(off, len), text(now_off, now_len)))
                    {
                        *at_mut!(ranges, at) = off;
                        *at_mut!(ranges, at + 1) = len;
                    }
                }
            }
        }
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut EvalContext,
        state: &mut BuiltinAggregateState,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        match state {
            BuiltinAggregateState::Strings { bytes, ranges } => {
                finish_strings(context, bytes, ranges, groups)
            }
            BuiltinAggregateState::Words(words) => match self.0 {
                AggregateKind::Count { .. } => {
                    finish_words(context, DataType::Int64, groups, &mut |g| {
                        Some(words.get(g as usize).copied().unwrap_or(0))
                    })
                }
                AggregateKind::Summation { double: true, mean } => {
                    finish_words(context, DataType::Float64, groups, &mut |g| {
                        let base = g as usize * 2;
                        let count = words.get(base + 1).copied().unwrap_or(0);
                        if count == 0 {
                            return None;
                        }
                        let sum = f64::from_bits(at!(words, base).cast_unsigned());
                        #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                        let value = if mean { sum / (count as f64) } else { sum };
                        Some(value.to_bits().cast_signed())
                    })
                }
                AggregateKind::Summation { mean: true, .. } => {
                    finish_words(context, DataType::Float64, groups, &mut |g| {
                        let base = g as usize * 3;
                        let count = words.get(base + 2).copied().unwrap_or(0);
                        if count == 0 {
                            return None;
                        }
                        let sum = i128::from(*at!(words, base + 1)) << 64
                            | i128::from(at!(words, base).cast_unsigned());
                        #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                        Some(((sum as f64) / (count as f64)).to_bits().cast_signed())
                    })
                }
                AggregateKind::Summation { .. } => {
                    finish_words(context, DataType::Int64, groups, &mut |g| {
                        let base = g as usize * 2;
                        (words.get(base + 1).copied().unwrap_or(0) != 0).then(|| *at!(words, base))
                    })
                }
                AggregateKind::Extreme(e) => finish_words(context, e.input, groups, &mut |g| {
                    let base = g as usize * 2;
                    (words.get(base + 1).copied().unwrap_or(0) != 0)
                        .then(|| e.decode(at!(words, base).cast_unsigned()))
                }),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::string::String;
    use std::vec::Vec;

    use pipit_kernel::Error;
    use pipit_kernel::batch::{ColumnView, DataType, EvalContext, StringsBuilder};
    use pipit_kernel::query::Session;
    use pipit_kernel::table::{Catalog, DynScannable, Table};
    use pipit_pipesql::stages::{AGGREGATION, RELATIONAL};
    use pipit_syntax::compile::compile;
    use pipit_syntax::registry::Registry;

    use crate::AGGREGATE_FUNCTIONS;

    static PIPESQL: pipit_pipesql::PipeSql =
        pipit_pipesql::PipeSql::new(&[RELATIONAL, AGGREGATION]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL]).with_aggregates(&[AGGREGATE_FUNCTIONS]);

    struct Tables(DynScannable<'static>);

    impl Catalog for Tables {
        fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
            (name == "t").then_some(&self.0)
        }
    }

    fn run(table: Table, query: &str) -> Result<Vec<Vec<String>>, Error> {
        let catalog = Tables(DynScannable::new(pipit_testing::env(), table).unwrap());
        let mut session = Session::new(pipit_testing::env());
        let plan = compile(pipit_testing::env(), &REGISTRY, &catalog, query.as_bytes()).unwrap();
        let prepared = session.prepare(plan)?;
        let mut rows = prepared.run(&mut session)?;
        let mut out = Vec::new();
        while let Some(batch) = rows.next()? {
            for i in 0..batch.selection().len() {
                let row = batch.selection().kept().row(i);
                let mut r = Vec::new();
                for col_info in prepared.columns() {
                    let col = batch.column(col_info.position);
                    r.push(match col.data_type() {
                        _ if col.is_null(row) => String::from("null"),
                        DataType::Int64 => std::format!("{}", col.int64s()[row as usize]),
                        DataType::Float64 => std::format!("{:?}", col.float64s()[row as usize]),
                        DataType::String => String::from(
                            core::str::from_utf8(col.string_values().get(row as usize)).unwrap(),
                        ),
                    });
                }
                out.push(r);
            }
        }
        Ok(out)
    }

    #[test]
    fn sums_averages_and_extremes() {
        let env = pipit_testing::env();
        let ctx = &mut EvalContext::new(env);
        let keys =
            ColumnView::from_int64s(ctx, [Some(1), Some(1), Some(2), Some(2)].into_iter()).unwrap();
        let vals = ColumnView::from_int64s(
            ctx,
            [Some(i64::MAX), Some(i64::MAX), Some(10), None].into_iter(),
        )
        .unwrap();
        let mut fbuf = ctx.values::<f64>(4).unwrap();
        fbuf.extend_from_slice(&[-0.0, f64::NAN, -2.5, 3.5]);
        let floats = ColumnView::new(ctx, DataType::Float64, fbuf.finish(), None).unwrap();
        let mut sb = StringsBuilder::new(ctx, 4, 32).unwrap();
        for text in ["b", "a", "z", "m"] {
            sb.push(text.as_bytes());
        }
        let strs = sb.finish(ctx, None).unwrap();
        let cols = &[
            ("k", DataType::Int64),
            ("v", DataType::Int64),
            ("f", DataType::Float64),
            ("s", DataType::String),
        ];

        // AVG past i64::MAX succeeds; SUM past i64::MAX overflows.
        let table =
            Table::new(env, cols, &[&[keys.clone(), vals.clone(), floats.clone(), strs.clone()]])
                .unwrap();
        let res =
            run(table, "FROM t |> AGGREGATE AVG(v) AS a, COUNT(*) AS c, COUNT(v) AS cv").unwrap();
        assert_eq!(res[0][1], "4");
        assert_eq!(res[0][2], "3");
        let avg: f64 = res[0][0].parse().unwrap();
        #[expect(clippy::cast_precision_loss, reason = "test check")]
        let expected = (i64::MAX as f64 * 2.0 + 10.0) / 3.0;
        assert!((avg - expected).abs() < 1e10);

        let table =
            Table::new(env, cols, &[&[keys.clone(), vals.clone(), floats.clone(), strs.clone()]])
                .unwrap();
        assert_eq!(run(table, "FROM t |> AGGREGATE SUM(v) AS s"), Err(Error::Overflow));

        // Grouped MIN/MAX on floats (with NaN/-0.0) and strings.
        let table = Table::new(env, cols, &[&[keys, vals, floats, strs]]).unwrap();
        let res = run(
            table,
            "FROM t |> AGGREGATE MIN(f) AS mf, MAX(f) AS xf, MIN(s) AS ms, MAX(s) AS xs GROUP BY k |> ORDER BY k",
        )
        .unwrap();
        assert_eq!(res, [["1", "0.0", "NaN", "a", "b"], ["2", "-2.5", "3.5", "m", "z"]]);
    }
}
