//! The built-in aggregate functions: `COUNT`, `SUM`, `AVG`, `MIN` and
//! `MAX`, each an `AggregateFunction` bound to the type it reads.

use core::cmp::Ordering;

use crate::aggregate::{
    AggregateBatch, AggregateFunction, AggregateInfo, AggregateReads, AggregateStates, SummaryValue,
};
use crate::allocator::AllocError;
use crate::buffer::Unwritten;
use crate::column::{ColumnView, DataType, Form};
use crate::containers::BitSlice;
use crate::context::Context;
use crate::error::Error;
use crate::group_table::write_strings;
use crate::ordered::{double, key_if, mask, ordered_if};
use crate::string_pool::Id;

// =============================================================================
// COUNT
// =============================================================================

/// `COUNT(x)`: how many of a group's rows hold a value, or `COUNT(*)`: how
/// many rows it holds.
#[derive(Clone, Copy)]
pub struct Count {
    /// Whether it counts rows, as `COUNT(*)`, rather than values.
    rows: bool,
}

impl Count {
    /// `COUNT(x)` of values of `input`, of any type, or `COUNT(*)` if
    /// `None`.
    pub fn new(input: Option<DataType>) -> Count {
        Count { rows: input.is_none() }
    }
}

impl AggregateFunction for Count {
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: DataType::Int64,
            nullable: false,
            ignores_distinct: false,
            from_summary: self.rows.then_some(SummaryValue::Rows),
            state_words: 1,
            reads: if self.rows { AggregateReads::Nothing } else { AggregateReads::Nulls },
            tracks_seen: false,
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &AggregateBatch,
        states: AggregateStates,
    ) -> Result<(), Error> {
        let mut words = states.words;
        let Some(groups) = input.groups else {
            let count = if self.rows {
                i64::try_from(input.rows).unwrap_or(0)
            } else {
                input.count_valid()
            };
            *at_mut!(words.get_mut(0), 0) += count;
            return Ok(());
        };
        if self.rows {
            words.each_mut(groups, 1, core::iter::repeat(()), |count, ()| *at_mut!(count, 0) += 1);
            return Ok(());
        }
        let groups = at!(groups, ..input.rows);
        let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(input.rows));
        let rows = (0..input.rows).map(move |row| valid.is_none_or(|valid| valid.get(row)));
        words.each_mut(groups, 1, rows, |count, valid| *at_mut!(count, 0) += i64::from(valid));
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        states.finish(context, DataType::Int64, groups, &|_| {})
    }
}

// =============================================================================
// SUM
// =============================================================================

/// `SUM(x)`: the total of a group's values, null if it holds none.
#[derive(Clone, Copy)]
pub struct Sum {
    /// Whether its values are doubles, rather than integers.
    double: bool,
}

impl Sum {
    /// `SUM(x)` of values of `input`, or `None` if it doesn't add them.
    pub fn new(input: DataType) -> Option<Sum> {
        match input {
            DataType::Int64 => Some(Sum { double: false }),
            DataType::Float64 => Some(Sum { double: true }),
            DataType::String => None,
        }
    }
}

impl AggregateFunction for Sum {
    /// An integer total's state is the total, whether its group has seen a
    /// value kept apart. A double's is as `AVG`'s.
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: if self.double { DataType::Float64 } else { DataType::Int64 },
            nullable: true,
            ignores_distinct: false,
            from_summary: None,
            state_words: if self.double { DOUBLE_WORDS } else { 1 },
            reads: AggregateReads::Values,
            tracks_seen: !self.double,
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &AggregateBatch,
        mut states: AggregateStates,
    ) -> Result<(), Error> {
        if self.double {
            Avg::update_doubles(input, states);
            return Ok(());
        }
        let mut overflow = false;
        if let Some(groups) = input.groups {
            states.scatter::<true>(input, groups, 1, |total, value, valid| {
                // A null row's value is added too, masked out, to avoid a
                // branch.
                let (sum, o) = at!(total, 0).overflowing_add(value & mask(valid));
                (*at_mut!(total, 0), overflow) = (sum, overflow | o);
            });
        } else {
            let sum = i64::try_from(input.sum());
            let (total, o) = states.word(0).overflowing_add(sum.unwrap_or(0));
            *states.word_mut(0) = total;
            overflow = sum.is_err() || o;
            states.mark(0, input.count_valid() != 0);
        }
        if overflow { Err(Error::Overflow) } else { Ok(()) }
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.double {
            return Avg::finalize_doubles(context, &states, groups, false);
        }
        states.finish(context, DataType::Int64, groups, &|_| {})
    }
}

// =============================================================================
// AVG
// =============================================================================

/// `AVG(x)`: the mean of a group's values, a double, null if it holds none.
#[derive(Clone, Copy)]
pub struct Avg {
    /// Whether its values are doubles, rather than integers.
    double: bool,
}

impl Avg {
    /// `AVG(x)` of values of `input`, or `None` if it doesn't average them.
    pub fn new(input: DataType) -> Option<Avg> {
        match input {
            DataType::Int64 => Some(Avg { double: false }),
            DataType::Float64 => Some(Avg { double: true }),
            DataType::String => None,
        }
    }

    /// The two words of an integer state's sum, low then high, as one.
    fn sum(state: &[i64]) -> i128 {
        i128::from(*at!(state, 1)) << 64 | i128::from(at!(state, 0).cast_unsigned())
    }

    /// Writes `sum` to an integer state's two words.
    fn set_sum(state: &mut [i64], sum: i128) {
        #[expect(clippy::cast_possible_truncation, reason = "split in two")]
        at_mut!(state, ..2).copy_from_slice(&[sum as i64, (sum >> 64) as i64]);
    }

    /// Adds `input`'s doubles to `SUM` or `AVG` states of doubles: a `SUM`
    /// of doubles keeps `AVG`'s state.
    fn update_doubles(input: &AggregateBatch, states: AggregateStates) {
        let Some(groups) = input.groups else {
            let mut words = states.words;
            let state = at_mut!(words.get_mut(0), ..DOUBLE_WORDS);
            let total = double(*at!(state, 0), true) + input.double_sum();
            *at_mut!(state, 0) = total.to_bits().cast_signed();
            *at_mut!(state, 1) += input.count_valid();
            return;
        };
        states.scatter::<false>(input, groups, DOUBLE_WORDS, |state, value, valid| {
            let sum = double(*at!(state, 0), true) + double(value, valid);
            *at_mut!(state, 0) = sum.to_bits().cast_signed();
            *at_mut!(state, 1) += i64::from(valid);
        });
    }

    /// Each of `groups`' total of doubles, or mean if `mean`.
    fn finalize_doubles(
        context: &mut Context,
        states: &AggregateStates,
        groups: &[u32],
        mean: bool,
    ) -> Result<ColumnView, Error> {
        states.finish(context, DataType::Float64, groups, &|results| {
            results.clear_empty(DOUBLE_WORDS);
            results.map(|[sum, count]: [i64; DOUBLE_WORDS]| {
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let count = if mean { count as f64 } else { 1.0 };
                (double(sum, true) / count).to_bits().cast_signed()
            });
        })
    }
}

/// How many words a `SUM` or `AVG` of doubles keeps: the total's bits, then
/// how many values it's of, which is 0 for a null result.
const DOUBLE_WORDS: usize = 2;

/// Where the count is in an integer `Avg` state.
const AVG_COUNT: usize = 2;

impl AggregateFunction for Avg {
    /// An integer mean's state is the sum, in two words, low then high, so
    /// it can't overflow, then how many values there are: a mean fits where
    /// the sum it's of may not, as with `AVG(UserID)` over ClickBench's 100M
    /// rows. A double's is the total, then the count.
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: DataType::Float64,
            nullable: true,
            ignores_distinct: false,
            from_summary: None,
            state_words: if self.double { DOUBLE_WORDS } else { AVG_COUNT + 1 },
            reads: AggregateReads::Values,
            tracks_seen: false,
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &AggregateBatch,
        states: AggregateStates,
    ) -> Result<(), Error> {
        if self.double {
            Avg::update_doubles(input, states);
            return Ok(());
        }
        let Some(groups) = input.groups else {
            let mut words = states.words;
            let state = at_mut!(words.get_mut(0), ..=AVG_COUNT);
            Avg::set_sum(state, Avg::sum(state) + input.sum());
            *at_mut!(state, AVG_COUNT) += input.count_valid();
            return Ok(());
        };
        states.scatter::<false>(input, groups, AVG_COUNT + 1, |state, value, valid| {
            Avg::set_sum(state, Avg::sum(state) + i128::from(value & mask(valid)));
            *at_mut!(state, AVG_COUNT) += i64::from(valid);
        });
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.double {
            return Avg::finalize_doubles(context, &states, groups, true);
        }
        states.finish(context, DataType::Float64, groups, &|results| {
            results.clear_empty(AVG_COUNT + 1);
            results.map(|state @ [low, high, count]: [i64; AVG_COUNT + 1]| {
                // i128 to f64 is a slow library call, and few sums need it.
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let sum = if high == low >> 63 { low as f64 } else { Avg::sum(&state) as f64 };
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let mean = sum / count as f64;
                mean.to_bits().cast_signed()
            });
        })
    }
}

// =============================================================================
// MIN and MAX
// =============================================================================

/// `MIN(x)`: a group's least value, null if it holds none.
#[derive(Clone, Copy)]
pub struct Min(Extreme);

impl Min {
    /// `MIN(x)` of values of `input`, of any type.
    pub fn new(input: DataType) -> Min {
        Min(Extreme { input, max: false })
    }
}

/// `MAX(x)`: a group's greatest value, null if it holds none.
#[derive(Clone, Copy)]
pub struct Max(Extreme);

impl Max {
    /// `MAX(x)` of values of `input`, of any type.
    pub fn new(input: DataType) -> Max {
        Max(Extreme { input, max: true })
    }
}

impl AggregateFunction for Min {
    fn info(&self) -> AggregateInfo {
        self.0.info()
    }

    fn update(
        &self,
        context: &mut Context,
        input: &AggregateBatch,
        states: AggregateStates,
    ) -> Result<(), Error> {
        self.0.update(context, input, states)
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, &states, groups)
    }
}

impl AggregateFunction for Max {
    fn info(&self) -> AggregateInfo {
        self.0.info()
    }

    fn update(
        &self,
        context: &mut Context,
        input: &AggregateBatch,
        states: AggregateStates,
    ) -> Result<(), Error> {
        self.0.update(context, input, states)
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, &states, groups)
    }
}

/// `MIN` or `MAX`. Of numbers, the state is the value, its bits flipped by
/// a mask chosen so that, as unsigned words, the larger state is the value
/// wanted and zero is below every value: a zeroed state holds nothing, and
/// states merge by unsigned maximum. A double's bits are first made to
/// order as an integer's, with `key_if`.
///
/// Of strings, the state is the string's id in the run's pool, 0 for none,
/// so it needs no seen bytes. While a batch is read, it's instead
/// `BATCH_ROW` and the row of the batch's best so far, and only each group's
/// best of the batch is interned, so strings beaten within it never are.
#[derive(Clone, Copy)]
struct Extreme {
    /// The type of its values.
    input: DataType,
    /// Whether it's `MAX`.
    max: bool,
}

/// Marks a string `Extreme`'s state that holds a row of the batch being read.
const BATCH_ROW: i64 = 1 << 32;

impl Extreme {
    fn info(self) -> AggregateInfo {
        let strings = self.input == DataType::String;
        AggregateInfo {
            output: self.input,
            nullable: true,
            ignores_distinct: true,
            from_summary: Some(if self.max { SummaryValue::Max } else { SummaryValue::Min }),
            state_words: 1,
            reads: if strings { AggregateReads::Strings } else { AggregateReads::Values },
            tracks_seen: !strings,
        }
    }

    /// What a number's bits are flipped by. Min flips every bit but the
    /// sign, so the least value is the greatest word; max flips the sign, so
    /// words order as the values do.
    fn mask(self) -> u64 {
        if self.max { 1 << 63 } else { !(1 << 63) }
    }

    fn double(self) -> bool {
        self.input == DataType::Float64
    }

    /// `value` as a state, or zero if not `valid`.
    fn encode(self, value: i64, valid: bool) -> u64 {
        (key_if(value, self.double()).cast_unsigned() ^ self.mask()) & mask(valid).cast_unsigned()
    }

    /// The value `state` holds.
    fn decode(self, state: i64) -> i64 {
        ordered_if((state.cast_unsigned() ^ self.mask()).cast_signed(), self.double())
    }

    fn update(
        self,
        context: &mut Context,
        input: &AggregateBatch,
        mut states: AggregateStates,
    ) -> Result<(), Error> {
        if self.input == DataType::String {
            return self.update_strings(context, input, states);
        }
        let Some(groups) = input.groups else {
            let mut best = states.word(0).cast_unsigned();
            for (row, &value) in input.values().iter().enumerate() {
                best = best.max(self.encode(value, input.is_valid(row)));
            }
            *states.word_mut(0) = best.cast_signed();
            states.mark(0, input.count_valid() != 0);
            return Ok(());
        };
        states.scatter::<true>(input, groups, 1, |state, value, valid| {
            let state = at_mut!(state, 0);
            *state = state.cast_unsigned().max(self.encode(value, valid)).cast_signed();
        });
        Ok(())
    }

    fn update_strings(
        self,
        context: &mut Context,
        input: &AggregateBatch,
        mut states: AggregateStates,
    ) -> Result<(), Error> {
        let Some((column, select)) = input.strings else { failed!() };
        check!(column.data_type() == DataType::String);
        let values = column.values();
        let strings = values.strings();
        let form = column.form();
        let indices = match form {
            Form::Flat => None,
            Form::Dictionary(indices) => Some(indices),
            Form::Constant | Form::Sequence(_) => failed!(),
        };
        // The string at batch row `row`, or `None` if it's null.
        let string = |row: usize| {
            let value = indices.map_or(row, |indices| *at!(indices, row) as usize);
            #[expect(clippy::cast_possible_truncation, reason = "a batch's value")]
            (!values.is_null(value as u32)).then(|| strings.get(value))
        };
        // Of one group, only a dictionary's first row of each entry need be
        // compared, if it has no more entries than rows.
        let (groups, mut rows) = (input.groups, input.rows);
        let mut firsts = None;
        if let Form::Dictionary(indices) = form
            && groups.is_none()
            && values.len() as usize <= rows
        {
            let entries = values.len() as usize;
            let firsts = firsts.insert(context.indices::<u32>(rows)?);
            Extreme::first_rows(context, indices, entries, select, rows, firsts)?;
            rows = firsts.written().len();
        }
        let firsts = firsts.as_ref().map(Unwritten::written);
        let wanted = if self.max { Ordering::Greater } else { Ordering::Less };
        let mut touched = context.indices::<u32>(rows)?;
        let env = context.env();
        let pool = context.string_pool()?;
        for i in 0..rows {
            let row = match firsts {
                Some(firsts) => *at!(firsts, i) as usize,
                None if select.is_empty() => i,
                None => usize::from(*at!(select, i)),
            };
            let Some(candidate) = string(row) else { continue };
            let group = groups.map_or(0, |groups| *at!(groups, i));
            let state = *states.word_mut(group);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a row or an id"
            )]
            let best = if state & BATCH_ROW != 0 {
                string((state & !BATCH_ROW) as usize)
            } else {
                pool.get(Id::raw(state as u32))
            };
            if best.is_none_or(|best| candidate.cmp(best) == wanted) {
                if state & BATCH_ROW == 0 {
                    touched.push(group);
                }
                #[expect(clippy::cast_possible_wrap, reason = "a batch's row")]
                let row = row as i64;
                *states.word_mut(group) = BATCH_ROW | row;
            }
        }
        for &group in touched.written() {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a row")]
            let row = (states.word(group) & !BATCH_ROW) as usize;
            *states.word_mut(group) = i64::from(pool.intern_string(env, string(row))?.raw_id());
        }
        Ok(())
    }

    /// Writes to `firsts` the first of the `rows` rows `select` keeps, all
    /// if it's empty, that holds each entry `indices` reads from `entries`.
    fn first_rows(
        context: &mut Context,
        indices: &[u32],
        entries: usize,
        select: &[u16],
        rows: usize,
        firsts: &mut Unwritten<u32>,
    ) -> Result<(), AllocError> {
        let mut seen = context.small::<u8>(entries.div_ceil(8))?;
        seen.fill(0);
        let seen = seen.written_mut();
        for i in 0..rows {
            let row = if select.is_empty() { i } else { usize::from(*at!(select, i)) };
            let entry = *at!(indices, row) as usize;
            let bit = 1 << (entry % 8);
            let byte = at_mut!(seen, entry / 8);
            if *byte & bit == 0 {
                *byte |= bit;
                #[expect(clippy::cast_possible_truncation, reason = "a batch's row")]
                firsts.push(row as u32);
            }
        }
        Ok(())
    }

    fn finalize(
        self,
        context: &mut Context,
        states: &AggregateStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.input == DataType::String {
            let mut ids = context.values::<i64>(groups.len())?;
            states.gather(groups, 1, &mut ids);
            return write_strings(context, ids.written());
        }
        states.finish(context, self.input, groups, &|results| {
            results.map(|[state]: [i64; 1]| self.decode(state));
        })
    }
}
