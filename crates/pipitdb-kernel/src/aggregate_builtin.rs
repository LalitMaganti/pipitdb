//! The built-in aggregate functions: `COUNT`, `SUM`, `AVG`, `MIN` and `MAX`.
//! Each is made for the type of the column it reads, and becomes a
//! `DynAggregate` through `From`.

use core::cmp::Ordering;

use crate::aggregate::{
    Accumulators, AggregateFunction, AggregateInfo, ColumnRead, GroupedValues, SummaryValue,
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

/// `COUNT(x)`: how many of a group's values aren't null. Or `COUNT(*)`: how
/// many rows the group has.
#[derive(Clone, Copy)]
pub struct Count {
    /// Whether it counts rows, as `COUNT(*)` does, rather than values.
    rows: bool,
}

impl Count {
    /// `COUNT(x)` of a column of type `input`, or `COUNT(*)` if `input` is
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
            accumulator_words: 1,
            reads: if self.rows { ColumnRead::Nothing } else { ColumnRead::Nulls },
            non_null_word: None,
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &GroupedValues,
        accumulators: Accumulators,
    ) -> Result<(), Error> {
        let mut words = accumulators.words;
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
        accumulators: Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        accumulators.finish(context, DataType::Int64, groups, None)
    }
}

// =============================================================================
// SUM
// =============================================================================

/// `SUM(x)`: the total of a group's values that aren't null, or null if it has
/// none.
#[derive(Clone, Copy)]
pub struct Sum {
    /// Whether its values are doubles, rather than integers.
    double: bool,
}

impl Sum {
    /// `SUM(x)` of a column of type `input`, or `None` for strings, which
    /// can't be summed.
    pub fn new(input: DataType) -> Option<Sum> {
        match input {
            DataType::Int64 => Some(Sum { double: false }),
            DataType::Float64 => Some(Sum { double: true }),
            DataType::String => None,
        }
    }
}

impl AggregateFunction for Sum {
    /// An integer `SUM`'s accumulator is the running total, then whether the
    /// group has had a value, once tracking. A double `SUM` keeps the same
    /// accumulator as a double `AVG`.
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: if self.double { DataType::Float64 } else { DataType::Int64 },
            nullable: true,
            ignores_distinct: false,
            from_summary: None,
            accumulator_words: if self.double { Avg::DOUBLE_WORDS } else { 2 },
            reads: ColumnRead::Values,
            non_null_word: (!self.double).then_some(1),
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &GroupedValues,
        mut accumulators: Accumulators,
    ) -> Result<(), Error> {
        if self.double {
            Avg::update_doubles(input, accumulators);
            return Ok(());
        }
        let (mut overflow, tracking) = (false, accumulators.tracking);
        if let Some(groups) = input.groups {
            accumulators.scatter(input, groups, 2, |total, value, valid| {
                // A null row's value is added too, masked out, to avoid a
                // branch.
                let (sum, o) = at!(total, 0).overflowing_add(value & mask(valid));
                (*at_mut!(total, 0), overflow) = (sum, overflow | o);
                if tracking {
                    *at_mut!(total, 1) |= i64::from(valid);
                }
            });
        } else {
            let sum = i64::try_from(input.sum());
            let total = at_mut!(accumulators.of(0), ..2);
            let (added, o) = at!(total, 0).overflowing_add(sum.unwrap_or(0));
            *at_mut!(total, 0) = added;
            overflow = sum.is_err() || o;
            if tracking {
                *at_mut!(total, 1) |= i64::from(input.count_valid() != 0);
            }
        }
        if overflow { Err(Error::Overflow) } else { Ok(()) }
    }

    fn finalize(
        &self,
        context: &mut Context,
        accumulators: Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.double {
            return Avg::finalize_doubles(context, &accumulators, groups, false);
        }
        // Until a null arrives, every group has a total, its first word.
        if !accumulators.tracking {
            return accumulators.finish(context, DataType::Int64, groups, None);
        }
        let result = |words: &[i64]| (*at!(words, 1) != 0).then(|| *at!(words, 0));
        accumulators.finish(context, DataType::Int64, groups, Some(&result))
    }
}

// =============================================================================
// AVG
// =============================================================================

/// `AVG(x)`: the mean of a group's values that aren't null, as a double, or
/// null if it has none.
#[derive(Clone, Copy)]
pub struct Avg {
    /// Whether its values are doubles, rather than integers.
    double: bool,
}

impl Avg {
    /// `AVG(x)` of a column of type `input`, or `None` for strings, which
    /// can't be averaged.
    pub fn new(input: DataType) -> Option<Avg> {
        match input {
            DataType::Int64 => Some(Avg { double: false }),
            DataType::Float64 => Some(Avg { double: true }),
            DataType::String => None,
        }
    }

    /// How many words an integer accumulator takes: the sum's low and high
    /// halves, then the count. The sum takes two words so it can't overflow:
    /// a mean can fit where its sum doesn't, as with `AVG(UserID)` over
    /// ClickBench's 100M rows.
    const INT_WORDS: usize = 3;

    /// Where an integer accumulator's count is.
    const INT_COUNT: usize = 2;

    /// How many words a double accumulator takes: the sum's bits, then the
    /// count. A count of 0 means the result is null.
    const DOUBLE_WORDS: usize = 2;

    /// An integer accumulator's sum, from its two words.
    fn sum(state: &[i64]) -> i128 {
        i128::from(*at!(state, 1)) << 64 | i128::from(at!(state, 0).cast_unsigned())
    }

    /// Writes `sum` into an integer accumulator's two words.
    fn set_sum(state: &mut [i64], sum: i128) {
        #[expect(clippy::cast_possible_truncation, reason = "split in two")]
        at_mut!(state, ..2).copy_from_slice(&[sum as i64, (sum >> 64) as i64]);
    }

    /// Adds `input`'s doubles to their groups' accumulators. Shared by `AVG`
    /// and `SUM` of doubles, which keep the same accumulator.
    fn update_doubles(input: &GroupedValues, accumulators: Accumulators) {
        let Some(groups) = input.groups else {
            let mut words = accumulators.words;
            let state = at_mut!(words.get_mut(0), ..Avg::DOUBLE_WORDS);
            let total = double(*at!(state, 0), true) + input.double_sum();
            *at_mut!(state, 0) = total.to_bits().cast_signed();
            *at_mut!(state, 1) += input.count_valid();
            return;
        };
        accumulators.scatter(input, groups, Avg::DOUBLE_WORDS, |state, value, valid| {
            let sum = double(*at!(state, 0), true) + double(value, valid);
            *at_mut!(state, 0) = sum.to_bits().cast_signed();
            *at_mut!(state, 1) += i64::from(valid);
        });
    }

    /// Each group's sum of doubles, or their mean if `mean`.
    fn finalize_doubles(
        context: &mut Context,
        accumulators: &Accumulators,
        groups: &[u32],
        mean: bool,
    ) -> Result<ColumnView, Error> {
        accumulators.finish(
            context,
            DataType::Float64,
            groups,
            Some(&|words| {
                let (sum, count) = (*at!(words, 0), *at!(words, 1));
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let divisor = if mean { count as f64 } else { 1.0 };
                (count != 0).then(|| (double(sum, true) / divisor).to_bits().cast_signed())
            }),
        )
    }
}

impl AggregateFunction for Avg {
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: DataType::Float64,
            nullable: true,
            ignores_distinct: false,
            from_summary: None,
            accumulator_words: if self.double { Avg::DOUBLE_WORDS } else { Avg::INT_WORDS },
            reads: ColumnRead::Values,
            non_null_word: None,
        }
    }

    fn update(
        &self,
        _: &mut Context,
        input: &GroupedValues,
        accumulators: Accumulators,
    ) -> Result<(), Error> {
        if self.double {
            Avg::update_doubles(input, accumulators);
            return Ok(());
        }
        let Some(groups) = input.groups else {
            let mut words = accumulators.words;
            let state = at_mut!(words.get_mut(0), ..=Avg::INT_COUNT);
            Avg::set_sum(state, Avg::sum(state) + input.sum());
            *at_mut!(state, Avg::INT_COUNT) += input.count_valid();
            return Ok(());
        };
        accumulators.scatter(input, groups, Avg::INT_WORDS, |state, value, valid| {
            Avg::set_sum(state, Avg::sum(state) + i128::from(value & mask(valid)));
            *at_mut!(state, Avg::INT_COUNT) += i64::from(valid);
        });
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        accumulators: Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.double {
            return Avg::finalize_doubles(context, &accumulators, groups, true);
        }
        accumulators.finish(
            context,
            DataType::Float64,
            groups,
            Some(&|words| {
                let (low, high, count) =
                    (*at!(words, 0), *at!(words, 1), *at!(words, Avg::INT_COUNT));
                // i128 to f64 is a slow library call, and few sums need it.
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let sum = if high == low >> 63 { low as f64 } else { Avg::sum(words) as f64 };
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let mean = sum / count as f64;
                (count != 0).then(|| mean.to_bits().cast_signed())
            }),
        )
    }
}

// =============================================================================
// MIN and MAX
// =============================================================================

/// `MIN(x)`: a group's least value that isn't null, or null if it has none.
#[derive(Clone, Copy)]
pub struct Min(Extreme);

impl Min {
    /// `MIN(x)` of a column of type `input`.
    pub fn new(input: DataType) -> Min {
        Min(Extreme { input, max: false })
    }
}

/// `MAX(x)`: a group's greatest value that isn't null, or null if it has none.
#[derive(Clone, Copy)]
pub struct Max(Extreme);

impl Max {
    /// `MAX(x)` of a column of type `input`.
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
        input: &GroupedValues,
        accumulators: Accumulators,
    ) -> Result<(), Error> {
        self.0.update(context, input, accumulators)
    }

    fn finalize(
        &self,
        context: &mut Context,
        accumulators: Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, &accumulators, groups)
    }
}

impl AggregateFunction for Max {
    fn info(&self) -> AggregateInfo {
        self.0.info()
    }

    fn update(
        &self,
        context: &mut Context,
        input: &GroupedValues,
        accumulators: Accumulators,
    ) -> Result<(), Error> {
        self.0.update(context, input, accumulators)
    }

    fn finalize(
        &self,
        context: &mut Context,
        accumulators: Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, &accumulators, groups)
    }
}

/// `MIN` or `MAX`, of any type.
///
/// For numbers, the accumulator is the value with its bits flipped by
/// `mask`, chosen so that, compared as unsigned words, the larger accumulator
/// holds the wanted value, so updating takes the larger of two; then whether
/// the group has had a value. Doubles' bits are first made to order as
/// integers' do, with `key_if`.
///
/// For strings, the accumulator is the string's id in the run's string pool,
/// 0 for none. While a batch is read, it may hold
/// `BATCH_ROW` plus the row of the batch's best string so far instead. Only
/// each group's best of the batch is interned, at the end of the batch, so
/// strings beaten within it never are.
#[derive(Clone, Copy)]
struct Extreme {
    /// The type of its values.
    input: DataType,
    /// Whether it's `MAX`.
    max: bool,
}

impl Extreme {
    /// Set in a string accumulator that holds a row of the batch being read,
    /// rather than an id.
    const BATCH_ROW: i64 = 1 << 32;

    fn info(self) -> AggregateInfo {
        let strings = self.input == DataType::String;
        AggregateInfo {
            output: self.input,
            nullable: true,
            ignores_distinct: true,
            from_summary: Some(if self.max { SummaryValue::Max } else { SummaryValue::Min }),
            accumulator_words: if strings { 1 } else { 2 },
            reads: if strings { ColumnRead::Strings } else { ColumnRead::Values },
            non_null_word: (!strings).then_some(1),
        }
    }

    /// What a number's bits are flipped by. `MIN` flips every bit but the
    /// sign, so the least value is the greatest word. `MAX` flips only the
    /// sign, so words order as the values do.
    fn mask(self) -> u64 {
        if self.max { 1 << 63 } else { !(1 << 63) }
    }

    fn double(self) -> bool {
        self.input == DataType::Float64
    }

    /// `value` as an accumulator, or 0 if not `valid`.
    fn encode(self, value: i64, valid: bool) -> u64 {
        (key_if(value, self.double()).cast_unsigned() ^ self.mask()) & mask(valid).cast_unsigned()
    }

    /// The value accumulator `state` holds.
    fn decode(self, state: i64) -> i64 {
        ordered_if((state.cast_unsigned() ^ self.mask()).cast_signed(), self.double())
    }

    fn update(
        self,
        context: &mut Context,
        input: &GroupedValues,
        mut accumulators: Accumulators,
    ) -> Result<(), Error> {
        if self.input == DataType::String {
            return self.update_strings(context, input, accumulators);
        }
        let tracking = accumulators.tracking;
        let Some(groups) = input.groups else {
            let accumulator = at_mut!(accumulators.of(0), ..2);
            let mut best = at!(accumulator, 0).cast_unsigned();
            for (row, &value) in input.values().iter().enumerate() {
                best = best.max(self.encode(value, input.is_valid(row)));
            }
            *at_mut!(accumulator, 0) = best.cast_signed();
            if tracking {
                *at_mut!(accumulator, 1) |= i64::from(input.count_valid() != 0);
            }
            return Ok(());
        };
        accumulators.scatter(input, groups, 2, |state, value, valid| {
            let best = at_mut!(state, 0);
            *best = best.cast_unsigned().max(self.encode(value, valid)).cast_signed();
            if tracking {
                *at_mut!(state, 1) |= i64::from(valid);
            }
        });
        Ok(())
    }

    /// `update` for strings: compares each row's string with its group's best
    /// so far.
    fn update_strings(
        self,
        context: &mut Context,
        input: &GroupedValues,
        mut accumulators: Accumulators,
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
            let state = *accumulators.word_mut(group);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a row or an id"
            )]
            let best = if state & Extreme::BATCH_ROW != 0 {
                string((state & !Extreme::BATCH_ROW) as usize)
            } else {
                pool.get(Id::raw(state as u32))
            };
            if best.is_none_or(|best| candidate.cmp(best) == wanted) {
                if state & Extreme::BATCH_ROW == 0 {
                    touched.push(group);
                }
                #[expect(clippy::cast_possible_wrap, reason = "a batch's row")]
                let row = row as i64;
                *accumulators.word_mut(group) = Extreme::BATCH_ROW | row;
            }
        }
        for &group in touched.written() {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a row")]
            let row = (accumulators.word(group) & !Extreme::BATCH_ROW) as usize;
            *accumulators.word_mut(group) =
                i64::from(pool.intern_string(env, string(row))?.raw_id());
        }
        Ok(())
    }

    /// Writes to `firsts` the first row holding each of a dictionary's
    /// `entries`, among the `rows` rows `select` keeps (all of them if it's
    /// empty). `indices` gives each row's entry.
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
        accumulators: &Accumulators,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        if self.input == DataType::String {
            let mut ids = context.values::<i64>(groups.len())?;
            accumulators.gather(groups, 1, &mut ids);
            return write_strings(context, ids.written());
        }
        let tracking = accumulators.tracking;
        let result =
            |words: &[i64]| (!tracking || *at!(words, 1) != 0).then(|| self.decode(*at!(words, 0)));
        accumulators.finish(context, self.input, groups, Some(&result))
    }
}
