//! `AggregateFunction`: an aggregate function, such as `SUM`: what it keeps
//! for each group, and how it adds a batch's rows to that and outputs it, as
//! Perfetto's do. Then the built-in ones: `COUNT`, `SUM`, `AVG`, `MIN` and
//! `MAX`.

use core::cmp::Ordering;
use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::buffer::Unwritten;
use crate::column::{ColumnView, DataType, Form};
use crate::containers::{BitSlice, Prefix, Records};
use crate::context::Context;
use crate::erase::{AggregateTable, Copied, Opaque};
use crate::error::Error;
use crate::group_table::write_strings;
use crate::ordered::{key_if, ordered_if};
use crate::row_batch::BATCH_ROWS_MAX;
use crate::string_pool::Id;

/// An aggregate function, such as `SUM`. The breaker that runs it keeps a
/// state for each group, starting zeroed, of as many words as `info` says,
/// and adds each batch's rows to it with `update`, then outputs every
/// group's result with `finalize`. Each call takes a whole batch, so it costs
/// once a batch rather than once a row.
pub(crate) trait AggregateFunction {
    fn info(&self) -> AggregateInfo;

    /// Adds `input`'s rows to their groups' `states`.
    fn update(&self, context: &mut Context, input: &Input, states: States) -> Result<(), Error>;

    /// Each of `groups`' results, from its state.
    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error>;
}

/// What's known of an aggregate function without running it, which planning
/// and the breaker read.
#[derive(Clone, Copy)]
pub struct AggregateInfo {
    /// The type of what it makes.
    pub output: DataType,
    /// Whether what it makes can be null: a count's never is.
    pub nullable: bool,
    /// Whether it's the same of each group's distinct values as of all its
    /// values, as `MIN` and `MAX` are.
    pub ignores_distinct: bool,
    /// Which value of an input's summary it is, for a whole input, if any.
    pub from_summary: Option<SummaryValue>,
    /// How many words of state each group keeps.
    pub(crate) state_words: usize,
    /// What `update` reads of the function's column.
    pub(crate) reads: Reads,
    /// Whether `update` and `finalize` need `States::seen`.
    pub(crate) tracks_seen: bool,
}

/// A value of an input's summary, which an aggregate of the whole input is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SummaryValue {
    Rows,
    Min,
    Max,
}

/// What an aggregate function reads of its column.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reads {
    /// Nothing, as `COUNT(*)`.
    Nothing,
    /// Only which rows are null, as `COUNT(x)`.
    Nulls,
    /// Its values, each a word: an integer, or a double's bits.
    Values,
    /// The column itself, as `MIN` and `MAX` of strings.
    Strings,
}

/// A batch's rows, as an aggregate function reads them: each row's group,
/// and what it `Reads` of its column.
#[derive(Clone, Copy)]
pub(crate) struct Input<'a> {
    /// How many rows there are.
    pub(crate) rows: usize,
    /// Each row's group, or `None` if every row is in group 0, as without
    /// keys.
    pub(crate) groups: Option<&'a [u32]>,
    /// A value a row, if it reads `Values`.
    pub(crate) values: &'a [i64],
    /// Bit `r` set if row `r` holds a value, or `None` if every row does.
    pub(crate) valid: Option<&'a [u64]>,
    /// If it reads `Strings`, the column, and the rows of it read, in turn:
    /// the first `rows` if empty.
    pub(crate) strings: Option<(&'a ColumnView, &'a [u16])>,
}

impl Input<'_> {
    /// Whether row `row` holds a value.
    fn is_valid(&self, row: usize) -> bool {
        self.valid.is_none_or(|valid| BitSlice::of(valid).get(row))
    }

    /// How many rows hold a value.
    fn count_valid(&self) -> i64 {
        let Some(valid) = self.valid else { return i64::try_from(self.rows).unwrap_or(0) };
        let words = at!(valid, ..BitSlice::<u64>::words_for(self.rows)).iter().enumerate();
        let counts = words.map(|(w, &word)| {
            let n = (self.rows - w * 64).min(64);
            let mask = if n == 64 { u64::MAX } else { (1 << n) - 1 };
            (word & mask).count_ones()
        });
        i64::from(counts.sum::<u32>())
    }

    /// The values, as far as there are rows.
    fn values(&self) -> &[i64] {
        at!(self.values, ..self.rows)
    }
}

/// One aggregate function's states, each its words of its group's record,
/// and, if it tracks it, whether each group has had a value: its byte of
/// `seen` is 1 once it has, or `seen` is `None` if every group has.
pub(crate) struct States<'a> {
    pub(crate) words: Records<'a, i64>,
    pub(crate) seen: Option<Records<'a, u8>>,
}

impl States<'_> {
    /// The first word of `group`'s state.
    fn word(&self, group: u32) -> i64 {
        *at!(self.words.get(group as usize), 0)
    }

    fn word_mut(&mut self, group: u32) -> &mut i64 {
        at_mut!(self.words.get_mut(group as usize), 0)
    }

    /// Marks `group` seen if `valid`.
    fn mark(&mut self, group: u32, valid: bool) {
        if let Some(seen) = &mut self.seen {
            *at_mut!(seen.get_mut(group as usize), 0) |= u8::from(valid);
        }
    }
}

/// An `AggregateFunction` of any type, held in place.
#[derive(Clone, Copy)]
pub struct DynAggregate(Copied<'static, AggregateTable<Opaque>>);

/// Holds `T`'s table.
struct Aggregates<T>(PhantomData<T>);

impl<T: AggregateFunction> Aggregates<T> {
    const TABLE: AggregateTable<T> = AggregateTable {
        info: |function| function.info(),
        update: |function, context, input, states| function.update(context, input, states),
        finalize: |function, context, states, groups| function.finalize(context, states, groups),
    };
}

impl DynAggregate {
    fn new<T: AggregateFunction + Copy + 'static>(function: T) -> DynAggregate {
        DynAggregate(Copied::with_table(function, &Aggregates::<T>::TABLE))
    }

    pub fn info(&self) -> AggregateInfo {
        self.0.info()
    }

    pub(crate) fn update(
        &self,
        context: &mut Context,
        input: &Input,
        states: States,
    ) -> Result<(), Error> {
        self.0.update(context, input, states)
    }

    pub(crate) fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        self.0.finalize(context, states, groups)
    }
}

/// `COUNT(x)` of values of any type, or `COUNT(*)` of rows if `input` is
/// `None`.
pub fn count(input: Option<DataType>) -> Option<DynAggregate> {
    Some(if input.is_some() { DynAggregate::new(Count) } else { DynAggregate::new(CountStar) })
}

/// `SUM(x)` of values of `input`, or `None` if it doesn't add them.
pub fn sum(input: Option<DataType>) -> Option<DynAggregate> {
    match input? {
        DataType::Int64 => Some(DynAggregate::new(Sum)),
        DataType::Float64 => Some(DynAggregate::new(DoubleSum { mean: false })),
        DataType::String => None,
    }
}

/// `AVG(x)` of values of `input`, a `Float64`, or `None` if it doesn't
/// average them.
pub fn avg(input: Option<DataType>) -> Option<DynAggregate> {
    match input? {
        DataType::Int64 => Some(DynAggregate::new(Avg)),
        DataType::Float64 => Some(DynAggregate::new(DoubleSum { mean: true })),
        DataType::String => None,
    }
}

/// `MIN(x)` of values of `input`, of any type.
pub fn min(input: Option<DataType>) -> Option<DynAggregate> {
    extreme(input, false)
}

/// `MAX(x)` of values of `input`, of any type.
pub fn max(input: Option<DataType>) -> Option<DynAggregate> {
    extreme(input, true)
}

/// `MIN(x)`, or `MAX(x)` if `max`, of values of `input`, of any type.
#[inline(never)]
fn extreme(input: Option<DataType>, max: bool) -> Option<DynAggregate> {
    // Min flips every bit but the sign, so the least value is the greatest
    // word; max flips the sign, so words order as the values do.
    let mask = if max { 1 << 63 } else { !(1 << 63) };
    match input? {
        DataType::Int64 => Some(DynAggregate::new(Extreme { mask, double: false })),
        DataType::Float64 => Some(DynAggregate::new(Extreme { mask, double: true })),
        DataType::String => Some(DynAggregate::new(StringExtreme { max })),
    }
}

/// What `SUM`, `AVG` and `COUNT` are known to be: the type they make, and
/// whether a count, which is never null.
const fn plain(output: DataType, count: bool) -> AggregateInfo {
    AggregateInfo {
        output,
        nullable: !count,
        ignores_distinct: false,
        from_summary: None,
        state_words: 1,
        reads: Reads::Values,
        tracks_seen: false,
    }
}

/// `COUNT(*)`: how many rows a group holds.
#[derive(Clone, Copy)]
struct CountStar;

impl AggregateFunction for CountStar {
    fn info(&self) -> AggregateInfo {
        let from_summary = Some(SummaryValue::Rows);
        AggregateInfo { reads: Reads::Nothing, from_summary, ..plain(DataType::Int64, true) }
    }

    fn update(&self, _: &mut Context, input: &Input, states: States) -> Result<(), Error> {
        let mut words = states.words;
        let Some(groups) = input.groups else {
            *at_mut!(words.get_mut(0), 0) += i64::try_from(input.rows).unwrap_or(0);
            return Ok(());
        };
        words.each_mut(groups, 1, core::iter::repeat(()), |count, ()| *at_mut!(count, 0) += 1);
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, DataType::Int64, &states, groups, &|_, _| {})
    }
}

/// `COUNT(column)`: how many of a group's rows hold a value.
#[derive(Clone, Copy)]
struct Count;

impl AggregateFunction for Count {
    fn info(&self) -> AggregateInfo {
        AggregateInfo { reads: Reads::Nulls, ..plain(DataType::Int64, true) }
    }

    fn update(&self, _: &mut Context, input: &Input, states: States) -> Result<(), Error> {
        let mut words = states.words;
        let Some(groups) = input.groups else {
            *at_mut!(words.get_mut(0), 0) += input.count_valid();
            return Ok(());
        };
        let groups = at!(groups, ..input.rows);
        let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(input.rows));
        let rows = (0..input.rows).map(move |row| valid.is_none_or(|valid| valid.get(row)));
        words.each_mut(groups, 1, rows, |count, valid| *at_mut!(count, 0) += i64::from(valid));
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, DataType::Int64, &states, groups, &|_, _| {})
    }
}

/// `SUM`: the total of a group's values, null if it holds none.
#[derive(Clone, Copy)]
struct Sum;

impl AggregateFunction for Sum {
    fn info(&self) -> AggregateInfo {
        AggregateInfo { tracks_seen: true, ..plain(DataType::Int64, false) }
    }

    fn update(&self, _: &mut Context, input: &Input, mut states: States) -> Result<(), Error> {
        let mut overflow = false;
        if let Some(groups) = input.groups {
            scatter::<true>(input, groups, states, 1, |total, value, valid| {
                // A null row's value is added too, masked out, to avoid a
                // branch.
                let (sum, o) = at!(total, 0).overflowing_add(value & mask(valid));
                (*at_mut!(total, 0), overflow) = (sum, overflow | o);
            });
        } else {
            let sum = i64::try_from(batch_sum(input));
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
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, DataType::Int64, &states, groups, &|_, _| {})
    }
}

/// `MIN` or `MAX`: a group's extreme value, null if it holds none. The state
/// is the value, its bits flipped by a mask chosen so that, as unsigned
/// words, the larger state is the value wanted and zero is below every value:
/// a zeroed state holds nothing, and states merge by unsigned maximum. A
/// double's bits are first made to order as an integer's, with `key_if`.
#[derive(Clone, Copy)]
struct Extreme {
    /// What a value's bits are flipped by.
    mask: u64,
    /// Whether its values are doubles' bits.
    double: bool,
}

impl Extreme {
    /// `value` as a state, or zero if not `valid`.
    fn encode(&self, value: i64, valid: bool) -> u64 {
        (key_if(value, self.double).cast_unsigned() ^ self.mask) & mask(valid).cast_unsigned()
    }

    /// The value `state` holds.
    fn decode(&self, state: i64) -> i64 {
        ordered_if((state.cast_unsigned() ^ self.mask).cast_signed(), self.double)
    }

    fn output(&self) -> DataType {
        if self.double { DataType::Float64 } else { DataType::Int64 }
    }
}

impl AggregateFunction for Extreme {
    fn info(&self) -> AggregateInfo {
        extreme_info(self.output(), self.mask == 1 << 63, true)
    }

    fn update(&self, _: &mut Context, input: &Input, mut states: States) -> Result<(), Error> {
        let Some(groups) = input.groups else {
            let mut best = states.word(0).cast_unsigned();
            for (row, &value) in input.values().iter().enumerate() {
                best = best.max(self.encode(value, input.is_valid(row)));
            }
            *states.word_mut(0) = best.cast_signed();
            states.mark(0, input.count_valid() != 0);
            return Ok(());
        };
        scatter::<true>(input, groups, states, 1, |state, value, valid| {
            let state = at_mut!(state, 0);
            *state = state.cast_unsigned().max(self.encode(value, valid)).cast_signed();
        });
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, self.output(), &states, groups, &|states, _| {
            for state in states {
                *state = self.decode(*state);
            }
        })
    }
}

/// What `MIN` or `MAX`, if `max`, of `output` values is known to be.
fn extreme_info(output: DataType, max: bool, tracks_seen: bool) -> AggregateInfo {
    let from_summary = Some(if max { SummaryValue::Max } else { SummaryValue::Min });
    let reads = if output == DataType::String { Reads::Strings } else { Reads::Values };
    let plain = plain(output, false);
    AggregateInfo { ignores_distinct: true, from_summary, reads, tracks_seen, ..plain }
}

/// `MIN` or `MAX` of strings: a group's least or greatest, by their bytes,
/// null if it holds none. The state is the string's id in the run's pool, 0
/// for none, so it needs no seen bytes. While a batch is read, it's instead
/// `BATCH_ROW` and the row of the batch's best so far, and only each group's
/// best of the batch is interned, so strings beaten within it never are.
#[derive(Clone, Copy)]
struct StringExtreme {
    /// Whether the greatest string is wanted, rather than the least.
    max: bool,
}

/// Marks a `StringExtreme` state that holds a row of the batch being read.
const BATCH_ROW: i64 = 1 << 32;

impl AggregateFunction for StringExtreme {
    fn info(&self) -> AggregateInfo {
        extreme_info(DataType::String, self.max, false)
    }

    fn update(
        &self,
        context: &mut Context,
        input: &Input,
        mut states: States,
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
            first_rows(context, indices, entries, select, rows, firsts)?;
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

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        let mut ids = context.values::<i64>(groups.len())?;
        gather(&states.words, groups, 1, &mut ids);
        write_strings(context, ids.written())
    }
}

/// Writes to `firsts` the first of the `rows` rows `select` keeps, all if
/// it's empty, that holds each entry `indices` reads from `entries`.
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

/// `AVG`: the mean of a group's values, a float, null if it holds none. The
/// state is the sum, in two words, low then high, so it can't overflow, then
/// how many values there are: a mean fits where the sum it's of may not, as
/// with `AVG(UserID)` over ClickBench's 100M rows.
#[derive(Clone, Copy)]
struct Avg;

/// Where the count is in an `Avg` state.
const AVG_COUNT: usize = 2;

impl AggregateFunction for Avg {
    fn info(&self) -> AggregateInfo {
        AggregateInfo { state_words: AVG_COUNT + 1, ..plain(DataType::Float64, false) }
    }

    fn update(&self, _: &mut Context, input: &Input, states: States) -> Result<(), Error> {
        let Some(groups) = input.groups else {
            let mut words = states.words;
            let state = at_mut!(words.get_mut(0), ..=AVG_COUNT);
            set_int128(state, int128(state) + batch_sum(input));
            *at_mut!(state, AVG_COUNT) += input.count_valid();
            return Ok(());
        };
        scatter::<false>(input, groups, states, AVG_COUNT + 1, |state, value, valid| {
            set_int128(state, int128(state) + i128::from(value & mask(valid)));
            *at_mut!(state, AVG_COUNT) += i64::from(valid);
        });
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, DataType::Float64, &states, groups, &|states, valid| {
            clear_empty(valid, states, AVG_COUNT + 1);
            in_place(states, |state @ [low, high, count]: [i64; AVG_COUNT + 1]| {
                // i128 to f64 is a slow library call, and few sums need it.
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let sum = if high == low >> 63 { low as f64 } else { int128(&state) as f64 };
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let mean = sum / count as f64;
                mean.to_bits().cast_signed()
            });
        })
    }
}

/// `SUM` or `AVG` of doubles: the state is the total's bits, then how many
/// values it's of, which is 0 for a null result.
#[derive(Clone, Copy)]
struct DoubleSum {
    /// Whether it's `AVG`.
    mean: bool,
}

impl AggregateFunction for DoubleSum {
    fn info(&self) -> AggregateInfo {
        AggregateInfo { state_words: 2, ..plain(DataType::Float64, false) }
    }

    fn update(&self, _: &mut Context, input: &Input, states: States) -> Result<(), Error> {
        let Some(groups) = input.groups else {
            let mut words = states.words;
            let state = at_mut!(words.get_mut(0), ..2);
            let values = input.values().iter().enumerate();
            let batch =
                values.fold(0.0, |sum, (row, &value)| sum + double(value, input.is_valid(row)));
            *at_mut!(state, 0) = (double(*at!(state, 0), true) + batch).to_bits().cast_signed();
            *at_mut!(state, 1) += input.count_valid();
            return Ok(());
        };
        scatter::<false>(input, groups, states, 2, |state, value, valid| {
            let sum = double(*at!(state, 0), true) + double(value, valid);
            *at_mut!(state, 0) = sum.to_bits().cast_signed();
            *at_mut!(state, 1) += i64::from(valid);
        });
        Ok(())
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: States,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        finish(context, DataType::Float64, &states, groups, &|states, valid| {
            clear_empty(valid, states, 2);
            in_place(states, |[sum, count]: [i64; 2]| {
                #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
                let count = if self.mean { count as f64 } else { 1.0 };
                (double(sum, true) / count).to_bits().cast_signed()
            });
        })
    }
}

// The loops the built-in functions share.

/// Calls `add` with the first `words` words of the state of each row's
/// group, its value, and whether it holds one, and marks the group seen if it
/// does and `SEEN`, as the function tracks it. Its bounds are checked once,
/// so the loop reads without checks.
#[inline]
fn scatter<const SEEN: bool>(
    input: &Input,
    groups: &[u32],
    states: States,
    words: usize,
    mut add: impl FnMut(&mut [i64], i64, bool),
) {
    let rows = input.rows;
    let groups = at!(groups, ..rows);
    let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(rows));
    let values = input.values().iter().enumerate();
    let rows = values.map(move |(row, &value)| (value, valid.is_none_or(|valid| valid.get(row))));
    let States { words: mut states, seen } = states;
    states.each_mut(groups, words, rows, |state, (value, valid)| add(state, value, valid));
    // Seen bytes are marked after, as they're kept only once a null has
    // arrived.
    if SEEN && let Some(seen) = seen {
        mark_seen(seen, groups, valid);
    }
}

/// Marks each row's group in `seen` if the row holds a value, as `valid`
/// says, all if it's `None`. Out of line, as it's shared, and runs only
/// once a null has arrived.
#[inline(never)]
fn mark_seen(mut seen: Records<u8>, groups: &[u32], valid: Option<Prefix<u64>>) {
    let rows = (0..groups.len()).map(move |row| valid.is_none_or(|valid| valid.get(row)));
    seen.each_mut(groups, 1, rows, |seen, valid| *at_mut!(seen, 0) |= u8::from(valid));
}

/// The sum of `input`'s values that aren't null, exactly. The high and low
/// 32 bits of the values are summed apart, which can't overflow for a batch
/// and vectorizes, unlike checking each addition.
fn batch_sum(input: &Input) -> i128 {
    check!(input.rows <= BATCH_ROWS_MAX as usize);
    let values = input.values();
    let (mut high, mut low) = (0_i64, 0_u64);
    match input.valid {
        None => {
            for &value in values {
                high += value >> 32;
                low += value.cast_unsigned() & 0xffff_ffff;
            }
        }
        // A word of validity at a time, rather than a bit for each row.
        Some(valid) => {
            for (values, &valid) in values.chunks(64).zip(valid) {
                for (i, &value) in values.iter().enumerate() {
                    let value = value & mask(valid >> i & 1 != 0);
                    high += value >> 32;
                    low += value.cast_unsigned() & 0xffff_ffff;
                }
            }
        }
    }
    (i128::from(high) << 32) + i128::from(low)
}

/// A word that's 0 if not `valid`, and all ones if so.
fn mask(valid: bool) -> i64 {
    -i64::from(valid)
}

/// The double whose bits are `value`, or 0.0 if not `valid`.
fn double(value: i64, valid: bool) -> f64 {
    f64::from_bits((value & mask(valid)).cast_unsigned())
}

/// The two words of a sum, low then high, as one.
fn int128(state: &[i64]) -> i128 {
    i128::from(*at!(state, 1)) << 64 | i128::from(at!(state, 0).cast_unsigned())
}

/// Writes `sum` to its two words.
fn set_int128(state: &mut [i64], sum: i128) {
    #[expect(clippy::cast_possible_truncation, reason = "split in two")]
    at_mut!(state, ..2).copy_from_slice(&[sum as i64, (sum >> 64) as i64]);
}

/// Each of `groups`' results, of type `output`. `result` turns each state's
/// words into its result, the `i`th's at word `i`, and clears its bit of
/// `valid`, which says whether its group has seen a value, if it has none.
#[inline(never)]
fn finish(
    context: &mut Context,
    output: DataType,
    states: &States,
    groups: &[u32],
    result: &dyn Fn(&mut [i64], &mut [u8]),
) -> Result<ColumnView, Error> {
    let rows = groups.len();
    let mut values = context.values::<i64>(rows)?;
    let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
    valid.fill(u8::MAX);
    if let Some(seen) = &states.seen {
        let valid = BitSlice::of_mut(valid.written_mut());
        for (i, byte) in seen.each(groups, 1).enumerate() {
            if *at!(byte, 0) == 0 {
                valid.clear(i);
            }
        }
    }
    // A state of a word is its result's place, so it needs no copy.
    let width = states.words.width();
    if width == 1 {
        gather(&states.words, groups, 1, &mut values);
        result(values.written_mut(), valid.written_mut());
    } else {
        let mut words = context.values::<i64>(rows * width)?;
        gather(&states.words, groups, width, &mut words);
        result(words.written_mut(), valid.written_mut());
        values.extend_from_slice(at!(words.written(), ..rows));
    }
    let bits = valid.written();
    let (whole, last) = (rows / 8, rows % 8);
    let all = at!(bits, ..whole).iter().all(|&byte| byte == u8::MAX)
        && (last == 0 || !*at!(bits, whole) & ((1 << last) - 1) == 0);
    let validity = (!all).then(|| valid.finish());
    Ok(ColumnView::new(context, output, values.finish(), validity)?)
}

/// Writes the first `width` words of the state of each of `groups` to
/// `words`, in turn.
#[inline(never)]
fn gather(states: &Records<i64>, groups: &[u32], width: usize, words: &mut Unwritten<i64>) {
    // Most states are a word, which is copied without a loop of its own.
    if width == 1 {
        words.extend(states.each(groups, 1).map(|state| *at!(state, 0)));
        return;
    }
    for state in states.each(groups, width) {
        words.extend(state.iter().copied());
    }
}

/// Clears the bit of `valid` of each state of `states`, `width` words each,
/// whose last word, a count of values, is 0.
fn clear_empty(valid: &mut [u8], states: &[i64], width: usize) {
    let valid = BitSlice::of_mut(valid);
    for (i, state) in states.chunks_exact(width).enumerate() {
        if *at!(state, width - 1) == 0 {
            valid.clear(i);
        }
    }
}

/// Replaces state `i` of `states`, `N` words each, by `result` of it, at
/// word `i`, in turn, so each is read before it's written over.
fn in_place<const N: usize>(states: &mut [i64], result: impl Fn([i64; N]) -> i64) {
    for i in 0..states.len() / N {
        let state = *at!(states.as_chunks::<N>().0, i);
        *at_mut!(states, i) = result(state);
    }
}
