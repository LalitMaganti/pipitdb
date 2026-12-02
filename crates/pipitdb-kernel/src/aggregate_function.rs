//! `AggregateFunction`: what an aggregate function, such as `SUM`, keeps for
//! each group, and how it updates and outputs it, a batch at a time, as
//! Perfetto's do, for the operators that aggregate.

use crate::containers::{BitSlice, Blocks, Prefix, Records};
use core::cmp::Ordering;
use core::marker::PhantomData;

use crate::allocator::AllocError;
use crate::buffer::{Buffer, Unwritten};
use crate::column::{ColumnView, DataType, Form, Validity};
use crate::context::Context;
use crate::env::Env;
use crate::erase::{AggregateTable, Copied, Opaque};
use crate::error::Error;
use crate::flat_hash_map::{FlatHashMap, Key};
use crate::group_table::{Interned, load_string_words, write_strings};
use crate::murmur_hash;
use crate::ordered::{canonical, key_if, ordered_if};
use crate::row_batch::BATCH_ROWS_MAX;
use crate::string_pool::{CACHED_SLOTS, Id};

/// What an aggregate reads of one batch: a value a row, contiguous, and
/// which rows hold one.
#[derive(Clone, Copy)]
pub(crate) struct AggregateInput<'a> {
    /// A value a row: none for `COUNT(*)`.
    pub(crate) values: &'a [i64],
    /// Bit r set if row r holds a value, or `None` if every row does.
    pub(crate) valid: Option<&'a [u64]>,
    /// How many rows there are.
    pub(crate) rows: usize,
}

impl AggregateInput<'_> {
    /// Whether row `row` holds a value.
    pub(crate) fn is_valid(&self, row: usize) -> bool {
        self.valid.is_none_or(|valid| BitSlice::of(valid).get(row))
    }

    /// How many rows hold a value.
    fn count_valid(&self) -> usize {
        let Some(valid) = self.valid else { return self.rows };
        let words = at!(valid, ..BitSlice::<u64>::words_for(self.rows)).iter().enumerate();
        let counts = words.map(|(w, &word)| {
            let n = (self.rows - w * 64).min(64);
            let mask = if n == 64 { u64::MAX } else { (1 << n) - 1 };
            (word & mask).count_ones()
        });
        counts.sum::<u32>() as usize
    }
}

/// Loads a batch's column at the rows it keeps into the shape
/// `AggregateInput` describes, pointing at the column's own values when it
/// keeps every row and copying them otherwise.
#[derive(Default)]
pub(crate) struct AggregateInputLoader {
    /// The values, if copied.
    values: Option<Buffer>,
    /// The rows' validity, from bit 0.
    valid: Option<Buffer>,
}

impl AggregateInputLoader {
    /// Loads the first `rows` rows `select` keeps of `column`, a flat
    /// `Int64` or `Float64`, or the first `rows` of it if `select` is empty.
    pub(crate) fn load<'a>(
        &'a mut self,
        context: &mut Context,
        column: &'a ColumnView,
        select: &[u16],
        rows: usize,
    ) -> Result<AggregateInput<'a>, Error> {
        let AggregateInputLoader { values, valid } = self;
        let values = gathered(context, select, column.values().words(), values)?;
        *valid = valid_rows(context, column, select, rows)?;
        Ok(AggregateInput { values, valid: valid.as_ref().map(Buffer::as_slice), rows })
    }

    /// As `load`, with no values: only which rows hold one, of a column of
    /// any type and form, for `COUNT(x)`.
    pub(crate) fn load_valid<'a>(
        &'a mut self,
        context: &mut Context,
        column: &ColumnView,
        select: &[u16],
        rows: usize,
    ) -> Result<AggregateInput<'a>, Error> {
        self.valid = valid_rows(context, column, select, rows)?;
        Ok(AggregateInput { values: &[], valid: self.valid.as_ref().map(Buffer::as_slice), rows })
    }

    /// As `load`, of a string column, flat, a dictionary or a constant: each
    /// value as its word in the run's string pool, which is the same for the
    /// same string in every batch, as a `DISTINCT` aggregate hashes it.
    pub(crate) fn load_strings<'a>(
        &'a mut self,
        context: &mut Context,
        interned: &mut Option<Interned>,
        column: &ColumnView,
        select: &[u16],
        rows: usize,
    ) -> Result<AggregateInput<'a>, Error> {
        let words = self.values.insert(load_string_words(context, interned, column, select, rows)?);
        self.valid = valid_rows(context, column, select, rows)?;
        let values = at!(words.as_slice::<i64>(), ..rows);
        Ok(AggregateInput { values, valid: self.valid.as_ref().map(Buffer::as_slice), rows })
    }
}

/// Which of the first `rows` rows `select` keeps of `column`, of any form,
/// hold a value, bit `i` for row `i`: `None` if every row does.
fn valid_rows(
    context: &mut Context,
    column: &ColumnView,
    select: &[u16],
    rows: usize,
) -> Result<Option<Buffer>, Error> {
    if column.values().validity().is_none() {
        return Ok(None);
    }
    let mut words = context.small::<u64>(BitSlice::<u64>::words_for(rows))?;
    words.fill(0);
    let out = BitSlice::of_mut(words.written_mut());
    let row_of = |i: usize| if select.is_empty() { i } else { usize::from(*at!(select, i)) };
    match column.form() {
        // A flat column's bits are read as they are, as most are.
        Form::Flat => {
            let Some(validity) = column.validity() else { failed!() };
            for i in 0..rows {
                out.set_if(i, is_valid(validity, row_of(i)));
            }
        }
        _ => {
            for i in 0..rows {
                #[expect(clippy::cast_possible_truncation, reason = "a batch's row")]
                out.set_if(i, !column.is_null(row_of(i) as u32));
            }
        }
    }
    Ok(Some(words.finish()))
}

/// Each group's state for one aggregate, its words of the group's record.
/// For a function that tracks seen, each group's byte of `seen` is 1 once it
/// has added a value, or `seen` is `None` if every group has: see
/// `SeenBytes`.
pub(crate) struct GroupStates<'a> {
    pub(crate) states: Records<'a, i64>,
    pub(crate) seen: Option<Records<'a, u8>>,
}

impl GroupStates<'_> {
    /// The first word of `group`'s state.
    fn word(&self, group: u32) -> i64 {
        *at!(self.states.get(group as usize), 0)
    }

    fn word_mut(&mut self, group: u32) -> &mut i64 {
        at_mut!(self.states.get_mut(group as usize), 0)
    }

    /// Marks `group` seen if `valid`.
    fn mark(&mut self, group: u32, valid: bool) {
        if let Some(seen) = &mut self.seen {
            *at_mut!(seen.get_mut(group as usize), 0) |= u8::from(valid);
        }
    }
}

/// A byte, of 8 bits of which bit `i` is `bit(i)`, for each 8 of `count`.
fn pack(count: usize, mut bits: impl Iterator<Item = bool>) -> impl Iterator<Item = u8> {
    (0..count.div_ceil(8))
        .map(move |_| (0..8).fold(0, |byte, i| byte | u8::from(bits.next().unwrap_or(false)) << i))
}

/// Keeps `GroupStates::seen` for one aggregate. A group exists only because
/// a row of it arrived, so while no input row has been null every group has
/// seen a value and nothing is kept. From the first null, a byte a group:
/// a byte rather than a bit, so neighbouring groups' updates don't wait on
/// each other.
pub(crate) struct SeenBytes {
    /// A byte a group, once tracking.
    bytes: Blocks<u8>,
    /// Whether an input row has been null.
    tracking: bool,
    /// How many groups there were when last asked.
    groups: usize,
}

impl SeenBytes {
    pub(crate) fn new(env: &Env) -> Result<SeenBytes, AllocError> {
        Ok(SeenBytes { bytes: Blocks::new(env, 1)?, tracking: false, groups: 0 })
    }

    /// What to pass as `GroupStates::seen` for a batch with `groups` groups
    /// in all, whose input holds nulls if `nulls`.
    pub(crate) fn get(
        &mut self,
        env: &Env,
        groups: usize,
        nulls: bool,
    ) -> Result<Option<Records<'_, u8>>, AllocError> {
        if !self.tracking && !nulls {
            self.groups = groups;
            return Ok(None);
        }
        // New groups' bytes start zeroed.
        self.bytes.reserve(env, groups)?;
        let mut bytes = self.bytes.records();
        if !self.tracking {
            // Every group so far added only values.
            self.tracking = true;
            for group in 0..self.groups {
                *at_mut!(bytes.get_mut(group), 0) = 1;
            }
        }
        self.groups = groups;
        Ok(Some(bytes))
    }
}

/// An aggregate function, e.g. `SUM`. Each operator keeps a state for each
/// of its groups, starting zeroed, and the function says how many words it
/// needs and how to add a batch's rows to it and output it. Every method
/// takes a whole batch, so a call costs once a batch rather than once a row.
pub(crate) trait AggregateFunction {
    /// How many words of state each group keeps.
    fn state_words(&self) -> usize;
    /// What `update` reads of `AggregateRows::column`.
    fn reads(&self) -> Reads;
    /// Whether the function needs `GroupStates::seen`.
    fn tracks_seen(&self) -> bool;
    /// Adds `rows` into their groups' states, only those whose value their
    /// group hasn't had before if `distinct`, which keeps the values had.
    fn update(
        &self,
        context: &mut Context,
        rows: AggregateRows,
        distinct: Option<&mut Distinct>,
        states: GroupStates,
    ) -> Result<(), Error>;
    /// Each of `groups`' results.
    fn finalize(
        &self,
        context: &mut Context,
        states: GroupStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error>;
}

/// The rows of a batch an aggregate adds: the first `rows` that `select`
/// keeps of `column`, all if it's empty, row `i` in group `groups[i]`, or
/// all in group 0 if `None`.
#[derive(Clone, Copy)]
pub(crate) struct AggregateRows<'a> {
    pub(crate) column: Option<&'a ColumnView>,
    pub(crate) select: &'a [u16],
    pub(crate) rows: usize,
    pub(crate) groups: Option<&'a [u32]>,
}

/// An aggregate over a column's words, such as `SUM`, which `Words` runs.
trait WordAggregate {
    /// How many words of state each group keeps.
    fn state_words(&self) -> usize;
    /// Whether the function needs `GroupStates::seen`.
    fn tracks_seen(&self) -> bool;
    /// Adds each row of `input` into the state of its group `groups[row]`.
    fn update(
        &self,
        input: &AggregateInput,
        groups: &[u32],
        states: GroupStates,
        overflow: &mut bool,
    );
    /// As `update`, with every row of `input` in group `group`, as without
    /// keys. A function can then fold the batch before touching the state.
    fn update_group(
        &self,
        input: &AggregateInput,
        group: u32,
        states: GroupStates,
        overflow: &mut bool,
    );
    /// Writes the result of each of `groups` to `values`, and to `valid`, a
    /// bit each, whether it holds one.
    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    );
}

/// What a `DISTINCT` aggregate has read.
pub(crate) struct Distinct {
    /// The values of each group.
    set: FlatHashMap<GroupValue, ()>,
    /// If it reads strings, the words of their last dictionary's entries.
    interned: Option<Interned>,
    /// Whether it reads doubles, whose -0 is 0 and whose NaNs are one value.
    float: bool,
}

impl Distinct {
    pub(crate) fn new(env: &Env, float: bool) -> Result<Distinct, AllocError> {
        Ok(Distinct { set: FlatHashMap::for_len(env, 0)?, interned: None, float })
    }
}

/// A value of a group, as a `DISTINCT` aggregate keeps the ones it's read.
#[derive(Clone, Copy, PartialEq, Eq)]
struct GroupValue {
    group: u32,
    value: i64,
}

impl Key for GroupValue {
    fn hash(&self) -> u64 {
        murmur_hash::mix(self.value.cast_unsigned() ^ murmur_hash::mix(u64::from(self.group)))
    }
}

/// How many rows ahead `first_values` fetches a row's slot.
const SLOT_AHEAD: usize = 16;

/// The values of `input`'s rows that aren't null and that their group, in
/// `groups`, all 0 if `None`, hadn't had before, adding them to `set`; and
/// each one's group, both as far as written. If `float`, the values are
/// doubles' bits, which are made `canonical` first, so -0 is 0 and every NaN
/// is one value.
fn first_values(
    context: &mut Context,
    set: &mut FlatHashMap<GroupValue, ()>,
    input: &AggregateInput,
    groups: Option<&[u32]>,
    float: bool,
) -> Result<(Unwritten<i64>, Unwritten<u32>), Error> {
    // A set too big for the cache misses it a row, so each row's slot is
    // fetched ahead. `prefetch` does nothing on other targets, so they don't.
    let ahead = cfg!(target_arch = "x86_64") && set.capacity() > CACHED_SLOTS;
    let mut values = context.values::<i64>(input.rows)?;
    let mut firsts = context.indices::<u32>(input.rows)?;
    let mut all = at!(input.values, ..input.rows);
    let mut canonicals = None;
    if float {
        let words = canonicals.insert(context.values::<i64>(input.rows)?);
        words.extend(all.iter().map(|&value| canonical(value)));
        all = words.written();
    }
    let group_of = |row: usize| groups.map_or(0, |groups| *at!(groups, row));
    for (row, &value) in all.iter().enumerate() {
        if ahead && let Some(&next) = all.get(row + SLOT_AHEAD) {
            set.prefetch(GroupValue { group: group_of(row + SLOT_AHEAD), value: next }.hash());
        }
        let group = group_of(row);
        if input.is_valid(row) && set.insert(context.env(), GroupValue { group, value }, ())?.1 {
            values.push(value);
            firsts.push(group);
        }
    }
    Ok((values, firsts))
}

/// What an aggregate reads of its column.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reads {
    /// Nothing, as `COUNT(*)`.
    Nothing,
    /// Only which rows are null, as `COUNT(x)`.
    Nulls,
    /// Its values.
    Values,
}

/// A `WordAggregate`, run over the words it `reads` of a column, making
/// values of `output`.
#[derive(Clone, Copy)]
struct Words {
    function: &'static dyn WordAggregate,
    reads: Reads,
    output: DataType,
}

impl AggregateFunction for Words {
    fn state_words(&self) -> usize {
        self.function.state_words()
    }

    fn reads(&self) -> Reads {
        self.reads
    }

    fn tracks_seen(&self) -> bool {
        self.function.tracks_seen()
    }

    fn update(
        &self,
        context: &mut Context,
        rows: AggregateRows,
        distinct: Option<&mut Distinct>,
        states: GroupStates,
    ) -> Result<(), Error> {
        let AggregateRows { column, select, rows: count, groups } = rows;
        let mut loader = AggregateInputLoader::default();
        let mut distinct = distinct;
        let input = match (self.reads, column, distinct.as_deref_mut()) {
            (_, Some(column), Some(Distinct { interned, .. }))
                if column.data_type() == DataType::String =>
            {
                loader.load_strings(context, interned, column, select, count)?
            }
            (Reads::Nulls, Some(column), None) => {
                loader.load_valid(context, column, select, count)?
            }
            (Reads::Nulls | Reads::Values, Some(column), _) => {
                loader.load(context, column, select, count)?
            }
            _ => AggregateInput { values: &[], valid: None, rows: count },
        };
        let mut overflow = false;
        if let Some(Distinct { set, float, .. }) = distinct {
            // Only the rows with values their group hasn't had, as if the
            // batch were only those.
            let (values, firsts) = first_values(context, set, &input, groups, *float)?;
            let (kept, firsts) = (values.written(), firsts.written());
            let values = AggregateInput { values: kept, valid: None, rows: kept.len() };
            match groups {
                Some(_) => self.function.update(&values, firsts, states, &mut overflow),
                None => self.function.update_group(&values, 0, states, &mut overflow),
            }
        } else {
            match groups {
                Some(groups) => self.function.update(&input, groups, states, &mut overflow),
                None => self.function.update_group(&input, 0, states, &mut overflow),
            }
        }
        if overflow { Err(Error::Overflow) } else { Ok(()) }
    }

    fn finalize(
        &self,
        context: &mut Context,
        states: GroupStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        let rows = groups.len();
        let mut values = context.values::<i64>(rows)?;
        let mut valid = context.small::<u8>(BitSlice::<u8>::words_for(rows))?;
        self.function.finalize(states, groups, &mut values, &mut valid);
        let bits = valid.written();
        let (whole, last) = (rows / 8, rows % 8);
        let all = at!(bits, ..whole).iter().all(|&byte| byte == u8::MAX)
            && (last == 0 || !*at!(bits, whole) & ((1 << last) - 1) == 0);
        let validity = (!all).then(|| valid.finish());
        Ok(ColumnView::new(context, self.output, values.finish(), validity)?)
    }
}

/// What planning knows of an aggregate, as its function says.
#[derive(Clone, Copy)]
pub struct AggregateInfo {
    /// The type of what it makes.
    pub output: DataType,
    /// Whether what it makes can be null: a count's never is.
    pub nullable: bool,
    /// Whether it's the same of each group's distinct values as of all its
    /// values, as `MIN` and `MAX` are.
    pub ignores_distinct: bool,
    /// What it makes of a whole input from that input's summary, if it can.
    pub answer: Option<Answer>,
}

/// What an aggregate of a whole input is, from its summary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Answer {
    /// How many rows there are.
    Rows,
    /// The least value.
    Least,
    /// The greatest value.
    Greatest,
}

/// An `AggregateFunction` of any type, held in place, and what planning
/// knows of it.
#[derive(Clone, Copy)]
pub struct DynAggregate {
    function: Copied<'static, AggregateTable<Opaque>>,
    info: AggregateInfo,
}

/// Holds `T`'s table.
struct Aggregates<T>(PhantomData<T>);

impl<T: AggregateFunction> Aggregates<T> {
    const TABLE: AggregateTable<T> = AggregateTable {
        state_words: |function| function.state_words(),
        reads: |function| function.reads(),
        tracks_seen: |function| function.tracks_seen(),
        update: |function, context, rows, distinct, states| {
            function.update(context, rows, distinct, states)
        },
        finalize: |function, context, states, groups| function.finalize(context, states, groups),
    };
}

impl DynAggregate {
    fn new<T: AggregateFunction + Copy + 'static>(
        function: T,
        info: AggregateInfo,
    ) -> DynAggregate {
        DynAggregate { function: Copied::with_table(function, &Aggregates::<T>::TABLE), info }
    }

    pub fn info(&self) -> AggregateInfo {
        self.info
    }

    pub(crate) fn function(&self) -> &Copied<'static, AggregateTable<Opaque>> {
        &self.function
    }
}

/// A built-in aggregate of words, as `info` describes it.
fn words(function: &'static dyn WordAggregate, reads: Reads, info: AggregateInfo) -> DynAggregate {
    DynAggregate::new(Words { function, reads, output: info.output }, info)
}

/// What `SUM`, `AVG` and `COUNT` are known to be: the type they make, and
/// whether a count, which is never null.
const fn plain(output: DataType, count: bool) -> AggregateInfo {
    let answer = None;
    AggregateInfo { output, nullable: !count, ignores_distinct: false, answer }
}

/// `COUNT(x)` of values of any type, or `COUNT(*)` of rows if `input` is
/// `None`.
pub fn count(input: Option<DataType>) -> Option<DynAggregate> {
    let info = plain(DataType::Int64, true);
    if input.is_some() {
        return Some(words(&Count, Reads::Nulls, info));
    }
    let info = AggregateInfo { answer: Some(Answer::Rows), ..info };
    Some(words(&CountStar, Reads::Nothing, info))
}

/// `SUM(x)` of values of `input`, or `None` if it doesn't add them.
pub fn sum(input: Option<DataType>) -> Option<DynAggregate> {
    Some(match input? {
        DataType::Int64 => words(&Sum, Reads::Values, plain(DataType::Int64, false)),
        DataType::Float64 => {
            let info = plain(DataType::Float64, false);
            words(&DoubleSum { mean: false }, Reads::Values, info)
        }
        DataType::String => return None,
    })
}

/// `AVG(x)` of values of `input`, a `Float64`, or `None` if it doesn't
/// average them.
pub fn avg(input: Option<DataType>) -> Option<DynAggregate> {
    let info = plain(DataType::Float64, false);
    Some(match input? {
        DataType::Int64 => words(&Avg, Reads::Values, info),
        DataType::Float64 => words(&DoubleSum { mean: true }, Reads::Values, info),
        DataType::String => return None,
    })
}

/// `MIN(x)`, or `MAX(x)` if `max`, of values of `input`, of any type.
#[inline(never)]
fn extreme(input: Option<DataType>, max: bool) -> Option<DynAggregate> {
    let input = input?;
    let answer = Some(if max { Answer::Greatest } else { Answer::Least });
    let info = AggregateInfo { output: input, nullable: true, ignores_distinct: true, answer };
    // Min flips every bit but the sign, so the least value is the greatest
    // word; max flips the sign, so words order as the values do.
    let function: &'static dyn WordAggregate = match (max, input) {
        (_, DataType::String) => return Some(DynAggregate::new(StringExtreme { max }, info)),
        (false, DataType::Int64) => &Extreme { mask: !(1 << 63), double: false },
        (false, DataType::Float64) => &Extreme { mask: !(1 << 63), double: true },
        (true, DataType::Int64) => &Extreme { mask: 1 << 63, double: false },
        (true, DataType::Float64) => &Extreme { mask: 1 << 63, double: true },
    };
    Some(words(function, Reads::Values, info))
}

/// `MIN(x)` of values of `input`, of any type.
pub fn min(input: Option<DataType>) -> Option<DynAggregate> {
    extreme(input, false)
}

/// `MAX(x)` of values of `input`, of any type.
pub fn max(input: Option<DataType>) -> Option<DynAggregate> {
    extreme(input, true)
}

/// Writes to `valid` a bit for each of `groups`, set if it's seen a value.
fn write_seen(valid: &mut Unwritten<u8>, groups: &[u32], states: &GroupStates) {
    let Some(seen) = &states.seen else {
        valid.fill(u8::MAX);
        return;
    };
    let seen = seen.each(groups, 1).map(|byte| *at!(byte, 0) != 0);
    valid.extend(pack(groups.len(), seen));
}

/// Calls `add` with the first `words` words of the state of each row's
/// group, its value, and whether it holds one, and marks the group seen if it
/// does and `SEEN`, as the function tracks it: the loop each function's
/// `update` shares. Its bounds are checked once, so the loop reads without
/// checks, and there's a loop for each case, as one deciding them each row
/// is slower.
#[inline]
fn scatter<const SEEN: bool>(
    input: &AggregateInput,
    groups: &[u32],
    states: GroupStates,
    words: usize,
    add: impl FnMut(&mut [i64], i64, bool),
) {
    let rows = input.rows;
    let groups = at!(groups, ..rows);
    let states = GroupStates { seen: if SEEN { states.seen } else { None }, ..states };
    let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(rows));
    let values = at!(input.values, ..rows);
    match valid {
        None => {
            let rows = values.iter().map(|&value| (value, true));
            update_each(states, groups, words, (rows, None), add);
        }
        Some(valid) => {
            let rows = values.iter().enumerate().map(|(row, &value)| (value, valid.get(row)));
            update_each(states, groups, words, (rows, Some(valid)), add);
        }
    }
}

/// As `scatter`, given each row's value and whether it holds one. Seen
/// bytes are marked after, as they're kept only once a null has arrived.
#[inline]
fn update_each(
    states: GroupStates,
    groups: &[u32],
    words: usize,
    (rows, valid): (impl Iterator<Item = (i64, bool)>, Option<Prefix<u64>>),
    mut add: impl FnMut(&mut [i64], i64, bool),
) {
    let GroupStates { mut states, seen } = states;
    states.each_mut(groups, words, rows, |state, (value, valid)| add(state, value, valid));
    if let Some(seen) = seen {
        mark_seen(seen, groups, valid);
    }
}

/// Marks each row's group in `seen` if the row holds a value, as `valid`
/// says, all if it's `None`. Out of line, as it's shared, and runs only
/// once a null has arrived.
#[inline(never)]
fn mark_seen(mut seen: Records<u8>, groups: &[u32], valid: Option<Prefix<u64>>) {
    let rows = (0..groups.len()).map(|row| valid.is_none_or(|valid| valid.get(row)));
    seen.each_mut(groups, 1, rows, |seen, valid| *at_mut!(seen, 0) |= u8::from(valid));
}

/// The sum of `input`'s values that aren't null, exactly. The high and low
/// 32 bits of the values are summed apart, which can't overflow for a batch
/// and vectorizes, unlike checking each addition.
fn batch_sum(input: &AggregateInput) -> i128 {
    check!(input.rows <= BATCH_ROWS_MAX as usize);
    let values = at!(input.values, ..input.rows);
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

/// `COUNT(*)`: how many rows a group holds.
struct CountStar;

impl WordAggregate for CountStar {
    fn state_words(&self) -> usize {
        1
    }

    fn tracks_seen(&self) -> bool {
        false
    }

    fn update(&self, _: &AggregateInput, groups: &[u32], states: GroupStates, _: &mut bool) {
        let mut states = states.states;
        states.each_mut(groups, 1, core::iter::repeat(()), |count, ()| *at_mut!(count, 0) += 1);
    }

    fn update_group(
        &self,
        input: &AggregateInput,
        group: u32,
        mut states: GroupStates,
        _: &mut bool,
    ) {
        *states.word_mut(group) += i64::try_from(input.rows).unwrap_or(0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        values.extend(states.states.each(groups, 1).map(|state| *at!(state, 0)));
        valid.fill(u8::MAX);
    }
}

/// `COUNT(column)`: how many of a group's rows hold a value. Reads as
/// `COUNT(*)` does.
struct Count;

impl WordAggregate for Count {
    fn state_words(&self) -> usize {
        1
    }

    fn tracks_seen(&self) -> bool {
        false
    }

    fn update(&self, input: &AggregateInput, groups: &[u32], states: GroupStates, _: &mut bool) {
        let groups = at!(groups, ..input.rows);
        let valid = input.valid.map(|valid| BitSlice::of(valid).prefix(input.rows));
        let rows = (0..input.rows).map(|row| valid.is_none_or(|valid| valid.get(row)));
        let mut states = states.states;
        states.each_mut(groups, 1, rows, |count, valid| *at_mut!(count, 0) += i64::from(valid));
    }

    fn update_group(
        &self,
        input: &AggregateInput,
        group: u32,
        mut states: GroupStates,
        _: &mut bool,
    ) {
        *states.word_mut(group) += i64::try_from(input.count_valid()).unwrap_or(0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        CountStar.finalize(states, groups, values, valid);
    }
}

/// `SUM`: the total of a group's values, null if it holds none.
struct Sum;

impl WordAggregate for Sum {
    fn state_words(&self) -> usize {
        1
    }

    fn tracks_seen(&self) -> bool {
        true
    }

    fn update(
        &self,
        input: &AggregateInput,
        groups: &[u32],
        states: GroupStates,
        overflow: &mut bool,
    ) {
        let mut ovf = false;
        scatter::<true>(input, groups, states, 1, |total, value, valid| {
            // A null row's value is added too, masked out, to avoid a branch.
            let (sum, o) = at!(total, 0).overflowing_add(value & mask(valid));
            (*at_mut!(total, 0), ovf) = (sum, ovf | o);
        });
        *overflow |= ovf;
    }

    fn update_group(
        &self,
        input: &AggregateInput,
        group: u32,
        mut states: GroupStates,
        overflow: &mut bool,
    ) {
        let sum = i64::try_from(batch_sum(input));
        let (total, o) = states.word(group).overflowing_add(sum.unwrap_or(0));
        *states.word_mut(group) = total;
        *overflow |= sum.is_err() || o;
        states.mark(group, input.count_valid() != 0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        values.extend(states.states.each(groups, 1).map(|state| *at!(state, 0)));
        write_seen(valid, groups, &states);
    }
}

/// `MIN` or `MAX`: a group's extreme value, null if it holds none. The state
/// is the value, its bits flipped by a mask chosen so that, as unsigned
/// words, the larger state is the value wanted and zero is below every value:
/// a zeroed state holds nothing, and states merge by unsigned maximum. A
/// double's bits are first made to order as an integer's, with `key_if`.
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
}

impl WordAggregate for Extreme {
    fn state_words(&self) -> usize {
        1
    }

    fn tracks_seen(&self) -> bool {
        true
    }

    fn update(&self, input: &AggregateInput, groups: &[u32], states: GroupStates, _: &mut bool) {
        scatter::<true>(input, groups, states, 1, |state, value, valid| {
            let state = at_mut!(state, 0);
            *state = state.cast_unsigned().max(self.encode(value, valid)).cast_signed();
        });
    }

    fn update_group(
        &self,
        input: &AggregateInput,
        group: u32,
        mut states: GroupStates,
        _: &mut bool,
    ) {
        let mut best = states.word(group).cast_unsigned();
        for (row, &value) in at!(input.values, ..input.rows).iter().enumerate() {
            best = best.max(self.encode(value, input.is_valid(row)));
        }
        *states.word_mut(group) = best.cast_signed();
        states.mark(group, input.count_valid() != 0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        values.extend(states.states.each(groups, 1).map(|state| self.decode(*at!(state, 0))));
        write_seen(valid, groups, &states);
    }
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

impl AggregateFunction for StringExtreme {
    fn state_words(&self) -> usize {
        1
    }

    fn reads(&self) -> Reads {
        Reads::Values
    }

    fn tracks_seen(&self) -> bool {
        false
    }

    fn update(
        &self,
        context: &mut Context,
        rows: AggregateRows,
        distinct: Option<&mut Distinct>,
        mut states: GroupStates,
    ) -> Result<(), Error> {
        check!(distinct.is_none());
        let AggregateRows { column, select, rows, groups } = rows;
        let Some(column) = column else { failed!() };
        check!(column.data_type() == DataType::String);
        let values = column.values();
        let strings = values.strings();
        let form = column.form();
        // The string at batch row `row`, or `None` if it's null.
        let string = |row: usize| {
            let value = match form {
                Form::Flat => row,
                Form::Dictionary(indices) => *at!(indices, row) as usize,
                Form::Constant | Form::Sequence(_) => failed!(),
            };
            #[expect(clippy::cast_possible_truncation, reason = "a batch's value")]
            (!values.is_null(value as u32)).then(|| strings.get(value))
        };
        // Of one group, only a dictionary's first row of each entry need be
        // compared, if it has no more entries than rows.
        let mut firsts = None;
        let rows = match form {
            Form::Dictionary(indices) if groups.is_none() && values.len() as usize <= rows => {
                let entries = values.len() as usize;
                let firsts = firsts.insert(context.indices::<u32>(rows)?);
                first_rows(context, indices, entries, select, rows, firsts)?;
                firsts.written().len()
            }
            _ => rows,
        };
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
            let better = best.is_none_or(|best| candidate.cmp(best) == wanted);
            if better {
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
        states: GroupStates,
        groups: &[u32],
    ) -> Result<ColumnView, Error> {
        let mut ids = context.values::<i64>(groups.len())?;
        ids.extend(states.states.each(groups, 1).map(|state| *at!(state, 0)));
        write_strings(context, ids.written())
    }
}

/// `AVG`: the mean of a group's values, a float, null if it holds none. The
/// state is the sum, in two words, low then high, so it can't overflow, then
/// how many values there are: a mean fits where the sum it's of may not, as
/// with `AVG(UserID)` over ClickBench's 100M rows.
struct Avg;

/// Where the count is in an `Avg` state.
const AVG_COUNT: usize = 2;

/// The two words of a sum, low then high, as one.
fn int128(state: &[i64]) -> i128 {
    i128::from(*at!(state, 1)) << 64 | i128::from(at!(state, 0).cast_unsigned())
}

/// Writes `sum` to its two words.
fn set_int128(state: &mut [i64], sum: i128) {
    #[expect(clippy::cast_possible_truncation, reason = "split in two")]
    at_mut!(state, ..2).copy_from_slice(&[sum as i64, (sum >> 64) as i64]);
}

impl WordAggregate for Avg {
    fn state_words(&self) -> usize {
        AVG_COUNT + 1
    }

    fn tracks_seen(&self) -> bool {
        false
    }

    fn update(&self, input: &AggregateInput, groups: &[u32], states: GroupStates, _: &mut bool) {
        scatter::<false>(input, groups, states, AVG_COUNT + 1, |state, value, valid| {
            set_int128(state, int128(state) + i128::from(value & mask(valid)));
            *at_mut!(state, AVG_COUNT) += i64::from(valid);
        });
    }

    fn update_group(&self, input: &AggregateInput, group: u32, states: GroupStates, _: &mut bool) {
        let mut states = states.states;
        let state = at_mut!(states.get_mut(group as usize), ..=AVG_COUNT);
        set_int128(state, int128(state) + batch_sum(input));
        *at_mut!(state, AVG_COUNT) += i64::try_from(input.count_valid()).unwrap_or(0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        let states = states.states;
        values.extend(states.each(groups, AVG_COUNT + 1).map(|state| {
            let (low, high) = (*at!(state, 0), *at!(state, 1));
            // i128 to f64 is a slow library call, and few sums need it.
            #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
            let sum = if high == low >> 63 { low as f64 } else { int128(state) as f64 };
            #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
            let mean = sum / *at!(state, AVG_COUNT) as f64;
            mean.to_bits().cast_signed()
        }));
        let held = states.each(groups, AVG_COUNT + 1).map(|state| *at!(state, AVG_COUNT) != 0);
        valid.extend(pack(groups.len(), held));
    }
}

/// The double whose bits are `value`, or 0.0 if not `valid`.
fn double(value: i64, valid: bool) -> f64 {
    f64::from_bits((value & mask(valid)).cast_unsigned())
}

/// The sum of `input`'s doubles that aren't null, added in order.
fn batch_double_sum(input: &AggregateInput) -> f64 {
    let values = at!(input.values, ..input.rows).iter().enumerate();
    values.fold(0.0, |sum, (row, &value)| sum + double(value, input.is_valid(row)))
}

/// `SUM` or `AVG` of doubles: the state is the total's bits, then how many
/// values it's of, which is 0 for a null result.
struct DoubleSum {
    /// Whether it's `AVG`.
    mean: bool,
}

impl WordAggregate for DoubleSum {
    fn state_words(&self) -> usize {
        2
    }

    fn tracks_seen(&self) -> bool {
        false
    }

    fn update(&self, input: &AggregateInput, groups: &[u32], states: GroupStates, _: &mut bool) {
        scatter::<false>(input, groups, states, 2, |state, value, valid| {
            let sum = double(*at!(state, 0), true) + double(value, valid);
            *at_mut!(state, 0) = sum.to_bits().cast_signed();
            *at_mut!(state, 1) += i64::from(valid);
        });
    }

    fn update_group(&self, input: &AggregateInput, group: u32, states: GroupStates, _: &mut bool) {
        let mut states = states.states;
        let state = at_mut!(states.get_mut(group as usize), ..2);
        let sum = double(*at!(state, 0), true) + batch_double_sum(input);
        *at_mut!(state, 0) = sum.to_bits().cast_signed();
        *at_mut!(state, 1) += i64::try_from(input.count_valid()).unwrap_or(0);
    }

    fn finalize(
        &self,
        states: GroupStates,
        groups: &[u32],
        values: &mut Unwritten<i64>,
        valid: &mut Unwritten<u8>,
    ) {
        let states = states.states;
        values.extend(states.each(groups, 2).map(|state| {
            #[expect(clippy::cast_precision_loss, reason = "means are approximate")]
            let count = if self.mean { *at!(state, 1) as f64 } else { 1.0 };
            (double(*at!(state, 0), true) / count).to_bits().cast_signed()
        }));
        let held = states.each(groups, 2).map(|state| *at!(state, 1) != 0);
        valid.extend(pack(groups.len(), held));
    }
}

/// Whether `row` isn't null by `validity`.
pub(crate) fn is_valid(validity: Validity, row: usize) -> bool {
    check!(row < validity.row_count() as usize);
    #[expect(clippy::cast_possible_truncation, reason = "a batch's row")]
    validity.is_valid(row as u32)
}

/// The words of `column` at the rows `select` keeps: all of them if it's
/// empty, or else a copy, in `copy`.
pub(crate) fn gathered<'a>(
    context: &mut Context,
    select: &[u16],
    column: &'a [i64],
    copy: &'a mut Option<Buffer>,
) -> Result<&'a [i64], Error> {
    if select.is_empty() {
        return Ok(column);
    }
    let mut words = context.values::<i64>(select.len())?;
    words.extend(select.iter().map(|&row| *at!(column, usize::from(row))));
    Ok(copy.insert(words.finish()).as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `COUNT(x)` counts a dictionary with a null entry, as Parquet's are.
    #[test]
    fn counts_the_values_of_a_dictionary_with_nulls() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let mut entries = Buffer::allocate(env, 16).unwrap();
        entries.as_mut_slice::<i64>().copy_from_slice(&[7, 8]);
        let mut validity = Buffer::allocate(env, 1).unwrap();
        validity.as_mut_slice::<u8>()[0] = 0b01;
        let entries =
            ColumnView::new(&mut context, DataType::Int64, entries, Some(validity)).unwrap();
        let mut indices = Buffer::allocate(env, 12).unwrap();
        indices.as_mut_slice::<u32>().copy_from_slice(&[1, 0, 0]);
        let column = ColumnView::dictionary(&mut context, &entries, indices).unwrap();
        let valid = valid_rows(&mut context, &column, &[], 3).unwrap().unwrap();
        assert_eq!(valid.as_slice::<u64>()[0], 0b110);
    }
}
