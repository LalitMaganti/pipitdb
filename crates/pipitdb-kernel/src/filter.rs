//! Filters on one column, such as `x > 5` or `x IS NULL`.
//!
//! Each narrows a `Selection` to the rows its condition is true for. It
//! drops the rest: those it's false for, and for a comparison the null rows,
//! for which SQL's condition is neither true nor false.

use crate::containers::{Array, BitSlice};
use core::cmp::Ordering;

use crate::algorithms::murmur_hash;
pub use crate::algorithms::ordered::{float_key, string_key};
use crate::allocator::AllocError;
use crate::column::{ColumnView, DataType, Form, Forms, Strings};
use crate::containers::{FlatHashMap, Key};
use crate::env::Env;
use crate::row_batch::BATCH_ROWS_MAX;
use crate::selection::Selection;
use crate::simd;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Comparison {
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

impl Comparison {
    /// Whether it holds for a cell ordered `order` against the value.
    pub(crate) fn holds(self, order: Ordering) -> bool {
        match self {
            Comparison::Equal => order.is_eq(),
            Comparison::NotEqual => order.is_ne(),
            Comparison::Less => order.is_lt(),
            Comparison::LessEqual => order.is_le(),
            Comparison::Greater => order.is_gt(),
            Comparison::GreaterEqual => order.is_ge(),
        }
    }
    /// Whether it holds for `cell` against `string`, byte by byte. Equality
    /// needn't order, so reads no string of another length.
    pub(crate) fn holds_for(self, cell: &[u8], string: &[u8]) -> bool {
        match self {
            Comparison::Equal => cell == string,
            Comparison::NotEqual => cell != string,
            _ => self.holds(cell.cmp(string)),
        }
    }

    /// The comparison with its sides swapped.
    pub fn flipped(self) -> Comparison {
        match self {
            Comparison::Less => Comparison::Greater,
            Comparison::LessEqual => Comparison::GreaterEqual,
            Comparison::Greater => Comparison::Less,
            Comparison::GreaterEqual => Comparison::LessEqual,
            Comparison::Equal | Comparison::NotEqual => self,
        }
    }

    /// The least and greatest of the integers this holds for against
    /// `value`; none for `NotEqual`, which holds for two ranges.
    pub fn range(self, value: i64) -> Option<(i64, i64)> {
        Some(match self {
            Comparison::Equal => (value, value),
            Comparison::NotEqual => return None,
            Comparison::Less => (i64::MIN, value.checked_sub(1)?),
            Comparison::LessEqual => (i64::MIN, value),
            Comparison::Greater => (value.checked_add(1)?, i64::MAX),
            Comparison::GreaterEqual => (value, i64::MAX),
        })
    }

    /// The comparison true for exactly the non-null rows this is false for.
    /// Floats are ordered totally, so this holds for them too.
    pub fn negated(self) -> Comparison {
        match self {
            Comparison::Equal => Comparison::NotEqual,
            Comparison::NotEqual => Comparison::Equal,
            Comparison::Less => Comparison::GreaterEqual,
            Comparison::LessEqual => Comparison::Greater,
            Comparison::Greater => Comparison::LessEqual,
            Comparison::GreaterEqual => Comparison::Less,
        }
    }
}

/// Narrows `selection` to the rows where `column <comparison> key`: an
/// integer column's value, or a double column's `float_key`.
pub fn compare(column: &ColumnView, comparison: Comparison, key: i64, selection: &mut Selection) {
    let Some(range) = Range::of(comparison, key) else {
        check_covers(column, selection);
        return drop_all(selection);
    };
    within(column, range, selection);
}

/// Narrows `selection` to the rows of `column` within `range`: an integer
/// column's values, or a double column's `float_key`s.
pub(crate) fn within(column: &ColumnView, range: Range, selection: &mut Selection) {
    check_covers(column, selection);
    if column.data_type() == DataType::Float64 {
        return compare_form(column, column.values().float64s(), float_key, range, selection);
    }
    keep_within(column, range, selection);
}

/// Narrows `selection` to the rows of `column`, an integer column, within
/// `range`.
pub(crate) fn keep_within(column: &ColumnView, range: Range, selection: &mut Selection) {
    check!(column.data_type() == DataType::Int64);
    if column.is_in(Forms::SEQUENCE) {
        return keep_sequence(column, range, selection);
    }
    let cells = column.values().int64s();
    let flat = matches!(column.form(), Form::Flat);
    let validity = flat.then(|| column.validity()).flatten();
    // Eight at a time, but where a slice's first row isn't a byte's first
    // bit, which is rare.
    let aligned = validity.is_none_or(|validity| validity.bits().1 == 0);
    if simd::EIGHT_AT_A_TIME && flat && selection.is_prefix() && aligned {
        let cells = at!(cells, ..selection.len() as usize);
        let kept = |eight| simd::in_range(eight, range.lo, range.span);
        let eights = cells.as_chunks::<8>().0;
        let one = |row: usize| {
            let valid = validity.is_none_or(|validity| {
                let (bits, start) = validity.bits();
                BitSlice::of(bits).get(start as usize + row)
            });
            valid & range.contains(*at!(cells, row))
        };
        let Some(validity) = validity else {
            return selection.keep_prefix(eights.iter().map(kept), one);
        };
        let (bits, _) = validity.bits();
        // Every row has a bit, so each eight's bits are a byte of the bitmap.
        check!(bits.len() * 8 >= cells.len());
        // Each half kept and not null.
        let both = |(low, high): simd::Halves, valid: u8| (low & valid, high & valid >> 4);
        let eights = eights.iter().zip(bits).map(|(eight, &valid)| both(kept(eight), valid));
        return selection.keep_prefix(eights, one);
    }
    compare_form(column, cells, |cell| cell, range, selection);
}

/// The most values an `IN` list can have for each row to be compared with
/// each: Perfetto's `kFilterInKeyScanThreshold`. Longer lists are kept in a
/// hash map, as Perfetto's are.
pub const IN_SCAN_MAX: usize = 16;

/// A value of a longer `IN` list, in its set: its hash, and the value, an
/// integer, or a string's place in the predicate's strings. It's found by
/// what it stands for, with `FlatHashMap::find_by`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Listed {
    pub hash: u64,
    pub value: i64,
}

impl Key for Listed {
    fn hash(&self) -> u64 {
        self.hash
    }
}

/// Narrows `selection` to the rows where `column`, an integer column, is one
/// of `values` if `want`, or none of them if not. Null rows are dropped
/// either way. A list of more than `IN_SCAN_MAX` values is looked up in
/// `set`, which holds them.
pub fn is_in(
    column: &ColumnView,
    values: &[i64],
    set: Option<&FlatHashMap<Listed, ()>>,
    want: bool,
    selection: &mut Selection,
) {
    check!(!values.is_empty());
    check!(column.data_type() == DataType::Int64);
    // A sequence holds one value, not one a row.
    if let Form::Sequence(first) = column.form() {
        return sequence_in(column, first, values, set, want, selection);
    }
    check_covers(column, selection);
    let cells = column.values().int64s();
    match column.form() {
        Form::Flat => {}
        // One value for every row: kept or dropped together.
        Form::Constant if !column.is_null(0) && values.contains(at!(cells, 0)) == want => {
            return;
        }
        Form::Constant => return drop_all(selection),
        // Only string conditions take dictionaries: see `FilterOp::accepts`.
        Form::Dictionary(_) | Form::Sequence(_) => failed!(),
    }
    if values.len() > IN_SCAN_MAX {
        let Some(set) = set else { failed!() };
        let listed = |cell: i64| {
            set.find_by(murmur_hash::mix(cell.cast_unsigned()), |held| held.value == cell).is_some()
        };
        retain_valid(column, selection, cells, |cell| listed(cell) == want);
    } else {
        // Each row is compared with all of a list of fixed length at once:
        // 4 values, or 16, padded with copies of the first.
        let mut list = [*at!(values, 0); IN_SCAN_MAX];
        at_mut!(list, ..values.len()).copy_from_slice(values);
        match list.first_chunk::<4>() {
            Some(&four) if values.len() <= 4 => scan(column, selection, cells, four, want),
            _ => scan(column, selection, cells, list, want),
        }
    }
}

/// Narrows `selection` to the rows of `column`, a flat integer column whose
/// values `cells` are, that are among `list` if `want`, or not if not.
fn scan<const N: usize>(
    column: &ColumnView,
    selection: &mut Selection,
    cells: &[i64],
    list: [i64; N],
    want: bool,
) {
    let listed = move |cell| crate::simd::listed(&list, cell) == want;
    retain_valid(column, selection, cells, listed);
}

/// As `is_in`, for `column`, a sequence from `first`: each listed value is
/// one row, its number from `first`, so the rows are marked from the values
/// if there are fewer of them, and no value is read.
#[inline(never)]
fn sequence_in(
    column: &ColumnView,
    first: i64,
    values: &[i64],
    set: Option<&FlatHashMap<Listed, ()>>,
    want: bool,
    selection: &mut Selection,
) {
    let rows = column.row_count();
    check!(selection.rows() <= rows);
    let mut marked = [0_u8; BATCH_ROWS_MAX as usize / 8];
    let mut mark = |row: u32| *at_mut!(marked, row as usize / 8) |= 1 << (row % 8);
    match set {
        Some(set) if values.len() > rows as usize => {
            for row in 0..rows {
                let value = first.wrapping_add(i64::from(row));
                let hash = murmur_hash::mix(value.cast_unsigned());
                if set.find_by(hash, |held| held.value == value).is_some() {
                    mark(row);
                }
            }
        }
        _ => {
            for &value in values {
                let row = value.checked_sub(first).and_then(|row| u32::try_from(row).ok());
                if let Some(row) = row.filter(|&row| row < rows) {
                    mark(row);
                }
            }
        }
    }
    if !selection.is_prefix() {
        return keep_bits(selection, &marked, 0, want);
    }
    if !want {
        for byte in &mut marked {
            *byte = !*byte;
        }
    }
    selection.keep_marked(&marked);
}

/// Narrows `selection` to the rows where `column <comparison> string`, a
/// string column compared byte by byte.
pub fn compare_string(
    column: &ColumnView,
    comparison: Comparison,
    string: &[u8],
    selection: &mut Selection,
) {
    let equality = matches!(comparison, Comparison::Equal | Comparison::NotEqual);
    if !equality || !matches!(column.form(), Form::Flat) {
        let holds = |cell: &[u8]| comparison.holds_for(cell, string);
        return keep_strings(column, &holds, selection);
    }
    check_covers(column, selection);
    check!(column.data_type() == DataType::String);
    let strings = column.values().strings();
    check!(strings.len() >= selection.rows() as usize);
    // Equality needn't order: most cells differ in length, so aren't read.
    // One test for both `=` and `<>`, so the loop isn't copied.
    let equal = comparison == Comparison::Equal;
    keep_valid(column, false, selection);
    if string.is_empty() {
        return retain_strings(selection, strings, |cell| cell.is_empty() == equal);
    }
    retain_strings(selection, strings, |cell| (cell == string) == equal);
}

/// Narrows `selection` to the rows of `column`, a string column that isn't a
/// dictionary, whose string `holds` is true for. One loop for every such
/// test, so it isn't copied.
#[inline(never)]
pub fn keep_strings(column: &ColumnView, holds: &dyn Fn(&[u8]) -> bool, selection: &mut Selection) {
    check_covers(column, selection);
    check!(column.data_type() == DataType::String);
    let strings = column.values().strings();
    match column.form() {
        Form::Flat => {}
        // One value for every row: kept or dropped together.
        Form::Constant if !column.is_null(0) && holds(strings.get(0)) => {
            return;
        }
        Form::Constant => return drop_all(selection),
        // Only string conditions take dictionaries, which they test by entry:
        // see `FilterOp::accepts`. Sequences are integers.
        Form::Dictionary(_) | Form::Sequence(_) => failed!(),
    }
    keep_valid(column, false, selection);
    retain_strings(selection, strings, holds);
}

/// What `Entries::find` sets an entry's bit for.
#[derive(Clone, Copy)]
pub enum EntryTest<'a> {
    /// Being null if wanted, or else not.
    Null,
    /// Not being null, and the function being true for its string.
    String(&'a dyn Fn(&[u8]) -> bool),
    /// Not being null, and its string comparing so with this one: the
    /// commonest test, made without a call.
    Compare(Comparison, &'a [u8]),
}

/// Which entries of a dictionary a condition is `want` for, a bit for each:
/// found once for each dictionary, and kept while batches share it, as a
/// chunk's do, so a dictionary of a few strings over many rows costs a few
/// tests.
#[derive(Default)]
pub struct Entries {
    /// A column of the dictionary they're for, kept so its values aren't
    /// freed, and their address reused, while the bits are.
    dictionary: Option<ColumnView>,
    /// What the condition is wanted to be for the entries with bits set.
    want: bool,
    /// Bit `e` is set if the condition is `want` for entry `e`.
    bits: Option<Array<u64>>,
    /// How many bits are set.
    matched: u32,
    /// The entry whose bit is set, if it's the only one.
    only: u32,
}

impl Entries {
    /// Finds the bits for `column`'s dictionary and `want`, set by `test`,
    /// unless found already.
    pub fn find(
        &mut self,
        env: &Env,
        column: &ColumnView,
        want: bool,
        test: EntryTest<'_>,
    ) -> Result<&Self, AllocError> {
        let found = self.want == want
            && self.dictionary.as_ref().is_some_and(|dictionary| dictionary.shares_values(column));
        if !found {
            let values = column.values();
            let mut bits: Array<u64> =
                Array::zeroed(env, BitSlice::<u64>::words_for(values.len() as usize))?;
            let strings = (!matches!(test, EntryTest::Null)).then(|| values.strings());
            for e in 0..values.len() {
                let null = values.is_null(e);
                let passes = match (test, strings) {
                    (EntryTest::String(holds), Some(strings)) => {
                        !null && holds(strings.get(e as usize))
                    }
                    (EntryTest::Compare(comparison, string), Some(strings)) => {
                        !null && comparison.holds_for(strings.get(e as usize), string)
                    }
                    _ => null == want,
                };
                BitSlice::of_mut(&mut bits).set_if(e as usize, passes);
            }
            self.matched = BitSlice::of(&bits).count_ones();
            if self.matched == 1 {
                for (word, &set) in (0..).zip(bits.iter()) {
                    if set != 0 {
                        self.only = word * 64 + set.trailing_zeros();
                    }
                }
            }
            (self.dictionary, self.want, self.bits) = (Some(column.clone()), want, Some(bits));
        }
        Ok(self)
    }
}

/// Narrows `selection` to the rows of `column`, a dictionary, whose entry's
/// bit is set in `entries`. One test for every condition, so the loops it
/// runs aren't copied for each.
pub fn keep_entries(column: &ColumnView, entries: &Entries, selection: &mut Selection) {
    check_covers(column, selection);
    let Form::Dictionary(indices) = column.form() else { failed!() };
    let Some(bits) = &entries.bits else { failed!() };
    // When no entry or every entry matches, rows needn't be read.
    if entries.matched == 0 {
        return drop_all(selection);
    }
    if entries.matched == column.values().len() {
        return;
    }
    let only = entries.matched == 1;
    if simd::EIGHT_AT_A_TIME && only && selection.is_prefix() {
        let indices = at!(indices, ..selection.len() as usize);
        let eights =
            indices.as_chunks::<8>().0.iter().map(|eight| simd::equal(eight, entries.only));
        return selection.keep_prefix(eights, |row| *at!(indices, row) == entries.only);
    }
    // One entry, as an equality's, is tested as Perfetto tests an interned
    // string: by comparing each row's index with it.
    if only {
        return keep_cells(selection, indices, |e| e == entries.only);
    }
    keep_bits_at(selection, indices, bits);
}

/// `compare` for any form of `column`, whose values `cells` reads.
fn compare_form<T: Copy>(
    column: &ColumnView,
    cells: &[T],
    key: impl Fn(T) -> i64 + Copy,
    range: Range,
    selection: &mut Selection,
) {
    let values = column.values();
    match column.form() {
        Form::Flat => compare_cells(column, cells, key, range, selection),
        // One value for every row: kept or dropped together.
        Form::Constant => {
            if values.is_null(0) || !range.contains(key(*at!(cells, 0))) {
                drop_all(selection);
            }
        }
        // Only string comparisons take dictionaries: see `FilterOp::accepts`.
        // `compare` takes sequences before reading values.
        Form::Dictionary(_) | Form::Sequence(_) => failed!(),
    }
}

/// Narrows `selection` to the rows of `column`, a sequence from `first`,
/// whose values are in `range`. Each row's value is its number from `first`,
/// so no value is read, and when every row is kept and `range` doesn't wrap,
/// those kept are one run of them, kept at once, as Perfetto keeps a range of
/// ids.
#[inline(never)]
fn keep_sequence(column: &ColumnView, range: Range, selection: &mut Selection) {
    let Form::Sequence(first) = column.form() else { failed!() };
    let (lo, hi) = (i128::from(range.lo), i128::from(range.lo) + i128::from(range.span));
    if selection.is_prefix() && hi <= i128::from(i64::MAX) {
        let rows = i128::from(selection.len());
        let start = (lo - i128::from(first)).clamp(0, rows);
        let end = (hi - i128::from(first) + 1).clamp(start, rows);
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "rows")]
        return selection.keep_range(start as u32, (end - start) as u32);
    }
    keep(selection, move |row| range.contains(first.wrapping_add(i64::from(row))));
}

/// Narrows `selection` to the null rows if `nulls`, or else to the others.
pub fn is_null(column: &ColumnView, nulls: bool, selection: &mut Selection) {
    check_covers(column, selection);
    match column.form() {
        Form::Flat => {}
        // One value for every row: kept or dropped together.
        Form::Constant if column.is_null(0) == nulls => return,
        Form::Constant => return drop_all(selection),
        // A sequence has no nulls.
        Form::Sequence(_) if nulls => return drop_all(selection),
        Form::Sequence(_) => return,
        // Tested by entry: see `Entries::find`.
        Form::Dictionary(_) => failed!(),
    }
    keep_valid(column, nulls, selection);
}

/// The keys `lo` to `lo + span`, wrapping from `i64::MAX` to `i64::MIN`, so
/// one test covers every comparison: `!= v` is `v + 1` round to `v - 1`.
#[derive(Clone, Copy)]
pub(crate) struct Range {
    pub(crate) lo: i64,
    pub(crate) span: u64,
}

impl Range {
    /// The keys `key <comparison> value` is true for, or `None` if none.
    pub(crate) fn of(comparison: Comparison, value: i64) -> Option<Range> {
        let (lo, hi) = match comparison {
            Comparison::Equal => (value, value),
            Comparison::NotEqual => (value.wrapping_add(1), value.wrapping_sub(1)),
            Comparison::Less => (i64::MIN, value.checked_sub(1)?),
            Comparison::LessEqual => (i64::MIN, value),
            Comparison::Greater => (value.checked_add(1)?, i64::MAX),
            Comparison::GreaterEqual => (value, i64::MAX),
        };
        Some(Range::between(lo, hi))
    }

    /// The keys `lo` to `hi`, round from `i64::MAX` to `i64::MIN` if `hi`
    /// is below `lo`.
    pub(crate) fn between(lo: i64, hi: i64) -> Range {
        Range { lo, span: hi.wrapping_sub(lo).cast_unsigned() }
    }

    /// One subtraction and one comparison, with no branch.
    #[inline]
    pub(crate) fn contains(self, key: i64) -> bool {
        key.wrapping_sub(self.lo).cast_unsigned() <= self.span
    }
}

/// `compare` for `cells`, the values of `column`, whose keys are `key`.
fn compare_cells<T: Copy>(
    column: &ColumnView,
    cells: &[T],
    key: impl Fn(T) -> i64 + Copy,
    range: Range,
    selection: &mut Selection,
) {
    retain_valid(column, selection, cells, move |cell| range.contains(key(cell)));
}

/// As `keep_cells`, but first drops the null rows of `column`, in one loop
/// every test shares, so `test` reads only rows that aren't null.
pub(crate) fn retain_valid<T: Copy>(
    column: &ColumnView,
    selection: &mut Selection,
    cells: &[T],
    test: impl FnMut(T) -> bool,
) {
    keep_valid(column, false, selection);
    keep_cells(selection, cells, test);
}

/// Narrows `selection` to the null rows of `column`, a flat column, if
/// `nulls`, or else to the others. One loop for every test that drops null
/// rows.
#[inline(never)]
fn keep_valid(column: &ColumnView, nulls: bool, selection: &mut Selection) {
    match column.validity() {
        // No row is null.
        None if nulls => drop_all(selection),
        None => {}
        Some(validity) => {
            let (bits, start) = validity.bits();
            keep_bits(selection, bits, start, !nulls);
        }
    }
}

/// Narrows `selection` to the rows whose bit of `bits`, from bit `start`,
/// is `want`. One loop for null rows and marked ones.
#[inline(never)]
fn keep_bits(selection: &mut Selection, bits: &[u8], start: u32, want: bool) {
    selection.retain_bits(bits, start, |bit| bit == want);
}

fn drop_all(selection: &mut Selection) {
    selection.keep_range(0, 0);
}

/// Narrows `selection` to the rows `test` is true for. Never inlined, so
/// each test's loop is in a small function of its own, where it's aligned:
/// inlined into a large one, it looks cold, and isn't.
#[inline(never)]
fn keep(selection: &mut Selection, test: impl FnMut(u16) -> bool) {
    selection.retain(test);
}

/// As `keep`, giving `test` each row's value of `cells`, read without
/// checking each, as `Selection::retain_cells` checks once.
#[inline(never)]
fn keep_cells<T: Copy>(selection: &mut Selection, cells: &[T], test: impl FnMut(T) -> bool) {
    selection.retain_cells(cells, test);
}

/// Keeps the rows whose entry in `indices` has its bit in `bits` set. Never
/// inlined, as `keep` isn't.
#[inline(never)]
fn keep_bits_at(selection: &mut Selection, indices: &[u32], bits: &[u64]) {
    selection.retain_bits_at(indices, bits);
}

/// As `keep`, giving `test` each row's string of `strings`, read without
/// checking each, as `Strings::retain` checks once.
#[inline(never)]
fn retain_strings(selection: &mut Selection, strings: Strings, test: impl FnMut(&[u8]) -> bool) {
    strings.retain(selection, test);
}

/// Checks every row `selection` may keep is a row of `column`.
fn check_covers(column: &ColumnView, selection: &Selection) {
    check!(selection.rows() <= column.row_count());
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    use crate::buffer::Buffer;
    use crate::column::Forms;
    use crate::context::Context;
    use crate::selection::Kept;

    /// `0, 1, ..., 9`, with rows in `nulls` null.
    fn int64s(nulls: &[u16]) -> ColumnView {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 80).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let validity = (!nulls.is_empty()).then(|| {
            let mut validity = Buffer::allocate(env, 2).unwrap();
            for row in 0..10_u16 {
                if !nulls.contains(&row) {
                    BitSlice::of_mut(validity.as_mut_slice::<u8>()).set(row as usize);
                }
            }
            validity
        });
        ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, validity).unwrap()
    }

    /// The rows `filter` keeps of all ten.
    fn kept(filter: impl FnOnce(&mut Selection)) -> Vec<u16> {
        let mut selection = Selection::all(10);
        filter(&mut selection);
        match selection.kept() {
            #[expect(clippy::cast_possible_truncation, reason = "at most 10")]
            Kept::Prefix => (0..selection.len() as u16).collect(),
            Kept::None => Vec::new(),
            Kept::Select(rows) => rows.to_vec(),
        }
    }

    #[test]
    fn compares() {
        let column = int64s(&[]);
        let rows = |comparison| kept(|s| compare(&column, comparison, 6, s));
        assert_eq!(rows(Comparison::Equal), [6]);
        assert_eq!(rows(Comparison::NotEqual), [0, 1, 2, 3, 4, 5, 7, 8, 9]);
        assert_eq!(rows(Comparison::Less), [0, 1, 2, 3, 4, 5]);
        assert_eq!(rows(Comparison::LessEqual), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(rows(Comparison::Greater), [7, 8, 9]);
        assert_eq!(rows(Comparison::GreaterEqual), [6, 7, 8, 9]);
    }

    #[test]
    fn compares_sequences_by_their_rows() {
        let env = Env::current();
        let context = &mut Context::new(env, None);
        let (flat, sequence) = (int64s(&[]), ColumnView::sequence(context, 0, 10).unwrap());
        for comparison in [
            Comparison::Equal,
            Comparison::NotEqual,
            Comparison::Less,
            Comparison::LessEqual,
            Comparison::Greater,
            Comparison::GreaterEqual,
        ] {
            let rows = |column| kept(|s| compare(column, comparison, 6, s));
            assert_eq!(rows(&sequence), rows(&flat));
        }
        // Row 0 of a slice from row 3 of one from 100 is 103.
        let from = ColumnView::sequence(context, 100, 13).unwrap().slice(3, 10);
        assert_eq!(kept(|s| compare(&from, Comparison::Less, 105, s)), [0, 1]);
        assert!(kept(|s| is_null(&from, true, s)).is_empty());
        let mut flat = from.clone();
        flat.make_in(context, Forms::FLAT).unwrap();
        assert_eq!(flat.int64s(), [103, 104, 105, 106, 107, 108, 109, 110, 111, 112]);
    }

    /// Whether a comparison holds, as Rust's operators say.
    type Holds = fn(&i64, &i64) -> bool;

    #[test]
    fn compares_at_the_ends_of_the_range() {
        let env = Env::current();
        let cells = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        let mut values = Buffer::allocate(env, 56).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&cells);
        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();
        let comparisons: [(Comparison, Holds); 6] = [
            (Comparison::Equal, i64::eq),
            (Comparison::NotEqual, i64::ne),
            (Comparison::Less, i64::lt),
            (Comparison::LessEqual, i64::le),
            (Comparison::Greater, i64::gt),
            (Comparison::GreaterEqual, i64::ge),
        ];
        for (comparison, holds) in comparisons {
            for value in cells {
                let mut selection = Selection::all(7);
                compare(&column, comparison, value, &mut selection);
                let rows: Vec<u16> = match selection.kept() {
                    Kept::Prefix => (0..7).collect(),
                    Kept::None => Vec::new(),
                    Kept::Select(rows) => rows.to_vec(),
                };
                let expected: Vec<u16> =
                    (0..7).filter(|&row| holds(&cells[usize::from(row)], &value)).collect();
                assert_eq!(rows, expected, "{comparison:?} {value}");
            }
        }
    }

    #[test]
    fn compares_eight_rows_at_a_time() {
        let env = Env::current();
        // Groups of eight and the rows after them, with the ends of the range
        // among values spread over it, and every third row null.
        let ends = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        let cells: Vec<i64> = (0..1003_u64)
            .map(|i| match i % 9 {
                0..7 => ends[(i % 7) as usize],
                _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15).cast_signed(),
            })
            .collect();
        let column = |nulls: bool| {
            let mut values = Buffer::allocate(env, cells.len() * 8).unwrap();
            values.as_mut_slice::<i64>().copy_from_slice(&cells);
            let validity = nulls.then(|| {
                let mut validity =
                    Buffer::allocate(env, BitSlice::<u8>::words_for(cells.len())).unwrap();
                validity.as_mut_slice::<u8>().fill(0);
                for row in (0..cells.len()).filter(|row| !row.is_multiple_of(3)) {
                    BitSlice::of_mut(validity.as_mut_slice::<u8>()).set(row);
                }
                validity
            });
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, validity)
                .unwrap()
        };
        let comparisons: [(Comparison, Holds); 6] = [
            (Comparison::Equal, i64::eq),
            (Comparison::NotEqual, i64::ne),
            (Comparison::Less, i64::lt),
            (Comparison::LessEqual, i64::le),
            (Comparison::Greater, i64::gt),
            (Comparison::GreaterEqual, i64::ge),
        ];
        // No nulls; nulls; and nulls in a column whose first row isn't the
        // first bit of a byte.
        for (column, first) in
            [(column(false), None), (column(true), Some(0)), (column(true).slice(3, 1000), Some(3))]
        {
            let rows = column.row_count();
            let valid = |row: usize| first.is_none_or(|first| !(first + row).is_multiple_of(3));
            for (comparison, holds) in comparisons {
                for value in ends.into_iter().chain([cells[7], cells[500]]) {
                    let mut selection = Selection::all(rows);
                    compare(&column, comparison, value, &mut selection);
                    let kept: Vec<u16> = match selection.kept() {
                        Kept::Prefix => (0..u16::try_from(selection.len()).unwrap()).collect(),
                        Kept::None => Vec::new(),
                        Kept::Select(rows) => rows.to_vec(),
                    };
                    let shift = first.unwrap_or(0);
                    let expected: Vec<u16> = (0..u16::try_from(rows).unwrap())
                        .filter(|&row| {
                            let row = usize::from(row);
                            valid(row) && holds(&cells[shift + row], &value)
                        })
                        .collect();
                    assert_eq!(kept, expected, "{comparison:?} {value} {first:?}");
                }
            }
        }
    }

    #[test]
    fn compares_floats_as_duckdb_does() {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 48).unwrap();
        let cells = [-1.5, -0.0, 0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        values.as_mut_slice::<f64>().copy_from_slice(&cells);
        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Float64, values, None).unwrap();
        let rows = |comparison, value| {
            let mut selection = Selection::all(6);
            compare(&column, comparison, float_key(value), &mut selection);
            match selection.kept() {
                Kept::Prefix => (0..6).collect(),
                Kept::None => Vec::new(),
                Kept::Select(rows) => rows.to_vec(),
            }
        };
        // NaN is above every number, infinity too, and equals NaN.
        assert_eq!(rows(Comparison::Greater, 0.0), [2, 3, 4]);
        assert_eq!(rows(Comparison::Less, f64::NAN), [0, 1, 2, 4, 5]);
        assert_eq!(rows(Comparison::Equal, f64::NAN), [3]);
        // -0 equals 0.
        assert_eq!(rows(Comparison::Equal, 0.0), [1]);
        assert_eq!(rows(Comparison::LessEqual, -1.5), [0, 5]);
    }

    #[test]
    fn never_keeps_nulls() {
        let column = int64s(&[2, 7]);
        assert_eq!(kept(|s| compare(&column, Comparison::NotEqual, 5, s)), [0, 1, 3, 4, 6, 8, 9]);
        assert_eq!(kept(|s| is_null(&column, true, s)), [2, 7]);
        assert_eq!(kept(|s| is_null(&column, false, s)).len(), 8);
        assert_eq!(kept(|s| is_null(&int64s(&[]), true, s)), []);
    }

    #[test]
    fn narrows_what_is_already_kept() {
        let column = int64s(&[]);
        let rows = kept(|s| {
            compare(&column, Comparison::Greater, 2, s);
            compare(&column, Comparison::NotEqual, 5, s);
        });
        assert_eq!(rows, [3, 4, 6, 7, 8, 9]);
    }

    #[test]
    fn filters_constants_once() {
        let env = Env::current();
        let mut values = Buffer::allocate(env, 2 * 8).unwrap();
        values.as_mut_slice::<i64>().copy_from_slice(&[20, 0]);
        let mut bits = Buffer::allocate(env, 1).unwrap();
        bits.as_mut_slice::<u8>()[0] = 0b01;
        let values =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, Some(bits))
                .unwrap();
        let compare_on = |column: &ColumnView, value| {
            let mut selection = Selection::all(column.row_count());
            compare(column, Comparison::GreaterEqual, value, &mut selection);
            selection.len()
        };
        let twenties =
            ColumnView::constant(&mut Context::new(env, None), &values.slice(0, 1), 4).unwrap();
        assert_eq!((compare_on(&twenties, 15), compare_on(&twenties, 25)), (4, 0));
        let nulls =
            ColumnView::constant(&mut Context::new(env, None), &values.slice(1, 1), 4).unwrap();
        assert_eq!(compare_on(&nulls, -100), 0);
        let mut selection = Selection::all(4);
        is_null(&nulls, true, &mut selection);
        assert_eq!(selection.len(), 4);
    }

    /// Ten strings, ordered as bytes, not as text: `B` is before `a`, and
    /// `é`, two bytes from 0xc3, after `zz`. Row 3 is null, and its word
    /// is `zz`'s, so it's in no comparison's result only if it's not read.
    const STRINGS: [&[u8]; 10] =
        [b"", b"a", b"ab", b"", b"B", "é".as_bytes(), b"ab", b"abc", b"\0", b"zz"];

    fn strings() -> ColumnView {
        let env = Env::current();
        let mut bytes = Vec::new();
        let mut words = Buffer::allocate(env, 10 * 8).unwrap();
        for (row, string) in STRINGS.iter().enumerate() {
            let at = u64::try_from(bytes.len()).unwrap();
            words.as_mut_slice::<u64>()[row] = at;
            bytes.extend_from_slice(&u32::try_from(string.len()).unwrap().to_le_bytes());
            bytes.extend_from_slice(string);
        }
        let zz = words.as_slice::<u64>()[9];
        words.as_mut_slice::<u64>()[3] = zz;
        let mut stored = Buffer::allocate(env, bytes.len()).unwrap();
        stored.as_mut_slice::<u8>().copy_from_slice(&bytes);
        let mut validity = Buffer::allocate(env, 2).unwrap();
        validity.as_mut_slice::<u8>().copy_from_slice(&[!(1 << 3), 0b11]);
        ColumnView::strings(&mut Context::new(env, None), words, stored, Some(validity)).unwrap()
    }

    #[test]
    fn compares_strings_byte_by_byte() {
        let column = strings();
        for comparison in [
            Comparison::Equal,
            Comparison::NotEqual,
            Comparison::Less,
            Comparison::LessEqual,
            Comparison::Greater,
            Comparison::GreaterEqual,
        ] {
            let rows = kept(|s| compare_string(&column, comparison, b"ab", s));
            let expected: Vec<u16> = (0..10)
                .filter(|&row| row != 3)
                .filter(|&row| comparison.holds(STRINGS[row as usize].cmp(b"ab".as_slice())))
                .collect();
            assert_eq!(rows, expected, "{comparison:?}");
        }
        // Bytes, not text: `B` and "" are below `a`, and `é` above `zz`.
        assert_eq!(kept(|s| compare_string(&column, Comparison::Less, b"a", s)), [0, 4, 8]);
        assert_eq!(kept(|s| compare_string(&column, Comparison::Greater, b"zz", s)), [5]);
    }

    #[test]
    fn filters_constant_strings_once() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let value = ColumnView::from_strings(&mut context, 1, |_| Some(&b"ab"[..])).unwrap();
        let column = ColumnView::constant(&mut context, &value, 10).unwrap();
        let equal = kept(|s| compare_string(&column, Comparison::Equal, b"ab", s));
        assert_eq!(equal, (0..10).collect::<Vec<u16>>());
        assert!(kept(|s| compare_string(&column, Comparison::Less, b"ab", s)).is_empty());
    }
}
