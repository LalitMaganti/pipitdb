//! `Estimate`: what planning knows about the rows a plan node will make,
//! before the query runs, so it can choose between plans. Each op works out
//! its estimate from its inputs' estimates. `docs/join-planner.md` gives
//! the model.

use crate::column::Bounds;
use crate::plan::ColumnId;
use crate::scannable::Key;

/// The most rows there can be, and how many planning expects.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowEstimate {
    pub max: u64,
    pub estimated: u64,
}

impl RowEstimate {
    /// Nothing known, so as many rows as there could possibly be.
    pub const UNKNOWN: RowEstimate = RowEstimate { max: u64::MAX, estimated: u64::MAX };

    /// Exactly `rows`.
    pub fn exactly(rows: u64) -> RowEstimate {
        RowEstimate { max: rows, estimated: rows }
    }
}

/// The rows a node will make, and what's known about their columns.
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    /// How many rows it will make.
    pub rows: RowEstimate,
    /// The columns known to be keys, and what kind of key each is: the
    /// first `key_count` entries. Any more are dropped, which only means
    /// less is known.
    keys: [(ColumnId, Key); KEYS_MAX],
    /// How many of `keys` are known.
    key_count: u8,
    /// The columns whose values are known to lie within bounds, and those
    /// bounds: the first `bounded_count` entries. Any more are dropped.
    bounds: [(ColumnId, Bounds); BOUNDS_MAX],
    bounded_count: u8,
    /// The columns whose distinct values a source counted, and those
    /// counts: the first `counted` entries. Any more are dropped.
    distinct: [(ColumnId, u64); BOUNDS_MAX],
    counted: u8,
    /// The share of rows kept by the most selective filter whose
    /// selectivity was guessed rather than known.
    guessed: f64,
    /// The least trustworthy fact the estimate rests on.
    #[cfg(feature = "explain")]
    pub(crate) source: Source,
}

/// Where an estimate came from, from most to least trustworthy.
#[cfg(feature = "explain")]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Source {
    /// A row count a source recorded.
    Recorded,
    /// A key's distinct values: one per row.
    Key,
    /// A column's bounds.
    Span,
    /// A column's distinct values, as a source counted them.
    Stats,
    /// A guess.
    Guess,
}

/// The share of rows a conjunct with no estimate keeps: the conventional guess.
pub(crate) const KEPT: f64 = 0.5;

/// The most keys an `Estimate` knows of.
const KEYS_MAX: usize = 4;

/// The most columns an `Estimate` knows the bounds of.
const BOUNDS_MAX: usize = 16;

impl Estimate {
    /// Nothing known.
    pub const UNKNOWN: Estimate = Estimate {
        rows: RowEstimate::UNKNOWN,
        keys: [(0, Key::None); KEYS_MAX],
        key_count: 0,
        bounds: [(0, Bounds { min: 0, max: 0 }); BOUNDS_MAX],
        bounded_count: 0,
        distinct: [(0, 0); BOUNDS_MAX],
        counted: 0,
        guessed: 1.0,
        #[cfg(feature = "explain")]
        source: Source::Guess,
    };

    /// `rows` rows, with nothing known about their columns.
    pub fn of(rows: RowEstimate) -> Estimate {
        #[cfg(feature = "explain")]
        if rows != RowEstimate::UNKNOWN {
            return Estimate { rows, source: Source::Recorded, ..Estimate::UNKNOWN };
        }
        Estimate { rows, ..Estimate::UNKNOWN }
    }

    /// Notes that the estimate rests on `source` too.
    #[cfg(feature = "explain")]
    pub(crate) fn rests_on(&mut self, source: Source) {
        self.source = self.source.max(source);
    }

    /// Where `distinct(column)` comes from.
    #[cfg(feature = "explain")]
    pub(crate) fn distinct_source(&self, column: ColumnId) -> Source {
        match self.known_distinct(column) {
            None => Source::Guess,
            Some(_) if self.key(column) >= Key::Unique => Source::Key,
            Some(_) if self.span(column).is_some() => Source::Span,
            Some(_) => Source::Stats,
        }
    }

    /// What kind of key `column` is known to be.
    pub fn key(&self, column: ColumnId) -> Key {
        let found = self.known_keys().iter().find(|&&(c, _)| c == column);
        found.map_or(Key::None, |&(_, key)| key)
    }

    /// Records that `column` is a key of kind `key`, if there's room.
    pub fn add_key(&mut self, column: ColumnId, key: Key) {
        let Some(slot) = self.keys.get_mut(self.key_count as usize) else { return };
        if key != Key::None {
            *slot = (column, key);
            self.key_count += 1;
        }
    }

    pub(crate) fn known_keys(&self) -> &[(ColumnId, Key)] {
        at!(self.keys, ..self.key_count as usize)
    }

    /// Records that `column`'s values lie within `bounds`, if there's room.
    pub fn add_bounds(&mut self, column: ColumnId, bounds: Bounds) {
        let Some(slot) = self.bounds.get_mut(self.bounded_count as usize) else { return };
        *slot = (column, bounds);
        self.bounded_count += 1;
    }

    /// How many values `column` can take, if its bounds are known: as many
    /// as lie within them.
    pub fn span(&self, column: ColumnId) -> Option<u64> {
        let &(_, bounds) = self.known_bounds().iter().find(|&&(c, _)| c == column)?;
        Some(bounds.count())
    }

    /// Records that `column` has `count` distinct values, as a source
    /// counted them, if there's room.
    pub fn add_distinct(&mut self, column: ColumnId, count: u64) {
        let Some(slot) = self.distinct.get_mut(self.counted as usize) else { return };
        *slot = (column, count);
        self.counted += 1;
    }

    /// How many distinct values a source counted `column` to have.
    pub(crate) fn counted(&self, column: ColumnId) -> Option<u64> {
        let counted = at!(self.distinct, ..self.counted as usize);
        counted.iter().find(|&&(c, _)| c == column).map(|&(_, count)| count)
    }

    fn known_bounds(&self) -> &[(ColumnId, Bounds)] {
        at!(self.bounds, ..self.bounded_count as usize)
    }

    /// For an op that may drop rows: its keys stay unique, but a sequence
    /// may now have gaps, so none is known to be a sequence any more.
    pub fn demote_ids(&mut self) {
        for (_, key) in at_mut!(self.keys, ..self.key_count as usize) {
            *key = (*key).min(Key::Unique);
        }
    }

    /// How many distinct values `column` takes: all of them if it's a key,
    /// else as many as its bounds hold, else twice the log of the most rows,
    /// as Perfetto's dataframe planner guesses. Filters scale rows, not
    /// values, so never more than the rows expected.
    pub fn distinct(&self, column: ColumnId) -> u64 {
        let guess = || 2 * u64::from(self.rows.max.max(1).ilog2());
        self.known_distinct(column).unwrap_or_else(guess).min(self.rows.estimated).max(1)
    }

    /// How many distinct values `column` is known to take: all of them if
    /// it's a key, else as many as its bounds hold, or as a source counted,
    /// whichever is fewer.
    fn known_distinct(&self, column: ColumnId) -> Option<u64> {
        if self.key(column) >= Key::Unique {
            return Some(self.rows.max);
        }
        match (self.span(column), self.counted(column)) {
            (Some(span), Some(counted)) => Some(span.min(counted)),
            (span, counted) => span.or(counted),
        }
    }

    /// Applies a filter whose selectivity can't be estimated: it keeps `KEPT`.
    pub fn keep_some(&mut self) {
        self.keep_guessed(KEPT);
    }

    /// Applies a filter guessed to keep `share` of the rows. A guess says
    /// nothing of how a relation's columns correlate, so guesses don't
    /// compound: only the most selective one applies.
    fn keep_guessed(&mut self, share: f64) {
        #[cfg(feature = "explain")]
        self.rests_on(Source::Guess);
        if share < self.guessed {
            #[expect(clippy::cast_possible_truncation, reason = "at most the rows")]
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            #[expect(clippy::cast_sign_loss, reason = "a share of the rows")]
            let rows = (self.rows.estimated as f64 * (share / self.guessed)) as u64;
            self.rows.estimated = rows.max(1).min(self.rows.estimated);
            self.guessed = share;
        }
    }

    /// Applies a filter keeping the rows where `column` is from `min` to
    /// `max`. If its bounds are known, the rows kept are the share of them
    /// that range covers, as if its values were spread evenly, and it
    /// narrows them; otherwise, as `keep_some`.
    pub fn keep_within(&mut self, column: ColumnId, min: i64, max: i64) {
        let count = self.bounded_count as usize;
        let Some((_, bounds)) =
            at_mut!(self.bounds, ..count).iter_mut().find(|(c, _)| *c == column)
        else {
            return self.keep_some();
        };
        let before = bounds.count();
        let after = Bounds { min: bounds.min.max(min), max: bounds.max.min(max) };
        let kept = if after.min > after.max { 0 } else { after.count() };
        *bounds = after;
        #[cfg(feature = "explain")]
        self.rests_on(Source::Span);
        #[expect(clippy::cast_possible_truncation, reason = "at most the rows")]
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        #[expect(clippy::cast_sign_loss, reason = "a share of the rows")]
        let rows = (self.rows.estimated as f64 * (kept as f64 / before as f64)) as u64;
        self.rows.estimated = rows.max(1).min(self.rows.estimated);
        if self.key(column) >= Key::Unique {
            self.rows.max = self.rows.max.min(kept);
        }
    }

    /// Applies a filter keeping the rows where `column` has one of `count`
    /// values: `count` of its distinct values' share of the rows.
    pub fn keep_values(&mut self, column: ColumnId, count: u64) {
        if self.key(column) >= Key::Unique {
            self.rows.max = self.rows.max.min(count);
        }
        if self.known_distinct(column).is_none() {
            #[expect(clippy::cast_precision_loss, reason = "an estimate")]
            let share = count as f64 / self.distinct(column) as f64;
            return self.keep_guessed(share.min(1.0));
        }
        #[cfg(feature = "explain")]
        self.rests_on(self.distinct_source(column));
        let distinct = self.distinct(column);
        let kept = self.rows.estimated / distinct * count.min(distinct);
        self.rows.estimated = kept.clamp(1, self.rows.max.max(1)).min(self.rows.estimated);
    }

    /// Applies a limit: skipping `skip` rows, then keeping at most `count`.
    pub fn keep_at_most(&mut self, skip: u64, count: u64) {
        self.rows.max = self.rows.max.saturating_sub(skip).min(count);
        self.rows.estimated = self.rows.estimated.saturating_sub(skip).min(self.rows.max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_share_of_a_columns_bounds_a_range_covers() {
        let mut years = Estimate::of(RowEstimate::exactly(73_000));
        years.add_bounds(0, Bounds { min: 1900, max: 2099 });
        let mut one = years;
        one.keep_within(0, 2000, 2000);
        assert_eq!(one.rows.estimated, 365);
        // A second range on the same column narrows the first.
        let mut decade = years;
        decade.keep_within(0, 2000, i64::MAX);
        decade.keep_within(0, i64::MIN, 2009);
        assert_eq!(decade.rows.estimated, 3650);
        assert_eq!(decade.span(0), Some(10));
        // A list of values keeps their share of the values its bounds hold.
        let mut two = years;
        two.keep_values(0, 2);
        assert_eq!(two.rows.estimated, 730);
        // Without bounds, a range keeps half.
        years.keep_within(1, 0, 10);
        assert_eq!(years.rows.estimated, 36_500);
    }

    #[test]
    fn filters_keep_fewer_rows_the_more_selective_they_are() {
        let mut ids = Estimate::of(RowEstimate::exactly(1 << 20));
        ids.add_key(0, Key::Id);
        // A unique column has one row of each value.
        let mut one = ids;
        one.keep_values(0, 1);
        assert_eq!(one.rows, RowEstimate::exactly(1));
        one.keep_values(0, 3);
        assert_eq!(one.rows, RowEstimate::exactly(1));
        let mut three = ids;
        three.keep_values(0, 3);
        assert_eq!(three.rows, RowEstimate::exactly(3));

        // On another column, 1M rows / (2 * 20) per value, a guess. Further
        // guesses don't compound with it, but a known selectivity does.
        let mut equal = ids;
        equal.keep_values(1, 1);
        assert_eq!(equal.rows.estimated, 26_214);
        equal.keep_values(2, 1);
        equal.keep_some();
        assert_eq!(equal.rows.estimated, 26_214);
        assert_eq!(equal.rows.max, 1 << 20);
        equal.add_bounds(3, Bounds { min: 0, max: 1 });
        equal.keep_values(3, 1);
        assert_eq!(equal.rows.estimated, 13_107);

        // A counted column's values share its rows, and compound.
        equal.add_distinct(4, 3);
        equal.keep_values(4, 1);
        assert_eq!(equal.rows.estimated, 4369);

        let mut limited = ids;
        limited.keep_at_most(10, 100);
        assert_eq!(limited.rows, RowEstimate::exactly(100));
    }
}
