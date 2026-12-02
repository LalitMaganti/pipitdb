//! `Estimate`: what planning knows about the rows a plan node will make,
//! before the query runs, so it can choose between plans. It follows the
//! rules Perfetto's dataframe planner uses to estimate the rows a query
//! leaves. Each op works out its estimate from its inputs' estimates.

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
    /// When several selective filters run one after another, the rows
    /// expected before the first of them. Each estimates from this count
    /// rather than from the previous filter's result: filters on one table
    /// tend to be correlated, so multiplying their selectivities would
    /// estimate far too few rows.
    selective_base: Option<u64>,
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
    /// The columns whose distinct values are counted, and those counts:
    /// the first `distinct_count` entries. Any more are dropped.
    distincts: [(ColumnId, u64); BOUNDS_MAX],
    distinct_count: u8,
}

/// The most keys an `Estimate` knows of.
const KEYS_MAX: usize = 4;

/// The most columns an `Estimate` knows the bounds of.
const BOUNDS_MAX: usize = 16;

impl Estimate {
    /// Nothing known.
    pub const UNKNOWN: Estimate = Estimate {
        rows: RowEstimate::UNKNOWN,
        selective_base: None,
        keys: [(0, Key::None); KEYS_MAX],
        key_count: 0,
        bounds: [(0, Bounds { min: 0, max: 0 }); BOUNDS_MAX],
        bounded_count: 0,
        distincts: [(0, 0); BOUNDS_MAX],
        distinct_count: 0,
    };

    /// `rows` rows, with nothing known about their columns.
    pub fn of(rows: RowEstimate) -> Estimate {
        Estimate { rows, ..Estimate::UNKNOWN }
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

    /// Records that `column` has about `count` distinct values, if there's
    /// room.
    pub fn add_distinct(&mut self, column: ColumnId, count: u64) {
        let Some(slot) = self.distincts.get_mut(self.distinct_count as usize) else { return };
        *slot = (column, count);
        self.distinct_count += 1;
    }

    /// How many distinct values `column` has: as many as its bounds hold,
    /// else as counted. Bounds first: counts are of a row group's values,
    /// too few where a column is clustered.
    pub fn distinct(&self, column: ColumnId) -> Option<u64> {
        let distincts = at!(self.distincts, ..self.distinct_count as usize);
        let counted = || distincts.iter().find(|&&(c, _)| c == column).map(|&(_, n)| n);
        self.span(column).or_else(counted)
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

    /// For an op other than a filter: filters after it don't share a
    /// selective base with filters before it.
    pub fn after_filters(mut self) -> Estimate {
        self.selective_base = None;
        self
    }

    /// Applies a filter whose selectivity can't be estimated: it is assumed
    /// to keep half the rows.
    pub fn keep_some(&mut self) {
        if self.rows.estimated > 1 {
            self.rows.estimated /= 2;
        }
    }

    /// Applies a filter keeping the rows where `column` has one value. On a
    /// unique column that leaves at most one row. Otherwise it leaves the
    /// rows one value would have, assuming as many distinct values as its
    /// bounds hold, or else twice the log of the row count.
    pub fn keep_equal(&mut self, column: ColumnId) {
        self.keep_values(column, 1);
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
    /// values: `keep_equal`'s estimate for each of them.
    pub fn keep_in(&mut self, column: ColumnId, count: u64) {
        self.keep_values(column, count);
    }

    fn keep_values(&mut self, column: ColumnId, count: u64) {
        if self.key(column) >= Key::Unique {
            self.rows.max = self.rows.max.min(count);
            self.rows.estimated = self.rows.estimated.min(count);
            return;
        }
        if self.rows.estimated <= 1 {
            return;
        }
        let base = *self.selective_base.get_or_insert(self.rows.estimated);
        // As many values as known, else twice the log of the rows.
        let distinct = self.distinct(column).unwrap_or(2 * u64::from(base.ilog2()));
        let per_value = base / distinct.max(1);
        let kept = per_value.saturating_mul(count).clamp(1, base);
        self.rows.estimated = self.rows.estimated.min(kept);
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
        two.keep_in(0, 2);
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
        one.keep_equal(0);
        assert_eq!(one.rows, RowEstimate::exactly(1));
        one.keep_in(0, 3);
        assert_eq!(one.rows, RowEstimate::exactly(1));
        let mut three = ids;
        three.keep_in(0, 3);
        assert_eq!(three.rows, RowEstimate::exactly(3));

        // On another column, 1M rows / (2 * 20) per value, and a second
        // filter doesn't multiply the first's selectivity.
        let mut equal = ids;
        equal.keep_equal(1);
        assert_eq!(equal.rows.estimated, 26_214);
        equal.keep_equal(2);
        assert_eq!(equal.rows.estimated, 26_214);
        assert_eq!(equal.rows.max, 1 << 20);
        // A range keeps half.
        equal.keep_some();
        assert_eq!(equal.rows.estimated, 13_107);

        let mut limited = ids;
        limited.keep_at_most(10, 100);
        assert_eq!(limited.rows, RowEstimate::exactly(100));
    }
}
