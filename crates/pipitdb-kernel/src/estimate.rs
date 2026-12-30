//! `Estimate`: what planning knows about the rows a plan node will make,
//! before the query runs, so it can choose between plans. It follows the
//! rules Perfetto's dataframe planner uses to estimate the rows a query
//! leaves. Each op works out its estimate from its inputs' estimates.

use crate::column::Bounds;
use crate::plan::ColumnId;
use crate::scannable::Key;

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowEstimate {
    pub max: u64,
    pub estimated: u64,
}

impl RowEstimate {
    /// TODO(#1087)
    pub const UNKNOWN: RowEstimate = RowEstimate { max: u64::MAX, estimated: u64::MAX };

    /// TODO(#1087)
    pub fn exactly(rows: u64) -> RowEstimate {
        RowEstimate { max: rows, estimated: rows }
    }
}

/// TODO(#1087)
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    /// TODO(#1087)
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
}

/// The most keys an `Estimate` knows of.
const KEYS_MAX: usize = 4;

/// The most columns an `Estimate` knows the bounds of.
const BOUNDS_MAX: usize = 16;

impl Estimate {
    /// TODO(#1087)
    pub const UNKNOWN: Estimate = Estimate {
        rows: RowEstimate::UNKNOWN,
        selective_base: None,
        keys: [(0, Key::None); KEYS_MAX],
        key_count: 0,
        bounds: [(0, Bounds { min: 0, max: 0 }); BOUNDS_MAX],
        bounded_count: 0,
    };

    /// TODO(#1087)
    #[inline(never)]
    pub fn of(rows: RowEstimate) -> Estimate {
        Estimate {
            rows,
            selective_base: None,
            keys: [(0, Key::None); KEYS_MAX],
            key_count: 0,
            bounds: [(0, Bounds { min: 0, max: 0 }); BOUNDS_MAX],
            bounded_count: 0,
        }
    }

    /// TODO(#1087)
    pub fn key(&self, column: ColumnId) -> Key {
        let found = self.known_keys().iter().find(|&&(c, _)| c == column);
        found.map_or(Key::None, |&(_, key)| key)
    }

    /// TODO(#1087)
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

    /// TODO(#1087)
    pub fn add_bounds(&mut self, column: ColumnId, bounds: Bounds) {
        let Some(slot) = self.bounds.get_mut(self.bounded_count as usize) else { return };
        *slot = (column, bounds);
        self.bounded_count += 1;
    }

    /// TODO(#1087)
    #[inline(never)]
    pub fn bounds_of(&self, column: ColumnId) -> Option<Bounds> {
        let &(_, bounds) = self.known_bounds().iter().find(|&&(c, _)| c == column)?;
        Some(bounds)
    }

    /// TODO(#1087)
    pub fn span(&self, column: ColumnId) -> Option<u64> {
        Some(self.bounds_of(column)?.count())
    }

    fn known_bounds(&self) -> &[(ColumnId, Bounds)] {
        at!(self.bounds, ..self.bounded_count as usize)
    }

    /// TODO(#1087)
    pub fn demote_ids(&mut self) {
        for (_, key) in at_mut!(self.keys, ..self.key_count as usize) {
            *key = (*key).min(Key::Unique);
        }
    }

    /// TODO(#1087)
    pub fn after_filters(mut self) -> Estimate {
        self.selective_base = None;
        self
    }

    /// TODO(#1087)
    pub fn keep_some(&mut self) {
        if self.rows.estimated > 1 {
            self.rows.estimated /= 2;
        }
    }

    /// TODO(#1087)
    pub fn keep_equal(&mut self, column: ColumnId) {
        self.keep_values(column, 1);
    }

    /// TODO(#1087)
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
        self.scale(kept, before);
        if self.key(column) >= Key::Unique {
            self.rows.max = self.rows.max.min(kept);
        }
    }

    /// TODO(#1087)
    #[inline(never)]
    pub fn scale(&mut self, kept: u64, of: u64) {
        if kept >= of || of == 0 {
            return;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most the rows")]
        #[expect(clippy::cast_precision_loss, reason = "an estimate")]
        #[expect(clippy::cast_sign_loss, reason = "a share of the rows")]
        let rows = (self.rows.estimated as f64 * (kept as f64 / of as f64)) as u64;
        self.rows.estimated = rows.max(1).min(self.rows.estimated);
    }

    /// TODO(#1087)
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
        let per_value = base / (2 * u64::from(base.ilog2())).max(1);
        let kept = per_value.saturating_mul(count).clamp(1, base);
        self.rows.estimated = self.rows.estimated.min(kept);
    }

    /// TODO(#1087)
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
