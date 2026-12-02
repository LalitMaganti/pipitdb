//! `Condition`: what a plan's filters keep of one column, pushed down to
//! the scan that makes it, which may apply it as it reads.

use crate::column::{Bounds, DataType};
use crate::column::{ColumnView, Form};
use core::cell::Cell;

use crate::allocator::AllocError;
use crate::containers::Bitmap;
use crate::context::Context;
use crate::env::Env;
use crate::expression::{ExprOp, ExprStep};
use crate::filter::{self, Range, float_key};
use crate::selection::Selection;

/// The most conditions a scan has.
pub const CONDITIONS_MAX: usize = 1 << 16;

/// What the rows of one of a scannable's columns must meet: the filters'
/// conjuncts that read only it. Scannables use it to skip what can't meet
/// it; the filters still test every row.
pub struct Condition {
    /// Which of the scannable's columns.
    column: u32,
    /// The values it keeps that aren't null, a double's by its `float_key`.
    values: Values,
    /// Whether it keeps nulls, as `IS NULL` does.
    nulls: bool,
    /// The slot of the `Bound` a step publishes as the run goes on, if it's
    /// that: it then keeps every row until one is published.
    slot: Option<u32>,
}

impl Condition {
    /// The condition node `root` of a plan's `nodes`, which reads only that
    /// column, of type `data_type`, sets on `column`, its `IN` lists of
    /// `listed`: none if it can't tell what that keeps.
    pub(crate) fn new(
        column: u32,
        data_type: DataType,
        nodes: &[ExprStep],
        root: u32,
        listed: &[i64],
    ) -> Option<Condition> {
        let step = at!(nodes, root as usize);
        if step.op == ExprOp::Bounded {
            return Some(Condition::bounded(column, step.b));
        }
        let (values, nulls) = kept(nodes, data_type, listed, root)?;
        Some(Condition { column, values, nulls: nulls == Some(true), slot: None })
    }

    /// The condition `min <= column <= max` sets on `column`.
    pub fn between(column: u32, min: i64, max: i64) -> Condition {
        let values = Values::Range(Range::between(min, max));
        Condition { column, values, nulls: false, slot: None }
    }

    pub fn column(&self) -> u32 {
        self.column
    }

    /// The `Bound` a step publishes in `slot`, on `column`.
    pub fn bounded(column: u32, slot: u32) -> Condition {
        let every = Values::Range(Range::between(i64::MIN, i64::MAX));
        Condition { column, values: every, nulls: true, slot: Some(slot) }
    }

    /// Where a step publishes its `Bound`, if it's one.
    pub fn dynamic(&self) -> Option<Dynamic> {
        self.slot.map(|slot| Dynamic { slot, column: self.column })
    }

    /// Whether one of `rows` rows, whose values, or doubles' `float_key`s,
    /// are within `bounds` and of which `nulls` are null, each if known,
    /// could be kept.
    pub fn may_keep(&self, bounds: Option<Bounds>, nulls: Option<u64>, rows: u64) -> bool {
        let values = match bounds {
            Some(bounds) => self.values.and(Values::Range(Range::between(bounds.min, bounds.max))),
            None => self.values,
        };
        let some_values = nulls.is_none_or(|nulls| nulls < rows);
        let some_nulls = nulls != Some(0);
        (some_values && !matches!(values, Values::None)) || (some_nulls && self.nulls)
    }
}

/// What a step publishes, as a run goes on, that the rows of a column of a
/// scan below it must meet: as a `TopK` that holds enough rows publishes
/// that later rows must come before its last. Its values, or doubles'
/// `float_key`s, and whether it keeps nulls. A step only narrows it, so a
/// scan may read it at any time.
#[derive(Clone, Copy)]
pub struct Bound {
    range: Range,
    nulls: bool,
}

impl Bound {
    /// Values from `lo` to `hi`, and nulls if `nulls`.
    pub fn between(lo: i64, hi: i64, nulls: bool) -> Bound {
        Bound { range: Range::between(lo, hi), nulls }
    }

    #[cfg(test)]
    /// Its least and greatest values, and whether it keeps nulls.
    pub(crate) fn parts(self) -> (i64, i64, bool) {
        (self.range.lo, self.range.lo.wrapping_add_unsigned(self.range.span), self.nulls)
    }

    /// Whether testing rows whose values that aren't null are within
    /// `bounds`, if known, against it is worth it: whether more than a tenth
    /// of `bounds` is outside it. Testing costs the rows it keeps too, and
    /// rows it drops leave the rest sparse for every step after. Nulls are
    /// left to what reads the bound's rows to drop.
    pub fn worth_testing(self, bounds: Option<Bounds>) -> bool {
        let Some(bounds) = bounds else { return true };
        let hi = self.range.lo.wrapping_add_unsigned(self.range.span);
        // A range that wraps round is rare: it's tested.
        if hi < self.range.lo {
            return true;
        }
        let (lo, hi) = (self.range.lo.max(bounds.min), hi.min(bounds.max));
        let kept = if lo > hi { 0 } else { hi.abs_diff(lo).saturating_add(1) };
        (bounds.count() - kept).saturating_mul(10) > bounds.count()
    }

    /// Narrows `selection` to the rows of `column`, read flat, it keeps.
    pub fn keep(self, column: &ColumnView, selection: &mut Selection) {
        // `within` drops nulls, so rows are dropped only where none are kept
        // or there are none.
        if !self.nulls || !column.has_nulls() {
            filter::within(column, self.range, selection);
        }
    }
}

/// The keys a join's build side holds, which a scan below its probe side
/// tests rows against before they reach it: a bit for each key's hash, so
/// some rows without a key are kept.
pub struct KeySet {
    bits: Bitmap,
    /// How far a hash is shifted down to a bit.
    shift: u32,
    /// How many rows it has tested, and kept: it stops testing once it's
    /// seen it keeps most.
    tested: Cell<(u64, u64)>,
}

impl KeySet {
    /// The set of `keys`, from `min` to `max`, if it's worth testing: if
    /// they're few and most values between them aren't keys.
    pub fn of(
        env: &Env,
        keys: impl Iterator<Item = i64> + Clone,
        (min, max): (i64, i64),
    ) -> Result<Option<KeySet>, AllocError> {
        let count = keys.clone().count();
        if count == 0 || count > 1 << 16 || count as u64 * 8 > max.abs_diff(min) {
            return Ok(None);
        }
        // About 16 bits a key, for few false hits.
        let len = (count * 16).next_power_of_two().max(64);
        let bits = Bitmap::new(env, len)?;
        let mut set = KeySet { bits, shift: 64 - len.trailing_zeros(), tested: Cell::new((0, 0)) };
        for key in keys {
            let bit = set.bit(key);
            set.bits.set(bit);
        }
        Ok(Some(set))
    }

    #[expect(clippy::cast_possible_truncation, reason = "below the bitmap's length")]
    fn bit(&self, key: i64) -> usize {
        (key.cast_unsigned().wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    /// Narrows `selection` to the rows of `column`, flat integers, that may
    /// hold a key.
    pub fn keep(&self, column: &ColumnView, selection: &mut Selection) {
        let (tested, kept) = self.tested.get();
        let flat = column.data_type() == DataType::Int64 && matches!(column.form(), Form::Flat);
        if !flat || tested >= 1 << 16 && kept * 4 > tested * 3 {
            return;
        }
        let (cells, words) = (column.values().int64s(), self.bits.words());
        let before = selection.len();
        selection.retain(|row| {
            let bit = self.bit(cells.get(row as usize).copied().unwrap_or_default());
            words.get(bit >> 6).is_some_and(|word| word >> (bit & 63) & 1 != 0)
        });
        self.tested.set((tested + u64::from(before), kept + u64::from(selection.len())));
    }
}

/// A column of a scan whose rows must meet the `Bound` a step above it
/// publishes in the run's `Context`, in `slot`, once it has.
#[derive(Clone, Copy)]
pub struct Dynamic {
    pub slot: u32,
    pub column: u32,
}

impl Dynamic {
    /// The bound published, if any.
    pub fn bound(self, context: &Context) -> Option<Bound> {
        context.bound(self.slot)
    }

    /// Whether one of `rows` rows, within `bounds` and of which `nulls` are
    /// null, each if known, could meet the bound published, if any.
    pub fn may_keep(
        self,
        context: &Context,
        bounds: Option<Bounds>,
        nulls: Option<u64>,
        rows: u64,
    ) -> bool {
        self.bound(context).is_none_or(|Bound { range, nulls: kept }| {
            let values = Values::Range(range);
            let condition = Condition { column: self.column, values, nulls: kept, slot: None };
            condition.may_keep(bounds, nulls, rows)
        })
    }
}

/// Values: no integers, one wrapping range of them, as filters test, some
/// within one, as an `IN` list's, or what one range doesn't say, such as
/// two, or strings.
#[derive(Clone, Copy)]
enum Values {
    None,
    Range(Range),
    Within(Range),
    Ranges,
}

impl Values {
    /// Those not in this.
    fn not(self) -> Values {
        match self {
            Values::None => Values::Range(Range::between(i64::MIN, i64::MAX)),
            Values::Range(range) if range.span == u64::MAX => Values::None,
            // From past its end round to before its start.
            Values::Range(Range { lo, span }) => Values::Range(Range {
                lo: lo.wrapping_add_unsigned(span).wrapping_add(1),
                span: u64::MAX - span - 1,
            }),
            // What isn't some of a range could be any.
            Values::Within(_) | Values::Ranges => Values::Ranges,
        }
    }

    /// Those in both.
    fn and(self, other: Values) -> Values {
        let within = |values| match values {
            Values::Range(range) => Values::Within(range),
            values => values,
        };
        match (self, other) {
            (Values::Within(a), b) => return within(Values::Range(a).and(b)),
            (a, Values::Within(b)) => return within(a.and(Values::Range(b))),
            _ => {}
        }
        let (a, b) = match (self, other) {
            (Values::None, _) | (_, Values::None) => return Values::None,
            (Values::Ranges, _) | (_, Values::Ranges) => return Values::Ranges,
            (Values::Range(a), Values::Range(b)) => (a, b),
            (Values::Within(_), _) | (_, Values::Within(_)) => failed!(),
        };
        if b.span == u64::MAX {
            return Values::Range(a);
        }
        // Counted from `a`'s start, `a` is `0..=a.span`, and `b` one or two
        // pieces that don't wrap.
        let start = b.lo.wrapping_sub(a.lo).cast_unsigned();
        let pieces = match start.checked_add(b.span) {
            Some(end) => [(start, end), (1, 0)],
            None => [(start, u64::MAX), (0, start.wrapping_add(b.span))],
        };
        let mut out = Values::None;
        for (lo, hi) in pieces {
            let hi = hi.min(a.span);
            if lo > hi {
                continue;
            }
            if !matches!(out, Values::None) {
                return Values::Ranges;
            }
            out = Values::Range(Range { lo: a.lo.wrapping_add_unsigned(lo), span: hi - lo });
        }
        out
    }
}

/// What node `node` of a plan's `nodes`, of a column of type `data_type`,
/// keeps: the values that aren't null it's true for, and what it is for a
/// null, in SQL's three-valued logic, `None` for null: a double's by its
/// `float_key`, as filters compare it. An `IN` list's values are in
/// `listed`; it keeps no more than those from its least to its greatest.
/// `None` if it can't tell, such as for what's computed.
fn kept(
    nodes: &[ExprStep],
    data_type: DataType,
    listed: &[i64],
    node: u32,
) -> Option<(Values, Option<bool>)> {
    let kept = |node| kept(nodes, data_type, listed, node);
    let step = at!(nodes, node as usize);
    let op = |i: u32| at!(nodes, i as usize).op;
    // Whether a filter compares a number of type `of` with the column.
    let compared = |of| {
        matches!(
            (data_type, of),
            (DataType::Int64, DataType::Int64)
                | (DataType::Float64, DataType::Int64 | DataType::Float64)
        )
    };
    Some(match step.op {
        ExprOp::And => and(kept(step.a)?, kept(step.b)?),
        // Not both false.
        ExprOp::Or => not(and(not(kept(step.a)?), not(kept(step.b)?))),
        ExprOp::Not => not(kept(step.a)?),
        // No value that isn't null is null. Only a column's own nulls are
        // known: `a / 0` is null where `a` isn't.
        ExprOp::IsNull | ExprOp::IsNotNull if op(step.a) == ExprOp::Column => {
            let null = (Values::None, Some(true));
            if step.op == ExprOp::IsNull { null } else { not(null) }
        }
        ExprOp::In if op(step.a) == ExprOp::Column && compared(step.data_type) => {
            let list = at!(listed, step.b as usize..(step.b + step.c) as usize);
            // A list of doubles is of their keys already.
            let doubles = step.data_type == DataType::Float64;
            let (lo, hi) = list.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &v| {
                let v = if doubles { v } else { key(data_type, DataType::Int64, v, 0.0) };
                (lo.min(v), hi.max(v))
            });
            let values =
                if lo <= hi { Values::Within(Range::between(lo, hi)) } else { Values::None };
            (values, None)
        }
        ExprOp::In | ExprOp::Like if op(step.a) == ExprOp::Column => (Values::Ranges, None),
        _ => {
            let comparison = step.op.comparison()?;
            // A constant on the left is as one on the right the other way.
            let (constant, comparison) = match (op(step.a), op(step.b)) {
                (ExprOp::Column, ExprOp::Constant) => (step.b, comparison),
                (ExprOp::Constant, ExprOp::Column) => (step.a, comparison.flipped()),
                _ => return None,
            };
            let constant = at!(nodes, constant as usize);
            if !compared(constant.data_type) {
                return Some((Values::Ranges, None));
            }
            let key = key(data_type, constant.data_type, constant.int_value, constant.double_value);
            let range = Range::of(comparison, key);
            (range.map_or(Values::None, Values::Range), None)
        }
    })
}

/// What a filter compares a column of type `data_type` by, for a number of
/// type `of`, `int` or `double`: its value, or a double's `float_key`.
/// Integers met with a double are widened.
fn key(data_type: DataType, of: DataType, int: i64, double: f64) -> i64 {
    #[expect(clippy::cast_precision_loss, reason = "as filters widen it")]
    match data_type {
        DataType::Int64 => int,
        _ => float_key(if of == DataType::Int64 { int as f64 } else { double }),
    }
}

/// What `a AND b` keeps, given what each does.
#[inline(never)]
fn and(
    (a, a_null): (Values, Option<bool>),
    (b, b_null): (Values, Option<bool>),
) -> (Values, Option<bool>) {
    let null = match (a_null, b_null) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    };
    (a.and(b), null)
}

/// What `NOT a` keeps, given what `a` does.
#[inline(never)]
fn not((values, null): (Values, Option<bool>)) -> (Values, Option<bool>) {
    (values.not(), null.map(|null| !null))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec as StdVec;

    use super::*;

    use crate::env::Env;
    use crate::filter::Comparison;

    /// A predicate on one column, to build and to evaluate by hand.
    #[derive(Clone)]
    enum Expr {
        Compare(Comparison, i64),
        IsNull,
        And(alloc::boxed::Box<Expr>, alloc::boxed::Box<Expr>),
        Or(alloc::boxed::Box<Expr>, alloc::boxed::Box<Expr>),
        Not(alloc::boxed::Box<Expr>),
    }

    /// SQL's three-valued logic, for a row holding `value`: `None` is null.
    fn reference(expr: &Expr, value: Option<i64>) -> Option<bool> {
        match expr {
            Expr::Compare(comparison, v) => value.map(|value| match comparison {
                Comparison::Equal => value == *v,
                Comparison::NotEqual => value != *v,
                Comparison::Less => value < *v,
                Comparison::LessEqual => value <= *v,
                Comparison::Greater => value > *v,
                Comparison::GreaterEqual => value >= *v,
            }),
            Expr::IsNull => Some(value.is_none()),
            Expr::And(a, b) => match (reference(a, value), reference(b, value)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Expr::Or(a, b) => match (reference(a, value), reference(b, value)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            Expr::Not(a) => reference(a, value).map(|value| !value),
        }
    }

    /// Adds `expr`'s nodes to `nodes`, as a plan holds them, returning its
    /// root.
    fn build(expr: &Expr, nodes: &mut StdVec<ExprStep>) -> u32 {
        let mut push = |node: ExprStep| {
            nodes.push(node);
            u32::try_from(nodes.len() - 1).unwrap()
        };
        let node = match expr {
            &Expr::Compare(comparison, value) => {
                let column = push(ExprStep::new(ExprOp::Column, 0, 0, 0));
                let value = push(ExprStep::new(ExprOp::Constant, 0, 0, value));
                ExprStep::new(ExprOp::from(comparison), column, value, 0)
            }
            Expr::IsNull => {
                let column = push(ExprStep::new(ExprOp::Column, 0, 0, 0));
                ExprStep::new(ExprOp::IsNull, column, 0, 0)
            }
            Expr::And(a, b) | Expr::Or(a, b) => {
                let (a, b) = (build(a, nodes), build(b, nodes));
                let op = if matches!(expr, Expr::And(..)) { ExprOp::And } else { ExprOp::Or };
                ExprStep::new(op, a, b, 0)
            }
            Expr::Not(a) => ExprStep::new(ExprOp::Not, build(a, nodes), 0, 0),
        };
        nodes.push(node);
        u32::try_from(nodes.len() - 1).unwrap()
    }

    /// The condition `expr` sets on an integer column.
    fn condition_of(expr: &Expr) -> Condition {
        let mut nodes = StdVec::new();
        let root = build(expr, &mut nodes);
        Condition::new(0, DataType::Int64, &nodes, root, &[]).unwrap()
    }

    /// An `IN` list of integers keeps no more than its least to its greatest,
    /// and `NOT` of it may keep anything.
    #[test]
    fn keeps_an_in_lists_values() {
        let listed = [9, 7, 12, -3];
        let mut in_list = ExprStep::new(ExprOp::In, 0, 1, 0);
        in_list.c = 2;
        let condition = |not: bool| {
            let mut nodes = StdVec::from([ExprStep::new(ExprOp::Column, 0, 0, 0), in_list]);
            if not {
                nodes.push(ExprStep::new(ExprOp::Not, 1, 0, 0));
            }
            let root = u32::try_from(nodes.len() - 1).unwrap();
            Condition::new(0, DataType::Int64, &nodes, root, &listed).unwrap()
        };
        let keeps = |condition: &Condition, min, max| {
            condition.may_keep(Some(Bounds { min, max }), None, 10)
        };
        let tested = condition(false);
        assert!(keeps(&tested, 10, 20) && keeps(&tested, 0, 7));
        assert!(!keeps(&tested, 13, 20) && !keeps(&tested, -5, 6));
        assert!(keeps(&condition(true), 8, 9));
    }

    /// What's computed says nothing: `a / 0 IS NULL` is true where `a`
    /// isn't null.
    #[test]
    fn says_nothing_of_what_is_computed() {
        let step = |op, a, b, value| ExprStep::new(op, a, b, value);
        let divided = [
            step(ExprOp::Column, 0, 0, 0),
            step(ExprOp::Constant, 0, 0, 0),
            step(ExprOp::Div, 0, 1, 0),
            step(ExprOp::IsNull, 2, 0, 0),
        ];
        assert!(Condition::new(0, DataType::Int64, &divided, 3, &[]).is_none());
    }

    /// A double is kept by its key, as filters compare it, where -0 is 0 and
    /// NaN is above every number. An integer it's compared with is widened.
    #[test]
    fn keeps_doubles_by_their_keys() {
        let keys = |min: f64, max: f64| Some(Bounds { min: float_key(min), max: float_key(max) });
        let greater = [
            ExprStep::new(ExprOp::Column, 0, 0, 0),
            ExprStep::new(ExprOp::Constant, 0, 0, 2),
            ExprStep::new(ExprOp::Gt, 0, 1, 0),
        ];
        let above_2 = Condition::new(0, DataType::Float64, &greater, 2, &[]).unwrap();
        assert!(!above_2.may_keep(keys(-1.0, 2.0), None, 10));
        assert!(above_2.may_keep(keys(f64::NAN, f64::NAN), None, 10));
        let mut in_list = ExprStep::new(ExprOp::In, 0, 0, 0);
        (in_list.c, in_list.data_type) = (2, DataType::Float64);
        let nodes = [ExprStep::new(ExprOp::Column, 0, 0, 0), in_list];
        let listed = [float_key(0.5), float_key(-0.0)];
        let listed = Condition::new(0, DataType::Float64, &nodes, 1, &listed).unwrap();
        assert!(listed.may_keep(keys(0.0, 0.0), None, 10));
        assert!(!listed.may_keep(keys(1.0, f64::NAN), None, 10));
        assert!(!listed.may_keep(keys(-1.0, -0.5), None, 10));
    }

    #[test]
    fn keeps_the_values_and_nulls_sql_does() {
        use alloc::boxed::Box;
        let comparisons = [
            Comparison::Equal,
            Comparison::NotEqual,
            Comparison::Less,
            Comparison::LessEqual,
            Comparison::Greater,
            Comparison::GreaterEqual,
        ];
        let mut leaves: StdVec<Expr> =
            comparisons.iter().map(|&comparison| Expr::Compare(comparison, 3)).collect();
        leaves.extend([
            Expr::IsNull,
            Expr::Compare(Comparison::Less, i64::MIN),
            Expr::Compare(Comparison::Greater, i64::MAX),
            Expr::Compare(Comparison::NotEqual, i64::MIN),
        ]);
        let combined = |exprs: &[Expr]| {
            let mut out: StdVec<Expr> =
                exprs.iter().map(|e| Expr::Not(Box::new(e.clone()))).collect();
            for a in exprs {
                for b in &leaves {
                    out.push(Expr::And(Box::new(a.clone()), Box::new(b.clone())));
                    out.push(Expr::Or(Box::new(a.clone()), Box::new(b.clone())));
                }
            }
            out
        };
        let first = combined(&leaves);
        let second = combined(&first);
        let values = (-2..=8).chain([i64::MIN, i64::MAX]);
        let mut said = 0;
        for expr in leaves.iter().chain(&first).chain(&second) {
            let condition = condition_of(expr);
            assert_eq!(condition.nulls, reference(expr, None) == Some(true));
            let within = |v: i64| match condition.values {
                Values::None => Some(false),
                Values::Range(range) => Some(range.contains(v)),
                Values::Within(_) | Values::Ranges => None,
            };
            for v in values.clone() {
                if let Some(within) = within(v) {
                    assert_eq!(within, reference(expr, Some(v)) == Some(true), "value {v}");
                }
            }
            said += usize::from(!matches!(condition.values, Values::Ranges));
        }
        // Every comparison, and most of what's made of them, is one range.
        assert!(leaves.iter().all(|leaf| !matches!(condition_of(leaf).values, Values::Ranges)));
        assert!(said * 2 > first.len() + second.len());
    }

    #[test]
    fn may_keep_rows_within_bounds_only_if_a_value_there_is_kept() {
        let condition = condition_of;
        let between = |min, max| Some(Bounds { min, max });
        let above_3 = condition(&Expr::Compare(Comparison::Greater, 3));
        assert!(!above_3.may_keep(between(0, 3), None, 10));
        assert!(above_3.may_keep(between(0, 4), None, 10));
        let not_3 = condition(&Expr::Compare(Comparison::NotEqual, 3));
        assert!(!not_3.may_keep(between(3, 3), None, 10));
        assert!(not_3.may_keep(between(3, 4), None, 10));
        // Nulls aren't within bounds, which say nothing of them.
        let null_or_above_3 = condition(&Expr::Or(
            alloc::boxed::Box::new(Expr::IsNull),
            alloc::boxed::Box::new(Expr::Compare(Comparison::Greater, 3)),
        ));
        assert!(null_or_above_3.may_keep(between(0, 3), None, 10));
        // Unless their count says there are none, or only nulls.
        assert!(!null_or_above_3.may_keep(between(0, 3), Some(0), 10));
        let null = condition(&Expr::IsNull);
        assert!(!null.may_keep(None, Some(0), 10) && null.may_keep(None, Some(1), 10));
        let not_null = condition(&Expr::Not(alloc::boxed::Box::new(Expr::IsNull)));
        assert!(!not_null.may_keep(None, Some(10), 10) && not_null.may_keep(None, Some(9), 10));
    }

    #[test]
    fn bounds_skip_only_rows_they_rule_out() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let scan = Dynamic { slot: 1, column: 0 };
        let bounds = Some(Bounds { min: 10, max: 20 });
        // Until one is published, nothing is skipped.
        assert!(scan.may_keep(&context, bounds, Some(0), 10));
        context.reserve_bound(1).unwrap();
        // As a `TopK` ascending publishes: at most 5, and nulls, which come
        // first.
        context.set_bound(1, Some(Bound::between(i64::MIN, 5, true)));
        assert!(!scan.may_keep(&context, bounds, Some(0), 10));
        assert!(scan.may_keep(&context, bounds, None, 10));
        // A tie may win on later keys.
        context.set_bound(1, Some(Bound::between(i64::MIN, 10, true)));
        assert!(scan.may_keep(&context, bounds, Some(0), 10));
        // As one descending publishes: at least 25, and no nulls.
        context.set_bound(1, Some(Bound::between(25, i64::MAX, false)));
        assert!(!scan.may_keep(&context, bounds, None, 10));
        assert!(scan.may_keep(&context, None, Some(0), 10));
        // A bound in another slot is another step's, for another scan.
        let other = Dynamic { slot: 0, ..scan };
        assert!(other.may_keep(&context, bounds, Some(0), 10));
    }

    #[test]
    fn key_sets_keep_their_keys_and_drop_most_else() {
        let env = Env::current();
        let keys = (0..100).map(|key| key * 1000);
        let set = KeySet::of(env, keys.clone(), (0, 99_000)).unwrap().unwrap();
        // Too dense a set isn't worth testing.
        assert!(KeySet::of(env, 0..100, (0, 99)).unwrap().is_none());
        let mut values = crate::buffer::Buffer::allocate(env, 1000 * 8).unwrap();
        let cells = values.as_mut_slice::<i64>();
        for (cell, value) in cells.iter_mut().zip(0..) {
            *cell = value * 37;
        }
        let column =
            ColumnView::new(&mut Context::new(env, None), DataType::Int64, values, None).unwrap();
        let mut selection = Selection::all(1000);
        set.keep(&column, &mut selection);
        let kept = selection.kept();
        let rows: StdVec<i64> = (0..selection.len()).map(|i| i64::from(kept.row(i)) * 37).collect();
        for key in keys.filter(|key| key % 37 == 0 && *key < 37 * 1000) {
            assert!(rows.contains(&key));
        }
        assert!(rows.len() < 100);
    }
}
