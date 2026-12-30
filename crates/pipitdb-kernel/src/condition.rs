//! `Condition`: what a plan's filters keep of one column, pushed down to
//! the scan that makes it, which may apply it as it reads.

use crate::algorithms::ordered::string_key_padded;
use crate::column::ColumnView;
use crate::column::{Bounds, DataType};
use crate::constraints::{Summary, Values, summarize_one};
use crate::context::ScanContext;
use crate::expression::{ExprOp, ExprStep};
use crate::filter::{self, Range};
pub use crate::filter::{float_key, string_key};
use crate::selection::Selection;
use crate::string_pool::{Id, StringPool};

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
    /// `listed` and string `literals`: none if it can't tell what that keeps.
    pub(crate) fn new(
        column: u32,
        data_type: DataType,
        nodes: &[ExprStep],
        root: u32,
        listed: &[i64],
        literals: Option<&StringPool>,
    ) -> Option<Condition> {
        let step = at!(nodes, root as usize);
        if step.op == ExprOp::Bounded {
            return Some(Condition::bounded(column, step.b));
        }
        let mut summary = Summary::new();
        summarize_one(nodes, listed, root, Some(data_type), &mut summary);
        let dom = summary.single_domain()?;
        let values = if data_type == DataType::String && !matches!(dom.values, Values::None) {
            literals
                .and_then(|pool| string_values(nodes, listed, pool, root))
                .unwrap_or(Values::ANY)
        } else {
            dom.values
        };
        Some(Condition { column, values, nulls: dom.keeps_null, slot: None })
    }

    /// The condition `min <= column <= max` sets on `column`.
    pub fn between(column: u32, min: i64, max: i64) -> Condition {
        let values = Values::Range(Range::between(min, max), true);
        Condition { column, values, nulls: false, slot: None }
    }

    pub fn column(&self) -> u32 {
        self.column
    }

    /// The `Bound` a step publishes in `slot`, on `column`.
    pub fn bounded(column: u32, slot: u32) -> Condition {
        let every = Values::Range(Range::between(i64::MIN, i64::MAX), true);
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
        let some_values = nulls.is_none_or(|nulls| nulls < rows);
        let some_nulls = nulls != Some(0);
        (some_values && self.values.intersects(bounds)) || (some_nulls && self.nulls)
    }
}

/// Bounding `string_key` range for a single-column string predicate (`=`, `<`,
/// `<=`, `>`, `>=`, `IN`, or prefix `LIKE`).
#[inline(never)]
fn string_values(
    nodes: &[ExprStep],
    listed: &[i64],
    literals: &StringPool,
    root: u32,
) -> Option<Values> {
    #[inline(never)]
    fn pool_get(literals: &StringPool, raw: u32) -> Option<&[u8]> {
        literals.get(Id::raw(raw))
    }

    let step = nodes.get(root as usize)?;
    let (mut lo, mut hi) = (i64::MIN, i64::MAX);
    match step.op {
        ExprOp::Eq | ExprOp::Lt | ExprOp::Le | ExprOp::Gt | ExprOp::Ge => {
            let a = nodes.get(step.a as usize)?;
            let b = nodes.get(step.b as usize)?;
            let (const_node, swapped) = if a.op == ExprOp::Column {
                (b, false)
            } else if b.op == ExprOp::Column {
                (a, true)
            } else {
                return None;
            };
            if const_node.op != ExprOp::Constant || const_node.data_type != DataType::String {
                return None;
            }
            let k = string_key_padded(pool_get(literals, const_node.a)?, 0);
            let less = matches!(step.op, ExprOp::Lt | ExprOp::Le);
            let greater = matches!(step.op, ExprOp::Gt | ExprOp::Ge);
            if step.op == ExprOp::Eq || (!swapped && greater) || (swapped && less) {
                lo = k;
            }
            if step.op == ExprOp::Eq || (!swapped && less) || (swapped && greater) {
                hi = k;
            }
        }
        ExprOp::In if nodes.get(step.a as usize)?.op == ExprOp::Column => {
            let slice = listed.get(step.b as usize..step.b as usize + step.c as usize)?;
            if slice.is_empty() {
                return Some(Values::None);
            }
            (lo, hi) = (i64::MAX, i64::MIN);
            for &raw in slice {
                #[expect(clippy::cast_possible_truncation, reason = "StringPool Id is u32")]
                let k = string_key_padded(pool_get(literals, raw.cast_unsigned() as u32)?, 0);
                lo = lo.min(k);
                hi = hi.max(k);
            }
        }
        ExprOp::Like if nodes.get(step.a as usize)?.op == ExprOp::Column => {
            let pattern = pool_get(literals, step.b)?;
            let prefix_len =
                pattern.iter().position(|&b| b == b'%' || b == b'_').unwrap_or(pattern.len());
            if prefix_len == 0 {
                return None;
            }
            let prefix = pattern.get(..prefix_len)?;
            lo = string_key_padded(prefix, 0);
            hi = if prefix_len == pattern.len() { lo } else { string_key_padded(prefix, 0xff) };
        }
        _ => return None,
    }
    Some(Values::Range(Range::between(lo, hi), false))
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

    /// Its least and greatest values, and whether it keeps nulls.
    pub(crate) fn parts(self) -> (i64, i64, bool) {
        (self.range.lo, self.range.lo.wrapping_add_unsigned(self.range.span), self.nulls)
    }

    /// Whether testing rows whose values that aren't null are within
    /// `bounds`, if known, against it is worth it: whether more than a tenth
    /// of `bounds` is outside it. Testing costs the rows it keeps too, and
    /// rows it drops leave the rest sparse for every step after. Nulls are
    /// left to what reads the bound's rows to drop.
    pub(crate) fn worth_testing(self, bounds: Option<Bounds>) -> bool {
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

/// A column of a scan whose rows must meet the `Bound` a step above it
/// publishes in the run's `Context`, in `slot`, once it has.
#[derive(Clone, Copy)]
pub struct Dynamic {
    pub slot: u32,
    pub column: u32,
}

impl Dynamic {
    /// The bound published, if any.
    pub fn bound(self, context: &ScanContext) -> Option<Bound> {
        context.bound(self.slot)
    }

    /// Whether one of `rows` rows, within `bounds` and of which `nulls` are
    /// null, each if known, could meet the bound published, if any.
    pub fn may_keep(
        self,
        context: &ScanContext,
        bounds: Option<Bounds>,
        nulls: Option<u64>,
        rows: u64,
    ) -> bool {
        self.bound(context).is_none_or(|Bound { range, nulls: kept }| {
            let values = Values::Range(range, true);
            let condition = Condition { column: self.column, values, nulls: kept, slot: None };
            condition.may_keep(bounds, nulls, rows)
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec as StdVec;

    use super::*;

    use crate::env::Env;
    use crate::filter::{Comparison, float_key};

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
        Condition::new(0, DataType::Int64, &nodes, root, &[], None).unwrap()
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
            Condition::new(0, DataType::Int64, &nodes, root, &listed, None).unwrap()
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
        assert!(Condition::new(0, DataType::Int64, &divided, 3, &[], None).is_none());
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
        let above_2 = Condition::new(0, DataType::Float64, &greater, 2, &[], None).unwrap();
        assert!(!above_2.may_keep(keys(-1.0, 2.0), None, 10));
        assert!(above_2.may_keep(keys(f64::NAN, f64::NAN), None, 10));
        let mut in_list = ExprStep::new(ExprOp::In, 0, 0, 0);
        (in_list.c, in_list.data_type) = (2, DataType::Float64);
        let nodes = [ExprStep::new(ExprOp::Column, 0, 0, 0), in_list];
        let listed = [float_key(0.5), float_key(-0.0)];
        let listed = Condition::new(0, DataType::Float64, &nodes, 1, &listed, None).unwrap();
        assert!(listed.may_keep(keys(0.0, 0.0), None, 10));
        assert!(!listed.may_keep(keys(1.0, f64::NAN), None, 10));
        assert!(!listed.may_keep(keys(-1.0, -0.5), None, 10));
    }

    #[test]
    fn keeps_strings_by_their_keys() {
        let env = crate::env::Env::current();
        let mut pool = StringPool::new(env).unwrap();
        let apple = pool.intern_string(env, Some(b"apple")).unwrap();
        let mango = pool.intern_string(env, Some(b"mango")).unwrap();
        let zebra = pool.intern_string(env, Some(b"zebra")).unwrap();
        let pre = pool.intern_string(env, Some(b"man%")).unwrap();
        let keys = |min: &[u8], max: &[u8]| {
            Some(Bounds { min: string_key_padded(min, 0), max: string_key_padded(max, 0) })
        };

        let mut c_mango = ExprStep::new(ExprOp::Constant, mango.raw_id(), 0, 0);
        c_mango.data_type = DataType::String;
        let eq =
            [ExprStep::new(ExprOp::Column, 0, 0, 0), c_mango, ExprStep::new(ExprOp::Eq, 0, 1, 0)];
        let eq_c = Condition::new(0, DataType::String, &eq, 2, &[], Some(&pool)).unwrap();
        assert!(eq_c.may_keep(keys(b"a", b"z"), None, 10));
        assert!(!eq_c.may_keep(keys(b"a", b"lime"), None, 10));
        assert!(!eq_c.may_keep(keys(b"orange", b"z"), None, 10));

        let mut in_step = ExprStep::new(ExprOp::In, 0, 0, 0);
        (in_step.c, in_step.data_type) = (2, DataType::String);
        let in_nodes = [ExprStep::new(ExprOp::Column, 0, 0, 0), in_step];
        let listed = [i64::from(apple.raw_id()), i64::from(mango.raw_id())];
        let in_c = Condition::new(0, DataType::String, &in_nodes, 1, &listed, Some(&pool)).unwrap();
        assert!(in_c.may_keep(keys(b"banana", b"cherry"), None, 10));
        assert!(!in_c.may_keep(keys(b"orange", b"z"), None, 10));

        let like_nodes = [
            ExprStep::new(ExprOp::Column, 0, 0, 0),
            ExprStep::new(ExprOp::Like, 0, pre.raw_id(), 0),
        ];
        let like_c = Condition::new(0, DataType::String, &like_nodes, 1, &[], Some(&pool)).unwrap();
        assert!(like_c.may_keep(keys(b"man", b"many"), None, 10));
        assert!(!like_c.may_keep(keys(b"a", b"mam"), None, 10));
        assert!(!like_c.may_keep(keys(b"mao", b"z"), None, 10));
        let _ = zebra;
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
                Values::Range(range, true) => Some(range.contains(v)),
                Values::Range(..) => None,
            };
            for v in values.clone() {
                if let Some(within) = within(v) {
                    assert_eq!(within, reference(expr, Some(v)) == Some(true), "value {v}");
                }
            }
            said += usize::from(!condition.values.is_any());
        }
        // Every comparison, and most of what's made of them, is one range.
        assert!(leaves.iter().all(|leaf| !condition_of(leaf).values.is_any()));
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
        let mut context = ScanContext::new(env);
        let scan = Dynamic { slot: 2, column: 0 };
        let bounds = Some(Bounds { min: 10, max: 20 });
        // Until one is published, nothing is skipped.
        assert!(scan.may_keep(&context, bounds, Some(0), 10));
        context.reserve_bound(2).unwrap();
        // As a `TopK` ascending publishes: at most 5, and nulls, which come
        // first.
        context.set_bound(2, Some(Bound::between(i64::MIN, 5, true)));
        assert!(!scan.may_keep(&context, bounds, Some(0), 10));
        assert!(scan.may_keep(&context, bounds, None, 10));
        // A tie may win on later keys.
        context.set_bound(2, Some(Bound::between(i64::MIN, 10, true)));
        assert!(scan.may_keep(&context, bounds, Some(0), 10));
        // As one descending publishes: at least 25, and no nulls.
        context.set_bound(2, Some(Bound::between(25, i64::MAX, false)));
        assert!(!scan.may_keep(&context, bounds, None, 10));
        assert!(scan.may_keep(&context, None, Some(0), 10));
        // A bound in another slot is another step's, for another scan.
        let other = Dynamic { slot: 0, ..scan };
        assert!(other.may_keep(&context, bounds, Some(0), 10));
    }
}
