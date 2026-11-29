//! `Condition`: what a plan's filters keep of one column, pushed down to
//! the scan that makes it, which may apply it as it reads.

use crate::column::Bounds;
use crate::context::Context;
use crate::filter::{Range, Value};
use crate::predicate::{Leaf, Node, Predicate};

/// The most conditions a scan has.
pub const CONDITIONS_MAX: usize = 1 << 16;

/// What the rows of one of a scannable's columns must meet: the filters'
/// conjuncts that read only it. Scannables use it to skip what can't meet
/// it; the filters still test every row.
pub struct Condition {
    /// Which of the scannable's columns.
    column: u32,
    /// The values it keeps that aren't null.
    values: Values,
    /// Whether it keeps nulls, as `IS NULL` does.
    nulls: bool,
}

impl Condition {
    /// The condition `predicate`, which reads only that column, sets on
    /// `column`.
    pub fn new(column: u32, predicate: &Predicate) -> Condition {
        #[expect(clippy::cast_possible_truncation, reason = "a predicate's nodes fit `u32`")]
        let root = predicate.nodes().len() as u32 - 1;
        let (values, nulls) = kept(predicate.nodes(), predicate.values(), root);
        Condition { column, values, nulls: nulls == Some(true) }
    }

    pub fn column(&self) -> u32 {
        self.column
    }

    /// Whether one of `rows` rows, whose values are within `bounds` and of
    /// which `nulls` are null, each if known, could be kept.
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

/// A column of a scannable a `TopK` above its scan sorts by first, and
/// whether descending: once the `TopK` holds enough rows, it publishes the
/// first key of the last it keeps in the run's `Context`, in `slot`, and
/// rows which sort after that can be skipped.
#[derive(Clone, Copy)]
pub struct Cutoff {
    pub slot: u32,
    pub column: u32,
    pub descending: bool,
}

impl Cutoff {
    /// Whether rows within `bounds`, with `nulls` nulls if known, could come
    /// before the cutoff `context` holds, if any. A row equal to it may, as
    /// later keys can break the tie. Nulls sort first, so before any cutoff
    /// ascending and after it descending.
    pub fn may_keep(self, context: &Context, bounds: Option<Bounds>, nulls: Option<u64>) -> bool {
        let (Some(cutoff), Some(bounds)) = (context.cutoff(self.slot), bounds) else {
            return true;
        };
        if self.descending {
            bounds.max >= cutoff
        } else {
            nulls != Some(0) || bounds.min <= cutoff
        }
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

/// What node `node` of `nodes` keeps: the values that aren't null it's true
/// for, and what it is for a null, in SQL's three-valued logic, `None` for
/// null. An `IN` list's integers are in `listed`; it keeps no more than
/// those from its least to its greatest.
fn kept(nodes: &[Node], listed: &[i64], node: u32) -> (Values, Option<bool>) {
    let kept = |node| kept(nodes, listed, node);
    match *at!(nodes, node as usize) {
        Node::Leaf(Leaf::Compare { comparison, value: Value::Int64(value), .. }) => {
            (Range::of(comparison, value).map_or(Values::None, Values::Range), None)
        }
        Node::Leaf(Leaf::In { start, len, .. }) => {
            let list = at!(listed, start as usize..(start + len) as usize);
            let (lo, hi) = (list.iter().min(), list.iter().max());
            let values = match (lo, hi) {
                (Some(&lo), Some(&hi)) => Values::Within(Range::between(lo, hi)),
                _ => Values::None,
            };
            (values, None)
        }
        // No value that isn't null is null.
        Node::Leaf(Leaf::IsNull { .. }) => (Values::None, Some(true)),
        Node::Leaf(_) => (Values::Ranges, None),
        Node::And(a, b) => and(kept(a), kept(b)),
        // Not both false.
        Node::Or(a, b) => not(and(not(kept(a)), not(kept(b)))),
        Node::Not(a) => not(kept(a)),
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

    use crate::containers::SmallVec;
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

    fn build(expr: &Expr, nodes: &mut SmallVec<Node>) -> u32 {
        let node = match expr {
            &Expr::Compare(comparison, value) => {
                Node::Leaf(Leaf::Compare { column: 0, comparison, value: Value::Int64(value) })
            }
            Expr::IsNull => Node::Leaf(Leaf::IsNull { column: 0 }),
            Expr::And(a, b) => Node::And(build(a, nodes), build(b, nodes)),
            Expr::Or(a, b) => Node::Or(build(a, nodes), build(b, nodes)),
            Expr::Not(a) => Node::Not(build(a, nodes)),
        };
        assert!(nodes.push(node).is_ok());
        u32::try_from(nodes.len() - 1).unwrap()
    }

    /// An `IN` list of integers keeps no more than its least to its greatest,
    /// and `NOT` of it may keep anything.
    #[test]
    fn keeps_an_in_lists_values() {
        let env = Env::current();
        let listed = [9, 7, 12, -3];
        let in_list = Node::Leaf(Leaf::In { column: 0, start: 1, len: 2 });
        let condition = |nodes: &[Node]| {
            let nodes = SmallVec::fixed_from(env, nodes.iter().copied()).unwrap();
            Condition::new(0, &Predicate::with_values(env, nodes, &listed).unwrap())
        };
        let keeps = |condition: &Condition, min, max| {
            condition.may_keep(Some(Bounds { min, max }), None, 10)
        };
        let tested = condition(&[in_list]);
        assert!(keeps(&tested, 10, 20) && keeps(&tested, 0, 7));
        assert!(!keeps(&tested, 13, 20) && !keeps(&tested, -5, 6));
        assert!(keeps(&condition(&[in_list, Node::Not(0)]), 8, 9));
    }

    #[test]
    fn keeps_the_values_and_nulls_sql_does() {
        use alloc::boxed::Box;
        let env = Env::current();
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
            let mut nodes = SmallVec::new(env, 64).unwrap();
            build(expr, &mut nodes);
            let condition = Condition::new(0, &Predicate::new(env, nodes).unwrap());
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
        assert!(leaves.iter().all(|leaf| {
            let mut nodes = SmallVec::new(env, 64).unwrap();
            build(leaf, &mut nodes);
            !matches!(
                Condition::new(0, &Predicate::new(env, nodes).unwrap()).values,
                Values::Ranges
            )
        }));
        assert!(said * 2 > first.len() + second.len());
    }

    #[test]
    fn may_keep_rows_within_bounds_only_if_a_value_there_is_kept() {
        let env = Env::current();
        let condition = |expr: &Expr| {
            let mut nodes = SmallVec::new(env, 8).unwrap();
            build(expr, &mut nodes);
            Condition::new(0, &Predicate::new(env, nodes).unwrap())
        };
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
    fn cutoffs_skip_only_rows_that_sort_after_them() {
        let env = Env::current();
        let mut context = Context::new(env, None);
        let ascending = Cutoff { slot: 1, column: 0, descending: false };
        let descending = Cutoff { slot: 1, column: 0, descending: true };
        let bounds = Some(Bounds { min: 10, max: 20 });
        // Until one is published, nothing is skipped.
        assert!(ascending.may_keep(&context, bounds, Some(0)));
        context.reserve_cutoff(1).unwrap();
        context.set_cutoff(1, Some(5));
        assert!(!ascending.may_keep(&context, bounds, Some(0)));
        // Nulls come first ascending, and a tie may win on later keys.
        assert!(ascending.may_keep(&context, bounds, None));
        context.set_cutoff(1, Some(10));
        assert!(ascending.may_keep(&context, bounds, Some(0)));
        context.set_cutoff(1, Some(25));
        assert!(!descending.may_keep(&context, bounds, None));
        assert!(descending.may_keep(&context, None, Some(0)));
        // A cutoff in another slot is another `TopK`'s, for another scan.
        let other = Cutoff { slot: 0, ..ascending };
        assert!(other.may_keep(&context, bounds, Some(0)));
    }
}
