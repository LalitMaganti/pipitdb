//! `constraints`: pure abstract-domain lattice over boolean `Expr` trees.
//!
//! Summarizes a boolean expression into a bounded per-column domain (`Values`
//! over the engine's uniform `i64` key space plus `keeps_null` for SQL
//! three-valued logic) and column equalities (`a = b`), using `and` and `or`
//! with `NOT` pushed to leaves via De Morgan's laws.
//! The lattice computation is pure and allocation-free.
//!
//! Three consumers share this single interpreter:
//! - `Condition::new` (row-group pruning on scans)
//! - `FilterOp::estimate` (cardinality estimation)
//! - `simplify_filters` (`OR` -> `IN` / merged ranges, dead-branch removal,
//!   multi-column `OR` factoring, and `Int64` equality hoisting/propagation).

use crate::allocator::AllocError;
use crate::column::{Bounds, DataType};
use crate::containers::SmallVec;
use crate::env::Env;
use crate::estimate::Estimate;
use crate::expression::{Expr, ExprOp, ExprStep, Exprs};
use crate::filter::{Comparison, Range, float_key};
use crate::plan::{ColumnId, ColumnSchema, DynOp, FilterOp, LogicalPlan};

/// Maximum distinct values collected when rewriting `OR` equalities to `IN`.
const SET_MAX: usize = 16;

/// Maximum distinct columns tracked per `Summary`.
const COLS_MAX: usize = 8;

/// Maximum column-equality pairs tracked per `Summary`.
const EQS_MAX: usize = 4;

/// Maximum recursion depth when summarizing an expression tree.
const DEPTH_MAX: usize = 32;

const EVERY: Range = Range { lo: i64::MIN, span: u64::MAX };

/// Constraint on the non-null values of one column, in its uniform `i64` key
/// space (`Int64` value, `ordered::float_key` for `Float64`, or interned
/// `StringPool` id for `String`).
#[derive(Clone, Copy)]
pub(crate) enum Values {
    /// No non-null values.
    None,
    /// Wrapping range of keys (as `filter::Range` tests). `exact` is true when
    /// every key in the range is kept, false when only a subset may be kept
    /// (`Range(EVERY, false)` is unconstrained / top).
    Range(Range, bool),
}

impl Values {
    pub(crate) const ANY: Values = Values::Range(EVERY, false);

    pub(crate) const fn is_any(self) -> bool {
        matches!(self, Values::Range(r, false) if r.span == u64::MAX)
    }

    /// Those not in this, for an ordered numeric type.
    #[inline(never)]
    pub(crate) fn not(self) -> Values {
        match self {
            Values::None => Values::Range(EVERY, true),
            Values::Range(range, true) if range.span == u64::MAX => Values::None,
            Values::Range(Range { lo, span }, true) => Values::Range(
                Range {
                    lo: lo.wrapping_add_unsigned(span).wrapping_add(1),
                    span: u64::MAX - span - 1,
                },
                true,
            ),
            Values::Range(..) => Values::ANY,
        }
    }

    /// Whether any non-null value in `bounds` (if known) could be in `self`.
    pub(crate) fn intersects(self, bounds: Option<Bounds>) -> bool {
        let kept = match bounds {
            Some(b) => and_values(self, Values::Range(Range::between(b.min, b.max), true)),
            None => self,
        };
        !matches!(kept, Values::None)
    }
}

/// Per-column abstract domain entry: column id, type, non-null `values`,
/// whether `NULL` makes the predicate true, and optional `IN` cardinality.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub(crate) col: ColumnId,
    pub(crate) data_type: DataType,
    pub(crate) keeps_null: bool,
    /// Upper bound on distinct values for `FilterOp::estimate` (`0` = unknown).
    pub(crate) count: u16,
    pub(crate) values: Values,
}

impl Entry {
    const ZERO: Entry = Entry {
        col: 0,
        data_type: DataType::Int64,
        keeps_null: false,
        count: 0,
        values: Values::None,
    };

    const TOP: Entry = Entry {
        col: 0,
        data_type: DataType::Int64,
        keeps_null: true,
        count: 0,
        values: Values::ANY,
    };

    const fn is_empty(self) -> bool {
        matches!(self.values, Values::None) && !self.keeps_null
    }
}

/// Sound over-approximation of a boolean expression: `expr(row) => summary(row)`.
/// When `exact` is true, `expr(row) <=> summary(row)`.
#[derive(Clone, Copy)]
pub(crate) struct Summary {
    entries: [Entry; COLS_MAX],
    col_len: u8,
    eqs: [[ColumnId; 2]; EQS_MAX],
    eq_len: u8,
    pub(crate) empty: bool,
    pub(crate) exact: bool,
    pub(crate) unknown: bool,
}

impl Summary {
    pub(crate) const fn new() -> Summary {
        Summary {
            entries: [Entry::ZERO; COLS_MAX],
            col_len: 0,
            eqs: [[0; 2]; EQS_MAX],
            eq_len: 0,
            empty: false,
            exact: true,
            unknown: false,
        }
    }

    fn entries(&self) -> &[Entry] {
        at!(self.entries, ..usize::from(self.col_len))
    }

    fn eqs(&self) -> &[[ColumnId; 2]] {
        at!(self.eqs, ..usize::from(self.eq_len))
    }

    #[inline(never)]
    fn set_top(&mut self, exact: bool, unknown: bool) {
        (self.col_len, self.eq_len, self.empty, self.exact, self.unknown) =
            (0, 0, false, exact, unknown);
    }

    #[inline(never)]
    fn set_bottom(&mut self) {
        (self.col_len, self.eq_len, self.empty, self.exact, self.unknown) =
            (0, 0, true, true, false);
    }

    #[inline(never)]
    fn set_col(&mut self, entry: Entry, exact: bool) {
        if entry.is_empty() {
            self.set_bottom();
            return;
        }
        self.set_top(exact, false);
        *at_mut!(self.entries, 0) = entry;
        self.col_len = 1;
    }

    fn find_col(&self, col: ColumnId) -> Option<usize> {
        self.entries().iter().position(|e| e.col == col)
    }

    /// Domain for a single-column expression (used by `Condition::new`).
    pub(crate) fn single_domain(&self) -> Option<Entry> {
        if self.empty {
            return Some(Entry::ZERO);
        }
        if self.col_len == 1 {
            return Some(*at!(self.entries, 0));
        }
        if self.unknown { None } else { Some(Entry::TOP) }
    }
}

/// Summarizes one expression tree into `out` (pure, allocation-free).
#[inline(never)]
pub(crate) fn summarize_one(
    nodes: &[ExprStep],
    listed: &[i64],
    root: u32,
    col_type: Option<DataType>,
    out: &mut Summary,
) {
    summarize(nodes, listed, root, true, 0, col_type, out);
}

/// Applies `summary` of one filter conjunct to cardinality `estimate`.
#[inline(never)]
pub(crate) fn apply_estimate(summary: &Summary, out: &mut Estimate) {
    if summary.col_len == 0 {
        out.keep_some();
        return;
    }
    for &e in summary.entries() {
        if e.keeps_null {
            out.keep_some();
        } else if e.count > 0 {
            out.keep_in(e.col, u64::from(e.count));
        } else if let Values::Range(r, _) = e.values {
            let hi = r.lo.wrapping_add_unsigned(r.span);
            if e.data_type == DataType::Int64
                && r.span < u64::MAX
                && hi >= r.lo
                && out.span(e.col).is_some()
            {
                out.keep_within(e.col, r.lo, hi);
            } else if r.span == 0 {
                out.keep_equal(e.col);
            } else {
                out.keep_some();
            }
        } else {
            out.keep_some();
        }
    }
}

/// Fixed buffer for building rewritten `FilterOp` conjuncts without
/// intermediate `SmallVec` allocations or drop glue.
struct OutExprs {
    buf: [Expr; 32],
    len: usize,
    overflow: bool,
}

impl OutExprs {
    const fn new() -> OutExprs {
        OutExprs { buf: [Expr { start: 0, root: 0 }; 32], len: 0, overflow: false }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.overflow = false;
    }

    fn push(&mut self, expr: Expr) {
        if self.len < self.buf.len() {
            *at_mut!(self.buf, self.len) = expr;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }
}

/// Runs the constraint-lattice pass over every `FilterOp` in `plan`.
#[inline(never)]
pub(crate) fn simplify_filters(env: &Env, plan: &mut LogicalPlan<'_>) -> Result<(), AllocError> {
    let mut combined = Summary::new();
    let mut scratch = Summary::new();
    let mut out = OutExprs::new();
    for id in 0..plan.nodes.len() {
        let changed = {
            let Some(filter) = at!(plan.nodes, id).op.as_filter() else { continue };
            out.reset();
            rewrite_filter(
                &mut plan.exprs,
                &plan.columns,
                &filter.conjuncts,
                &mut combined,
                &mut scratch,
                &mut out,
            )?
        };
        if changed {
            let conjuncts = SmallVec::from_slice(env, at!(out.buf, ..out.len))?;
            at_mut!(plan.nodes, id).op = DynOp::new(env, FilterOp { conjuncts })?;
        }
    }
    Ok(())
}

/// Analyzes and rewrites one `FilterOp`'s `conjuncts` into `out`, returning
/// whether at least one conjunct was replaced or hoisted.
#[inline(never)]
fn rewrite_filter(
    exprs: &mut Exprs,
    columns: &[ColumnSchema],
    conjuncts: &[Expr],
    combined: &mut Summary,
    s: &mut Summary,
    out: &mut OutExprs,
) -> Result<bool, AllocError> {
    if conjuncts.is_empty() || conjuncts.len() >= out.buf.len() {
        return Ok(false);
    }
    if let &[only] = conjuncts
        && at!(exprs.nodes(only), only.root as usize).op != ExprOp::Or
    {
        return Ok(false);
    }
    combined.set_top(true, false);
    let mut has_or = false;
    let mut replaced_any = false;
    let mut seen_cols = 0_u64;
    let mut seen_eqs = 0_u8;
    for &conjunct in conjuncts {
        let nodes = exprs.nodes(conjunct);
        let is_or = at!(nodes, conjunct.root as usize).op == ExprOp::Or;
        has_or |= is_or;
        summarize(nodes, exprs.values(), conjunct.root, true, 0, None, s);
        let e0 = *at!(s.entries, 0);
        let single_exact = s.exact && !s.empty && s.col_len == 1 && s.eq_len == 0 && emittable(e0);
        if single_exact && e0.col < 64 {
            seen_cols |= 1_u64 << e0.col;
        }
        if is_or && single_exact {
            emit_domain(exprs, e0, out)?;
            replaced_any = true;
        } else if is_or && try_rewrite_or_in(exprs, conjunct, out)? {
            replaced_any = true;
            if s.col_len == 1 && e0.col < 64 {
                seen_cols |= 1_u64 << e0.col;
            }
        } else {
            out.push(conjunct);
        }
        let direct_eq = (!is_or && s.eq_len == 1 && s.col_len == 0).then(|| *at!(s.eqs, 0));
        and(combined, s);
        if let Some(pair) = direct_eq
            && let Some(pos) = combined.eqs().iter().position(|&p| p == pair)
        {
            seen_eqs |= 1_u8 << pos;
        }
    }
    if !replaced_any && !has_or && combined.eq_len == 0 {
        return Ok(false);
    }
    propagate_equalities(combined);
    let before_hoist = out.len;
    if !combined.empty {
        for &e in combined.entries() {
            if !(e.col < 64 && (seen_cols >> e.col) & 1 != 0) && emittable(e) {
                emit_domain(exprs, e, out)?;
            }
        }
        for (i, &[a, b]) in combined.eqs().iter().enumerate() {
            if (seen_eqs >> i) & 1 != 0 || at!(columns, a as usize).data_type != DataType::Int64 {
                continue;
            }
            let steps = [
                ExprStep::new(ExprOp::Column, a, 0, 0),
                ExprStep::new(ExprOp::Column, b, 0, 0),
                ExprStep::new(ExprOp::Eq, 0, 1, 0),
            ];
            out.push(exprs.add(&steps)?);
        }
    }
    Ok(!out.overflow && (replaced_any || out.len != before_hoist))
}

/// Whether `e` can be emitted as a tight `Eq`/`Ge`/`Le` filter conjunct.
#[inline(never)]
fn emittable(e: Entry) -> bool {
    !e.keeps_null
        && matches!(
            e.values,
            Values::Range(r, _)
                if r.span < u64::MAX
                    && r.lo.wrapping_add_unsigned(r.span) >= r.lo
                    && (e.data_type != DataType::String || r.span == 0)
        )
}

/// Pure `OR` -> `IN` collector for a tree of `col = const` / `col IN (...)`
/// on one column.
fn collect_or_in(
    nodes: &[ExprStep],
    listed: &[i64],
    root: u32,
    target: &mut Option<(ColumnId, DataType)>,
    buf: &mut [i64; SET_MAX],
    len: &mut usize,
    scratch: &mut Summary,
) -> bool {
    let step = *at!(nodes, root as usize);
    match step.op {
        ExprOp::Or => {
            collect_or_in(nodes, listed, step.a, target, buf, len, scratch)
                && collect_or_in(nodes, listed, step.b, target, buf, len, scratch)
        }
        ExprOp::Eq => {
            summarize_comparison(nodes, step, true, None, scratch);
            let e = *at!(scratch.entries, 0);
            let Values::Range(r, true) = e.values else { return false };
            scratch.exact
                && scratch.col_len == 1
                && r.span == 0
                && *target.get_or_insert((e.col, e.data_type)) == (e.col, e.data_type)
                && insert_sorted(buf, len, r.lo)
        }
        ExprOp::In => {
            let col = *at!(nodes, step.a as usize);
            col.op == ExprOp::Column
                && col.data_type == step.data_type
                && *target.get_or_insert((col.a, col.data_type)) == (col.a, col.data_type)
                && at!(listed, step.b as usize..step.b as usize + step.c as usize)
                    .iter()
                    .all(|&v| insert_sorted(buf, len, v))
        }
        _ => false,
    }
}

#[inline(never)]
fn try_rewrite_or_in(
    exprs: &mut Exprs,
    conjunct: Expr,
    out: &mut OutExprs,
) -> Result<bool, AllocError> {
    let mut target = None;
    let mut buf = [0_i64; SET_MAX];
    let mut len = 0usize;
    let mut scratch = Summary::new();
    if !collect_or_in(
        exprs.nodes(conjunct),
        exprs.values(),
        conjunct.root,
        &mut target,
        &mut buf,
        &mut len,
        &mut scratch,
    ) || len < 2
    {
        return Ok(false);
    }
    let Some((col, data_type)) = target else { return Ok(false) };
    #[expect(clippy::cast_possible_truncation, reason = "bounded by `PLAN_EXPR_VALUES_MAX`")]
    let v_start = exprs.values().len() as u32;
    for &v in at!(buf, ..len) {
        exprs.add_value(v)?;
    }
    let mut col_step = ExprStep::new(ExprOp::Column, col, 0, 0);
    col_step.data_type = data_type;
    let mut in_step = ExprStep::new(ExprOp::In, 0, v_start, 0);
    #[expect(clippy::cast_possible_truncation, reason = "bounded by `SET_MAX`")]
    {
        in_step.c = len as u32;
    }
    in_step.data_type = data_type;
    out.push(exprs.add(&[col_step, in_step])?);
    Ok(true)
}

/// Bottom-up abstract interpretation of `nodes[root]` with polarity `want`.
fn summarize(
    nodes: &[ExprStep],
    listed: &[i64],
    root: u32,
    want: bool,
    depth: usize,
    col_type: Option<DataType>,
    out: &mut Summary,
) {
    if depth >= DEPTH_MAX {
        out.set_top(false, true);
        return;
    }
    let step = *at!(nodes, root as usize);
    match step.op {
        ExprOp::Not => summarize(nodes, listed, step.a, !want, depth + 1, col_type, out),
        ExprOp::And | ExprOp::Or => {
            let is_and = (step.op == ExprOp::And) == want;
            summarize(nodes, listed, step.a, want, depth + 1, col_type, out);
            let mut rhs = Summary::new();
            summarize(nodes, listed, step.b, want, depth + 1, col_type, &mut rhs);
            if is_and {
                and(out, &rhs);
            } else {
                or(out, &rhs);
            }
        }
        ExprOp::IsNull | ExprOp::IsNotNull | ExprOp::Like => {
            let col = *at!(nodes, step.a as usize);
            if col.op != ExprOp::Column {
                out.set_top(false, true);
                return;
            }
            let (values, keeps_null, exact) = if step.op == ExprOp::Like {
                (Values::ANY, false, false)
            } else if (step.op == ExprOp::IsNull) == want {
                (Values::None, true, true)
            } else {
                (Values::Range(EVERY, true), false, true)
            };
            let data_type = col_type.unwrap_or(col.data_type);
            out.set_col(Entry { col: col.a, data_type, keeps_null, count: 0, values }, exact);
        }
        ExprOp::In => summarize_in(nodes, listed, step, want, col_type, out),
        _ => summarize_comparison(nodes, step, want, col_type, out),
    }
}

/// Whether a filter compares a numeric value of type `of` with `data_type`.
fn numeric_compared(data_type: DataType, of: DataType) -> bool {
    matches!(
        (data_type, of),
        (DataType::Int64, DataType::Int64)
            | (DataType::Float64, DataType::Int64 | DataType::Float64)
    )
}

/// Uniform `i64` key for a numeric constant of type `of` compared against a
/// column of type `data_type`.
#[inline(never)]
fn numeric_key(data_type: DataType, of: DataType, int: i64, double: f64) -> i64 {
    #[expect(clippy::cast_precision_loss, reason = "as filters widen it")]
    match data_type {
        DataType::Int64 => int,
        _ => float_key(if of == DataType::Int64 { int as f64 } else { double }),
    }
}

#[inline(never)]
fn summarize_in(
    nodes: &[ExprStep],
    listed: &[i64],
    step: ExprStep,
    want: bool,
    col_type: Option<DataType>,
    out: &mut Summary,
) {
    let col = *at!(nodes, step.a as usize);
    if col.op != ExprOp::Column {
        out.set_top(false, true);
        return;
    }
    let dt = col_type.unwrap_or(col.data_type);
    let len = step.c as usize;
    let (mut values, mut count) = (Values::ANY, 0_u16);
    if want {
        if len == 0 {
            values = Values::None;
        } else {
            let list = at!(listed, step.b as usize..step.b as usize + len);
            let range = if numeric_compared(dt, step.data_type) {
                let doubles = step.data_type == DataType::Float64;
                let (lo, hi) = list.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &v| {
                    let v = if doubles { v } else { numeric_key(dt, DataType::Int64, v, 0.0) };
                    (lo.min(v), hi.max(v))
                });
                Range::between(lo, hi)
            } else {
                EVERY
            };
            values = Values::Range(range, false);
            count = u16::try_from(step.c).unwrap_or(u16::MAX);
        }
    }
    out.set_col(Entry { col: col.a, data_type: dt, keeps_null: false, count, values }, false);
}

#[inline(never)]
fn summarize_comparison(
    nodes: &[ExprStep],
    step: ExprStep,
    want: bool,
    col_type: Option<DataType>,
    out: &mut Summary,
) {
    out.set_top(false, true);
    let Some(mut cmp) = step.op.comparison() else { return };
    if !want {
        cmp = cmp.negated();
    }
    let (left, right) = (at!(nodes, step.a as usize), at!(nodes, step.b as usize));
    if cmp == Comparison::Equal && left.op == ExprOp::Column && right.op == ExprOp::Column {
        if left.a != right.a {
            out.set_top(true, false);
            *at_mut!(out.eqs, 0) = [left.a.min(right.a), left.a.max(right.a)];
            out.eq_len = 1;
        }
        return;
    }
    let (col, lit) = if left.op == ExprOp::Column && right.op == ExprOp::Constant {
        (left, right)
    } else if right.op == ExprOp::Column && left.op == ExprOp::Constant {
        cmp = cmp.flipped();
        (right, left)
    } else {
        return;
    };
    let dt = col_type.unwrap_or(col.data_type);
    let (values, exact) = if dt == DataType::String
        && lit.data_type == DataType::String
        && cmp == Comparison::Equal
    {
        let k = i64::from(lit.a);
        (Values::Range(Range::between(k, k), true), true)
    } else if numeric_compared(dt, lit.data_type) {
        let key = numeric_key(dt, lit.data_type, lit.int_value, lit.double_value);
        let exact = dt == DataType::Int64
            || (lit.data_type == DataType::Float64
                && !lit.double_value.is_nan()
                && matches!(
                    cmp,
                    Comparison::Equal | Comparison::LessEqual | Comparison::GreaterEqual
                ));
        match Range::of(cmp, key) {
            Some(range) => (Values::Range(range, true), exact),
            None => (Values::None, true),
        }
    } else {
        (Values::ANY, false)
    };
    out.set_col(Entry { col: col.a, data_type: dt, keeps_null: false, count: 0, values }, exact);
}

#[inline(never)]
fn and(a: &mut Summary, b: &Summary) {
    if a.empty || b.empty {
        a.set_bottom();
        return;
    }
    a.exact &= b.exact;
    a.unknown |= b.unknown;
    for &be in b.entries() {
        if let Some(pos) = a.find_col(be.col) {
            let ae = *at!(a.entries, pos);
            let entry = Entry {
                col: ae.col,
                data_type: ae.data_type,
                keeps_null: ae.keeps_null && be.keeps_null,
                count: 0,
                values: and_values(ae.values, be.values),
            };
            if entry.is_empty() {
                a.set_bottom();
                return;
            }
            *at_mut!(a.entries, pos) = entry;
        } else if usize::from(a.col_len) < COLS_MAX {
            *at_mut!(a.entries, usize::from(a.col_len)) = be;
            a.col_len += 1;
        } else {
            a.exact = false;
        }
    }
    for &pair in b.eqs() {
        if !a.eqs().contains(&pair) {
            if usize::from(a.eq_len) < EQS_MAX {
                *at_mut!(a.eqs, usize::from(a.eq_len)) = pair;
                a.eq_len += 1;
            } else {
                a.exact = false;
            }
        }
    }
}

#[inline(never)]
fn or(a: &mut Summary, b: &Summary) {
    if a.empty {
        *a = *b;
        return;
    }
    if b.empty {
        return;
    }
    a.unknown |= b.unknown;
    a.exact = a.exact
        && b.exact
        && a.col_len == 1
        && b.col_len == 1
        && a.eq_len == 0
        && b.eq_len == 0
        && at!(a.entries, 0).col == at!(b.entries, 0).col;
    let mut kept = 0usize;
    for i in 0..usize::from(a.col_len) {
        let ae = *at!(a.entries, i);
        let Some(pos) = b.find_col(ae.col) else { continue };
        let be = *at!(b.entries, pos);
        let (values, exact) = or_values(ae.data_type, ae.values, be.values);
        let keeps_null = ae.keeps_null || be.keeps_null;
        if values.is_any() && keeps_null {
            a.exact = false;
            continue;
        }
        a.exact &= exact;
        *at_mut!(a.entries, kept) =
            Entry { col: ae.col, data_type: ae.data_type, keeps_null, count: 0, values };
        kept += 1;
    }
    #[expect(clippy::cast_possible_truncation, reason = "bounded by `COLS_MAX`")]
    {
        a.col_len = kept as u8;
    }
    let mut kept_eqs = 0usize;
    for i in 0..usize::from(a.eq_len) {
        let pair = *at!(a.eqs, i);
        if b.eqs().contains(&pair) {
            *at_mut!(a.eqs, kept_eqs) = pair;
            kept_eqs += 1;
        }
    }
    #[expect(clippy::cast_possible_truncation, reason = "bounded by `EQS_MAX`")]
    {
        a.eq_len = kept_eqs as u8;
    }
}

/// Pure intersection of two `Values`.
#[inline(never)]
fn and_values(a: Values, b: Values) -> Values {
    let (Values::Range(a, ea), Values::Range(b, eb)) = (a, b) else {
        return Values::None;
    };
    let exact = ea && eb;
    if b.span == u64::MAX {
        return Values::Range(a, exact);
    }
    if a.span == u64::MAX {
        return Values::Range(b, exact);
    }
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
            return Values::ANY;
        }
        out = Values::Range(Range { lo: a.lo.wrapping_add_unsigned(lo), span: hi - lo }, exact);
    }
    out
}

/// Pure union of two `Values`.
#[inline(never)]
fn or_values(data_type: DataType, a: Values, b: Values) -> (Values, bool) {
    match (a, b) {
        (Values::None, x) | (x, Values::None) => {
            return (x, matches!(x, Values::None | Values::Range(_, true)));
        }
        (x, y) if x.is_any() || y.is_any() => return (Values::ANY, false),
        _ => {}
    }
    let (Values::Range(ra, ea), Values::Range(rb, eb)) = (a, b) else {
        return (Values::ANY, false);
    };
    if data_type == DataType::String {
        return if ea && eb && ra.span == 0 && rb.span == 0 && ra.lo == rb.lo {
            (Values::Range(ra, true), true)
        } else {
            (Values::ANY, false)
        };
    }
    if ea && eb {
        let comp = and_values(a.not(), b.not());
        if !comp.is_any() {
            return (comp.not(), true);
        }
    }
    let (ha, hb) = (ra.lo.wrapping_add_unsigned(ra.span), rb.lo.wrapping_add_unsigned(rb.span));
    if ha >= ra.lo && hb >= rb.lo && ra.span < u64::MAX && rb.span < u64::MAX {
        return (Values::Range(Range::between(ra.lo.min(rb.lo), ha.max(hb)), false), false);
    }
    (Values::ANY, false)
}

#[inline(never)]
fn propagate_equalities(summary: &mut Summary) {
    if summary.empty {
        return;
    }
    for i in 0..usize::from(summary.eq_len) {
        let [a, b] = *at!(summary.eqs, i);
        let (pa, pb) = (summary.find_col(a), summary.find_col(b));
        match (pa, pb) {
            (Some(ia), Some(ib))
                if at!(summary.entries, ia).data_type == at!(summary.entries, ib).data_type =>
            {
                let (ea, eb) = (*at!(summary.entries, ia), *at!(summary.entries, ib));
                let values = and_values(ea.values, eb.values);
                let keeps_null = ea.keeps_null && eb.keeps_null;
                if matches!(values, Values::None) && !keeps_null {
                    summary.empty = true;
                    return;
                }
                at_mut!(summary.entries, ia).values = values;
                at_mut!(summary.entries, ia).keeps_null = keeps_null;
                at_mut!(summary.entries, ib).values = values;
                at_mut!(summary.entries, ib).keeps_null = keeps_null;
            }
            (Some(src), None) | (None, Some(src)) if usize::from(summary.col_len) < COLS_MAX => {
                let mut e = *at!(summary.entries, src);
                e.col = if pa.is_some() { b } else { a };
                *at_mut!(summary.entries, usize::from(summary.col_len)) = e;
                summary.col_len += 1;
            }
            _ => {}
        }
    }
}

#[inline(never)]
fn emit_cmp(
    exprs: &mut Exprs,
    col_step: ExprStep,
    op: ExprOp,
    key: i64,
    out: &mut OutExprs,
) -> Result<(), AllocError> {
    let mut c = ExprStep::new(ExprOp::Constant, 0, 0, 0);
    c.data_type = col_step.data_type;
    match col_step.data_type {
        DataType::Int64 => c.int_value = key,
        DataType::Float64 => {
            c.double_value =
                f64::from_bits(crate::algorithms::ordered::ordered(key).cast_unsigned());
        }
        DataType::String => {
            #[expect(clippy::cast_possible_truncation, reason = "StringPool Id is u32")]
            let id = key.cast_unsigned() as u32;
            c.a = id;
        }
    }
    out.push(exprs.add(&[col_step, c, ExprStep::new(op, 0, 1, 0)])?);
    Ok(())
}

#[inline(never)]
fn emit_domain(exprs: &mut Exprs, e: Entry, out: &mut OutExprs) -> Result<(), AllocError> {
    let Values::Range(r, _) = e.values else { return Ok(()) };
    let mut col_step = ExprStep::new(ExprOp::Column, e.col, 0, 0);
    col_step.data_type = e.data_type;
    let hi = r.lo.wrapping_add_unsigned(r.span);
    if r.lo == hi {
        emit_cmp(exprs, col_step, ExprOp::Eq, r.lo, out)?;
    } else {
        if r.lo > i64::MIN {
            emit_cmp(exprs, col_step, ExprOp::Ge, r.lo, out)?;
        }
        if hi < i64::MAX {
            emit_cmp(exprs, col_step, ExprOp::Le, hi, out)?;
        }
    }
    Ok(())
}

fn insert_sorted(buf: &mut [i64; SET_MAX], len: &mut usize, val: i64) -> bool {
    let mut pos = 0;
    while pos < *len && *at!(buf, pos) < val {
        pos += 1;
    }
    if pos < *len && *at!(buf, pos) == val {
        return true;
    }
    if *len == SET_MAX {
        return false;
    }
    let mut i = *len;
    while i > pos {
        *at_mut!(buf, i) = *at!(buf, i - 1);
        i -= 1;
    }
    *at_mut!(buf, pos) = val;
    *len += 1;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::Forms;
    use crate::plan::{ScanColumn, ScanOp};
    use crate::scannable::{DynScannable, Scannable};

    struct Dummy;
    impl Scannable for Dummy {
        type State<'s>
            = ()
        where
            Self: 's;
        type Loader<'s>
            = ()
        where
            Self: 's;
        fn column_count(&self) -> u32 {
            3
        }
        fn column_name(&self, _: u32) -> &'static str {
            "x"
        }
        fn column_type(&self, _: u32) -> DataType {
            DataType::Int64
        }
        fn open(
            &self,
            _: &mut crate::context::ScanContext,
            _: &[(u32, Forms)],
        ) -> Result<(), crate::error::Error> {
            Ok(())
        }
        fn next(
            &self,
            _: &mut crate::context::ScanContext,
            _: &[(u32, Forms)],
            (): &mut (),
            _: &mut crate::row_batch::RowBatch,
        ) -> Result<bool, crate::error::Error> {
            Ok(false)
        }
    }

    #[test]
    fn rewrites_or_equalities_to_in() {
        let env = Env::current();
        let table = DynScannable::new(env, Dummy).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut scanned = SmallVec::fixed(env, 3).unwrap();
        for i in 0..3 {
            let b = plan.add_column("c", DataType::Int64, false).unwrap();
            scanned
                .push(ScanColumn { column: i, binding: b.column.0, forms: Forms::FLAT })
                .unwrap();
            plan.output.push(b).unwrap();
        }
        let scan =
            plan.add_node(DynOp::new(env, ScanOp::new(&table, scanned)).unwrap(), &[]).unwrap();
        let col = |c| ExprStep::new(ExprOp::Column, c, 0, 0);
        let k = |v| ExprStep::new(ExprOp::Constant, 0, 0, v);
        let steps = [
            col(0),
            k(3),
            ExprStep::new(ExprOp::Eq, 0, 1, 0),
            col(0),
            k(1),
            ExprStep::new(ExprOp::Eq, 3, 4, 0),
            ExprStep::new(ExprOp::Or, 2, 5, 0),
            col(0),
            k(2),
            ExprStep::new(ExprOp::Eq, 7, 8, 0),
            ExprStep::new(ExprOp::Or, 6, 9, 0),
        ];
        let cond = plan.exprs.add(&steps).unwrap();
        let filter = FilterOp::new(env, &plan.exprs, cond).unwrap();
        plan.root = plan.add_node(DynOp::new(env, filter).unwrap(), &[scan]).unwrap();
        simplify_filters(env, &mut plan).unwrap();
        let f = at!(plan.nodes, plan.root as usize).op.as_filter().unwrap();
        assert_eq!(f.conjuncts.len(), 1);
        let nodes = plan.exprs.nodes(*at!(f.conjuncts, 0));
        let root = at!(nodes, nodes.len() - 1);
        assert_eq!(root.op, ExprOp::In);
        assert_eq!(root.c, 3);
        assert_eq!(at!(plan.exprs.values(), root.b as usize..root.b as usize + 3), &[1, 2, 3]);
    }

    #[test]
    fn factors_multi_column_or_and_propagates_equalities() {
        let env = Env::current();
        let table = DynScannable::new(env, Dummy).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut scanned = SmallVec::fixed(env, 3).unwrap();
        for i in 0..3 {
            let b = plan.add_column("c", DataType::Int64, false).unwrap();
            scanned
                .push(ScanColumn { column: i, binding: b.column.0, forms: Forms::FLAT })
                .unwrap();
            plan.output.push(b).unwrap();
        }
        let scan =
            plan.add_node(DynOp::new(env, ScanOp::new(&table, scanned)).unwrap(), &[]).unwrap();
        let col = |c| ExprStep::new(ExprOp::Column, c, 0, 0);
        let k = |v| ExprStep::new(ExprOp::Constant, 0, 0, v);
        let steps = [
            col(0),
            col(1),
            ExprStep::new(ExprOp::Eq, 0, 1, 0),
            col(2),
            k(10),
            ExprStep::new(ExprOp::Eq, 3, 4, 0),
            ExprStep::new(ExprOp::And, 2, 5, 0),
            col(1),
            col(0),
            ExprStep::new(ExprOp::Eq, 7, 8, 0),
            col(2),
            k(20),
            ExprStep::new(ExprOp::Eq, 10, 11, 0),
            ExprStep::new(ExprOp::And, 9, 12, 0),
            ExprStep::new(ExprOp::Or, 6, 13, 0),
        ];
        let cond = plan.exprs.add(&steps).unwrap();
        let filter = FilterOp::new(env, &plan.exprs, cond).unwrap();
        plan.root = plan.add_node(DynOp::new(env, filter).unwrap(), &[scan]).unwrap();
        simplify_filters(env, &mut plan).unwrap();
        let f = at!(plan.nodes, plan.root as usize).op.as_filter().unwrap();
        assert_eq!(f.conjuncts.len(), 4);
    }

    #[test]
    fn merges_ranges_and_drops_dead_or_branch() {
        let env = Env::current();
        let table = DynScannable::new(env, Dummy).unwrap();
        let mut plan = LogicalPlan::new(env).unwrap();
        let mut scanned = SmallVec::fixed(env, 3).unwrap();
        for i in 0..3 {
            let b = plan.add_column("c", DataType::Int64, false).unwrap();
            scanned
                .push(ScanColumn { column: i, binding: b.column.0, forms: Forms::FLAT })
                .unwrap();
            plan.output.push(b).unwrap();
        }
        let scan =
            plan.add_node(DynOp::new(env, ScanOp::new(&table, scanned)).unwrap(), &[]).unwrap();
        let col = |c| ExprStep::new(ExprOp::Column, c, 0, 0);
        let k = |v| ExprStep::new(ExprOp::Constant, 0, 0, v);
        let steps = [
            col(0),
            k(1),
            ExprStep::new(ExprOp::Eq, 0, 1, 0),
            col(0),
            k(2),
            ExprStep::new(ExprOp::Eq, 3, 4, 0),
            ExprStep::new(ExprOp::And, 2, 5, 0),
            col(0),
            k(3),
            ExprStep::new(ExprOp::Eq, 7, 8, 0),
            ExprStep::new(ExprOp::Or, 6, 9, 0),
        ];
        let cond = plan.exprs.add(&steps).unwrap();
        let filter = FilterOp::new(env, &plan.exprs, cond).unwrap();
        plan.root = plan.add_node(DynOp::new(env, filter).unwrap(), &[scan]).unwrap();
        simplify_filters(env, &mut plan).unwrap();
        let f = at!(plan.nodes, plan.root as usize).op.as_filter().unwrap();
        assert_eq!(f.conjuncts.len(), 1);
        let nodes = plan.exprs.nodes(*at!(f.conjuncts, 0));
        assert_eq!(at!(nodes, nodes.len() - 1).op, ExprOp::Eq);
        assert_eq!(at!(nodes, 1).int_value, 3);
    }
}
