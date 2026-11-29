//! Shrinking a failing case: smaller queries, expressions and tables, each
//! step kept only if the same failure, by class and signature, remains.

use std::time::{Duration, Instant};

use crate::case::{Case, Check, Class};
use crate::data::Layout;
use crate::query::{Expr, Stage, Ty, sql};

/// What a case fails with, if it does.
pub type Failure = (Class, String);

/// Whether `case`'s query has columns to read and defined rows.
fn valid(case: &Case) -> bool {
    sql(&case.tables, &case.query).is_some()
}

/// `e` with one expression in it made simpler: one of its children of its
/// type, a literal or NULL.
fn simpler(e: &Expr) -> Vec<Expr> {
    let ty = e.ty();
    let mut copy = e.clone();
    let children: Vec<Expr> = copy.children_mut().into_iter().map(|c| c.clone()).collect();
    let mut out: Vec<Expr> =
        children.iter().filter(|c| c.ty() == ty || c.ty().stored() == ty).cloned().collect();
    if !matches!(e, Expr::Int(0 | 1) | Expr::Str(_) | Expr::Col(..) | Expr::Null(_)) {
        out.extend(match ty {
            Ty::Int | Ty::Bool => vec![Expr::Int(0), Expr::Int(1)],
            Ty::Str => vec![Expr::Str(Vec::new())],
            Ty::Double => Vec::new(),
        });
    }
    if !matches!(e, Expr::Null(_)) {
        out.push(Expr::Null(ty.stored()));
    }
    for (i, child) in children.iter().enumerate() {
        for simple in simpler(child) {
            let mut copy = e.clone();
            *copy.children_mut().swap_remove(i) = simple;
            out.push(copy);
        }
    }
    out
}

/// The expressions of a case, each a mutable reference: the query's, then
/// the check's predicate.
fn exprs_mut(case: &mut Case) -> Vec<&mut Expr> {
    let mut out: Vec<&mut Expr> = case.query.stages.iter_mut().flat_map(Stage::exprs_mut).collect();
    if let Check::Norec { predicate, .. } = &mut case.check {
        out.push(predicate);
    }
    out
}

/// Each simpler case to try next, in order.
fn candidates(case: &Case) -> Vec<Case> {
    let mut out = Vec::new();
    // Fewer stages.
    for i in (0..case.query.stages.len()).rev() {
        let mut c = case.clone();
        c.query.stages.remove(i);
        if let Check::Norec { at, .. } = &mut c.check
            && *at > i
        {
            *at -= 1;
        }
        out.push(c);
    }
    // Fewer rows.
    for (t, table) in case.tables.iter().enumerate() {
        let n = table.rows;
        if n == 0 {
            continue;
        }
        let mut cuts = vec![(0, n / 2), (n / 2, n)];
        if n <= 64 {
            cuts.extend((0..n).map(|i| (i, i + 1)));
        } else {
            cuts.extend([(0, n / 4), (n / 4, n / 2), (n / 2, 3 * n / 4), (3 * n / 4, n)]);
        }
        for (a, b) in cuts {
            if b <= a {
                continue;
            }
            let mut c = case.clone();
            let mut keep: Vec<usize> = (0..a).collect();
            keep.extend(b..n);
            for column in &mut c.tables[t].columns {
                column.values = keep.iter().map(|&i| column.values[i].clone()).collect();
            }
            c.tables[t].rows = keep.len();
            out.push(c);
        }
    }
    // Fewer items in lists, a smaller LIMIT, and no DISTINCT.
    for (s, stage) in case.query.stages.iter().enumerate() {
        let len = match stage {
            Stage::Extend(v) => v.len(),
            Stage::Select(v) => v.len(),
            Stage::Aggregate { aggregates, keys } => aggregates.len() + keys.len(),
            Stage::OrderBy(v) => v.len(),
            _ => 0,
        };
        for i in 0..len {
            let mut c = case.clone();
            match &mut c.query.stages[s] {
                Stage::Extend(v) => drop(v.remove(i)),
                Stage::Select(v) => drop(v.remove(i)),
                Stage::Aggregate { keys, .. } if i < keys.len() => drop(keys.remove(i)),
                Stage::Aggregate { aggregates, keys } => drop(aggregates.remove(i - keys.len())),
                Stage::OrderBy(v) => drop(v.remove(i)),
                _ => {}
            }
            out.push(c);
        }
        if let Stage::Limit(n, o) = stage {
            for (m, p) in [(*n / 2, *o), (*n, None), (n.saturating_sub(1), *o)] {
                if (m, p) != (*n, *o) {
                    let mut c = case.clone();
                    c.query.stages[s] = Stage::Limit(m, p);
                    out.push(c);
                }
            }
        }
        if let Stage::Aggregate { aggregates, .. } = stage {
            for i in (0..aggregates.len()).filter(|&i| aggregates[i].distinct) {
                let mut c = case.clone();
                if let Stage::Aggregate { aggregates, .. } = &mut c.query.stages[s] {
                    aggregates[i].distinct = false;
                }
                out.push(c);
            }
        }
    }
    // Simpler expressions.
    let mut probe = case.clone();
    let roots: Vec<Expr> = exprs_mut(&mut probe).into_iter().map(|e| e.clone()).collect();
    for (k, root) in roots.iter().enumerate() {
        for simple in simpler(root) {
            let mut c = case.clone();
            *exprs_mut(&mut c).swap_remove(k) = simple;
            out.push(c);
        }
    }
    // Fewer columns and tables.
    for (t, table) in case.tables.iter().enumerate() {
        if case.tables.len() > 1 {
            let mut c = case.clone();
            c.tables.remove(t);
            out.push(c);
        }
        for i in 0..table.columns.len() {
            if table.columns.len() > 1 {
                let mut c = case.clone();
                c.tables[t].columns.remove(i);
                out.push(c);
            }
        }
    }
    // A plainer layout, a field at a time.
    let (p, l) = (Layout::PLAIN, case.layout);
    let plainer = [
        Layout { row_group_rows: p.row_group_rows, ..l },
        Layout { files: p.files, ..l },
        Layout { snappy: p.snappy, ..l },
        Layout { dictionary: p.dictionary, ..l },
        Layout { int32: p.int32, ..l },
        Layout { memory: p.memory, ..l },
    ];
    for layout in plainer.into_iter().filter(|&layout| layout != l) {
        out.push(Case { layout, ..case.clone() });
    }
    out
}

/// A size to keep shrinking down: the smaller, the simpler.
pub fn size(case: &Case) -> usize {
    let rows: usize = case.tables.iter().map(|t| t.rows * t.columns.len()).sum();
    let mut query = case.query.clone();
    let exprs: usize = query.stages.iter_mut().flat_map(Stage::exprs_mut).map(|e| e.size()).sum();
    rows + 10 * exprs + 20 * case.query.stages.len()
}

/// `case` shrunk while `fails` gives `failure`, within `limit`.
pub fn shrink(
    case: &Case,
    failure: &Failure,
    limit: Duration,
    fails: &mut dyn FnMut(&Case) -> Option<Failure>,
) -> (Case, usize) {
    let start = Instant::now();
    let mut best = case.clone();
    let mut tries = 0;
    loop {
        let mut progressed = false;
        for candidate in candidates(&best) {
            if start.elapsed() > limit {
                return (best, tries);
            }
            if size(&candidate) >= size(&best) && candidate.layout == best.layout {
                continue;
            }
            if !valid(&candidate) {
                continue;
            }
            tries += 1;
            if fails(&candidate).as_ref() == Some(failure) {
                best = candidate;
                progressed = true;
                break;
            }
        }
        if !progressed {
            return (best, tries);
        }
    }
}
