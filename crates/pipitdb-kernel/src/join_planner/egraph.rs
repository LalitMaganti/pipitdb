//! A small e-graph of a join region's conditions, as egg's (Willsey et al.
//! 2021): each distinct term once, hash-consed, in classes merged by
//! union-find. Equal parts of different conditions share a class, and so do
//! columns required equal. Columns are merged before compound terms are
//! added, so no term needs hashing again.

use crate::allocator::AllocError;
use crate::containers::{Array, SmallVec};
use crate::env::Env;
use crate::expression::{Expr, ExprOp, ExprStep, Exprs};
use crate::plan::ColumnId;

/// The most terms it holds. Past it, conditions are left as written.
const TERMS_MAX: usize = 1 << 12;

/// No term.
const NONE: u32 = u32::MAX;

pub(super) struct EGraph {
    /// Each term, its operands replaced by their classes.
    terms: SmallVec<ExprStep>,
    /// Each term's parent in union-find: a class is its root term.
    parents: SmallVec<u32>,
    /// Term ids, open-addressed by hash, `NONE` where empty.
    table: Array<u32>,
}

impl EGraph {
    pub(super) fn new(env: &Env) -> Result<EGraph, AllocError> {
        Ok(EGraph {
            terms: SmallVec::new(env, TERMS_MAX)?,
            parents: SmallVec::new(env, TERMS_MAX)?,
            table: Array::from_fn(env, 2 * TERMS_MAX, |_| NONE)?,
        })
    }

    pub(super) fn find(&self, mut class: u32) -> u32 {
        while *at!(self.parents, class as usize) != class {
            class = *at!(self.parents, class as usize);
        }
        class
    }

    pub(super) fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        *at_mut!(self.parents, a.max(b) as usize) = a.min(b);
    }

    /// The class of `column`.
    pub(super) fn column(&mut self, exprs: &Exprs, column: ColumnId) -> Option<u32> {
        self.add(exprs, ExprStep::new(ExprOp::Column, column, 0, 0), true)
    }

    /// The class of each node of `expr` up to its root, or `None` if there's
    /// no room.
    pub(super) fn classes(
        &mut self,
        env: &Env,
        exprs: &Exprs,
        expr: Expr,
    ) -> Result<Option<SmallVec<u32>>, AllocError> {
        let nodes = exprs.nodes(expr);
        let mut classes = SmallVec::fixed(env, nodes.len())?;
        for &node in nodes {
            let mut term = node;
            let [(a, a_count), (b, b_count)] = node.operands();
            // Runs of operands, as a `Case`'s, are never shared.
            let shared = a_count <= 1 && b_count <= 1 && node.op != ExprOp::When;
            if a_count == 1 {
                term.a = self.find(*at!(classes, a as usize));
            }
            if b_count == 1 {
                term.b = self.find(*at!(classes, b as usize));
            }
            let Some(class) = self.add(exprs, term, shared) else { return Ok(None) };
            classes.extend_within(core::iter::once(class));
        }
        Ok(Some(classes))
    }

    /// The class of `term`: an equal one's if `shared`, or a new one.
    fn add(&mut self, exprs: &Exprs, term: ExprStep, shared: bool) -> Option<u32> {
        let mask = self.table.len() - 1;
        #[expect(clippy::cast_possible_truncation, reason = "a hash")]
        let mut slot = hash(exprs, &term) as usize & mask;
        while shared && *at!(self.table, slot) != NONE {
            let id = *at!(self.table, slot);
            if same(exprs, at!(self.terms, id as usize), &term) {
                return Some(self.find(id));
            }
            slot = (slot + 1) & mask;
        }
        #[expect(clippy::cast_possible_truncation, reason = "at most `TERMS_MAX`")]
        let id = self.terms.len() as u32;
        self.terms.push(term).ok()?;
        self.parents.push(id).ok()?;
        if shared {
            *at_mut!(self.table, slot) = id;
        }
        Some(id)
    }
}

/// The values an `In` term lists, or none for another term.
fn listed<'e>(exprs: &'e Exprs, term: &ExprStep) -> &'e [i64] {
    if term.op != ExprOp::In {
        return &[];
    }
    at!(exprs.values(), term.b as usize..(term.b + term.c) as usize)
}

fn hash(exprs: &Exprs, term: &ExprStep) -> u64 {
    let b = if term.op == ExprOp::In { 0 } else { term.b };
    let fields = [term.op as u64, term.data_type as u64, u64::from(term.a), u64::from(b)];
    let fields = fields.into_iter().chain([u64::from(term.c), term.int_value.cast_unsigned()]);
    let fields = fields.chain([term.double_value.to_bits()]);
    let values = listed(exprs, term).iter();
    let mut hash = 0_u64;
    for field in fields.chain(values.map(|&value| value.cast_unsigned())) {
        hash = (hash ^ field).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }
    hash
}

fn same(exprs: &Exprs, x: &ExprStep, y: &ExprStep) -> bool {
    let values = listed(exprs, x) == listed(exprs, y);
    let b = x.op == ExprOp::In || x.b == y.b;
    (x.op, x.data_type, x.a, x.c, x.int_value) == (y.op, y.data_type, y.a, y.c, y.int_value)
        && x.double_value.to_bits() == y.double_value.to_bits()
        && b
        && values
}

/// The nodes `node` of `nodes` joins by `op`, or itself: an `OR`'s
/// disjuncts, or an `AND`'s conjuncts.
pub(super) fn parts(nodes: &[ExprStep], op: ExprOp, node: u32, each: &mut dyn FnMut(u32)) {
    let step = at!(nodes, node as usize);
    if step.op == op {
        parts(nodes, op, step.a, each);
        parts(nodes, op, step.b, each);
    } else {
        each(node);
    }
}
