//! Keeping some of the rows.

use crate::column::DataType;
use crate::error::{Error, TypeError};
use crate::expression::ExprOp;
use crate::limit::{LimitOp, LimitSpec};
use crate::ops::Compute;
use crate::plan::DynOp;
use crate::query::{Builder, Expr, Relation};

/// Limits rows.
pub trait Limit {
    /// The first `count` rows of `relation`, after skipping `offset` (default 0).
    /// Both must be `Int64` expressions.
    ///
    /// # Errors
    ///
    /// [`Error::WrongType`] if `count` or `offset` is not `Int64`,
    /// [`Error::NotInScope`] if either references a column not in `relation`,
    /// or [`Error::OutOfMemory`] if `env` has too little left.
    fn limit(
        &mut self,
        relation: Relation,
        count: Expr,
        offset: Option<Expr>,
    ) -> Result<Relation, Error>;
}

/// If `expr` is a single non-negative `Int64` constant node, returns its value.
fn literal_u64(builder: &Builder<'_>, expr: &Expr) -> Option<u64> {
    let nodes = builder.plan.exprs.nodes(expr.plan_expr());
    if nodes.len() == 1 && nodes[0].op == ExprOp::Constant {
        u64::try_from(nodes[0].int_value).ok()
    } else {
        None
    }
}

impl Limit for Builder<'_> {
    fn limit(
        &mut self,
        relation: Relation,
        count: Expr,
        offset: Option<Expr>,
    ) -> Result<Relation, Error> {
        let mut ext = self.extend(2)?;
        let mut specs = [LimitSpec::Literal(0); 2];
        for (slot, expr) in specs.iter_mut().zip([Some(count), offset]) {
            let Some(expr) = expr else { continue };
            if expr.data_type() != DataType::Int64 {
                return Err(Error::WrongType(TypeError::Integers));
            }
            *slot = match literal_u64(self, &expr) {
                Some(n) => LimitSpec::Literal(n),
                None => LimitSpec::Column(self.compute(&mut ext, expr)?.0),
            };
        }
        let relation = self.extended(relation, ext)?;
        self.add(DynOp::new(self.env, LimitOp { count: specs[0], offset: specs[1] })?, [relation])
    }
}
