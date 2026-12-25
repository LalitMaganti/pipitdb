//! Keeping some of the rows.

use crate::column::DataType;
use crate::error::{Error, TypeError};
use crate::expression::ExprOp;
use crate::limit::{LimitOp, LimitSpec};
use crate::plan::DynOp;
use crate::query::{Builder, Expr, Relation};

/// Limits rows.
pub trait Limit {
    /// The first `count` rows of `relation`, after skipping `offset` (default 0).
    /// Both must be column-free `Int64` expressions.
    ///
    /// # Errors
    ///
    /// [`Error::WrongType`] if `count` or `offset` is not `Int64`,
    /// [`Error::NotInScope`] if either references a column,
    /// [`Error::TooLarge`] if the query has the most scalar slots, or
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn limit(
        &mut self,
        relation: Relation,
        count: Expr,
        offset: Option<Expr>,
    ) -> Result<Relation, Error>;
}

#[inline(never)]
fn limit_spec(
    builder: &mut Builder<'_>,
    mut relation: Relation,
    expr: &Expr,
) -> Result<(Relation, LimitSpec), Error> {
    if expr.data_type() != DataType::Int64 {
        return Err(Error::WrongType(TypeError::Integers));
    }
    let spec = match builder.plan.exprs.nodes(expr.plan_expr()) {
        [step] if step.op == ExprOp::Constant && step.int_value >= 0 => {
            LimitSpec::Literal(step.int_value.cast_unsigned())
        }
        [step] if step.op == ExprOp::Bound => {
            if step.b == 0 {
                LimitSpec::Param(step.a)
            } else {
                LimitSpec::Scalar(step.a)
            }
        }
        _ => {
            let (rel, scalar) = builder.bind_expr(relation, expr)?;
            relation = rel;
            LimitSpec::Scalar(scalar.index)
        }
    };
    Ok((relation, spec))
}

impl Limit for Builder<'_> {
    fn limit(
        &mut self,
        relation: Relation,
        count: Expr,
        offset: Option<Expr>,
    ) -> Result<Relation, Error> {
        let (relation, count) = limit_spec(self, relation, &count)?;
        let (relation, offset) = match offset {
            Some(expr) => limit_spec(self, relation, &expr)?,
            None => (relation, LimitSpec::Literal(0)),
        };
        self.add(DynOp::new(self.env, LimitOp { count, offset })?, [relation])
    }
}
