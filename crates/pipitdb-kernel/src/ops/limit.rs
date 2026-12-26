//! Keeping some of the rows.

use crate::error::Error;
use crate::limit::LimitOp;
use crate::ops::count_spec;
use crate::plan::DynOp;
use crate::query::{Builder, Expr, Relation};
use crate::scalar::CountSpec;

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

impl Limit for Builder<'_> {
    fn limit(
        &mut self,
        relation: Relation,
        count: Expr,
        offset: Option<Expr>,
    ) -> Result<Relation, Error> {
        let (relation, count) = count_spec(self, relation, &count)?;
        let (relation, offset) = match offset {
            Some(expr) => count_spec(self, relation, &expr)?,
            None => (relation, CountSpec::Literal(0)),
        };
        self.add(DynOp::new(self.env, LimitOp { count, offset })?, [relation])
    }
}
