//! Computing columns from each row.

use crate::containers::SmallVec;
use crate::error::Error;
use crate::expression::{ComputeItem, ComputeOp, expr_can_be_null};
use crate::plan::DynOp;
use crate::query::{Builder, Column, Expr, Relation};

/// Rows being extended, by computed columns added one at a time.
pub struct Extension {
    /// The columns, each with what computes it.
    items: SmallVec<ComputeItem>,
}

/// Computes columns.
pub trait Compute {
    /// Up to `len` columns to extend rows by, which [`Compute::compute`]
    /// adds.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn extend(&mut self, len: usize) -> Result<Extension, Error>;

    /// A column of `extension`, of `expr`, computed for each row.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn compute(&mut self, extension: &mut Extension, expr: Expr) -> Result<Column, Error>;

    /// The rows of `relation`, with the columns of `extension`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn extended(&mut self, relation: Relation, extension: Extension) -> Result<Relation, Error>;
}

impl Compute for Builder<'_> {
    fn extend(&mut self, len: usize) -> Result<Extension, Error> {
        Ok(Extension { items: SmallVec::fixed(self.env, len)? })
    }

    fn compute(&mut self, extension: &mut Extension, expr: Expr) -> Result<Column, Error> {
        let (data_type, expr) = (expr.data_type, expr.plan_expr());
        let (columns, nodes) = (&self.plan.columns, self.plan.exprs.nodes(expr));
        let nullable = expr_can_be_null(nodes, &|column| at!(columns, column as usize).nullable);
        let column = self.add_column(data_type, nullable)?;
        extension.items.push(ComputeItem { output: column.0, expr })?;
        Ok(column)
    }

    fn extended(&mut self, relation: Relation, extension: Extension) -> Result<Relation, Error> {
        let Extension { items } = extension;
        if items.is_empty() {
            return Ok(relation);
        }
        self.add(DynOp::new(self.env, ComputeOp { items })?, [relation])
    }
}
