//! Combining relations vertically.

use crate::column::DataType;
use crate::containers::{SMALL_VEC_MAX, SmallVec};
use crate::error::{Error, TypeError};
use crate::plan::DynOp;
use crate::query::{Builder, Column, Relation};
use crate::union::UnionOp;

/// Combines rows from two relations vertically.
pub trait Union {
    /// Appends `right`'s rows after `left`'s rows, pairing `left_columns` with
    /// `right_columns` by position. Mixed `Int64` and `Float64` pairs promote
    /// to `Float64`. Replaces `left_columns` with the combined relation's
    /// output columns.
    ///
    /// # Errors
    ///
    /// [`Error::WrongType`] if the column lists differ in length or have
    /// incompatible types, [`Error::NotInScope`] if a column isn't in its
    /// relation, or [`Error::OutOfMemory`] if `env` has too little left.
    fn union_all(
        &mut self,
        left: Relation,
        left_columns: &mut [Column],
        right: Relation,
        right_columns: &[Column],
    ) -> Result<Relation, Error>;
}

impl Union for Builder<'_> {
    #[inline(never)]
    fn union_all(
        &mut self,
        left: Relation,
        left_columns: &mut [Column],
        right: Relation,
        right_columns: &[Column],
    ) -> Result<Relation, Error> {
        if left_columns.len() != right_columns.len() {
            return Err(Error::WrongType(TypeError::Kinds));
        }
        let mut columns = SmallVec::new(self.env, SMALL_VEC_MAX)?;
        for (l, &r) in left_columns.iter_mut().zip(right_columns) {
            let out_type = match (self.column_type(*l), self.column_type(r)) {
                (a, b) if a == b => a,
                (DataType::Int64, DataType::Float64) | (DataType::Float64, DataType::Int64) => {
                    DataType::Float64
                }
                _ => return Err(Error::WrongType(TypeError::Kinds)),
            };
            let output = self.plan.add_unnamed_column(out_type, true)?;
            columns.push(l.0)?;
            columns.push(r.0)?;
            columns.push(output)?;
            *l = Column(output);
        }
        self.add(DynOp::new(self.env, UnionOp { columns })?, [left, right])
    }
}
