//! Keeping some of the rows.

use crate::column::DataType;
use crate::error::{Error, TypeError};
use crate::limit::{LimitBound as PlanBound, LimitOp};
use crate::plan::DynOp;
use crate::query::{Builder, Column, Relation};

/// A row count or offset for [`Limit::limit_by`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LimitBound {
    /// A known non-negative count.
    Constant(u64),
    /// An `Int64` column of the input holding the bound.
    Column(Column),
}

impl LimitBound {
    fn plan(self) -> PlanBound {
        match self {
            LimitBound::Constant(n) => PlanBound::Constant(n),
            LimitBound::Column(column) => PlanBound::Column(column.0),
        }
    }
}

/// Limits rows.
pub trait Limit {
    /// The first `count` rows of `relation`, after skipping `offset`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn limit(&mut self, relation: Relation, count: u64, offset: u64) -> Result<Relation, Error>;

    /// The first `count` rows of `relation`, after skipping `offset`, where
    /// either bound may come from an `Int64` column of `relation`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left, or
    /// [`Error::NotInScope`] if a bound column isn't in `relation`.
    fn limit_by(
        &mut self,
        relation: Relation,
        count: LimitBound,
        offset: LimitBound,
    ) -> Result<Relation, Error>;
}

impl Limit for Builder<'_> {
    fn limit(&mut self, relation: Relation, count: u64, offset: u64) -> Result<Relation, Error> {
        self.limit_by(relation, LimitBound::Constant(count), LimitBound::Constant(offset))
    }

    fn limit_by(
        &mut self,
        relation: Relation,
        count: LimitBound,
        offset: LimitBound,
    ) -> Result<Relation, Error> {
        for bound in [count, offset] {
            if let LimitBound::Column(column) = bound {
                match self.plan.columns.get(column.0 as usize) {
                    Some(schema) if schema.data_type == DataType::Int64 => {}
                    Some(_) => return Err(Error::WrongType(TypeError::Integers)),
                    None => return Err(Error::NotInScope),
                }
            }
        }
        let op = LimitOp { count: count.plan(), offset: offset.plan() };
        self.add(DynOp::new(self.env, op)?, [relation])
    }
}
