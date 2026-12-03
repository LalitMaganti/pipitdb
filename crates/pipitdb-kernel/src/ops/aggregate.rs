//! Grouping rows, and aggregating each group's.

pub use crate::aggregate::DynAggregate;
use crate::aggregate::{AggregateCall, AggregateOp};
use crate::containers::SmallVec;
use crate::error::Error;
use crate::plan::{ColumnId, DynOp};
use crate::query::{Builder, Column, Relation};

/// Rows being grouped, by keys and into aggregates added one at a time.
pub struct Grouping {
    /// The keys, in turn.
    keys: SmallVec<ColumnId>,
    /// The aggregates, in turn.
    aggregates: SmallVec<AggregateCall>,
}

/// Groups and aggregates rows.
pub trait Aggregate {
    /// Groups `grouping` by `column` too.
    ///
    /// # Errors
    ///
    /// [`Error::WrongType`] if `column` isn't of integers or strings, and
    /// [`Error::OutOfMemory`] if there are more keys than the grouping was
    /// made for.
    fn group_by(&mut self, grouping: &mut Grouping, column: Column) -> Result<(), Error>;

    /// A grouping by up to `keys` keys, which [`Aggregate::group_by`] adds,
    /// into up to `aggregates` aggregates, which [`Aggregate::aggregate`]
    /// adds.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn group(&mut self, keys: usize, aggregates: usize) -> Result<Grouping, Error>;

    /// A column of `grouping`: `function`, bound to `input`'s type, of each
    /// group's values of `input`, of each distinct one if `distinct`, or of
    /// its rows if there's no input.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn aggregate(
        &mut self,
        grouping: &mut Grouping,
        function: impl Into<DynAggregate>,
        input: Option<Column>,
        distinct: bool,
    ) -> Result<Column, Error>;

    /// The rows of `relation`, grouped by `grouping`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn grouped(&mut self, relation: Relation, grouping: Grouping) -> Result<Relation, Error>;
}

impl Aggregate for Builder<'_> {
    fn group_by(&mut self, grouping: &mut Grouping, column: Column) -> Result<(), Error> {
        Ok(grouping.keys.push(column.0)?)
    }

    fn group(&mut self, keys: usize, aggregates: usize) -> Result<Grouping, Error> {
        let keys = SmallVec::fixed(self.env, keys)?;
        Ok(Grouping { keys, aggregates: SmallVec::fixed(self.env, aggregates)? })
    }

    fn aggregate(
        &mut self,
        grouping: &mut Grouping,
        function: impl Into<DynAggregate>,
        input: Option<Column>,
        distinct: bool,
    ) -> Result<Column, Error> {
        let function = function.into();
        let input = input.map(|column| column.0);
        let info = function.info();
        let binding = self.add_column(info.output, info.nullable)?.0;
        let distinct = distinct && !info.ignores_distinct;
        grouping.aggregates.push(AggregateCall { function, input, distinct, binding })?;
        Ok(Column(binding))
    }

    fn grouped(&mut self, relation: Relation, grouping: Grouping) -> Result<Relation, Error> {
        let Grouping { keys, aggregates } = grouping;
        let aggregate = AggregateOp { keys, aggregates, from_summary: None };
        self.add(DynOp::new(self.env, aggregate)?, [relation])
    }
}
