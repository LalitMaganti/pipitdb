//! Sorting rows.

use crate::containers::SmallVec;
use crate::error::Error;
use crate::order_by::OrderByOp;
use crate::plan::{DynOp, SortKey};
use crate::query::{Builder, Column, Relation};

/// Keys to sort rows by, added one at a time.
pub struct Sorting {
    /// The keys, in turn.
    pub(crate) keys: SmallVec<SortKey>,
}

impl Sorting {
    /// Sorts by `column`, in `order`, after the keys before. Nulls sort first
    /// ascending and last descending.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if there are more keys than the sorting was
    /// made for.
    pub fn by(&mut self, column: Column, order: Order) -> Result<(), Error> {
        let nulls = if order == Order::Descending { Nulls::Last } else { Nulls::First };
        self.by_nulls(column, order, nulls)
    }

    /// Sorts by `column`, in `order` with `nulls`, after the keys before.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if there are more keys than the sorting was
    /// made for.
    pub fn by_nulls(&mut self, column: Column, order: Order, nulls: Nulls) -> Result<(), Error> {
        let descending = order == Order::Descending;
        let nulls_first = nulls == Nulls::First;
        Ok(self.keys.push(SortKey { column: column.0, descending, nulls_first })?)
    }
}

/// Which way a sort key orders rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    Ascending,
    Descending,
}

/// Where a sort key puts nulls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Nulls {
    First,
    Last,
}

/// Sorts rows.
pub trait Sort {
    /// A sort by up to `len` keys, which [`Sorting::by`] adds.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn sort(&mut self, len: usize) -> Result<Sorting, Error>;

    /// The rows of `relation`, sorted by the keys of `sorting` in turn,
    /// stably.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `env` has too little left.
    fn sorted(&mut self, relation: Relation, sorting: Sorting) -> Result<Relation, Error>;
}

impl Sort for Builder<'_> {
    fn sort(&mut self, len: usize) -> Result<Sorting, Error> {
        Ok(Sorting { keys: SmallVec::fixed(self.env, len)? })
    }

    fn sorted(&mut self, relation: Relation, sorting: Sorting) -> Result<Relation, Error> {
        let Sorting { keys } = sorting;
        self.add(DynOp::new(self.env, OrderByOp { keys, publish: None })?, [relation])
    }
}
