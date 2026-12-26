//! The core operations, each an extension of the
//! [builder](crate::query::Builder) as an operation outside the kernel is,
//! built on its `add`: scanning, filtering, joining, computing, aggregating,
//! sorting and limiting rows.
//!
//! A builder made by [`Builder::new`](crate::query::Builder::new) checks
//! each operation as it's added: one that reads a column the rows it reads
//! don't have fails with [`Error::NotInScope`].

/// The built-in aggregate functions, each bound to the type it reads.
pub mod aggregates {
    pub use crate::aggregate_builtin::{Avg, Count, Max, Min, Sum};
}
/// The built-in window functions.
pub mod windows {
    pub use crate::window_builtin::{DenseRank, Lag, Lead, Rank, RowNumber, WindowAggregate};
}

pub(crate) use crate::cte::SpoolSink;
pub use crate::cte::{Cte, CteId, ReadCteOp};
pub use aggregate::{Aggregate, DynAggregate, Grouping};
pub use compute::{Compute, Extension};
pub use filter::Filter;
pub use join::{Join, JoinKind, Joining};
pub use limit::Limit;
pub use scan::Scan;
pub use sort::{Nulls, Order, Sort, Sorting};
pub use union::Union;
pub use window::{DynWindowFunction, Window, Windowing};

use crate::column::DataType;
use crate::error::{Error, TypeError};
use crate::expression::ExprOp;
use crate::query::{Builder, Expr, Relation};
use crate::scalar::CountSpec;

/// Checks a condition of type `data_type` is a number, true where it isn't
/// 0, as a comparison is.
pub(crate) fn check_condition(data_type: DataType) -> Result<(), Error> {
    match data_type {
        DataType::Int64 | DataType::Float64 => Ok(()),
        DataType::String => Err(Error::WrongType(TypeError::Condition)),
    }
}

/// Binds a column-free `Int64` count or offset expression (such as `LIMIT`,
/// `OFFSET`, or a `LAG`/`LEAD` offset) into a [`CountSpec`].
#[inline(never)]
pub(crate) fn count_spec(
    builder: &mut Builder<'_>,
    mut relation: Relation,
    expr: &Expr,
) -> Result<(Relation, CountSpec), Error> {
    if expr.data_type() != DataType::Int64 {
        return Err(Error::WrongType(TypeError::Integers));
    }
    let spec = match builder.plan.exprs.nodes(expr.plan_expr()) {
        [step] if step.op == ExprOp::Constant && step.int_value >= 0 => {
            CountSpec::Literal(step.int_value.cast_unsigned())
        }
        [step] if step.op == ExprOp::Bound => {
            if step.b == 0 {
                CountSpec::Param(step.a)
            } else {
                CountSpec::Scalar(step.a)
            }
        }
        _ => {
            let (rel, scalar) = builder.bind_expr(relation, expr)?;
            relation = rel;
            CountSpec::Scalar(scalar.index)
        }
    };
    Ok((relation, spec))
}

/// Grouping rows, and aggregating each group's.
mod aggregate {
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
}

/// Computing columns from each row.
mod compute {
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
        fn extended(&mut self, relation: Relation, extension: Extension)
        -> Result<Relation, Error>;
    }

    impl Compute for Builder<'_> {
        fn extend(&mut self, len: usize) -> Result<Extension, Error> {
            Ok(Extension { items: SmallVec::fixed(self.env, len)? })
        }

        fn compute(&mut self, extension: &mut Extension, expr: Expr) -> Result<Column, Error> {
            let (data_type, expr) = (expr.data_type, expr.plan_expr());
            let (columns, nodes) = (&self.plan.columns, self.plan.exprs.nodes(expr));
            let nullable =
                expr_can_be_null(nodes, &|column| at!(columns, column as usize).nullable);
            let column = self.add_column(data_type, nullable)?;
            extension.items.push(ComputeItem { output: column.0, expr })?;
            Ok(column)
        }

        fn extended(
            &mut self,
            relation: Relation,
            extension: Extension,
        ) -> Result<Relation, Error> {
            let Extension { items } = extension;
            if items.is_empty() {
                return Ok(relation);
            }
            self.add(DynOp::new(self.env, ComputeOp { items })?, [relation])
        }
    }
}

/// Keeping the rows a condition is true for.
mod filter {
    use crate::error::Error;
    use crate::ops::check_condition;
    use crate::plan::{DynOp, FilterOp};
    use crate::query::{Builder, Expr, Relation};

    /// Filters rows.
    pub trait Filter {
        /// The rows of `relation` that `condition`, an integer, is true for: not
        /// null or 0.
        ///
        /// # Errors
        ///
        /// [`Error::WrongType`] if `condition` isn't an integer, and
        /// [`Error::OutOfMemory`] if `env` has too little left.
        fn filter(&mut self, relation: Relation, condition: Expr) -> Result<Relation, Error>;
    }

    impl Filter for Builder<'_> {
        fn filter(&mut self, relation: Relation, condition: Expr) -> Result<Relation, Error> {
            check_condition(condition.data_type)?;
            let filter = FilterOp::new(self.env, &self.plan.exprs, condition.plan_expr())?;
            self.add(DynOp::new(self.env, filter)?, [relation])
        }
    }
}

/// Joining two relations' rows.
mod join {
    use crate::column::DataType;
    use crate::containers::{Bitmap, SmallVec};
    use crate::error::Error;
    pub use crate::join::JoinKind;
    use crate::join::JoinOp;
    use crate::ops::check_condition;
    use crate::plan::{ColumnId, DynOp, conjuncts_of};
    use crate::query::{Builder, Column, Expr, Relation};

    /// Two relations being joined, until their condition is built.
    pub struct Joining {
        /// How rows are paired.
        kind: JoinKind,
        /// The probe side, then the build side.
        inputs: [Relation; 2],
        /// Each side's columns.
        columns: [SmallVec<ColumnId>; 2],
        /// For a mark join, the column it makes.
        mark: Option<Column>,
    }

    impl Joining {
        /// For a mark join, the column it makes: whether a build row matched.
        pub fn mark(&self) -> Option<Column> {
            self.mark
        }
    }

    /// Joins relations.
    pub trait Join {
        /// A join of `probe` and `build`, as `kind` says, whose columns are
        /// `probe_columns` of `probe`, then `build_columns` of `build`, which a
        /// left join makes nullable. [`Join::joined`] gives it its condition.
        ///
        /// # Errors
        ///
        /// [`Error::OutOfMemory`] if `env` has too little left.
        fn join(
            &mut self,
            kind: JoinKind,
            probe: (Relation, impl ExactSizeIterator<Item = Column>),
            build: (Relation, impl ExactSizeIterator<Item = Column>),
        ) -> Result<Joining, Error>;

        /// Each pair of `joining`'s rows that `condition` is true for, or every
        /// pair without one.
        ///
        /// # Errors
        ///
        /// [`Error::WrongType`] if `condition` isn't an integer, and
        /// [`Error::OutOfMemory`] if `env` has too little left.
        fn joined(&mut self, joining: Joining, condition: Option<Expr>) -> Result<Relation, Error>;
    }

    impl Join for Builder<'_> {
        fn join(
            &mut self,
            kind: JoinKind,
            (probe, probe_columns): (Relation, impl ExactSizeIterator<Item = Column>),
            (build, build_columns): (Relation, impl ExactSizeIterator<Item = Column>),
        ) -> Result<Joining, Error> {
            let env = self.env;
            let probe_columns = SmallVec::fixed_from(env, probe_columns.map(|column| column.0))?;
            let build_columns = SmallVec::fixed_from(env, build_columns.map(|column| column.0))?;
            if kind == JoinKind::Left {
                for &column in build_columns.iter() {
                    at_mut!(self.plan.columns, column as usize).nullable = true;
                }
            }
            let mut columns = [probe_columns, build_columns];
            // Ids are places in the plan's columns, and no column is both sides'.
            let mut seen = Bitmap::new(env, self.plan.columns.len())?;
            for columns in &mut columns {
                distinct(&mut seen, columns);
            }
            let mark = if kind == JoinKind::Mark {
                Some(self.add_column(DataType::Int64, true)?)
            } else {
                None
            };
            Ok(Joining { kind, inputs: [probe, build], columns, mark })
        }

        fn joined(&mut self, joining: Joining, condition: Option<Expr>) -> Result<Relation, Error> {
            let env = self.env;
            let Joining { kind, inputs, columns, mark } = joining;
            let conjuncts = match condition {
                Some(condition) => {
                    check_condition(condition.data_type)?;
                    conjuncts_of(env, &self.plan.exprs, condition.plan_expr())?
                }
                None => SmallVec::fixed(env, 0)?,
            };
            let op = JoinOp::new(env, kind, conjuncts, columns)?.with_mark(mark.map(|mark| mark.0));
            self.add(DynOp::new(env, op)?, inputs)
        }
    }

    /// Keeps the first of each column in `columns` not in `seen`, adding them:
    /// a column of two names, as an alias makes, is joined once.
    fn distinct(seen: &mut Bitmap, columns: &mut SmallVec<ColumnId>) {
        let mut kept = 0;
        for i in 0..columns.len() {
            let column = *at!(columns, i);
            if !seen.get(column as usize) {
                seen.set(column as usize);
                *at_mut!(columns, kept) = column;
                kept += 1;
            }
        }
        columns.truncate(kept);
    }
}

/// Keeping some of the rows.
mod limit {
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
}

/// Scanning a table's rows.
mod scan {
    use crate::column::Forms;
    use crate::containers::SmallVec;
    use crate::error::Error;
    use crate::plan::{ColumnId, DynOp, ScanColumn, ScanOp};
    use crate::query::{Builder, Columns, Relation};
    use crate::scannable::DynScannable;

    /// Scans tables.
    pub trait Scan<'e> {
        /// The rows of `table`, of each of its columns, in order.
        ///
        /// # Errors
        ///
        /// [`Error::OutOfMemory`] if the query would have more columns than a
        /// plan can.
        fn scan(&mut self, table: &'e DynScannable<'e>) -> Result<(Relation, Columns), Error>;
    }

    impl<'e> Scan<'e> for Builder<'e> {
        fn scan(&mut self, table: &'e DynScannable<'e>) -> Result<(Relation, Columns), Error> {
            let count = table.column_count();
            let mut reads = SmallVec::fixed(self.env, count as usize)?;
            #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
            let first = self.plan.columns.len() as ColumnId;
            for column in 0..count {
                let data_type = table.column_type(column);
                let binding = self.add_column(data_type, table.column_nullable(column))?.0;
                reads.push(ScanColumn { column, binding, forms: Forms::FLAT })?;
            }
            let node = self.add(DynOp::new(self.env, ScanOp::new(table, reads))?, [])?;
            Ok((node, Columns { first, count }))
        }
    }
}

/// Sorting rows.
mod sort {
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
        pub fn by_nulls(
            &mut self,
            column: Column,
            order: Order,
            nulls: Nulls,
        ) -> Result<(), Error> {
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
}

/// Combining relations vertically.
mod union {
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
}

/// Window functions over partitioned, ordered rows.
mod window {
    use crate::containers::SmallVec;
    use crate::error::Error;
    use crate::ops::{Nulls, Order, count_spec};
    use crate::plan::{DynOp, SortKey};
    use crate::query::{Builder, Column, Expr, Relation};
    pub use crate::window::DynWindowFunction;
    use crate::window::WindowOp;

    /// A window specification (`PARTITION BY`, `ORDER BY`, and function inputs),
    /// built before [`Window::windowed`].
    pub struct Windowing {
        keys: SmallVec<SortKey>,
        partition_count: u16,
        function: DynWindowFunction,
        inputs: [Option<Column>; 2],
        offset: Option<Expr>,
    }

    impl Windowing {
        /// Partitions by `column`. Must be called before any [`Windowing::order_by`].
        pub fn partition_by(&mut self, column: Column) -> Result<(), Error> {
            check!(self.keys.len() == self.partition_count as usize);
            self.keys.push(SortKey { column: column.0, descending: false, nulls_first: true })?;
            self.partition_count += 1;
            Ok(())
        }

        /// Orders each partition by `column`, in `order` with `nulls`.
        pub fn order_by(
            &mut self,
            column: Column,
            order: Order,
            nulls: Nulls,
        ) -> Result<(), Error> {
            let descending = order == Order::Descending;
            let nulls_first = nulls == Nulls::First;
            Ok(self.keys.push(SortKey { column: column.0, descending, nulls_first })?)
        }

        /// Sets the window function's primary input column.
        pub fn input(&mut self, column: Column) {
            self.inputs[0] = Some(column);
        }

        /// Sets the window function's default/fallback column (for `LAG` / `LEAD`).
        pub fn default(&mut self, column: Column) {
            self.inputs[1] = Some(column);
        }

        /// Sets the window function's column-free `Int64` offset expression.
        pub fn offset(&mut self, expr: Expr) {
            self.offset = Some(expr);
        }
    }

    /// Evaluates window functions over a relation.
    pub trait Window {
        /// Begins a window specification for `function` with up to `keys`
        /// partition and order keys.
        fn window(
            &mut self,
            keys: usize,
            function: impl Into<DynWindowFunction>,
        ) -> Result<Windowing, Error>;

        /// Evaluates `windowing` over `relation`, returning the extended relation
        /// and the new output column.
        fn windowed(
            &mut self,
            relation: Relation,
            windowing: Windowing,
        ) -> Result<(Relation, Column), Error>;
    }

    impl Window for Builder<'_> {
        fn window(
            &mut self,
            keys: usize,
            function: impl Into<DynWindowFunction>,
        ) -> Result<Windowing, Error> {
            Ok(Windowing {
                keys: SmallVec::fixed(self.env, keys)?,
                partition_count: 0,
                function: function.into(),
                inputs: [None; 2],
                offset: None,
            })
        }

        #[inline(never)]
        fn windowed(
            &mut self,
            relation: Relation,
            windowing: Windowing,
        ) -> Result<(Relation, Column), Error> {
            let Windowing { keys, partition_count, function, inputs, offset } = windowing;
            let (relation, scalar) = match offset {
                Some(expr) => {
                    let (rel, spec) = count_spec(self, relation, &expr)?;
                    (rel, Some(spec))
                }
                None => (relation, None),
            };
            let info = function.info();
            let output = self.add_column(info.output, info.nullable)?;
            let op = WindowOp {
                keys,
                partition_count,
                function,
                inputs: [inputs[0].map(|c| c.0), inputs[1].map(|c| c.0)],
                scalar,
                output: output.0,
            };
            let relation = self.add(DynOp::new(self.env, op)?, [relation])?;
            Ok((relation, output))
        }
    }
}
