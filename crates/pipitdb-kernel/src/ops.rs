//! The core operations, each an extension of the
//! [builder](crate::query::Builder) as an operation outside the kernel is,
//! built on its `add`: scanning, filtering, joining, computing, aggregating,
//! sorting and limiting rows.
//!
//! A builder made by [`Builder::new`](crate::query::Builder::new) checks
//! each operation as it's added: one that reads a column the rows it reads
//! don't have fails with [`Error::NotInScope`].

pub use crate::cte::CteId;
pub(crate) use crate::cte::SpoolSink;
pub use aggregate::Grouping;
pub use compute::Extension;
pub use join::{JoinKind, Joining};
pub use sort::{Nulls, Order, Sorting};
pub use window::Windowing;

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
    use crate::aggregate::{AggregateCall, AggregateOp, DynAggregate};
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

    impl Builder<'_> {
        /// Groups `grouping` by `column` too.
        pub fn group_by(&mut self, grouping: &mut Grouping, column: Column) -> Result<(), Error> {
            Ok(grouping.keys.push(column.0)?)
        }

        /// A grouping by up to `keys` keys into up to `aggregates` aggregates.
        pub fn group(&mut self, keys: usize, aggregates: usize) -> Result<Grouping, Error> {
            let keys = SmallVec::fixed(self.env, keys)?;
            Ok(Grouping { keys, aggregates: SmallVec::fixed(self.env, aggregates)? })
        }

        /// A column of `grouping`: `function` over `input` (or rows if `None`).
        pub fn aggregate(
            &mut self,
            grouping: &mut Grouping,
            function: DynAggregate,
            input: Option<Column>,
            distinct: bool,
        ) -> Result<Column, Error> {
            let input = input.map(|column| column.0);
            let info = function.info();
            let Some(function) = self.plan.add_aggregate(self.env, function)? else {
                return Err(Error::TooLarge);
            };
            let binding = self.add_column(info.output, info.nullable)?.0;
            let distinct = distinct && !info.ignores_distinct;
            grouping.aggregates.push(AggregateCall { function, info, input, distinct, binding })?;
            Ok(Column(binding))
        }

        /// The rows of `relation`, grouped by `grouping`.
        pub fn grouped(
            &mut self,
            relation: Relation,
            grouping: Grouping,
        ) -> Result<Relation, Error> {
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

    impl Builder<'_> {
        /// Up to `len` columns to extend rows by.
        pub fn extend(&mut self, len: usize) -> Result<Extension, Error> {
            Ok(Extension { items: SmallVec::fixed(self.env, len)? })
        }

        /// A column of `extension`, of `expr`, computed for each row.
        #[expect(clippy::needless_pass_by_value, reason = "consumes the expression handle")]
        pub fn compute(&mut self, extension: &mut Extension, expr: Expr) -> Result<Column, Error> {
            let (data_type, expr) = (expr.data_type, expr.plan_expr());
            let (columns, nodes) = (&self.plan.columns, self.plan.exprs.nodes(expr));
            let nullable =
                expr_can_be_null(nodes, &|column| at!(columns, column as usize).nullable);
            let column = self.add_column(data_type, nullable)?;
            extension.items.push(ComputeItem { output: column.0, expr })?;
            Ok(column)
        }

        /// The rows of `relation`, with the columns of `extension`.
        pub fn extended(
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

    impl Builder<'_> {
        /// The rows of `relation` that `condition` is true for (not null or 0).
        #[expect(clippy::needless_pass_by_value, reason = "consumes the condition handle")]
        pub fn filter(&mut self, relation: Relation, condition: Expr) -> Result<Relation, Error> {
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

    impl Builder<'_> {
        /// Begins a join of `probe` and `build`, as `kind` says.
        pub fn join(
            &mut self,
            kind: JoinKind,
            (probe, probe_columns): (Relation, impl ExactSizeIterator<Item = Column>),
            (build, build_columns): (Relation, impl ExactSizeIterator<Item = Column>),
        ) -> Result<Joining, Error> {
            let env = self.env;
            let probe_columns = SmallVec::fixed_from(env, probe_columns.map(|column| column.0))?;
            let build_columns = SmallVec::fixed_from(env, build_columns.map(|column| column.0))?;
            let mut columns = [probe_columns, build_columns];
            for (side, cols) in columns.iter().enumerate() {
                if kind == JoinKind::Full || (kind == JoinKind::Left && side == 1) {
                    for &column in cols.iter() {
                        at_mut!(self.plan.columns, column as usize).nullable = true;
                    }
                }
            }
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

        /// Finishes `joining` with optional `condition`.
        pub fn joined(
            &mut self,
            joining: Joining,
            condition: Option<Expr>,
        ) -> Result<Relation, Error> {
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

    impl Builder<'_> {
        /// The first `count` rows of `relation`, after skipping `offset` (default 0).
        #[expect(clippy::needless_pass_by_value, reason = "consumes the count expression handle")]
        pub fn limit(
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
    use crate::column::{DataType, Forms};
    use crate::containers::SmallVec;
    use crate::error::{Error, TypeError};
    use crate::expression::ExprOp;
    use crate::plan::{ColumnId, DynOp, ScanColumn, ScanOp};
    use crate::query::{Builder, Columns, Expr, Relation};
    use crate::scannable::DynScannable;
    use crate::values::{ValuesColumn, ValuesOp};

    impl<'e> Builder<'e> {
        /// An inline `VALUES` source: `row_count` rows of `col_count`
        /// column-free expressions (`cells` in row-major order), widening
        /// mixed `Int64`/`Float64` columns to `Float64`. Use `row_count = 1`,
        /// `col_count = 0` for `SELECT` without `FROM`.
        pub fn values(
            &mut self,
            row_count: usize,
            col_count: usize,
            cells: &[Expr],
        ) -> Result<(Relation, Columns), Error> {
            check!(cells.len() == row_count * col_count);
            #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
            let first = self.plan.columns.len() as ColumnId;
            let mut columns = SmallVec::fixed(self.env, col_count)?;
            for c in 0..col_count {
                let mut data_type = None;
                let mut exprs = SmallVec::fixed(self.env, row_count)?;
                for r in 0..row_count {
                    let cell = at!(cells, r * col_count + c);
                    let nodes = self.plan.exprs.nodes(cell.plan_expr());
                    let is_null = matches!(nodes, [step] if step.op == ExprOp::Null);
                    if !is_null {
                        let cell_type = cell.data_type();
                        data_type = Some(match (data_type, cell_type) {
                            (None, t) => t,
                            (Some(a), b) if a == b => a,
                            (Some(DataType::Int64), DataType::Float64)
                            | (Some(DataType::Float64), DataType::Int64) => DataType::Float64,
                            _ => return Err(Error::WrongType(TypeError::Kinds)),
                        });
                    }
                    exprs.push(cell.plan_expr())?;
                }
                let data_type = data_type.unwrap_or(DataType::Int64);
                let binding = self.add_column(data_type, true)?.0;
                columns.push(ValuesColumn { binding, data_type, exprs })?;
            }
            let node = self.add(DynOp::new(self.env, ValuesOp { row_count, columns })?, [])?;
            #[expect(clippy::cast_possible_truncation, reason = "at most `SMALL_VEC_MAX`")]
            Ok((node, Columns { first, count: col_count as u32 }))
        }

        /// The rows of `table`, of each of its columns, in order.
        pub fn scan(&mut self, table: &'e DynScannable<'e>) -> Result<(Relation, Columns), Error> {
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
    use crate::plan::{DynOp, SortKey};
    use crate::query::{Builder, Column, Relation};
    use crate::sort::OrderByOp;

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

    impl Builder<'_> {
        /// A sort by up to `len` keys.
        pub fn sort(&mut self, len: usize) -> Result<Sorting, Error> {
            Ok(Sorting { keys: SmallVec::fixed(self.env, len)? })
        }

        /// The rows of `relation`, sorted by the keys of `sorting` in turn.
        pub fn sorted(&mut self, relation: Relation, sorting: Sorting) -> Result<Relation, Error> {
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

    impl Builder<'_> {
        /// Appends `right`'s rows after `left`'s rows, pairing columns by position.
        #[inline(never)]
        pub fn union_all(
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
    use crate::window::{DynWindowFunction, WindowOp};

    /// A window specification (`PARTITION BY`, `ORDER BY`, and function inputs),
    /// built before [`Builder::windowed`].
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

    impl Builder<'_> {
        /// Begins a window specification for `function` with up to `keys`
        /// partition and order keys.
        pub fn window(
            &mut self,
            keys: usize,
            function: DynWindowFunction,
        ) -> Result<Windowing, Error> {
            Ok(Windowing {
                keys: SmallVec::fixed(self.env, keys)?,
                partition_count: 0,
                function,
                inputs: [None; 2],
                offset: None,
            })
        }

        /// Evaluates `windowing` over `relation`, returning the extended relation
        /// and the new output column.
        #[inline(never)]
        pub fn windowed(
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
            let Some(function) = self.plan.add_window(self.env, function)? else {
                return Err(Error::TooLarge);
            };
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
