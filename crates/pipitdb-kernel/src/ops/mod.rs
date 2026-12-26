//! The core operations, each an extension of the
//! [builder](crate::query::Builder) as an operation outside the kernel is,
//! built on its `add`: scanning, filtering, joining, computing, aggregating,
//! sorting and limiting rows.
//!
//! A builder made by [`Builder::new`](crate::query::Builder::new) checks
//! each operation as it's added: one that reads a column the rows it reads
//! don't have fails with [`Error::NotInScope`].

mod aggregate;
/// The built-in aggregate functions, each bound to the type it reads.
pub mod aggregates {
    pub use crate::aggregate_builtin::{Avg, Count, Max, Min, Sum};
}
/// The built-in window functions.
pub mod windows {
    pub use crate::window_builtin::{DenseRank, Lag, Lead, Rank, RowNumber, WindowAggregate};
}
mod compute;
mod cte;
mod filter;
mod join;
mod limit;
mod scan;
mod sort;
mod union;
mod window;

pub use aggregate::{Aggregate, DynAggregate, Grouping};
pub use compute::{Compute, Extension};
pub(crate) use cte::SpoolSink;
pub use cte::{Cte, CteId, ReadCteOp};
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
