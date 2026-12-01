//! Subqueries used as values: a scalar subquery's value, `EXISTS`'s or
//! `IN`'s truth. Each is compiled where an expression reads it, as a join of
//! the rows so far with its rows that adds a column of its value, before the
//! stage reading it takes the rows. Only uncorrelated subqueries: one names
//! none of the query it's in.

use pipit_kernel::ops::{Join, JoinKind};
use pipit_kernel::query::{Column, Value};

use crate::ast::{Node, Operator, Tag};
use crate::compile::Compiler;
use crate::error::{Error, ErrorCode, Unsupported};

/// Whether `node`, a `Binary`, is `x IN (query)`.
pub fn is_in_subquery(compiler: &Compiler<'_, '_>, node: Node) -> bool {
    node.operator() == Operator::In && compiler.child(node, 1).tag() == Tag::Query
}

/// Adds the value of a subquery, `EXISTS` or `IN` to the rows so far, as a
/// column.
pub type Add = fn(&mut Compiler<'_, '_>, Node) -> Result<Column, Error>;

/// The value of `node`, a subquery, `EXISTS` or `IN`, in an expression
/// `depth` deep: the column `add` joins to the rows so far. The expression
/// being built is set aside meanwhile. Out of line, so as not to add to the
/// stack each level of nesting takes.
#[inline(never)]
pub fn value(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    depth: usize,
    add: Add,
) -> Result<Value, Error> {
    // As in a join's condition, which reads rows already taken.
    if !compiler.has_rows() {
        return Err(Error::unsupported(Unsupported::Subquery, compiler.span(node)));
    }
    let suspended = compiler.builder.suspend();
    let outer = core::mem::replace(&mut compiler.expr_depth, depth);
    let column = add(compiler, node);
    compiler.expr_depth = outer;
    compiler.builder.resume(suspended);
    let column = column.map_err(|error| correlated(compiler, error))?;
    Ok(compiler.builder.column_value(column)?)
}

/// `error`, unless it's of a name the subquery doesn't have but the query
/// it's in, whose scope is back, does: a correlation, which isn't taken
/// yet. Each query a subquery is within checks as the error leaves it.
#[cold]
fn correlated(compiler: &Compiler<'_, '_>, error: Error) -> Error {
    if error.code != ErrorCode::UnknownColumn {
        return error;
    }
    let named = (0..compiler.node_count()).map(|i| compiler.node(i)).any(|name| {
        matches!(name.tag(), Tag::Name | Tag::Qualified)
            && compiler.name_span(name) == error.span
            && compiler.find_column(name).is_ok()
    });
    if named { Error::unsupported(Unsupported::Subquery, error.span) } else { error }
}

/// A scalar subquery: a left join with its rows, which must be one at most,
/// so a row's value is its one column, or null if it made none.
pub fn add_scalar(compiler: &mut Compiler<'_, '_>, query: Node) -> Result<Column, Error> {
    let subquery = compiler.compile_subquery(query)?;
    let &[value] = &*subquery.columns else {
        return Err(Error::unsupported(Unsupported::Subquery, compiler.span(query)));
    };
    let joining = compiler.join_rows(JoinKind::Single, subquery.rows, &subquery.columns)?;
    let joined = compiler.builder.joined(joining, None).map_err(|e| compiler.at(e, query))?;
    compiler.set_rows(joined);
    Ok(value.column)
}

/// `EXISTS (query)`.
pub fn add_exists(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Column, Error> {
    Err(Error::unsupported(Unsupported::Subquery, compiler.span(node)))
}

/// `x IN (query)`.
pub fn add_in(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Column, Error> {
    Err(Error::unsupported(Unsupported::Subquery, compiler.span(node)))
}
