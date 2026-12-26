//! Compiles `Tag::Select` AST nodes into `pipit_kernel` logical plans.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::ops::{Aggregate, Compute, Extension, Filter, Join, JoinKind};
use pipit_kernel::query::{Column, SMALL_VEC_MAX};
use pipit_syntax::aggregate::{
    GroupKey, collect_post_agg, compute_group_key, count_aggregates, has_aggregate,
};
use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::compile::{Compiler, Named, SetOp};
use pipit_syntax::error::{Error, ErrorCode, Unsupported};
use pipit_syntax::expression::compile_expr;
use pipit_syntax::keywords::same_word;
use pipit_syntax::window::compile_windows;

use crate::parse::{SqlJoinKind, SqlSetOp};

/// Compiles a SQL query `Tag::List` node into `compiler`.
pub(crate) fn compile_sql(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    match node.child_count() {
        2 => {
            let (body, trailing) = (compiler.child(node, 0), compiler.child(node, 1));
            if body.tag() == Tag::List && body.child_count() == 6 {
                return compile_select_block(compiler, body, trailing);
            }
            if body.tag() == Tag::Query {
                let relation = compiler.compile_subquery(body)?;
                compiler.scope = relation.columns;
                compiler.set_rows(relation.rows);
            } else {
                compile_set_op(compiler, body)?;
            }
            compile_trailing(compiler, trailing)
        }
        6 => compile_select_block(compiler, node, Node::empty()),
        3 => compile_set_op(compiler, node),
        _ => failed!(),
    }
}

/// Compiles a single `SELECT ... FROM ... [WHERE ...] [GROUP BY ...] [HAVING ...]`
/// block, together with optional trailing `[order_by, limit, offset]`.
fn compile_select_block(
    compiler: &mut Compiler<'_, '_>,
    select: Node,
    trailing: Node,
) -> Result<(), Error> {
    let select_list = compiler.child(select, 1);
    let from = compiler.child(select, 2);
    let where_expr = compiler.child(select, 3);
    let group_by = compiler.child(select, 4);
    let having = compiler.child(select, 5);
    compile_from(compiler, from, select)?;
    if !where_expr.is_empty() {
        let condition = compile_expr(compiler, where_expr)?;
        let rows = compiler.rows();
        let rows =
            compiler.builder.filter(rows, condition).map_err(|e| compiler.at(e, where_expr))?;
        compiler.set_rows(rows);
    }
    let grouped = group_by.child_count() > 0
        || !having.is_empty()
        || has_aggregate(compiler, select_list)
        || (!trailing.is_empty() && has_aggregate(compiler, compiler.child(trailing, 0)));
    if grouped {
        compile_grouped(compiler, select, trailing)
    } else {
        compile_plain(compiler, select, trailing)
    }
}

/// Compiles `FROM` and all its comma/explicit joins.
fn compile_from(compiler: &mut Compiler<'_, '_>, from: Node, select: Node) -> Result<(), Error> {
    if from.child_count() == 0 {
        return Err(Error::new(ErrorCode::ExpectedSource, compiler.span(select)));
    }
    let (source, alias) = source_of(compiler, compiler.child(from, 0));
    let relation = compiler.compile_relation(source)?;
    if let Some(alias) = alias {
        compiler.add_alias(alias, relation.columns, relation.table)?;
    }
    compiler.scope = relation.columns;
    compiler.set_rows(relation.rows);
    for i in 1..from.child_count() {
        compile_join(compiler, compiler.child(from, i))?;
    }
    Ok(())
}

/// Compiles one join item `[kind_marker, source, on, using]`.
fn compile_join(compiler: &mut Compiler<'_, '_>, item: Node) -> Result<(), Error> {
    let kind = match compiler.child(item, 0).span().start {
        0 => SqlJoinKind::Inner,
        1 => SqlJoinKind::Left,
        2 => SqlJoinKind::Right,
        _ => failed!(),
    };
    let (table, alias) = source_of(compiler, compiler.child(item, 1));
    let on = compiler.child(item, 2);
    let using = compiler.child(item, 3);
    let build = compiler.compile_relation(table)?;
    if let Some(alias) = alias {
        compiler.add_alias(alias, build.columns, build.table)?;
    }
    let joining = match kind {
        SqlJoinKind::Inner => compiler.join_rows(JoinKind::Inner, build.rows, build.columns)?,
        SqlJoinKind::Left => compiler.join_rows(JoinKind::Left, build.rows, build.columns)?,
        SqlJoinKind::Right => {
            let so_far = compiler.rows();
            let carried = compiler.builder.columns(&so_far)?;
            let probe = (build.rows, build.columns.iter().map(|n| n.column));
            compiler.builder.join(JoinKind::Left, probe, (so_far, carried.iter().copied()))?
        }
    };
    let (condition, node) = if using.child_count() > 0 {
        (Some(compiler.compile_using(build.columns, using, kind == SqlJoinKind::Right)?), using)
    } else if !on.is_empty() {
        compiler.scope.extend_from_slice(build.columns)?;
        (Some(compile_expr(compiler, on)?), on)
    } else {
        compiler.scope.extend_from_slice(build.columns)?;
        (None, table)
    };
    let joined = compiler.builder.joined(joining, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(joined);
    Ok(())
}

/// Compiles a non-aggregated `SELECT [DISTINCT] ... [ORDER BY ...] [LIMIT ...]`.
fn compile_plain(
    compiler: &mut Compiler<'_, '_>,
    select: Node,
    trailing: Node,
) -> Result<(), Error> {
    let distinct = !compiler.child(select, 0).is_empty();
    let select_list = compiler.child(select, 1);
    let order_by = if trailing.is_empty() { Node::empty() } else { compiler.child(trailing, 0) };
    compile_windows(compiler, &[select_list, order_by])?;
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    let mut extension = compiler.builder.extend(select_list.child_count() as usize)?;
    for i in 0..select_list.child_count() {
        project_item(compiler, compiler.child(select_list, i), scope, &mut extension)?;
    }
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, extension)?;
    compiler.set_rows(rows);
    if distinct {
        compiler.substitutions.retain(|_| false);
        compiler.apply_distinct(scope)?;
        compiler.scope = scope;
        compiler.clear_aliases();
        return compile_trailing(compiler, trailing);
    }
    if trailing.is_empty() {
        compiler.substitutions.retain(|_| false);
        compiler.scope = scope;
        compiler.clear_aliases();
    } else {
        if order_by.child_count() > 0 {
            compiler.apply_order_by(order_by, Some(scope))?;
        }
        compiler.substitutions.retain(|_| false);
        compiler.scope = scope;
        compiler.clear_aliases();
        compile_limit_from_trailing(compiler, trailing)?;
    }
    Ok(())
}

/// Compiles an aggregated `SELECT [DISTINCT] ... [GROUP BY ...] [HAVING ...] [ORDER BY ...] [LIMIT ...]`.
fn compile_grouped(
    compiler: &mut Compiler<'_, '_>,
    select: Node,
    trailing: Node,
) -> Result<(), Error> {
    let distinct = !compiler.child(select, 0).is_empty();
    let select_list = compiler.child(select, 1);
    let group_by = compiler.child(select, 4);
    let having = compiler.child(select, 5);
    let order_by = if trailing.is_empty() { Node::empty() } else { compiler.child(trailing, 0) };

    let key_count = group_by.child_count() as usize;
    let agg_count = count_aggregates(compiler, select_list)
        + if having.is_empty() { 0 } else { count_aggregates(compiler, having) }
        + if order_by.is_empty() { 0 } else { count_aggregates(compiler, order_by) };
    let mut grouping = compiler.builder.group(key_count, agg_count)?;
    let mut pre_ext = compiler.builder.extend(key_count + agg_count)?;
    let group_keys = SmallVec::<GroupKey>::new_in(compiler.scoped(), SMALL_VEC_MAX)?;

    for i in 0..group_by.child_count() {
        let key_node = resolve_group_key(compiler, compiler.child(group_by, i), select_list)?;
        let (input_col, col) = compute_group_key(compiler, key_node, &mut pre_ext)?;
        compiler.builder.group_by(&mut grouping, col).map_err(|e| compiler.at(e, key_node))?;
        group_keys.push(GroupKey { node: key_node, input_column: input_col, column: col })?;
    }

    let subs = SmallVec::<(Node, Column)>::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    collect_post_agg(compiler, select_list, group_keys, &mut pre_ext, &mut grouping, subs)?;
    if !having.is_empty() {
        collect_post_agg(compiler, having, group_keys, &mut pre_ext, &mut grouping, subs)?;
    }
    if !order_by.is_empty() {
        collect_post_agg(compiler, order_by, group_keys, &mut pre_ext, &mut grouping, subs)?;
    }

    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, pre_ext)?;
    let rows = compiler.builder.grouped(rows, grouping)?;
    compiler.set_rows(rows);
    compiler.scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    compiler.clear_aliases();

    compiler.substitutions = subs;
    if !having.is_empty() {
        let cond = compile_expr(compiler, having)?;
        let rows = compiler.rows();
        let rows = compiler.builder.filter(rows, cond).map_err(|e| compiler.at(e, having))?;
        compiler.set_rows(rows);
    }
    compile_windows(compiler, &[select_list, order_by])?;
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    let mut post_ext = compiler.builder.extend(select_list.child_count() as usize)?;
    for i in 0..select_list.child_count() {
        project_grouped_item(compiler, compiler.child(select_list, i), scope, &mut post_ext)?;
    }
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, post_ext)?;
    compiler.set_rows(rows);
    if distinct {
        compiler.apply_distinct(scope)?;
    }
    compiler.scope = scope;
    if !order_by.is_empty() && order_by.child_count() > 0 {
        compiler.apply_order_by(order_by, None)?;
    }
    compiler.substitutions.retain(|_| false);
    if !trailing.is_empty() {
        compile_limit_from_trailing(compiler, trailing)?;
    }
    Ok(())
}

/// Resolves a `GROUP BY` item: 1-based ordinal into `select_list`, `SELECT`
/// alias fallback when not in `FROM` scope, or the expression itself.
fn resolve_group_key(
    compiler: &Compiler<'_, '_>,
    key: Node,
    select_list: Node,
) -> Result<Node, Error> {
    if key.tag() == Tag::Integer {
        let pos = compiler.integer(key)?;
        let Some(idx) = pos.checked_sub(1).and_then(|i| u32::try_from(i).ok()) else {
            return Err(Error::new(ErrorCode::UnknownColumn, compiler.span(key)));
        };
        if idx >= select_list.child_count() {
            return Err(Error::new(ErrorCode::UnknownColumn, compiler.span(key)));
        }
        let (expr, _) = unalias(compiler, compiler.child(select_list, idx));
        if expr.tag() == Tag::Star
            || (expr.tag() == Tag::Qualified && compiler.child(expr, 1).tag() == Tag::Star)
        {
            return Err(Error::new(ErrorCode::UnknownColumn, compiler.span(key)));
        }
        return Ok(expr);
    }
    if key.tag() == Tag::Name && compiler.find_column(key).is_err() {
        let wanted = compiler.bytes(key.span());
        for i in 0..select_list.child_count() {
            let item = compiler.child(select_list, i);
            if item.tag() == Tag::Named {
                let alias = compiler.child(item, 1);
                if same_word(compiler.bytes(alias.span()), wanted) {
                    return Ok(compiler.child(item, 0));
                }
            }
        }
    }
    Ok(key)
}

/// Projects one `SELECT` item in a non-aggregated query (`*`, `t.*`, or expr).
fn project_item(
    compiler: &mut Compiler<'_, '_>,
    item: Node,
    scope: &mut SmallVec<Named>,
    extension: &mut Extension,
) -> Result<(), Error> {
    if item.tag() == Tag::Star {
        scope.extend_from_slice(compiler.scope)?;
        return Ok(());
    }
    if item.tag() == Tag::Qualified && compiler.child(item, 1).tag() == Tag::Star {
        let cols = compiler.alias_columns(compiler.child(item, 0), compiler.name_span(item))?;
        scope.extend_from_slice(cols)?;
        return Ok(());
    }
    let (value, alias) = unalias(compiler, item);
    let name = alias.map(|a| compiler.add_name(a.span())).transpose()?;
    if matches!(value.tag(), Tag::Name | Tag::Qualified) {
        let column = compiler.find_column(value)?;
        scope.push(Named { name: name.unwrap_or(column.name), column: column.column })?;
        return Ok(());
    }
    let Some(name) = name else {
        return Err(Error::new(ErrorCode::ExpectedName, compiler.span(value)));
    };
    let expr = compile_expr(compiler, value)?;
    let column = compiler.builder.compute(extension, expr)?;
    scope.push(Named { name, column })?;
    Ok(())
}

/// Projects one `SELECT` item in an aggregated query using `compiler.substitutions`.
fn project_grouped_item(
    compiler: &mut Compiler<'_, '_>,
    item: Node,
    scope: &mut SmallVec<Named>,
    extension: &mut Extension,
) -> Result<(), Error> {
    if item.tag() == Tag::Star
        || (item.tag() == Tag::Qualified && compiler.child(item, 1).tag() == Tag::Star)
    {
        return Err(Error::unsupported(Unsupported::SelectExpression, compiler.span(item)));
    }
    let (value, alias) = unalias(compiler, item);
    let name = match alias {
        Some(a) => compiler.add_name(a.span())?,
        None if value.tag() == Tag::Name => compiler.add_name(value.span())?,
        None if value.tag() == Tag::Qualified => {
            compiler.add_name(compiler.child(value, 1).span())?
        }
        None => return Err(Error::new(ErrorCode::ExpectedName, compiler.span(value))),
    };
    let column = if let Some(column) = compiler.substitute(value) {
        column
    } else {
        let expr = compile_expr(compiler, value)?;
        compiler.builder.compute(extension, expr)?
    };
    scope.push(Named { name, column })?;
    Ok(())
}

/// Compiles trailing `[order_by, limit, offset]` against the current `scope`.
fn compile_trailing(compiler: &mut Compiler<'_, '_>, trailing: Node) -> Result<(), Error> {
    if trailing.is_empty() {
        return Ok(());
    }
    let order_by = compiler.child(trailing, 0);
    if order_by.child_count() > 0 {
        compiler.apply_order_by(order_by, None)?;
    }
    compile_limit_from_trailing(compiler, trailing)
}

/// Compiles `LIMIT` and optional `OFFSET` from `trailing`.
fn compile_limit_from_trailing(
    compiler: &mut Compiler<'_, '_>,
    trailing: Node,
) -> Result<(), Error> {
    let limit_node = compiler.child(trailing, 1);
    if limit_node.is_empty() {
        return Ok(());
    }
    let offset_node = compiler.child(trailing, 2);
    let offset = (!offset_node.is_empty()).then_some(offset_node);
    compiler.apply_limit(limit_node, offset)
}

/// Compiles a set operation (`UNION [ALL|DISTINCT]`, `INTERSECT`, `EXCEPT`).
fn compile_set_op(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    let op = match compiler.child(node, 0).span().start {
        0 => SqlSetOp::UnionAll,
        1 => SqlSetOp::UnionDistinct,
        2 => SqlSetOp::Intersect,
        3 => SqlSetOp::Except,
        _ => failed!(),
    };
    let left_node = compiler.child(node, 1);
    let right_node = compiler.child(node, 2);
    compile_branch(compiler, left_node)?;
    let right = compile_right_branch(compiler, right_node)?;
    let kind = match op {
        SqlSetOp::UnionAll | SqlSetOp::UnionDistinct => SetOp::UnionAll,
        SqlSetOp::Intersect => SetOp::Intersect,
        SqlSetOp::Except => SetOp::Except,
    };
    compiler.apply_set_op(right, kind, right_node)?;
    if op == SqlSetOp::UnionDistinct {
        compiler.apply_distinct_scope()?;
    }
    Ok(())
}

/// Compiles the left branch of a set operation into `compiler`.
fn compile_branch(compiler: &mut Compiler<'_, '_>, branch: Node) -> Result<(), Error> {
    if branch.tag() == Tag::Query {
        let scanned = compiler.compile_subquery(branch)?;
        compiler.scope = scanned.columns;
        compiler.set_rows(scanned.rows);
        return Ok(());
    }
    compile_sql(compiler, branch)
}

/// Compiles the right branch of a set operation in an isolated scope.
fn compile_right_branch<'q, 'c>(
    compiler: &mut Compiler<'q, 'c>,
    branch: Node,
) -> Result<pipit_syntax::compile::Scanned<'q, 'c>, Error> {
    if branch.tag() == Tag::Query {
        return compiler.compile_subquery(branch);
    }
    let rows = compiler.rows();
    let fresh = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    let scope = core::mem::replace(&mut compiler.scope, fresh);
    let result = compile_sql(compiler, branch);
    let right_scope = core::mem::replace(&mut compiler.scope, scope);
    let right_rows = if result.is_ok() { Some(compiler.rows()) } else { None };
    compiler.set_rows(rows);
    result?;
    let Some(right_rows) = right_rows else { failed!() };
    Ok(pipit_syntax::compile::Scanned { rows: right_rows, columns: right_scope, table: None })
}

/// The source and its alias (`Some(name)` for a bare table name or `AS alias`).
fn source_of(compiler: &Compiler<'_, '_>, node: Node) -> (Node, Option<Node>) {
    match node.tag() {
        Tag::Named => (compiler.child(node, 0), Some(compiler.child(node, 1))),
        Tag::Name => (node, Some(node)),
        _ => (node, None),
    }
}

/// Unwraps `Named(expr, alias)` into `(expr, Some(alias))`, or `(node, None)`.
fn unalias(compiler: &Compiler<'_, '_>, node: Node) -> (Node, Option<Node>) {
    if node.tag() == Tag::Named {
        (compiler.child(node, 0), Some(compiler.child(node, 1)))
    } else {
        (node, None)
    }
}
