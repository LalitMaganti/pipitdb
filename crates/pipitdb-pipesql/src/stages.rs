//! The stages PipeSQL comes with, as rules for a registry. They use the same
//! API as any extension.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::names::Name;
use pipit_kernel::ops::{Aggregate, Compute, Extension, Filter, Join, JoinKind};
use pipit_kernel::query::SMALL_VEC_MAX;

use crate::aggregate::{aggregate, compile_aggregate_call};
use crate::ast::{Node, Tag};
use crate::compile::{Compiler, Named, SetOp};
use crate::error::{Error, ErrorCode, Unsupported};
use crate::expression::compile_expr;
use crate::frontend::{Item, Point, Rule, Shared};
use crate::keywords::same_word;
use pipit_syntax::window::compile_windows;

pub const FROM: Rule = Rule {
    keyword: "from",
    point: Point::Source,
    items: &[Item::List(Shared::Source)],
    compile: compile_from,
};

pub const WHERE: Rule = Rule {
    keyword: "where",
    point: Point::Stage,
    items: &[Item::One(Shared::Expr)],
    compile: compile_where,
};

pub const SELECT: Rule = Rule {
    keyword: "select",
    point: Point::Stage,
    items: &[Item::List(Shared::Aliased)],
    compile: compile_select,
};

pub const EXTEND: Rule = Rule {
    keyword: "extend",
    point: Point::Stage,
    items: &[Item::List(Shared::Aliased)],
    compile: compile_extend,
};

pub const DROP: Rule = Rule {
    keyword: "drop",
    point: Point::Stage,
    items: &[Item::List(Shared::Column)],
    compile: compile_drop,
};

pub const RENAME: Rule = Rule {
    keyword: "rename",
    point: Point::Stage,
    items: &[Item::List(Shared::Renamed)],
    compile: compile_rename,
};

pub const SET: Rule = Rule {
    keyword: "set",
    point: Point::Stage,
    items: &[Item::List(Shared::Assigned)],
    compile: compile_set,
};

pub const LIMIT: Rule = Rule {
    keyword: "limit",
    point: Point::Stage,
    items: &[Item::One(Shared::Expr), Item::Clause("offset", Shared::Expr)],
    compile: compile_limit,
};

pub const AGGREGATE: Rule = Rule {
    keyword: "aggregate",
    point: Point::Stage,
    items: &[Item::ListUnless("group", Shared::Written), Item::Clause("group by", Shared::Written)],
    compile: compile_aggregate,
};

pub const ORDER_BY: Rule = Rule {
    keyword: "order",
    point: Point::Stage,
    items: &[Item::After("by", Shared::Ordered)],
    compile: compile_order_by,
};

pub const AS: Rule = Rule {
    keyword: "as",
    point: Point::Stage,
    items: &[Item::One(Shared::Name)],
    compile: compile_as,
};

pub const JOIN: Rule = Rule {
    keyword: "join",
    point: Point::Stage,
    items: &[
        Item::One(Shared::Source),
        Item::Clause("on", Shared::Expr),
        Item::Parenthesized("using", Shared::Name),
    ],
    compile: compile_inner_join,
};

pub const INNER_JOIN: Rule = Rule {
    keyword: "inner",
    point: Point::Stage,
    items: &[
        Item::After("join", Shared::Source),
        Item::Clause("on", Shared::Expr),
        Item::Parenthesized("using", Shared::Name),
    ],
    compile: compile_inner_join,
};

pub const LEFT_JOIN: Rule = Rule {
    keyword: "left",
    point: Point::Stage,
    items: &[
        Item::Optional("outer"),
        Item::After("join", Shared::Source),
        Item::Clause("on", Shared::Expr),
        Item::Parenthesized("using", Shared::Name),
    ],
    compile: compile_left_join,
};

pub const CROSS_JOIN: Rule = Rule {
    keyword: "cross",
    point: Point::Stage,
    items: &[Item::After("join", Shared::Source)],
    compile: compile_cross_join,
};

pub const UNION: Rule = Rule {
    keyword: "union",
    point: Point::Stage,
    items: &[Item::Clause("all", Shared::Source), Item::Clause("distinct", Shared::Source)],
    compile: compile_union,
};

pub const INTERSECT: Rule = Rule {
    keyword: "intersect",
    point: Point::Stage,
    items: &[Item::After("distinct", Shared::Source)],
    compile: compile_intersect,
};

pub const EXCEPT: Rule = Rule {
    keyword: "except",
    point: Point::Stage,
    items: &[Item::After("distinct", Shared::Source)],
    compile: compile_except,
};

pub const WITH: Rule =
    Rule { keyword: "with", point: Point::Stage, items: &[Item::Ctes], compile: compile_with };

/// Selecting and filtering rows.
pub const RELATIONAL: &[Rule] = &[
    FROM, WHERE, SELECT, EXTEND, DROP, RENAME, SET, ORDER_BY, LIMIT, AS, UNION, INTERSECT, EXCEPT,
    WITH,
];

/// Aggregating rows, apart, so a registry without it doesn't pay for it.
pub const AGGREGATION: &[Rule] = &[AGGREGATE];

/// Joining tables, apart, so a registry without it doesn't pay for it.
pub const JOINS: &[Rule] = &[JOIN, INNER_JOIN, LEFT_JOIN, CROSS_JOIN];

/// `FROM t [AS a], u [AS b], ...`: reads each source, a table or a query,
/// cross-joining any after the first. Each source's columns are in scope and
/// named by its alias, or by its table name if it has none.
fn compile_from(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let (source, alias) = source_of(compiler, compiler.child(list, 0));
    let relation = compiler.compile_relation(source)?;
    if let Some(alias) = alias {
        compiler.add_alias(alias, relation.columns, relation.table)?;
    }
    compiler.scope = relation.columns;
    compiler.set_rows(relation.rows);
    for i in 1..list.child_count() {
        join_source(compiler, compiler.child(list, i), JoinKind::Inner, None)?;
    }
    Ok(())
}

/// `UNION ALL`/`DISTINCT`, `INTERSECT DISTINCT`, and `EXCEPT DISTINCT`.
fn compile_set_op(
    compiler: &mut Compiler<'_, '_>,
    list: Node,
    kind: SetOp,
    distinct: bool,
) -> Result<(), Error> {
    for i in 0..list.child_count() {
        let item = compiler.child(list, i);
        if item.tag() != Tag::Query {
            return Err(Error {
                code: ErrorCode::ExpectedToken,
                detail: crate::lexer::TokenKind::LeftParen as u16,
                span: compiler.span(item),
            });
        }
        let right = compiler.compile_subquery(item)?;
        compiler.apply_set_op(right, kind, item)?;
    }
    if distinct {
        compiler.apply_distinct_scope()?;
    }
    Ok(())
}

/// `UNION ALL (q1), ...` or `UNION DISTINCT (q1), ...`.
fn compile_union(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let (all, distinct) = (compiler.child(stage, 0), compiler.child(stage, 1));
    let (list, is_distinct) = if all.child_count() > 0 {
        (all, false)
    } else if distinct.child_count() > 0 {
        (distinct, true)
    } else {
        return Err(Error::new(ErrorCode::ExpectedWord, compiler.span(stage)));
    };
    compile_set_op(compiler, list, SetOp::UnionAll, is_distinct)
}

fn compile_intersect(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compile_set_op(compiler, compiler.child(stage, 0), SetOp::Intersect, false)
}

fn compile_except(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compile_set_op(compiler, compiler.child(stage, 0), SetOp::Except, false)
}

/// `WITH a AS (query), ...`: passes rows through unchanged and adds the named
/// queries to the CTE scope for the rest of the pipe.
fn compile_with(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compiler.push_ctes(compiler.child(stage, 0))
}

/// `AS a`: the columns in scope, named by alias `a`, the only one.
fn compile_as(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compiler.clear_aliases();
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(compiler.scope)?;
    compiler.add_alias(compiler.child(stage, 0), scope, None)
}

/// Unpacks a `Shared::Source` node into the source and its alias: the `AS`
/// name if `Named`, or the source itself if it's a table name; a subquery
/// without `AS` has none.
fn source_of(compiler: &Compiler<'_, '_>, node: Node) -> (Node, Option<Node>) {
    if node.tag() == Tag::Named {
        (compiler.child(node, 0), Some(compiler.child(node, 1)))
    } else {
        (node, (node.tag() == Tag::Name).then_some(node))
    }
}

/// `WHERE c`: keeps the rows condition `c` is true for.
fn compile_where(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let node = compiler.child(stage, 0);
    let condition = compile_expr(compiler, node)?;
    let rows = compiler.rows();
    let rows = compiler.builder.filter(rows, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(rows);
    Ok(())
}

/// `[INNER] JOIN t ON c`: each pair of a row so far and a row of table `t`
/// that condition `c` is true for, with the columns of both. Or `USING (k)`,
/// as `ON k = t.k`, with `k` once.
fn compile_inner_join(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    join(compiler, stage, 0, JoinKind::Inner, true)
}

/// `LEFT [OUTER] JOIN t ON c`: as `JOIN`, and each row so far that `c` is
/// true for with no row of `t`, with nulls for `t`'s columns.
fn compile_left_join(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    join(compiler, stage, 1, JoinKind::Left, true)
}

/// `CROSS JOIN t`: each pair of a row so far and a row of table `t`.
fn compile_cross_join(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    join(compiler, stage, 0, JoinKind::Inner, false)
}

/// Joins the rows so far to the source of the join `stage`, its child
/// `first`: a `Shared::Source`, or a list of one. It's of `kind`, on a
/// condition, if `conditioned`, given as the lists of an `ON` and a `USING`
/// after the source, one of them empty. The scope is `USING`'s columns, then
/// the rest of both sides', so another name in both is ambiguous.
fn join(
    compiler: &mut Compiler<'_, '_>,
    stage: Node,
    first: u32,
    kind: JoinKind,
    conditioned: bool,
) -> Result<(), Error> {
    let mut source = compiler.child(stage, first);
    let condition =
        conditioned.then(|| (compiler.child(stage, first + 1), compiler.child(stage, first + 2)));
    if source.tag() == Tag::List {
        source = only(compiler, source)?;
    }
    join_source(compiler, source, kind, condition)
}

/// Joins the rows so far to `source` (a `Shared::Source`), of `kind`, with
/// optional `(on, using)` condition lists.
fn join_source(
    compiler: &mut Compiler<'_, '_>,
    source: Node,
    kind: JoinKind,
    condition: Option<(Node, Node)>,
) -> Result<(), Error> {
    let (table, alias) = source_of(compiler, source);
    let build = compiler.compile_relation(table)?;
    if let Some(alias) = alias {
        compiler.add_alias(alias, build.columns, build.table)?;
    }
    let joining = compiler.join_rows(kind, build.rows, build.columns)?;
    // The condition, and the node it's of, which a type error is about.
    let (condition, node) = match condition {
        Some((on, using)) if on.child_count() == 0 && using.child_count() == 0 => {
            return Err(Error::new(ErrorCode::ExpectedWord, compiler.span(table)));
        }
        Some((on, using)) if on.child_count() != 0 && using.child_count() != 0 => {
            return Err(Error::new(ErrorCode::UnexpectedToken, compiler.span(using)));
        }
        Some((_, using)) if using.child_count() != 0 => {
            (Some(compiler.compile_using(build.columns, using, false)?), using)
        }
        Some((on, _)) => {
            compiler.scope.extend_from_slice(build.columns)?;
            let on = only(compiler, on)?;
            (Some(compile_expr(compiler, on)?), on)
        }
        None => {
            compiler.scope.extend_from_slice(build.columns)?;
            (None, table)
        }
    };
    let joined = compiler.builder.joined(joining, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(joined);
    Ok(())
}

/// The one item of `list`.
fn only(compiler: &Compiler<'_, '_>, list: Node) -> Result<Node, Error> {
    if list.child_count() != 1 {
        let second = compiler.child(list, 1);
        return Err(Error::new(ErrorCode::UnexpectedToken, compiler.span(second)));
    }
    Ok(compiler.child(list, 0))
}

// These stages change which columns are in scope and what they're called,
// as Perfetto's. An item which is just a column runs nothing; any other
// expression is added to a `ComputeOp`.

/// `SELECT a, b + 1 AS c`: the items, in that order, are the new scope.
fn compile_select(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    project(compiler, stage, false)
}

/// `EXTEND a * 2 AS c`: adds the items to the scope. Each sees only the
/// scope before the stage.
fn compile_extend(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    project(compiler, stage, true)
}

/// The column of each item of `stage`'s list, under its alias if it has
/// one, after the scope's columns if `extend`, are the new scope.
fn project(compiler: &mut Compiler<'_, '_>, stage: Node, extend: bool) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    compile_windows(compiler, &[list])?;
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    if extend {
        scope.extend_from_slice(compiler.scope)?;
    }
    let mut extension = compiler.builder.extend(list.child_count() as usize)?;
    for i in 0..list.child_count() {
        let item = compiler.child(list, i);
        if !extend && item.tag() == Tag::Star {
            scope.extend_from_slice(compiler.scope)?;
            continue;
        }
        let (value, alias) = unalias(compiler, item);
        let name = name_of(compiler, alias)?;
        scope.push(value_of(compiler, value, name, &mut extension)?)?;
    }
    compiler.substitutions.retain(|_| false);
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, extension)?;
    compiler.set_rows(rows);
    // A new table, as GoogleSQL's `SELECT` makes, which no alias names.
    compiler.scope = scope;
    if !extend {
        compiler.clear_aliases();
    }
    Ok(())
}

/// `item`, and its name if it's a `Named`.
fn unalias(compiler: &Compiler<'_, '_>, item: Node) -> (Node, Option<Node>) {
    if item.tag() != Tag::Named {
        return (item, None);
    }
    (compiler.child(item, 0), Some(compiler.child(item, 1)))
}

/// The name `alias` gives, if there is one.
fn name_of(compiler: &mut Compiler<'_, '_>, alias: Option<Node>) -> Result<Option<Name>, Error> {
    let Some(alias) = alias else { return Ok(None) };
    Ok(Some(compiler.add_name(alias.span())?))
}

/// `DROP a, b`: removes every column named `a` or `b`. One must be left.
fn compile_drop(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(compiler.scope)?;
    for i in 0..list.child_count() {
        let name = listed_once(compiler, list, i, 0)?;
        let text = compiler.bytes(compiler.name_span(name));
        // A qualified name drops the one column it finds; a name alone,
        // every column of that name.
        let qualified =
            if name.tag() == Tag::Qualified { Some(compiler.find_column(name)?) } else { None };
        let kept = |column: &Named| match qualified {
            Some(found) => column.column != found.column || column.name != found.name,
            None => !same_word(compiler.builder.names().get(column.name).as_bytes(), text),
        };
        let before = scope.len();
        scope.retain(kept);
        if scope.len() == before {
            return Err(compiler.unknown_column(text, compiler.name_span(name)));
        }
    }
    if scope.is_empty() {
        let first = compiler.child(list, 0);
        return Err(Error::new(ErrorCode::NoColumnsLeft, first.span()));
    }
    compiler.scope = scope;
    Ok(())
}

/// `RENAME a AS b, b AS a`: renames columns in place, all at once.
fn compile_rename(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    change_in_place(compiler, stage, true)
}

/// `SET a = b + 1`: replaces the values of columns in place, all at once,
/// computed from the scope before the stage.
fn compile_set(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    change_in_place(compiler, stage, false)
}

/// Renames, or sets the value of, the column each item of `stage`'s list
/// names, in a copy of the scope that replaces it once every item is done,
/// so each item sees the scope before the stage. `RENAME a AS b` names the
/// column first, and `SET a = b` second.
fn change_in_place(
    compiler: &mut Compiler<'_, '_>,
    stage: Node,
    renames: bool,
) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(compiler.scope)?;
    let mut extension = compiler.builder.extend(list.child_count() as usize)?;
    let target = u32::from(!renames);
    for i in 0..list.child_count() {
        let listed = listed_once(compiler, list, i, target)?;
        let found = compiler.find_column(listed)?;
        // An alias's column can have left scope since, as by a `DROP`.
        let same = |column: &Named| (column.name, column.column) == (found.name, found.column);
        let Some(at) = compiler.scope.iter().position(same) else {
            return Err(Error::new(ErrorCode::UnknownColumn, compiler.name_span(listed)));
        };
        let item = compiler.child(list, i);
        let column = at_mut!(scope, at);
        if renames {
            let alias = compiler.child(item, 1);
            column.name = compiler.add_name(alias.span())?;
        } else {
            let value = compiler.child(item, 0);
            column.column = value_of(compiler, value, Some(found.name), &mut extension)?.column;
        }
    }
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, extension)?;
    compiler.set_rows(rows);
    compiler.scope = scope;
    Ok(())
}

/// The name item `i` of `list` lists: the item itself, as in `DROP`, or its
/// child `target`, as in `RENAME` and `SET`. Fails if an item before it lists
/// it too, ignoring case.
#[inline(never)]
fn listed_once(
    compiler: &Compiler<'_, '_>,
    list: Node,
    i: u32,
    target: u32,
) -> Result<Node, Error> {
    let name = |i: u32| {
        let item = compiler.child(list, i);
        if item.tag() == Tag::Named { compiler.child(item, target) } else { item }
    };
    let listed = name(i);
    let text = |node| compiler.bytes(compiler.name_span(node));
    if (0..i).any(|j| same_word(text(name(j)), text(listed))) {
        return Err(Error::new(ErrorCode::ListedTwice, compiler.name_span(listed)));
    }
    Ok(listed)
}

/// The column `value` names, under `name` if given; or else a new column
/// named `name`, which `value` computes, added to `computed`.
fn value_of(
    compiler: &mut Compiler<'_, '_>,
    value: Node,
    name: Option<Name>,
    extension: &mut Extension,
) -> Result<Named, Error> {
    if matches!(value.tag(), Tag::Name | Tag::Qualified) {
        let column = compiler.find_column(value)?;
        return Ok(Named { name: name.unwrap_or(column.name), column: column.column });
    }
    let Some(name) = name else {
        return Err(Error::new(ErrorCode::ExpectedName, compiler.span(value)));
    };
    let expr = compile_expr(compiler, value)?;
    let column = compiler.builder.compute(extension, expr)?;
    Ok(Named { name, column: (column) })
}

/// `ORDER BY a, b + 1 DESC`: the rows sorted by `a`, then `b + 1`
/// descending, stably. A key that's an expression is computed first, as an
/// `EXTEND` before the stage would, but isn't in scope after it. A bare
/// integer names a 1-based column position in scope.
fn compile_order_by(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compiler.apply_order_by(compiler.child(stage, 0), None)
}

/// `LIMIT expr OFFSET expr`: keeps the first `count` rows after skipping
/// `offset`.
fn compile_limit(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let count_node = compiler.child(stage, 0);
    let offsets = compiler.child(stage, 1);
    let offset_node = match offsets.child_count() {
        0 => None,
        1 => Some(compiler.child(offsets, 0)),
        _ => {
            let second = compiler.child(offsets, 1);
            return Err(Error::unsupported(Unsupported::Limit, compiler.span(second)));
        }
    };
    compiler.apply_limit(count_node, offset_node)
}

/// `AGGREGATE COUNT(*), SUM(a) GROUP BY k`: a row for each group of rows
/// with the same keys, or one for all rows with none, is the new scope: the
/// keys, then the aggregates, named as `count(*)` and `sum(a)`.
fn compile_aggregate(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let by = compiler.child(stage, 1);
    let (keys, aggregates) = (by.child_count() as usize, list.child_count() as usize);
    let mut grouping = compiler.builder.group(keys, aggregates)?;
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    let mut extension = compiler.builder.extend(keys + aggregates)?;
    for i in 0..by.child_count() {
        let (key, alias) = unalias(compiler, compiler.child(by, i));
        let name = name_of(compiler, alias)?;
        let column = value_of(compiler, key, name, &mut extension)?;
        compiler.builder.group_by(&mut grouping, column.column).map_err(|e| compiler.at(e, key))?;
        scope.push(column)?;
    }
    for i in 0..list.child_count() {
        let (item, alias) = unalias(compiler, compiler.child(list, i));
        let span = compiler.span(item);
        if item.tag() != Tag::Call || item.child_count() != 2 {
            return Err(Error::unsupported(Unsupported::Aggregate, span));
        }
        let called = compiler.child(item, 0).span();
        let Some((function_name, bind)) = aggregate(compiler.bytes(called)) else {
            return Err(Error::new(ErrorCode::UnknownFunction, called));
        };
        let column = compile_aggregate_call(
            compiler,
            item,
            function_name,
            bind,
            &mut extension,
            &mut grouping,
        )?;
        let name = match alias {
            Some(alias) if alias.span().start == called.start => {
                let Some(call) = compiler.text(alias.span()).get(called.len as usize..) else {
                    failed!()
                };
                compiler.builder.names_mut().add_parts(&[function_name, call])?
            }
            Some(alias) => compiler.add_name(alias.span())?,
            None => return Err(Error::new(ErrorCode::ExpectedName, span)),
        };
        scope.push(Named { name, column })?;
    }
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, extension)?;
    let rows = compiler.builder.grouped(rows, grouping)?;
    compiler.set_rows(rows);
    compiler.scope = scope;
    compiler.clear_aliases();
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::format;
    use std::string::{String, ToString};
    use std::vec::Vec;

    use crate::ast::{Ast, Tag};
    use crate::error::ErrorCode;
    use crate::parser::parse_query;
    use crate::registry::Registry;

    use super::*;

    static PIPESQL: crate::PipeSql = crate::PipeSql::new(&[RELATIONAL, AGGREGATION]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL]);

    /// Renders the tree as an s-expression.
    fn render(source: &str, ast: &Ast, index: u32) -> String {
        let node = ast.node(index);
        let (head, count) = match node.tag() {
            Tag::Query => {
                // Unwrap `Query(List(stages...))` so the rendered tree keeps
                // `(Query (FROM ...) (WHERE ...) ...)`.
                let list = ast.node(node.first_child());
                let children = (0..list.child_count())
                    .map(|i| render(source, ast, list.first_child() + i))
                    .collect::<Vec<_>>();
                return format!("(Query {})", children.join(" "));
            }
            Tag::List => ("List".to_string(), node.child_count()),
            Tag::Call => ("Call".to_string(), node.child_count()),
            Tag::Case => ("Case".to_string(), node.child_count()),
            Tag::Custom => {
                let rule = PIPESQL.rule(node.custom_kind());
                (rule.keyword.to_uppercase(), u32::try_from(rule.items.len()).unwrap())
            }
            Tag::Named | Tag::Qualified => (format!("{:?}", node.tag()), 2),
            Tag::SortKey => (
                format!(
                    "{}{}",
                    if node.descending() { "DESC" } else { "ASC" },
                    if node.nulls_first() != node.descending() {
                        ""
                    } else if node.nulls_first() {
                        " NULLS FIRST"
                    } else {
                        " NULLS LAST"
                    }
                ),
                1,
            ),
            Tag::Unary => (format!("{:?}", node.operator()), 1),
            Tag::Binary => (format!("{:?}", node.operator()), 2),
            _ => {
                let span = node.span();
                return source[span.start as usize..(span.start + span.len) as usize].to_string();
            }
        };
        let children: Vec<String> =
            (0..count).map(|i| render(source, ast, node.first_child() + i)).collect();
        format!("({head} {})", children.join(" "))
    }

    fn parse(source: &str) -> String {
        let env = pipit_testing::env();
        let ast = parse_query(env, &REGISTRY, source.as_bytes()).unwrap();
        render(source, &ast, ast.root())
    }

    fn error(source: &str) -> (ErrorCode, u32) {
        let env = pipit_testing::env();
        let error = parse_query(env, &REGISTRY, source.as_bytes()).unwrap_err();
        (error.code, error.span.start)
    }

    #[test]
    fn parses_queries() {
        assert_eq!(parse("from t"), "(Query (FROM (List t)))");
        assert_eq!(parse("from t AS a, u AS b"), "(Query (FROM (List (Named t a) (Named u b))))");
        assert_eq!(
            parse("FROM slice |> WHERE dur > 1000 |> SELECT name, dur / 1000, count(*)"),
            "(Query (FROM (List slice)) (WHERE (Greater dur 1000)) \
             (SELECT (List name (Divide dur 1000) (Call count *))))"
        );
        assert_eq!(
            parse("FROM t |> WHERE url LIKE '%x%' AND a = 1"),
            "(Query (FROM (List t)) (WHERE (And (Like url '%x%') (Equal a 1))))"
        );
        assert_eq!(
            parse("FROM t |> WHERE a IS NULL OR NOT b is not null"),
            "(Query (FROM (List t)) (WHERE (Or (IsNull a) (Not (IsNotNull b)))))"
        );
        assert_eq!(
            parse("FROM t |> LIMIT 10 offset 5"),
            "(Query (FROM (List t)) (LIMIT 10 (List 5)))"
        );
        // A qualified name is one name, spaces and all.
        assert_eq!(
            parse("FROM t |> WHERE t.a > u . b"),
            "(Query (FROM (List t)) (WHERE (Greater (Qualified t a) (Qualified u b))))"
        );
        assert_eq!(parse("FROM t |> LIMIT 1"), "(Query (FROM (List t)) (LIMIT 1 (List )))");
        assert_eq!(
            parse("FROM t |> ORDER BY a NULLS LAST, b DESC NULLS FIRST"),
            "(Query (FROM (List t)) (ORDER (List (ASC NULLS LAST a) (DESC NULLS FIRST b))))"
        );
        assert_eq!(
            parse("FROM t |> ORDER BY a, b + 1 DESC |> LIMIT 10"),
            "(Query (FROM (List t)) (ORDER (List (ASC a) (DESC (Add b 1)))) (LIMIT 10 (List )))"
        );
        assert_eq!(
            parse("FROM t |> SELECT a AS b, c |> RENAME b as d |> SET a = b"),
            "(Query (FROM (List t)) (SELECT (List (Named a b) c)) (RENAME (List (Named b d))) \
             (SET (List (Named b a))))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*), sum(x) group by a, b"),
            "(Query (FROM (List t)) (AGGREGATE (List (Named (Call count *) count(*)) \
             (Named (Call sum x) sum(x))) (List a b)))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*)"),
            "(Query (FROM (List t)) (AGGREGATE (List (Named (Call count *) count(*))) (List )))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*) AS n GROUP BY a AS k"),
            "(Query (FROM (List t)) (AGGREGATE (List (Named (Call count *) n)) (List (Named a k))))"
        );
        assert_eq!(
            parse("FROM t |> WITH a AS (FROM t), |> SELECT a"),
            "(Query (FROM (List t)) (WITH (List (Named (Query (FROM (List t))) a))) (SELECT (List a)))"
        );
    }

    #[test]
    fn reports_errors() {
        assert_eq!(error("WHERE x"), (ErrorCode::ExpectedSource, 0));
        assert_eq!(error("FROM t |> FROM u"), (ErrorCode::UnexpectedSource, 10));
        assert_eq!(error("FROM t |> SORT x"), (ErrorCode::UnknownStage, 10));
        assert_eq!(error("FROM t WHERE x"), (ErrorCode::UnexpectedToken, 7));
        assert_eq!(error("FROM t |> SELECT"), (ErrorCode::ExpectedExpression, 16));
        assert_eq!(error("FROM t |> WHERE a IS 1"), (ErrorCode::ExpectedWord, 21));
        assert_eq!(error("FROM t |> RENAME a b"), (ErrorCode::ExpectedAs, 19));
        assert_eq!(error("FROM t |> SET a b"), (ErrorCode::ExpectedToken, 16));
        assert_eq!(error("FROM t |> AGGREGATE count(*) GROUP a"), (ErrorCode::ExpectedWord, 35));
        assert_eq!(
            error("FROM t |> AGGREGATE count(*) GROUP BY"),
            (ErrorCode::ExpectedExpression, 37)
        );
        assert_eq!(error("FROM t |> ORDER a"), (ErrorCode::ExpectedWord, 16));
        assert_eq!(error("FROM t |> ORDER BY a NULLS x"), (ErrorCode::ExpectedWord, 27));
    }

    #[test]
    fn parses_lists_and_queries_longer_than_a_batch_is_wide() {
        let items: Vec<String> = (0..1000).map(|i| format!("c{i}")).collect();
        // Each stage's list is gathered above the query's stages so far.
        let wheres = "|> SELECT a, b ".repeat(100);
        let source = format!("FROM t {wheres}|> SELECT {}", items.join(", "));
        let ast = parse_query(pipit_testing::env(), &REGISTRY, source.as_bytes()).unwrap();
        let query = ast.node(ast.root());
        let stages = ast.node(query.first_child());
        assert_eq!(stages.child_count(), 102);
        let last = ast.node(stages.first_child() + 101);
        assert_eq!(ast.node(last.first_child()).child_count(), 1000);
        let second = ast.node(stages.first_child() + 1);
        assert_eq!(ast.node(second.first_child()).child_count(), 2);
    }
}
