//! The stages PipeSQL comes with, as rules for a registry. They use the same
//! API as any extension.

use pipit_kernel::column::DataType;
use pipit_kernel::containers::SmallVec;
use pipit_kernel::error::{Error as KernelError, TypeError};
use pipit_kernel::names::Name;
use pipit_kernel::ops::aggregates::{Avg, Count, Max, Min, Sum};
use pipit_kernel::ops::{
    Aggregate, Compute, DynAggregate, Extension, Filter, Join, JoinKind, Limit, Nulls, Order, Sort,
    Union,
};
use pipit_kernel::query::{Binary, Expr, SMALL_VEC_MAX};

use crate::ast::{Node, Operator, Tag};
use crate::compile::{Compiler, Named};
use crate::error::{Error, ErrorCode, Unsupported};
use crate::expression::{compile_expr, finish_expr};
use crate::keywords::same_word;
use crate::registry::{Item, Point, Rule, Shared};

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
    items: &[Item::One(Shared::Expr), Item::Clause(&["offset"], Shared::Expr)],
    compile: compile_limit,
};

pub const AGGREGATE: Rule = Rule {
    keyword: "aggregate",
    point: Point::Stage,
    items: &[
        Item::ListUnless("group", Shared::Written),
        Item::Clause(&["group", "by"], Shared::Written),
    ],
    compile: compile_aggregate,
};

pub const ORDER_BY: Rule = Rule {
    keyword: "order",
    point: Point::Stage,
    items: &[Item::After(&["by"], Shared::Ordered)],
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
        Item::Clause(&["on"], Shared::Expr),
        Item::Parenthesized(&["using"], Shared::Name),
    ],
    compile: compile_inner_join,
};

pub const INNER_JOIN: Rule = Rule {
    keyword: "inner",
    point: Point::Stage,
    items: &[
        Item::After(&["join"], Shared::Source),
        Item::Clause(&["on"], Shared::Expr),
        Item::Parenthesized(&["using"], Shared::Name),
    ],
    compile: compile_inner_join,
};

pub const LEFT_JOIN: Rule = Rule {
    keyword: "left",
    point: Point::Stage,
    items: &[
        Item::Optional("outer"),
        Item::After(&["join"], Shared::Source),
        Item::Clause(&["on"], Shared::Expr),
        Item::Parenthesized(&["using"], Shared::Name),
    ],
    compile: compile_left_join,
};

pub const CROSS_JOIN: Rule = Rule {
    keyword: "cross",
    point: Point::Stage,
    items: &[Item::After(&["join"], Shared::Source)],
    compile: compile_cross_join,
};

pub const UNION: Rule = Rule {
    keyword: "union",
    point: Point::Stage,
    items: &[Item::Clause(&["all"], Shared::Source), Item::Clause(&["distinct"], Shared::Source)],
    compile: compile_union,
};

pub const INTERSECT: Rule = Rule {
    keyword: "intersect",
    point: Point::Stage,
    items: &[Item::After(&["distinct"], Shared::Source)],
    compile: compile_intersect,
};

pub const EXCEPT: Rule = Rule {
    keyword: "except",
    point: Point::Stage,
    items: &[Item::After(&["distinct"], Shared::Source)],
    compile: compile_except,
};

/// Selecting and filtering rows.
pub const RELATIONAL: &[Rule] = &[
    FROM, WHERE, SELECT, EXTEND, DROP, RENAME, SET, ORDER_BY, LIMIT, AS, UNION, INTERSECT, EXCEPT,
];

/// Aggregating rows, apart, so a registry without it doesn't pay for it.
pub const AGGREGATION: &[Rule] = &[AGGREGATE];

/// Joining tables, apart, so a registry without it doesn't pay for it.
pub const JOINS: &[Rule] = &[JOIN, INNER_JOIN, LEFT_JOIN, CROSS_JOIN];

/// Binds an aggregate function to the type of what it reads, or to rows for
/// `*`, or says it can't read them.
type BindAggregate = fn(Option<DataType>) -> Option<DynAggregate>;

/// The aggregate functions, by name.
const FUNCTIONS: [(&str, BindAggregate); 5] = [
    ("count", |input| Some(Count::new(input).into())),
    ("sum", |input| Some(Sum::new(input?)?.into())),
    ("min", |input| Some(Min::new(input?).into())),
    ("max", |input| Some(Max::new(input?).into())),
    ("avg", |input| Some(Avg::new(input?)?.into())),
];

/// The aggregate function called `name`, ignoring case, and its name.
pub(crate) fn aggregate(name: &[u8]) -> Option<(&'static str, BindAggregate)> {
    FUNCTIONS.iter().find(|(f, _)| same_word(f.as_bytes(), name)).copied()
}

/// `FROM t [AS a], u [AS b], ...`: reads each source, a table or a query,
/// cross-joining any after the first. Each source's columns are in scope and
/// named by its alias, or by its table name if it has none.
fn compile_from(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let (source, alias) = source_of(compiler, compiler.child(list, 0));
    let relation = compiler.compile_relation(source)?;
    if let Some(alias) = alias {
        compiler.add_alias(alias, &relation.columns, relation.table)?;
    }
    compiler.scope = relation.columns;
    compiler.set_rows(relation.rows);
    for i in 1..list.child_count() {
        join_source(compiler, compiler.child(list, i), JoinKind::Inner, None)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetOp {
    UnionAll,
    UnionDistinct,
    Intersect,
    Except,
}

/// Appends a constant integer `tag` column to `relation`.
#[inline(never)]
fn tag_column(
    compiler: &mut Compiler<'_, '_>,
    relation: pipit_kernel::query::Relation,
    tag: i64,
) -> Result<(pipit_kernel::query::Relation, pipit_kernel::query::Column), Error> {
    compiler.builder.int(tag)?;
    let expr = compiler.builder.expr()?;
    let mut ext = compiler.builder.extend(1)?;
    let col = compiler.builder.compute(&mut ext, expr)?;
    Ok((compiler.builder.extended(relation, ext)?, col))
}

/// Groups `rows` on `keys` with `Min`/`Max` of `tag` and filters to groups
/// present in both inputs (`intersect`) or only the left input (`!intersect`).
fn filter_tagged(
    compiler: &mut Compiler<'_, '_>,
    rows: pipit_kernel::query::Relation,
    keys: &[pipit_kernel::query::Column],
    tag: pipit_kernel::query::Column,
    intersect: bool,
) -> Result<pipit_kernel::query::Relation, Error> {
    let mut grouping = compiler.builder.group(keys.len(), 1 + usize::from(intersect))?;
    for &k in keys {
        compiler.builder.group_by(&mut grouping, k)?;
    }
    let lo = compiler.builder.aggregate(
        &mut grouping,
        DynAggregate::from(Min::new(DataType::Int64)),
        Some(tag),
        false,
    )?;
    let hi = if intersect {
        Some(compiler.builder.aggregate(
            &mut grouping,
            DynAggregate::from(Max::new(DataType::Int64)),
            Some(tag),
            false,
        )?)
    } else {
        None
    };
    let rows = compiler.builder.grouped(rows, grouping)?;
    let lo_val = compiler.builder.column_value(lo)?;
    if let Some(hi) = hi {
        let hi_val = compiler.builder.column_value(hi)?;
        compiler.builder.binary(Binary::NotEqual, lo_val, hi_val)?;
    } else {
        let one = compiler.builder.int(1)?;
        compiler.builder.binary(Binary::Equal, lo_val, one)?;
    }
    let cond = compiler.builder.expr()?;
    Ok(compiler.builder.filter(rows, cond)?)
}

/// `UNION ALL`/`DISTINCT`, `INTERSECT DISTINCT`, and `EXCEPT DISTINCT`.
///
/// For `INTERSECT`/`EXCEPT`, tags left rows with `1` and right rows with `0`,
/// unions them, groups on all output columns with null-safe equality, and keeps
/// groups with `min != max` (`INTERSECT`, both sides) or `min == 1` (`EXCEPT`,
/// left only).
#[inline(never)]
fn compile_set_op(compiler: &mut Compiler<'_, '_>, list: Node, kind: SetOp) -> Result<(), Error> {
    let tagged = matches!(kind, SetOp::Intersect | SetOp::Except);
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
        let n = compiler.scope.len();
        if n != right.columns.len() {
            return Err(Error::new(ErrorCode::ColumnCount, compiler.span(item)));
        }
        let stride = n + usize::from(tagged);
        let mut cols = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
        let (mut left_rows, mut right_rows) = (compiler.rows(), right.rows);
        for named in compiler.scope.iter() {
            cols.push(named.column)?;
        }
        if tagged {
            let (rel, col) = tag_column(compiler, left_rows, 1)?;
            left_rows = rel;
            cols.push(col)?;
        }
        for named in right.columns.iter() {
            cols.push(named.column)?;
        }
        if tagged {
            let (rel, col) = tag_column(compiler, right_rows, 0)?;
            right_rows = rel;
            cols.push(col)?;
        }
        let Some((left_cols, right_cols)) = cols.split_at_mut_checked(stride) else {
            pipit_kernel::failed!()
        };
        let mut rows = compiler
            .builder
            .union_all(left_rows, left_cols, right_rows, right_cols)
            .map_err(|e| compiler.at(e, item))?;
        if tagged {
            rows = filter_tagged(
                compiler,
                rows,
                at!(left_cols, ..n),
                *at!(left_cols, n),
                kind == SetOp::Intersect,
            )?;
        }
        compiler.set_rows(rows);
        compiler.clear_aliases();
        for (named, &column) in compiler.scope.iter_mut().zip(at!(left_cols, ..n)) {
            named.column = column;
        }
    }
    if kind == SetOp::UnionDistinct {
        let mut grouping = compiler.builder.group(compiler.scope.len(), 0)?;
        for named in compiler.scope.iter() {
            compiler.builder.group_by(&mut grouping, named.column)?;
        }
        let rows = compiler.rows();
        let rows = compiler.builder.grouped(rows, grouping)?;
        compiler.set_rows(rows);
    }
    Ok(())
}

/// `UNION ALL (q1), ...` or `UNION DISTINCT (q1), ...`.
fn compile_union(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let (all, distinct) = (compiler.child(stage, 0), compiler.child(stage, 1));
    let (list, kind) = if all.child_count() > 0 {
        (all, SetOp::UnionAll)
    } else if distinct.child_count() > 0 {
        (distinct, SetOp::UnionDistinct)
    } else {
        return Err(Error::new(ErrorCode::ExpectedWord, compiler.span(stage)));
    };
    compile_set_op(compiler, list, kind)
}

fn compile_intersect(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compile_set_op(compiler, compiler.child(stage, 0), SetOp::Intersect)
}

fn compile_except(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compile_set_op(compiler, compiler.child(stage, 0), SetOp::Except)
}

/// `AS a`: the columns in scope, named by alias `a`, the only one.
fn compile_as(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compiler.clear_aliases();
    let mut scope = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(&compiler.scope)?;
    compiler.add_alias(compiler.child(stage, 0), &scope, None)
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
        compiler.add_alias(alias, &build.columns, build.table)?;
    }
    let joining = compiler.join_rows(kind, build.rows, &build.columns)?;
    // The condition, and the node it's of, which a type error is about.
    let (condition, node) = match condition {
        Some((on, using)) if on.child_count() == 0 && using.child_count() == 0 => {
            return Err(Error::new(ErrorCode::ExpectedWord, compiler.span(table)));
        }
        Some((on, using)) if on.child_count() != 0 && using.child_count() != 0 => {
            return Err(Error::new(ErrorCode::UnexpectedToken, compiler.span(using)));
        }
        Some((_, using)) if using.child_count() != 0 => {
            (Some(using_columns(compiler, &build.columns, using)?), using)
        }
        Some((on, _)) => {
            compiler.scope.extend_from_slice(&build.columns)?;
            let on = only(compiler, on)?;
            (Some(compile_expr(compiler, on)?), on)
        }
        None => {
            compiler.scope.extend_from_slice(&build.columns)?;
            (None, table)
        }
    };
    let joined = compiler.builder.joined(joining, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(joined);
    Ok(())
}

/// `USING`'s condition, that each column of the list `using` is equal on
/// both sides, and its scope: those columns, the rows so far's, then the
/// rest of `build`'s.
fn using_columns(
    compiler: &mut Compiler<'_, '_>,
    build: &[Named],
    using: Node,
) -> Result<Expr, Error> {
    let env = compiler.env();
    let mut scope = SmallVec::new(env, SMALL_VEC_MAX)?;
    let mut before = None;
    // Each build column joined on, one for each name in the list.
    let mut joined = SmallVec::new(env, SMALL_VEC_MAX)?;
    for i in 0..using.child_count() {
        let name = listed_once(compiler, using, i, 0)?;
        let (left, right) = (compiler.find_column(name)?, compiler.find_in(build, name)?);
        let a = compiler.builder.column_value(left.column)?;
        let b = compiler.builder.column_value(right.column)?;
        let mut equal = compiler.builder.binary(Binary::Equal, a, b)?;
        if let Some(before) = before {
            equal = compiler.builder.binary(Binary::And, before, equal)?;
        }
        before = Some(equal);
        scope.push(left)?;
        joined.push(right.column)?;
    }
    // The rest of the rows so far's, even another name for a column joined
    // on, or a second copy of one.
    let joined_on = scope.len();
    for column in compiler.scope.iter() {
        let named = |joined: &Named| joined == column;
        if !at!(scope, ..joined_on).iter().any(named) {
            scope.push(*column)?;
        }
    }
    for column in build {
        if !joined.contains(&column.column) {
            scope.push(*column)?;
        }
    }
    let expr = finish_expr(compiler, using)?;
    compiler.scope = scope;
    Ok(expr)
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
    let mut scope = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
    if extend {
        scope.extend_from_slice(&compiler.scope)?;
    }
    let list = compiler.child(stage, 0);
    let mut extension = compiler.builder.extend(list.child_count() as usize)?;
    for i in 0..list.child_count() {
        let item = compiler.child(list, i);
        if !extend && item.tag() == Tag::Star {
            scope.extend_from_slice(&compiler.scope)?;
            continue;
        }
        let (value, alias) = unalias(compiler, item);
        let name = name_of(compiler, alias)?;
        scope.push(value_of(compiler, value, name, &mut extension)?)?;
    }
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
    let mut scope = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(&compiler.scope)?;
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
    let mut scope = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(&compiler.scope)?;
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
    let list = compiler.child(stage, 0);
    let count = list.child_count() as usize;
    let mut sorting = compiler.builder.sort(count)?;
    let mut extension = compiler.builder.extend(count)?;
    for i in 0..list.child_count() {
        let key = compiler.child(list, i);
        let value = compiler.child(key, 0);
        let column = if value.tag() == Tag::Integer {
            let pos = compiler.integer(value)?;
            let Some(named) = pos
                .checked_sub(1)
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| compiler.scope.get(i))
            else {
                return Err(Error::new(ErrorCode::UnknownColumn, compiler.span(value)));
            };
            named.column
        } else {
            // A key needs no name, as it isn't in scope after.
            value_of(compiler, value, Some(Name::default()), &mut extension)?.column
        };
        let order = if key.descending() { Order::Descending } else { Order::Ascending };
        let nulls = if key.nulls_first() { Nulls::First } else { Nulls::Last };
        sorting.by_nulls(column, order, nulls)?;
    }
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, extension)?;
    let rows = compiler.builder.sorted(rows, sorting)?;
    compiler.set_rows(rows);
    Ok(())
}

/// `LIMIT expr OFFSET expr`: keeps the first `count` rows after skipping
/// `offset`. Both are compiled as `Int64` expressions with the outer column
/// scope hidden so outer columns are denied while literals, constant
/// expressions, and uncorrelated scalar subqueries work uniformly.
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
    let (count, offset) = compiler.without_columns(|compiler| {
        let count = compile_limit_expr(compiler, count_node)?;
        let offset = offset_node.map(|node| compile_limit_expr(compiler, node)).transpose()?;
        Ok((count, offset))
    })?;
    let rows = compiler.rows();
    let rows = compiler.builder.limit(rows, count, offset)?;
    compiler.set_rows(rows);
    Ok(())
}

/// Compiles one `LIMIT` or `OFFSET` expression and verifies it is `Int64`.
fn compile_limit_expr(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<Expr, Error> {
    let expr = compile_expr(compiler, node)?;
    if expr.data_type() != DataType::Int64 {
        return Err(Error::new(ErrorCode::ExpectedInteger, compiler.span(node)));
    }
    Ok(expr)
}

/// `AGGREGATE COUNT(*), SUM(a) GROUP BY k`: a row for each group of rows
/// with the same keys, or one for all rows with none, is the new scope: the
/// keys, then the aggregates, named as `count(*)` and `sum(a)`.
fn compile_aggregate(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let by = compiler.child(stage, 1);
    let env = compiler.env();
    let (keys, aggregates) = (by.child_count() as usize, list.child_count() as usize);
    let mut grouping = compiler.builder.group(keys, aggregates)?;
    let mut scope = SmallVec::new(env, SMALL_VEC_MAX)?;
    // Keys and arguments that are expressions are computed first, as an
    // `EXTEND` before the stage would.
    let mut extension = compiler.builder.extend(keys + aggregates)?;
    for i in 0..by.child_count() {
        let (key, alias) = unalias(compiler, compiler.child(by, i));
        let name = name_of(compiler, alias)?;
        let column = value_of(compiler, key, name, &mut extension)?;
        let grouped = compiler.builder.group_by(&mut grouping, column.column);
        grouped.map_err(|e| compiler.at(e, key))?;
        scope.push(column)?;
    }
    for i in 0..list.child_count() {
        let (item, alias) = unalias(compiler, compiler.child(list, i));
        let span = compiler.span(item);
        let unsupported = Error::unsupported(Unsupported::Aggregate, span);
        if item.tag() != Tag::Call || item.child_count() != 2 {
            return Err(unsupported);
        }
        let called = compiler.child(item, 0).span();
        let Some((function_name, bind)) = aggregate(compiler.bytes(called)) else {
            return Err(Error::new(ErrorCode::UnknownFunction, called));
        };
        let mut argument = compiler.child(item, 1);
        let distinct = argument.tag() == Tag::Unary && argument.operator() == Operator::Distinct;
        if distinct {
            argument = compiler.child(argument, 0);
        }
        let input = match argument.tag() {
            Tag::Star if function_name == "count" && !distinct => None,
            Tag::Star => return Err(unsupported),
            // The alias names both the aggregate and an argument it computes.
            _ => {
                let name = name_of(compiler, alias)?;
                Some(value_of(compiler, argument, name, &mut extension)?.column)
            }
        };
        let input_type = input.map(|input| compiler.builder.column_type(input));
        let Some(function) = bind(input_type) else {
            return Err(compiler.at(KernelError::WrongType(TypeError::Aggregated), item));
        };
        let name = match alias {
            // Named as written, but its function as the registry spells it.
            Some(alias) if alias.span().start == called.start => {
                let Some(call) = compiler.text(alias.span()).get(called.len as usize..) else {
                    failed!()
                };
                compiler.builder.names_mut().add_parts(&[function_name, call])?
            }
            Some(alias) => compiler.add_name(alias.span())?,
            None => return Err(Error::new(ErrorCode::ExpectedName, span)),
        };
        let column = compiler.builder.aggregate(&mut grouping, function, input, distinct);
        let column = column.map_err(|e| compiler.at(e, item))?;
        scope.push(Named { name, column: (column) })?;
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

    static REGISTRY: Registry = Registry::new(&[RELATIONAL, AGGREGATION]);

    /// Renders the tree as an s-expression.
    fn render(source: &str, ast: &Ast, index: u32) -> String {
        let node = ast.node(index);
        let (head, count) = match node.tag() {
            Tag::Query => ("Query".to_string(), node.child_count()),
            Tag::List => ("List".to_string(), node.child_count()),
            Tag::Call => ("Call".to_string(), node.child_count()),
            Tag::Case => ("Case".to_string(), node.child_count()),
            Tag::Stage => {
                let rule = REGISTRY.rule(node.rule());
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
}
