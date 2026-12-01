//! The stages PipeSQL comes with, as rules for a registry. They use the same
//! API as any extension.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::names::Name;
use pipit_kernel::ops::{
    Aggregate, Compute, Extension, Filter, Function, Grouping, Join, JoinKind, Limit, Order, Sort,
};
use pipit_kernel::query::{Binary, Column, Expr, SMALL_VEC_MAX};

use crate::ast::{Node, Operator, Tag};
use crate::compile::{Compiler, Named};
use crate::error::{Error, ErrorCode, Unsupported};
use crate::expression::{compile_expr, finish_expr};
use crate::keywords::same_word;
use crate::registry::{Item, Point, Rule, Shared};

pub const FROM: Rule = Rule {
    keyword: "from",
    point: Point::Source,
    items: &[Item::One(Shared::Source), Item::Clause(&["as"], Shared::Name)],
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
        Item::Clause(&["as"], Shared::Name),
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
        Item::Clause(&["as"], Shared::Name),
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
        Item::Clause(&["as"], Shared::Name),
        Item::Clause(&["on"], Shared::Expr),
        Item::Parenthesized(&["using"], Shared::Name),
    ],
    compile: compile_left_join,
};

pub const CROSS_JOIN: Rule = Rule {
    keyword: "cross",
    point: Point::Stage,
    items: &[Item::After(&["join"], Shared::Source), Item::Clause(&["as"], Shared::Name)],
    compile: compile_cross_join,
};

/// Selecting and filtering rows.
pub const RELATIONAL: &[Rule] =
    &[FROM, WHERE, SELECT, EXTEND, DROP, RENAME, SET, ORDER_BY, LIMIT, AS];

/// Aggregating rows, apart, so a registry without it doesn't pay for it.
pub const AGGREGATION: &[Rule] = &[AGGREGATE];

/// Joining tables, apart, so a registry without it doesn't pay for it.
pub const JOINS: &[Rule] = &[JOIN, INNER_JOIN, LEFT_JOIN, CROSS_JOIN];

/// The aggregate functions, by name.
const FUNCTIONS: [(&str, Function); 5] = [
    ("count", Function::Count),
    ("sum", Function::Sum),
    ("min", Function::Min),
    ("max", Function::Max),
    ("avg", Function::Avg),
];

/// The aggregate function called `name`, ignoring case, and its name.
pub(crate) fn aggregate(name: &[u8]) -> Option<(&'static str, Function)> {
    FUNCTIONS.iter().find(|(f, _)| same_word(f.as_bytes(), name)).copied()
}

/// `FROM t [AS a]`: reads source `t`, a table or a query, whose columns are
/// then in scope, and named by alias `a`, or else by `t` if it's a name.
fn compile_from(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let source = compiler.child(stage, 0);
    let relation = compiler.compile_relation(source)?;
    if let Some(alias) = alias_of(compiler, compiler.child(stage, 1), source)? {
        compiler.add_alias(alias, &relation.columns)?;
    }
    compiler.scope = relation.columns;
    compiler.set_rows(relation.rows);
    Ok(())
}

/// `AS a`: the columns in scope, named by alias `a`, the only one.
fn compile_as(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    compiler.clear_aliases();
    let mut scope = SmallVec::new(compiler.env(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(&compiler.scope)?;
    compiler.add_alias(compiler.child(stage, 0), &scope)
}

/// The alias in the list `alias`, `AS`'s, or if it's empty, `source` if it's
/// a name; a query in parentheses has none.
fn alias_of(compiler: &Compiler<'_, '_>, alias: Node, source: Node) -> Result<Option<Node>, Error> {
    if alias.child_count() != 0 {
        return only(compiler, alias).map(Some);
    }
    Ok((source.tag() == Tag::Name).then_some(source))
}

/// `WHERE c`: keeps the rows condition `c` is true for. Of the conditions
/// `c` combines with `AND`, each `EXISTS (q)` or `NOT EXISTS (q)` keeps the
/// rows a row of query `q` pairs with, or none does, as a semi or anti join;
/// and within such a `q`, one that names the query it's in is lifted out,
/// for that join to test. Without either, `c` is one filter.
fn compile_where(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let node = compiler.child(stage, 0);
    if compiler.is_correlated() || has_exists(compiler, node) {
        return where_terms(compiler, node);
    }
    compiler.clear_scalars();
    add_scalars(compiler, node)?;
    let condition = compile_expr(compiler, node)?;
    let rows = compiler.rows();
    let rows = compiler.builder.filter(rows, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(rows);
    Ok(())
}

/// As `compile_where`, of the conditions `node` combines with `AND`, each
/// in turn: an `EXISTS` a join, a condition lifted, or else a filter.
fn where_terms(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    if node.tag() == Tag::Binary && node.operator() == Operator::And {
        where_terms(compiler, compiler.child(node, 0))?;
        return where_terms(compiler, compiler.child(node, 1));
    }
    if let Some((query, anti)) = exists_of(compiler, node) {
        return compiler.exists(query, anti, node);
    }
    if node.tag() == Tag::Binary && node.operator() == Operator::In {
        let query = compiler.child(node, 1);
        if query.tag() == Tag::Query {
            return compiler.exists_in(query, compiler.child(node, 0), node);
        }
    }
    compiler.clear_scalars();
    add_scalars(compiler, node)?;
    let condition = compile_expr(compiler, node)?;
    if compiler.takes_correlated() {
        return compiler.lift(condition, node);
    }
    let rows = compiler.rows();
    let rows = compiler.builder.filter(rows, condition).map_err(|e| compiler.at(e, node))?;
    compiler.set_rows(rows);
    Ok(())
}

/// Groups `grouping` by `keys`, the columns a correlated scalar subquery's
/// lifted conditions name of it, if any, adding them to `scope` as they're
/// named in the subquery's.
fn group_by_lifted(
    compiler: &mut Compiler<'_, '_>,
    stage: Node,
    keys: Option<&[Column]>,
    grouping: &mut Grouping,
    scope: &mut SmallVec<Named>,
) -> Result<(), Error> {
    for &key in keys.unwrap_or_default() {
        compiler.builder.group_by(grouping, key).map_err(|e| compiler.at(e, stage))?;
        let Some(&named) = compiler.scope.iter().find(|named| named.column == key) else {
            failed!()
        };
        scope.push(named)?;
    }
    Ok(())
}

/// Adds the value of each scalar subquery in `node`, a `WHERE`'s condition,
/// to the rows so far, as `Compiler::add_scalar` does, and of each `IN` a
/// query, as `Compiler::add_in` does, so compiling `node` can read them.
fn add_scalars(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    // A stack, not recursion: a condition nests as deep as the parser lets it.
    // With each node, whether it keeps a row just where it's true, as each of
    // an `AND`'s or `OR`'s does: only there is `add_in`'s false as good as
    // null.
    let env = compiler.env();
    let (mut pending, mut ins) =
        (SmallVec::new(env, SMALL_VEC_MAX)?, SmallVec::new(env, SMALL_VEC_MAX)?);
    pending.push((node, true))?;
    while let Some((node, kept)) = pending.pop() {
        let (children, kept) = match node.tag() {
            Tag::Query => {
                compiler.add_scalar(node)?;
                continue;
            }
            Tag::Binary if matches!(node.operator(), Operator::And | Operator::Or) => (2, kept),
            Tag::Binary
                if node.operator() == Operator::In
                    && compiler.child(node, 1).tag() == Tag::Query =>
            {
                if !kept {
                    return Err(Error::unsupported(Unsupported::Subquery, compiler.span(node)));
                }
                // Joined once its operand's subqueries are.
                ins.push(node)?;
                (1, false)
            }
            Tag::Unary => (1, false),
            Tag::Binary => (2, false),
            Tag::Call | Tag::Case | Tag::List => (node.child_count(), false),
            _ => (0, false),
        };
        for i in 0..children {
            pending.push((compiler.child(node, i), kept))?;
        }
    }
    for &node in ins.iter() {
        compiler.add_in(node)?;
    }
    Ok(())
}

/// Whether `node`, or a condition it combines with `AND`, is an `EXISTS`
/// or `NOT EXISTS`, or `IN` a query.
fn has_exists(compiler: &Compiler<'_, '_>, node: Node) -> bool {
    if node.tag() == Tag::Binary && node.operator() == Operator::And {
        return has_exists(compiler, compiler.child(node, 0))
            || has_exists(compiler, compiler.child(node, 1));
    }
    let in_query = node.tag() == Tag::Binary
        && node.operator() == Operator::In
        && compiler.child(node, 1).tag() == Tag::Query;
    in_query || exists_of(compiler, node).is_some()
}

/// The query of `node`, if it's `EXISTS (query)`, or `NOT EXISTS (query)`,
/// which `anti` says.
fn exists_of(compiler: &Compiler<'_, '_>, node: Node) -> Option<(Node, bool)> {
    let (node, anti) = match node.tag() {
        Tag::Unary if node.operator() == Operator::Not => (compiler.child(node, 0), true),
        _ => (node, false),
    };
    let is_exists = node.tag() == Tag::Call
        && node.child_count() == 2
        && compiler.child(node, 1).tag() == Tag::Query
        && same_word(compiler.bytes(compiler.child(node, 0).span()), b"exists");
    is_exists.then(|| (compiler.child(node, 1), anti))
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
/// `first`: a table or a query, or a list of one, named by the alias in the
/// list after it or else its own name, if it's a table's. It's of `kind`,
/// on a condition, if `conditioned`, given as the lists of an `ON` and a
/// `USING` after the alias, one of them empty. The scope is `USING`'s
/// columns, then the rest of both sides', so another name in both is
/// ambiguous.
fn join(
    compiler: &mut Compiler<'_, '_>,
    stage: Node,
    first: u32,
    kind: JoinKind,
    conditioned: bool,
) -> Result<(), Error> {
    let (mut table, alias) = (compiler.child(stage, first), compiler.child(stage, first + 1));
    let condition =
        conditioned.then(|| (compiler.child(stage, first + 2), compiler.child(stage, first + 3)));
    if table.tag() == Tag::List {
        table = only(compiler, table)?;
    }
    let build = compiler.compile_relation(table)?;
    if let Some(alias) = alias_of(compiler, alias, table)? {
        compiler.add_alias(alias, &build.columns)?;
    }
    let probe = compiler.rows();
    let probe = (probe, compiler.scope.iter().map(|named| named.column));
    let build_columns = build.columns.iter().map(|named| named.column);
    let joining = compiler.builder.join(kind, probe, (build.rows, build_columns))?;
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
    let rows = compiler.rows();
    let mut extension = compiler.builder.extend(rows, list.child_count() as usize)?;
    for i in 0..list.child_count() {
        let (value, alias) = unalias(compiler, compiler.child(list, i));
        let name = name_of(compiler, alias)?;
        scope.push(value_of(compiler, value, name, &mut extension)?)?;
    }
    let rows = compiler.builder.extended(extension)?;
    compiler.set_rows(rows);
    compiler.scope = scope;
    // A new table, as GoogleSQL's `SELECT` makes, which no alias names.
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
            return Err(Error::new(ErrorCode::UnknownColumn, compiler.name_span(name)));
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
    let rows = compiler.rows();
    let mut extension = compiler.builder.extend(rows, list.child_count() as usize)?;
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
    let rows = compiler.builder.extended(extension)?;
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
/// integer, which SQL takes as a column's position, isn't taken yet.
fn compile_order_by(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let count = list.child_count() as usize;
    let mut sorting = compiler.builder.sort(count)?;
    let rows = compiler.rows();
    let mut extension = compiler.builder.extend(rows, count)?;
    for i in 0..list.child_count() {
        let key = compiler.child(list, i);
        let value = compiler.child(key, 0);
        if value.tag() == Tag::Integer {
            return Err(Error::unsupported(Unsupported::OrderBy, compiler.span(value)));
        }
        // A key needs no name, as it isn't in scope after.
        let column = value_of(compiler, value, Some(Name::default()), &mut extension)?.column;
        sorting.by(column, if key.descending() { Order::Descending } else { Order::Ascending })?;
    }
    let rows = compiler.builder.extended(extension)?;
    let rows = compiler.builder.sorted(rows, sorting)?;
    compiler.set_rows(rows);
    Ok(())
}

/// `LIMIT 10 OFFSET 20`: the first 10 rows after skipping 20. Both are
/// integers.
fn compile_limit(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let count = count(compiler, compiler.child(stage, 0))?;
    let offsets = compiler.child(stage, 1);
    let offset = match offsets.child_count() {
        0 => 0,
        1 => self::count(compiler, compiler.child(offsets, 0))?,
        _ => {
            let second = compiler.child(offsets, 1);
            return Err(Error::unsupported(Unsupported::Limit, compiler.span(second)));
        }
    };
    let rows = compiler.rows();
    let rows = compiler.builder.limit(rows, count, offset)?;
    compiler.set_rows(rows);
    Ok(())
}

/// The number of rows `node`, an integer, says.
fn count(compiler: &Compiler<'_, '_>, node: Node) -> Result<u64, Error> {
    if node.tag() != Tag::Integer {
        return Err(Error::unsupported(Unsupported::Limit, compiler.span(node)));
    }
    compiler.integer(node)
}

/// `AGGREGATE COUNT(*), SUM(a) GROUP BY k`: a row for each group of rows
/// with the same keys, or one for all rows with none, is the new scope: the
/// keys, then the aggregates, named as `count(*)` and `sum(a)`.
fn compile_aggregate(compiler: &mut Compiler<'_, '_>, stage: Node) -> Result<(), Error> {
    let list = compiler.child(stage, 0);
    let by = compiler.child(stage, 1);
    let env = compiler.env();
    // A correlated scalar subquery's also groups by the columns its lifted
    // conditions name of it, first.
    let lifted = compiler.scalar_keys();
    let extra = lifted.as_ref().map_or(0, |keys| keys.len());
    let (keys, aggregates) = (by.child_count() as usize, list.child_count() as usize);
    let mut grouping = compiler.builder.group(extra + keys, aggregates)?;
    let mut scope = SmallVec::new(env, SMALL_VEC_MAX)?;
    group_by_lifted(compiler, stage, lifted.as_deref(), &mut grouping, &mut scope)?;
    // Keys and arguments that are expressions are computed first, as an
    // `EXTEND` before the stage would.
    let rows = compiler.rows();
    let mut extension = compiler.builder.extend(rows, keys + aggregates)?;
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
        let Some((function_name, function)) = aggregate(compiler.bytes(called)) else {
            return Err(Error::new(ErrorCode::UnknownFunction, called));
        };
        let mut argument = compiler.child(item, 1);
        let distinct = argument.tag() == Tag::Unary && argument.operator() == Operator::Distinct;
        if distinct {
            argument = compiler.child(argument, 0);
        }
        let (function, input) = match argument.tag() {
            Tag::Star if function == Function::Count && !distinct => (Function::CountStar, None),
            Tag::Star => return Err(unsupported),
            // The alias names both the aggregate and an argument it computes.
            _ => {
                let name = name_of(compiler, alias)?;
                (function, Some(value_of(compiler, argument, name, &mut extension)?.column))
            }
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
        // An empty group's `COUNT` is 0, but a scalar subquery's left join
        // makes it null.
        if extra > 0 && matches!(function, Function::Count | Function::CountStar) {
            return Err(Error::unsupported(Unsupported::Subquery, span));
        }
        let column = compiler.builder.aggregate(&mut grouping, function, input, distinct);
        let column = column.map_err(|e| compiler.at(e, item))?;
        scope.push(Named { name, column: (column) })?;
    }
    let rows = compiler.builder.extended(extension)?;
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
            Tag::SortKey => ((if node.descending() { "DESC" } else { "ASC" }).to_string(), 1),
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
        assert_eq!(parse("from t"), "(Query (FROM t (List )))");
        assert_eq!(
            parse("FROM slice |> WHERE dur > 1000 |> SELECT name, dur / 1000, count(*)"),
            "(Query (FROM slice (List )) (WHERE (Greater dur 1000)) \
             (SELECT (List name (Divide dur 1000) (Call count *))))"
        );
        assert_eq!(
            parse("FROM t |> WHERE url LIKE '%x%' AND a = 1"),
            "(Query (FROM t (List )) (WHERE (And (Like url '%x%') (Equal a 1))))"
        );
        assert_eq!(
            parse("FROM t |> WHERE a IS NULL OR NOT b is not null"),
            "(Query (FROM t (List )) (WHERE (Or (IsNull a) (Not (IsNotNull b)))))"
        );
        assert_eq!(
            parse("FROM t |> LIMIT 10 offset 5"),
            "(Query (FROM t (List )) (LIMIT 10 (List 5)))"
        );
        // A qualified name is one name, spaces and all.
        assert_eq!(
            parse("FROM t |> WHERE t.a > u . b"),
            "(Query (FROM t (List )) (WHERE (Greater (Qualified t a) (Qualified u b))))"
        );
        assert_eq!(parse("FROM t |> LIMIT 1"), "(Query (FROM t (List )) (LIMIT 1 (List )))");
        assert_eq!(
            parse("FROM t |> ORDER BY a, b + 1 DESC |> LIMIT 10"),
            "(Query (FROM t (List )) (ORDER (List (ASC a) (DESC (Add b 1)))) (LIMIT 10 (List )))"
        );
        assert_eq!(
            parse("FROM t |> SELECT a AS b, c |> RENAME b as d |> SET a = b"),
            "(Query (FROM t (List )) (SELECT (List (Named a b) c)) (RENAME (List (Named b d))) \
             (SET (List (Named b a))))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*), sum(x) group by a, b"),
            "(Query (FROM t (List )) (AGGREGATE (List (Named (Call count *) count(*)) \
             (Named (Call sum x) sum(x))) (List a b)))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*)"),
            "(Query (FROM t (List )) (AGGREGATE (List (Named (Call count *) count(*))) (List )))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*) AS n GROUP BY a AS k"),
            "(Query (FROM t (List )) (AGGREGATE (List (Named (Call count *) n)) (List (Named a k))))"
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
    }
}
