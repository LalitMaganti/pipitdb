//! The stages PipeSQL comes with, as rules for a registry. They use the same
//! API as any extension.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::ops::{Aggregate, Compute, JoinKind};
use pipit_kernel::query::SMALL_VEC_MAX;

use pipit_syntax::aggregate::{aggregate, compile_aggregate_call};
use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::compile::{Compiler, Named, SetOp};
use pipit_syntax::error::{Error, ErrorCode, Unsupported};
use pipit_syntax::keywords::same_word;
use pipit_syntax::lexer::TokenKind;
use pipit_syntax::parser::Parser;
use pipit_syntax::window::compile_windows;

use crate::frontend::Rule;

/// Selecting and filtering rows.
#[expect(clippy::redundant_closure_for_method_calls, reason = "HRTB fn pointer coercion")]
pub const RELATIONAL: &[Rule] = &[
    Rule::source("from", |p| p.comma_list(parse_source), compile_from),
    Rule::stage("where", |p| p.expression(), |c, n| c.apply_filter(n)),
    Rule::stage("select", |p| p.comma_list(parse_aliased), |c, l| project(c, l, false)),
    Rule::stage("extend", |p| p.comma_list(parse_aliased), |c, l| project(c, l, true)),
    Rule::stage("drop", |p| p.comma_list(Parser::column_node), compile_drop),
    Rule::stage("rename", |p| p.comma_list(parse_renamed), |c, l| change_in_place(c, l, true)),
    Rule::stage("set", |p| p.comma_list(parse_assigned), |c, l| change_in_place(c, l, false)),
    Rule::stage(
        "order",
        |p| {
            p.expect_word("by")?;
            p.comma_list(Parser::ordered)
        },
        |c, l| c.apply_order_by(l, None),
    ),
    Rule::stage("limit", parse_limit, compile_limit),
    Rule::stage("as", |p| p.name_node(), compile_as),
    Rule::stage("union", parse_union, compile_union),
    Rule::stage("intersect", parse_distinct_sources, |c, l| {
        compile_set_op(c, l, SetOp::Intersect, false)
    }),
    Rule::stage("except", parse_distinct_sources, |c, l| {
        compile_set_op(c, l, SetOp::Except, false)
    }),
    Rule::stage("with", |p| p.with_list(true), |c, n| c.push_ctes(n)),
];

/// Aggregating rows, apart, so a registry without it doesn't pay for it.
pub const AGGREGATION: &[Rule] = &[Rule::stage("aggregate", parse_aggregate, compile_aggregate)];

/// Joining tables, apart, so a registry without it doesn't pay for it.
pub const JOINS: &[Rule] = &[
    Rule::stage(
        "join",
        |p| parse_join(p, false, false, true),
        |c, n| compile_join(c, JoinKind::Inner, n),
    ),
    Rule::stage(
        "inner",
        |p| parse_join(p, true, false, true),
        |c, n| compile_join(c, JoinKind::Inner, n),
    ),
    Rule::stage(
        "left",
        |p| parse_join(p, true, true, true),
        |c, n| compile_join(c, JoinKind::Left, n),
    ),
    Rule::stage(
        "cross",
        |p| parse_join(p, true, false, false),
        |c, s| c.apply_join(JoinKind::Inner, false, s, Node::empty(), Node::empty()),
    ),
];

// Stage parsers.

fn parse_as_name(parser: &mut Parser<'_>, node: Node, required: bool) -> Result<Node, Error> {
    if !parser.eat_word("as")? {
        if required {
            return Err(Error::new(ErrorCode::ExpectedAs, parser.current().span));
        }
        return Ok(node);
    }
    let name = parser.name_node()?;
    Ok(parser.list(Tag::Named, &[node, name]))
}

fn parse_source(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let source = if parser.current().kind == TokenKind::LeftParen {
        parser.subquery()?
    } else {
        parser.name_node()?
    };
    parse_as_name(parser, source, false)
}

fn parse_aliased(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let expr = parser.expression()?;
    parse_as_name(parser, expr, false)
}

fn parse_written(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let start = parser.token_start();
    let expr = parser.expression()?;
    if !parser.at_word("as") {
        return parser.written_name(expr, start);
    }
    parse_as_name(parser, expr, false)
}

fn parse_renamed(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let column = parser.column_node()?;
    parse_as_name(parser, column, true)
}

fn parse_assigned(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let name = parser.column_node()?;
    parser.expect(TokenKind::Equal)?;
    let expr = parser.expression()?;
    Ok(parser.list(Tag::Named, &[expr, name]))
}

fn parse_limit(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let count = parser.expression()?;
    let offset = if parser.eat_word("offset")? { parser.expression()? } else { Node::empty() };
    Ok(parser.list(Tag::List, &[count, offset]))
}

fn parse_aggregate(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let items = if parser.at_word("group") {
        parser.list(Tag::List, &[])
    } else {
        parser.comma_list(parse_written)?
    };
    let group_by = if parser.eat_word("group")? {
        parser.expect_word("by")?;
        parser.comma_list(parse_written)?
    } else {
        parser.list(Tag::List, &[])
    };
    Ok(parser.list(Tag::List, &[items, group_by]))
}

fn parse_join(
    parser: &mut Parser<'_>,
    require_join: bool,
    optional_outer: bool,
    conditioned: bool,
) -> Result<Node, Error> {
    if optional_outer {
        parser.eat_word("outer")?;
    }
    if require_join {
        parser.expect_word("join")?;
    }
    let source = parse_source(parser)?;
    if !conditioned {
        return Ok(source);
    }
    let (on, using) = if parser.eat_word("on")? {
        (parser.expression()?, parser.list(Tag::List, &[]))
    } else if parser.eat_word("using")? {
        let cols = parser.parens(|p| p.comma_list(Parser::name_node))?;
        (Node::empty(), cols)
    } else {
        return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
    };
    Ok(parser.list(Tag::List, &[source, on, using]))
}

fn parse_union(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let distinct = if parser.eat_word("all")? {
        Node::empty()
    } else if parser.at_word("distinct") {
        let token = parser.advance()?;
        Node::leaf(Tag::Word, token.span)
    } else {
        return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
    };
    let sources = parser.comma_list(parse_source)?;
    Ok(parser.list(Tag::List, &[distinct, sources]))
}

fn parse_distinct_sources(parser: &mut Parser<'_>) -> Result<Node, Error> {
    parser.expect_word("distinct")?;
    parser.comma_list(parse_source)
}

/// `FROM t [AS a], u [AS b], ...`: reads each source, cross-joining any after
/// the first.
fn compile_from(compiler: &mut Compiler<'_, '_>, list: Node) -> Result<(), Error> {
    compiler.apply_from(compiler.child(list, 0))?;
    for i in 1..list.child_count() {
        compiler.apply_join(
            JoinKind::Inner,
            false,
            compiler.child(list, i),
            Node::empty(),
            Node::empty(),
        )?;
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
                detail: TokenKind::LeftParen as u16,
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
fn compile_union(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    let is_distinct = !compiler.child(node, 0).is_empty();
    compile_set_op(compiler, compiler.child(node, 1), SetOp::UnionAll, is_distinct)
}

/// `AS a`: the columns in scope, named by alias `a`, the only one.
fn compile_as(compiler: &mut Compiler<'_, '_>, name: Node) -> Result<(), Error> {
    compiler.clear_aliases();
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    scope.extend_from_slice(compiler.scope)?;
    compiler.add_alias(name, scope, None)
}

/// `[INNER | LEFT [OUTER]] JOIN t ON c | USING (k)`.
fn compile_join(compiler: &mut Compiler<'_, '_>, kind: JoinKind, node: Node) -> Result<(), Error> {
    compiler.apply_join(
        kind,
        false,
        compiler.child(node, 0),
        compiler.child(node, 1),
        compiler.child(node, 2),
    )
}

/// `SELECT` (`extend == false`) or `EXTEND` (`extend == true`).
fn project(compiler: &mut Compiler<'_, '_>, list: Node, extend: bool) -> Result<(), Error> {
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
        scope.push(compiler.compile_named(item, &mut extension)?)?;
    }
    compiler.substitutions.retain(|_| false);
    compiler.apply_extension(extension)?;
    // A new table, as GoogleSQL's `SELECT` makes, which no alias names.
    compiler.scope = scope;
    if !extend {
        compiler.clear_aliases();
    }
    Ok(())
}

/// `DROP a, b`: removes every column named `a` or `b`. One must be left.
fn compile_drop(compiler: &mut Compiler<'_, '_>, list: Node) -> Result<(), Error> {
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

/// Renames, or sets the value of, the column each item of `list` names, in a
/// copy of the scope that replaces it once every item is done, so each item
/// sees the scope before the stage. `RENAME a AS b` names the column first,
/// and `SET a = b` second.
fn change_in_place(
    compiler: &mut Compiler<'_, '_>,
    list: Node,
    renames: bool,
) -> Result<(), Error> {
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
            column.column = compiler.compile_column(compiler.child(item, 0), &mut extension)?;
        }
    }
    compiler.apply_extension(extension)?;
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

/// `LIMIT expr OFFSET expr`: keeps the first `count` rows after skipping
/// `offset`.
fn compile_limit(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    let offset = compiler.child(node, 1);
    compiler.apply_limit(compiler.child(node, 0), (!offset.is_empty()).then_some(offset))
}

/// `AGGREGATE COUNT(*), SUM(a) GROUP BY k`: a row for each group of rows
/// with the same keys, or one for all rows with none, is the new scope: the
/// keys, then the aggregates, named as `count(*)` and `sum(a)`.
fn compile_aggregate(compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error> {
    let list = compiler.child(node, 0);
    let by = compiler.child(node, 1);
    let (keys, aggregates) = (by.child_count() as usize, list.child_count() as usize);
    let mut grouping = compiler.builder.group(keys, aggregates)?;
    let scope = SmallVec::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    let mut extension = compiler.builder.extend(keys + aggregates)?;
    for i in 0..by.child_count() {
        let item = compiler.child(by, i);
        let column = compiler.compile_named(item, &mut extension)?;
        compiler
            .builder
            .group_by(&mut grouping, column.column)
            .map_err(|e| compiler.at(e, item))?;
        scope.push(column)?;
    }
    for i in 0..list.child_count() {
        let (item, alias) = compiler.unalias(compiler.child(list, i));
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

    use pipit_syntax::ast::{Ast, Tag};
    use pipit_syntax::error::ErrorCode;
    use pipit_syntax::parser::parse_query;
    use pipit_syntax::registry::Registry;

    use super::*;

    static PIPESQL: crate::PipeSql = crate::PipeSql::new(&[RELATIONAL, AGGREGATION]);
    static REGISTRY: Registry = Registry::new(&[&PIPESQL]);

    /// Renders the tree as an s-expression.
    fn render(source: &str, ast: &Ast, index: u32) -> String {
        let node = ast.node(index);
        let (head, count) = match node.tag() {
            Tag::Query => {
                // Unwrap `Query(List(stages...), with)` so the rendered tree
                // keeps `(Query (FROM ...) ...)` (or `(With ... (Query ...))`).
                let list = ast.node(node.first_child());
                let with = ast.node(node.first_child() + 1);
                let children = (0..list.child_count())
                    .map(|i| render(source, ast, list.first_child() + i))
                    .collect::<Vec<_>>();
                let query = format!("(Query {})", children.join(" "));
                return if with.is_empty() {
                    query
                } else {
                    format!("(With {} {query})", render(source, ast, node.first_child() + 1))
                };
            }
            Tag::List => ("List".to_string(), node.child_count()),
            Tag::Call => ("Call".to_string(), node.child_count()),
            Tag::Case => ("Case".to_string(), node.child_count()),
            Tag::Custom => {
                let rule = PIPESQL.rule(node.custom_kind());
                (rule.keyword.to_uppercase(), 1)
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
            "(Query (FROM (List t)) (LIMIT (List 10 5)))"
        );
        // A qualified name is one name, spaces and all.
        assert_eq!(
            parse("FROM t |> WHERE t.a > u . b"),
            "(Query (FROM (List t)) (WHERE (Greater (Qualified t a) (Qualified u b))))"
        );
        assert_eq!(parse("FROM t |> LIMIT 1"), "(Query (FROM (List t)) (LIMIT (List 1 )))");
        assert_eq!(
            parse("FROM t |> ORDER BY a NULLS LAST, b DESC NULLS FIRST"),
            "(Query (FROM (List t)) (ORDER (List (ASC NULLS LAST a) (DESC NULLS FIRST b))))"
        );
        assert_eq!(
            parse("FROM t |> ORDER BY a, b + 1 DESC |> LIMIT 10"),
            "(Query (FROM (List t)) (ORDER (List (ASC a) (DESC (Add b 1)))) (LIMIT (List 10 )))"
        );
        assert_eq!(
            parse("FROM t |> SELECT a AS b, c |> RENAME b as d |> SET a = b"),
            "(Query (FROM (List t)) (SELECT (List (Named a b) c)) (RENAME (List (Named b d))) \
             (SET (List (Named b a))))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*), sum(x) group by a, b"),
            "(Query (FROM (List t)) (AGGREGATE (List (List (Named (Call count *) count(*)) \
             (Named (Call sum x) sum(x))) (List a b))))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*)"),
            "(Query (FROM (List t)) (AGGREGATE (List (List (Named (Call count *) count(*))) (List ))))"
        );
        assert_eq!(
            parse("FROM t |> AGGREGATE count(*) AS n GROUP BY a AS k"),
            "(Query (FROM (List t)) (AGGREGATE (List (List (Named (Call count *) n)) (List (Named a k)))))"
        );
        assert_eq!(
            parse("FROM t |> WITH a AS (FROM t), |> SELECT a"),
            "(Query (FROM (List t)) (WITH (List (Named (Query (FROM (List t))) a))) (SELECT (List a)))"
        );
        assert_eq!(
            parse("FROM (WITH a AS (FROM t) FROM a) AS s"),
            "(Query (FROM (List (Named (With (List (Named (Query (FROM (List t))) a)) (Query (FROM (List a)))) s))))"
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
