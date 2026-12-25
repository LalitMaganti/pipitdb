//! Parses plain SQL (`SELECT ...`, set operations, `ORDER BY`, `LIMIT`) into
//! `Tag::Select` nodes in the shared `pipit_syntax` AST.

use pipit_syntax::ast::{Node, Tag};
use pipit_syntax::error::{Error, ErrorCode, Span};
use pipit_syntax::keywords::same_word;
use pipit_syntax::lexer::{Token, TokenKind};
use pipit_syntax::parser::{Parser, leaf};

/// Join kind encoded in a join node's first child (`Tag::Integer`, `len == 0`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SqlJoinKind {
    Inner = 0,
    Left = 1,
    Right = 2,
}

/// Set operation kind encoded in a set-op node's first child.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SqlSetOp {
    UnionAll = 0,
    UnionDistinct = 1,
    Intersect = 2,
    Except = 3,
}

/// Words that cannot be used as an implicit alias (without `AS`) after a
/// `SELECT` expression.
const SELECT_CLAUSE_WORDS: &[&[u8]] = &[
    b"from",
    b"where",
    b"group",
    b"having",
    b"order",
    b"limit",
    b"offset",
    b"union",
    b"intersect",
    b"except",
    b"as",
    b"into",
    b"window",
];

/// Words that cannot be used as an implicit alias (without `AS`) after a
/// table reference in `FROM` or `JOIN`.
const FROM_CLAUSE_WORDS: &[&[u8]] = &[
    b"where",
    b"group",
    b"having",
    b"order",
    b"limit",
    b"offset",
    b"union",
    b"intersect",
    b"except",
    b"join",
    b"inner",
    b"left",
    b"right",
    b"cross",
    b"full",
    b"natural",
    b"outer",
    b"on",
    b"using",
    b"as",
    b"set",
    b"window",
];

/// Parses a SQL query (`SELECT ...`, set operations, trailing `ORDER BY` and
/// `LIMIT`) into a `Tag::List` node.
///
/// Node shapes (distinguished by `child_count()`):
/// - `6`: `[distinct, select_list, from_list, where_expr, group_by_list, having_expr]`
/// - `3`: `[set_op, left, right]`
/// - `2`: `[body, trailing]` where `trailing` is `[order_by_list, limit_expr, offset_expr]`
pub(crate) fn parse_sql(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let body = parse_set_op(parser)?;
    let trailing = parse_trailing(parser)?;
    if trailing.is_empty() && body.tag() == Tag::List {
        return Ok(body);
    }
    Ok(parser.list(Tag::List, &[body, trailing]))
}

/// Parses `term ((UNION [ALL | DISTINCT] | EXCEPT [DISTINCT]) term)*`.
fn parse_set_op(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let mut left = parse_intersect(parser)?;
    loop {
        let op = if parser.at_word("union") {
            parser.advance()?;
            if parser.at_word("all") {
                parser.advance()?;
                SqlSetOp::UnionAll
            } else {
                if parser.at_word("distinct") {
                    parser.advance()?;
                }
                SqlSetOp::UnionDistinct
            }
        } else if parser.at_word("except") {
            parser.advance()?;
            if parser.at_word("distinct") {
                parser.advance()?;
            }
            SqlSetOp::Except
        } else {
            return Ok(left);
        };
        let right = parse_intersect(parser)?;
        let tag = marker(op as u32);
        left = parser.list(Tag::List, &[tag, left, right]);
    }
}

/// Parses `primary (INTERSECT [DISTINCT] primary)*`.
fn parse_intersect(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let mut left = parse_primary(parser)?;
    while parser.at_word("intersect") {
        parser.advance()?;
        if parser.at_word("distinct") {
            parser.advance()?;
        }
        let right = parse_primary(parser)?;
        let tag = marker(SqlSetOp::Intersect as u32);
        left = parser.list(Tag::List, &[tag, left, right]);
    }
    Ok(left)
}

/// Parses either a single `SELECT ...` block or a parenthesized `( query )`.
fn parse_primary(parser: &mut Parser<'_>) -> Result<Node, Error> {
    if parser.current().kind == TokenKind::LeftParen {
        return parser.subquery();
    }
    parse_select_block(parser)
}

/// Parses `SELECT [DISTINCT|ALL] items [FROM ...] [WHERE ...] [GROUP BY ...] [HAVING ...]`.
fn parse_select_block(parser: &mut Parser<'_>) -> Result<Node, Error> {
    if !parser.at_word("select") {
        return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
    }
    parser.advance()?;
    let distinct = if parser.at_word("distinct") {
        let token = parser.advance()?;
        Node::leaf(Tag::Word, token.span)
    } else {
        if parser.at_word("all") {
            parser.advance()?;
        }
        Node::empty()
    };
    let select_list =
        parser.items(Tag::List, TokenKind::Comma, &mut |parser, _| parse_select_item(parser))?;
    let from = if parser.at_word("from") {
        parser.advance()?;
        parse_from(parser)?
    } else {
        parser.list(Tag::List, &[])
    };
    let where_expr = if parser.at_word("where") {
        parser.advance()?;
        parser.expression()?
    } else {
        Node::empty()
    };
    let group_by = if parser.at_word("group") {
        parser.advance()?;
        if !parser.at_word("by") {
            return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
        }
        parser.advance()?;
        parser.items(Tag::List, TokenKind::Comma, &mut |parser, _| parser.expression())?
    } else {
        parser.list(Tag::List, &[])
    };
    let having = if parser.at_word("having") {
        parser.advance()?;
        parser.expression()?
    } else {
        Node::empty()
    };
    Ok(parser.list(Tag::List, &[distinct, select_list, from, where_expr, group_by, having]))
}

/// Parses one `SELECT` item: `*`, `t.*`, `expr [[AS] alias]`.
fn parse_select_item(parser: &mut Parser<'_>) -> Result<Node, Error> {
    if parser.current().kind == TokenKind::Star {
        let token = parser.advance()?;
        return Ok(Node::leaf(Tag::Star, token.span));
    }
    let start_tok = parser.current();
    let start = start_tok.span.start - u32::from(start_tok.kind == TokenKind::Quoted);
    let expr = parser.expression()?;
    if let Some(alias) = parse_optional_alias(parser, SELECT_CLAUSE_WORDS)? {
        return Ok(parser.list(Tag::Named, &[expr, alias]));
    }
    if matches!(expr.tag(), Tag::Name | Tag::Qualified) {
        return Ok(expr);
    }
    // Name unaliased expressions as written, just like PipeSQL's `Written`.
    let end = parser.previous_end();
    let span = Span { start, len: end - start };
    if core::str::from_utf8(parser.bytes(span)).is_ok() {
        let name = leaf(Token { kind: TokenKind::Identifier, span })?;
        return Ok(parser.list(Tag::Named, &[expr, name]));
    }
    Ok(expr)
}

/// Parses `FROM` table references: comma joins and `[INNER|LEFT|RIGHT|CROSS] JOIN`.
fn parse_from(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let mut entries = [Node::empty(); 64];
    let mut count = 0usize;
    *at_mut!(entries, count) = parse_table_source(parser)?;
    count += 1;
    loop {
        if parser.current().kind == TokenKind::Comma {
            if count == entries.len() {
                return Err(Error::new(ErrorCode::ListTooLong, parser.current().span));
            }
            parser.advance()?;
            let source = parse_table_source(parser)?;
            let empty_using = parser.list(Tag::List, &[]);
            *at_mut!(entries, count) = parser.list(
                Tag::List,
                &[marker(SqlJoinKind::Inner as u32), source, Node::empty(), empty_using],
            );
            count += 1;
            continue;
        }
        let Some((kind, cross)) = parse_join_keyword(parser)? else {
            break;
        };
        if count == entries.len() {
            return Err(Error::new(ErrorCode::ListTooLong, parser.current().span));
        }
        let source = parse_table_source(parser)?;
        let (on, using) = if cross {
            (Node::empty(), parser.list(Tag::List, &[]))
        } else if parser.at_word("on") {
            parser.advance()?;
            (parser.expression()?, parser.list(Tag::List, &[]))
        } else if parser.at_word("using") {
            parser.advance()?;
            parser.expect(TokenKind::LeftParen)?;
            let cols = parser.items(Tag::List, TokenKind::Comma, &mut |parser, _| {
                Ok(Node::leaf(Tag::Name, parser.name()?.span))
            })?;
            parser.expect(TokenKind::RightParen)?;
            (Node::empty(), cols)
        } else {
            return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
        };
        *at_mut!(entries, count) =
            parser.list(Tag::List, &[marker(kind as u32), source, on, using]);
        count += 1;
    }
    Ok(parser.list(Tag::List, at!(entries, ..count)))
}

/// Parses `[INNER | LEFT [OUTER] | RIGHT [OUTER] | CROSS] JOIN`, returning
/// `(kind, is_cross)`.
fn parse_join_keyword(parser: &mut Parser<'_>) -> Result<Option<(SqlJoinKind, bool)>, Error> {
    if parser.at_word("join") {
        parser.advance()?;
        return Ok(Some((SqlJoinKind::Inner, false)));
    }
    if parser.at_word("inner") {
        parser.advance()?;
        expect_word(parser, "join")?;
        return Ok(Some((SqlJoinKind::Inner, false)));
    }
    if parser.at_word("cross") {
        parser.advance()?;
        expect_word(parser, "join")?;
        return Ok(Some((SqlJoinKind::Inner, true)));
    }
    if parser.at_word("left") || parser.at_word("right") {
        let kind = if parser.at_word("left") { SqlJoinKind::Left } else { SqlJoinKind::Right };
        parser.advance()?;
        if parser.at_word("outer") {
            parser.advance()?;
        }
        expect_word(parser, "join")?;
        return Ok(Some((kind, false)));
    }
    Ok(None)
}

/// Parses a table name or parenthesized subquery, with optional `[AS] alias`.
fn parse_table_source(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let source = if parser.current().kind == TokenKind::LeftParen {
        parser.subquery()?
    } else {
        Node::leaf(Tag::Name, parser.name()?.span)
    };
    if let Some(alias) = parse_optional_alias(parser, FROM_CLAUSE_WORDS)? {
        return Ok(parser.list(Tag::Named, &[source, alias]));
    }
    Ok(source)
}

/// Parses an optional `[AS] alias`, rejecting `forbidden` clause keywords when
/// `AS` is omitted.
fn parse_optional_alias(
    parser: &mut Parser<'_>,
    forbidden: &[&[u8]],
) -> Result<Option<Node>, Error> {
    if parser.at_word("as") {
        parser.advance()?;
        return Ok(Some(Node::leaf(Tag::Name, parser.name()?.span)));
    }
    let current = parser.current();
    let is_alias = match current.kind {
        TokenKind::Quoted => true,
        TokenKind::Identifier => {
            let text = parser.text(current);
            !forbidden.iter().any(|word| same_word(text, word))
        }
        _ => false,
    };
    if !is_alias {
        return Ok(None);
    }
    Ok(Some(Node::leaf(Tag::Name, parser.name()?.span)))
}

/// Parses optional trailing `ORDER BY ...` and `LIMIT expr [OFFSET expr]`.
fn parse_trailing(parser: &mut Parser<'_>) -> Result<Node, Error> {
    let order_by = if parser.at_word("order") {
        parser.advance()?;
        expect_word(parser, "by")?;
        parser.items(Tag::List, TokenKind::Comma, &mut |parser, _| parser.ordered())?
    } else {
        parser.list(Tag::List, &[])
    };
    let (limit, offset) = if parser.at_word("limit") {
        parser.advance()?;
        let limit = parser.expression()?;
        let offset = if parser.at_word("offset") {
            parser.advance()?;
            parser.expression()?
        } else {
            Node::empty()
        };
        (limit, offset)
    } else {
        (Node::empty(), Node::empty())
    };
    if order_by.child_count() == 0 && limit.is_empty() {
        return Ok(Node::empty());
    }
    Ok(parser.list(Tag::List, &[order_by, limit, offset]))
}

/// Consumes `word` (ignoring case) or returns `ExpectedWord`.
fn expect_word(parser: &mut Parser<'_>, word: &str) -> Result<(), Error> {
    if !parser.at_word(word) {
        return Err(Error::new(ErrorCode::ExpectedWord, parser.current().span));
    }
    parser.advance()?;
    Ok(())
}

/// Encodes a small enum discriminant as a non-empty `Tag::Integer` leaf.
fn marker(value: u32) -> Node {
    Node::leaf(Tag::Integer, Span { start: value, len: 0 })
}
