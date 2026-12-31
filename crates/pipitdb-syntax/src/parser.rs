//! Parses query text into an `Ast`.
//!
//! `Parser` is the cursor over tokens that every part of the grammar uses, and
//! writes the tree.

use crate::ast::{Ast, CteMaterialization, DATA_MAX, Node, Nodes, Operator, Tag};
use crate::error::{Error, ErrorCode, Span};
use crate::keywords::same_word;
use crate::lexer::{Lexer, Token, TokenKind};
use crate::registry::Registry;
use pipit_kernel::containers::SpillVec;
use pipit_kernel::memory::Env;
use pipit_kernel::query::build_setting;

/// How deeply operators, parentheses and calls can nest: by default as
/// deeply as DuckDB's parser allows. Each waiting argument counts as a
/// level. Compiling takes up to about 500 bytes of stack a level. Set at
/// build time with `PIPIT_NESTING_MAX`.
pub const NESTING_MAX: usize = build_setting(option_env!("PIPIT_NESTING_MAX"), 1000);

const _: () = assert!(NESTING_MAX >= 2, "PIPIT_NESTING_MAX must be at least 2");

/// How many stages a query, or items a list, can have: as many as a node
/// can count.
pub const LIST_MAX: usize = DATA_MAX as usize;

/// How many items of a list are gathered in place, as most lists have no
/// more. A longer list's are gathered in memory from the `Env`.
const LIST_INLINE: usize = 64;

/// The most queries nested in one another, by parentheses or by `WITH`
/// queries reading those before them. Parsing and compiling each takes a few
/// kilobytes of stack.
pub const QUERIES_NESTED_MAX: usize = 64;

/// Parses `source` as a query, with the stages in `registry`: maybe after
/// `WITH`, which names queries it can read.
pub fn parse_query<'a>(
    env: &'a Env,
    registry: &'a Registry,
    source: &'a [u8],
) -> Result<Ast, Error> {
    let mut parser = Parser::new(env, source)?;
    parser.registry = Some(registry);
    let root = parser.root_query();
    parser.finish(root)
}

/// Parses the next semicolon-delimited query in `source` starting at byte
/// `offset`, skipping any empty statements. Returns `Ok(None)` when no more
/// statements remain, or `Ok(Some((ast, next_offset)))` where all spans in
/// `ast` (and any error) are byte offsets into the full `source`.
pub fn parse_next_query<'a>(
    env: &'a Env,
    registry: &'a Registry,
    source: &'a [u8],
    offset: u32,
) -> Result<Option<(Ast, u32)>, Error> {
    let mut parser = Parser::new_at(env, source, offset)?;
    parser.registry = Some(registry);
    while parser.current().kind == TokenKind::Semicolon {
        parser.advance()?;
    }
    if parser.current().kind == TokenKind::End {
        return Ok(None);
    }
    let root = parser.query()?;
    let next_offset = match parser.current().kind {
        // Stop at `;` without lexing past it so a lex error in a later
        // statement doesn't fail this one.
        TokenKind::Semicolon => parser.current().span.start + parser.current().span.len,
        TokenKind::End => parser.current().span.start,
        _ => return Err(Error::new(ErrorCode::UnexpectedToken, parser.current().span)),
    };
    let ast = parser.finish(Ok(root))?;
    Ok(Some((ast, next_offset)))
}

/// Parses `source` as a single expression.
pub fn parse_expression(env: &Env, source: &[u8]) -> Result<Ast, Error> {
    let mut parser = Parser::new(env, source)?;
    let root = parser.expression().and_then(|root| parser.end(root));
    parser.finish(root)
}

pub struct Parser<'a> {
    /// What the tree's blocks, and lists too long for the stack, come from.
    env: &'a Env,
    /// The query's text.
    source: &'a [u8],
    /// The tokens of `source`.
    lexer: Lexer<'a>,
    /// The token the parser is on.
    current: Token,
    /// The tree's nodes so far.
    nodes: Nodes,
    /// The first error found, once there is one.
    failed: Option<Error>,
    /// The stages queries can have, if it parses queries.
    registry: Option<&'a Registry>,
    /// How many queries it's in, each within the last.
    queries: usize,
    /// Whether any `OVER (...)` window expression was parsed.
    has_window: bool,
}

impl<'a> Parser<'a> {
    pub(crate) fn new(env: &'a Env, source: &'a [u8]) -> Result<Parser<'a>, Error> {
        Parser::new_at(env, source, 0)
    }

    pub(crate) fn new_at(env: &'a Env, source: &'a [u8], offset: u32) -> Result<Parser<'a>, Error> {
        let mut lexer = Lexer::new_at(source, offset)?;
        let current = lexer.next_token()?;
        let nodes = Nodes::new(env)
            .map_err(|_| Error::new(ErrorCode::OutOfMemory, Span { start: 0, len: 1 }))?;
        Ok(Parser {
            env,
            source,
            lexer,
            current,
            nodes,
            failed: None,
            registry: None,
            queries: 0,
            has_window: false,
        })
    }

    /// The token the parser is on.
    pub fn current(&self) -> Token {
        self.current
    }

    /// Moves to the next token and returns the one it was on.
    pub fn advance(&mut self) -> Result<Token, Error> {
        let token = self.current;
        self.current = self.lexer.next_token()?;
        Ok(token)
    }

    /// Moves past the current token if it is `kind`, and fails otherwise.
    #[inline(never)]
    pub fn expect(&mut self, kind: TokenKind) -> Result<Token, Error> {
        if self.current.kind != kind {
            return Err(Error::expected(kind, self.current.span));
        }
        self.advance()
    }

    pub fn bytes(&self, span: Span) -> &'a [u8] {
        let start = span.start as usize;
        at!(self.source, start..start + span.len as usize)
    }

    pub fn text(&self, token: Token) -> &'a [u8] {
        self.bytes(token.span)
    }

    /// Where the token before `current` ended in `source`.
    pub(crate) fn previous_end(&self) -> u32 {
        self.lexer.previous_end()
    }

    /// Writes `children` to the tree, next to each other, and returns their
    /// parent, which is not in the tree yet.
    #[inline(never)]
    pub fn operation(&mut self, tag: Tag, operator: Operator, children: &[Node]) -> Node {
        Node::operation(tag, operator, self.write(children))
    }

    /// Writes `nodes` to the tree, next to each other, and returns the index
    /// of the first.
    #[inline(never)]
    pub fn write(&mut self, nodes: &[Node]) -> u32 {
        let first = self.nodes.len();
        for &node in nodes {
            self.push(node);
        }
        first
    }

    pub fn node_count(&self) -> u32 {
        self.nodes.len()
    }

    /// Returns `root` if the parser is at the end of the source.
    fn end(&self, root: Node) -> Result<Node, Error> {
        if self.current.kind != TokenKind::End {
            return Err(Error::new(ErrorCode::UnexpectedToken, self.current.span));
        }
        Ok(root)
    }

    /// Writes `root` to the tree, last, and returns the tree. Running out of
    /// memory comes first, as the parse went on past it.
    pub(crate) fn finish(mut self, root: Result<Node, Error>) -> Result<Ast, Error> {
        if let Ok(root) = root {
            self.push(root);
        }
        if let Some(error) = self.failed {
            return Err(error);
        }
        root?;
        Ok(Ast::new(self.nodes, self.has_window))
    }

    /// If the next block can't be had, later nodes overwrite the last block,
    /// which is safe as `finish` then fails, so the tree is never read.
    fn push(&mut self, node: Node) {
        self.nodes.push(node);
        if self.nodes.needs_block()
            && let Err(code) = self.nodes.grow(self.env)
        {
            self.failed.get_or_insert(Error::new(code, self.current.span));
        }
    }
}

// Expressions: Pratt parsing, with an explicit stack instead of recursion.
// Finished operands wait on the stack as nodes not yet in the tree. An
// operator's operands are written to the tree together, so they end up next
// to each other, as the tree needs.

// Binding powers: higher binds tighter. A binary operator with power `p`
// parses its right operand at `p + 1`, so equal operators group to the left.
const OR: u8 = 1;
const AND: u8 = 3;
const NOT: u8 = 5;
const COMPARISON: u8 = 7;
const SUM: u8 = 9;
const PRODUCT: u8 = 11;
const NEGATE: u8 = 13;

const TOKEN_KIND_COUNT: usize = TokenKind::End as usize + 1;

/// The binary operator each token kind stands for, and its binding power.
/// Keywords, such as `AND`, are identifiers, so they have their own table.
static INFIX: [Option<(Operator, u8)>; TOKEN_KIND_COUNT] = infix();

const fn infix() -> [Option<(Operator, u8)>; TOKEN_KIND_COUNT] {
    let mut infix = [None; TOKEN_KIND_COUNT];
    infix[TokenKind::Equal as usize] = Some((Operator::Equal, COMPARISON));
    infix[TokenKind::NotEqual as usize] = Some((Operator::NotEqual, COMPARISON));
    infix[TokenKind::Less as usize] = Some((Operator::Less, COMPARISON));
    infix[TokenKind::LessEqual as usize] = Some((Operator::LessEqual, COMPARISON));
    infix[TokenKind::Greater as usize] = Some((Operator::Greater, COMPARISON));
    infix[TokenKind::GreaterEqual as usize] = Some((Operator::GreaterEqual, COMPARISON));
    infix[TokenKind::Plus as usize] = Some((Operator::Add, SUM));
    infix[TokenKind::Minus as usize] = Some((Operator::Subtract, SUM));
    infix[TokenKind::Concat as usize] = Some((Operator::Concat, SUM));
    infix[TokenKind::Star as usize] = Some((Operator::Multiply, PRODUCT));
    infix[TokenKind::Slash as usize] = Some((Operator::Divide, PRODUCT));
    infix[TokenKind::Percent as usize] = Some((Operator::Modulo, PRODUCT));
    infix
}

const KEYWORD_COUNT: usize = Keyword::End as usize + 1;

/// The operator each keyword after an operand stands for, and its binding
/// power. `IS` stands for `IsNull`, as it starts `IS [NOT] NULL`.
static KEYWORD_INFIX: [Option<(Operator, u8)>; KEYWORD_COUNT] = keyword_infix();

const fn keyword_infix() -> [Option<(Operator, u8)>; KEYWORD_COUNT] {
    let mut infix = [None; KEYWORD_COUNT];
    infix[Keyword::And as usize] = Some((Operator::And, AND));
    infix[Keyword::Or as usize] = Some((Operator::Or, OR));
    infix[Keyword::Like as usize] = Some((Operator::Like, COMPARISON));
    infix[Keyword::Is as usize] = Some((Operator::IsNull, COMPARISON));
    infix[Keyword::In as usize] = Some((Operator::In, COMPARISON));
    infix[Keyword::Between as usize] = Some((Operator::Between, COMPARISON));
    // `x NOT IN (...)`, `x NOT LIKE p` and `x NOT BETWEEN a AND b`.
    infix[Keyword::Not as usize] = Some((Operator::Not, COMPARISON));
    infix
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Keyword {
    None,
    And,
    Or,
    Not,
    Like,
    Is,
    In,
    Between,
    Distinct,
    Case,
    When,
    Then,
    Else,
    Null,
    True,
    False,
    Exists,
    End,
}

#[derive(Clone, Copy)]
enum Pending {
    /// A unary operator, waiting for its operand.
    Unary(Operator),
    /// A binary operator and its left operand, waiting for its right.
    Binary(Operator, Node),
    /// `a || b`, waiting for its right operand; keeps `||`'s span for the call.
    Concat(Node, Span),
    /// A `(`, waiting for the expression in it and its `)`.
    Parenthesis,
    /// A call's name, waiting for its first argument.
    Call(Node),
    /// An argument of a call, waiting for the next, or the `)`.
    Argument(Node),
    /// A `CASE`, its parts on the frames above it.
    Case,
    /// A part of a `CASE`, and the keyword that ended it.
    CasePart(Node, Keyword),
}

/// What a part of a call or `CASE` ending did.
enum Ended {
    /// Another part follows.
    Next,
    /// The call or `CASE` closed, and the binding power to go back to.
    Closed(Node, u8),
    /// It wasn't part of one.
    No,
}

/// What a token in operand position does: gives an operand, or starts
/// something that waits on the stack for one.
enum Step {
    Operand(Node),
    Push(Pending, u8),
}

/// An operator, `(` or call waiting for its operand, and the binding power to
/// go back to once it has it.
#[derive(Clone, Copy)]
struct Frame {
    pending: Pending,
    min_power: u8,
}

/// How many frames are held in place: as many as most expressions nest, so
/// parsing them allocates nothing.
const FRAMES_INLINE: usize = 64;

/// The frames waiting for operands, the innermost last. The parser doesn't
/// recurse, so its depth costs memory, not stack.
struct Stack<'e> {
    frames: SpillVec<'e, Frame, FRAMES_INLINE>,
}

impl<'e> Stack<'e> {
    fn new(env: &'e Env) -> Stack<'e> {
        Stack { frames: SpillVec::new(env, NESTING_MAX) }
    }

    fn push(&mut self, pending: Pending, min_power: u8, token: Token) -> Result<(), Error> {
        if self.frames.len() == NESTING_MAX {
            return Err(Error::new(ErrorCode::NestingTooDeep, token.span));
        }
        Ok(self.frames.push(Frame { pending, min_power })?)
    }

    /// The frames, bottom first.
    fn frames(&self) -> &[Frame] {
        &self.frames
    }

    /// Keeps the bottom `depth` frames.
    fn truncate(&mut self, depth: usize) {
        self.frames.truncate(depth);
    }
}

impl Parser<'_> {
    /// Parses an expression, stopping at the first token that can't continue
    /// it. Returns its root, which is not in the tree yet.
    pub fn expression(&mut self) -> Result<Node, Error> {
        let mut stack = Stack::new(self.env);
        let mut min_power = 0;
        'operand: loop {
            let token = self.advance()?;
            let mut operand = match self.prefix(token)? {
                Step::Operand(operand) => operand,
                Step::Push(pending, power) => {
                    self.push_pending(&mut stack, pending, min_power, token)?;
                    min_power = power;
                    continue;
                }
            };
            loop {
                if let Some((operator, power)) = self.infix(self.current())
                    && power > min_power
                {
                    operand = match operator {
                        Operator::IsNull => self.is_null(operand)?,
                        Operator::In => self.in_list(operand)?,
                        Operator::Not => {
                            let not = self.negated_test()?;
                            stack.push(Pending::Unary(Operator::Not), min_power, not)?;
                            min_power = COMPARISON - 1;
                            continue;
                        }
                        _ => {
                            let token = self.advance()?;
                            let pending = if operator == Operator::Concat {
                                Pending::Concat(operand, token.span)
                            } else {
                                Pending::Binary(operator, operand)
                            };
                            stack.push(pending, min_power, token)?;
                            min_power = power + 1;
                            continue 'operand;
                        }
                    };
                    continue;
                }
                let Some(&frame) = stack.frames().last() else { return Ok(operand) };
                match self.end_part(&mut stack, frame, operand)? {
                    Ended::Next => {
                        min_power = 0;
                        continue 'operand;
                    }
                    Ended::Closed(closed, power) => {
                        (operand, min_power) = (closed, power);
                        continue;
                    }
                    Ended::No => {}
                }
                stack.truncate(stack.frames().len() - 1);
                min_power = frame.min_power;
                if let Pending::Binary(Operator::Between, tested) = frame.pending {
                    min_power = self.between_and(&mut stack, tested, operand, min_power)?;
                    continue 'operand;
                }
                operand = self.reduce(frame.pending, operand)?;
            }
        }
    }

    /// The `AND` of `tested BETWEEN low AND high`, from the `AND`: waits for
    /// `high` as the right of `tested >= low AND tested <= high`, at the
    /// binding power it returns.
    fn reduce(&mut self, pending: Pending, operand: Node) -> Result<Node, Error> {
        Ok(match pending {
            Pending::Unary(operator) => self.operation(Tag::Unary, operator, &[operand]),
            Pending::Concat(left, span) => {
                Node::list(Tag::Call, 3, self.write(&[Node::leaf(Tag::Name, span), left, operand]))
            }
            Pending::Binary(operator, left) => {
                self.operation(Tag::Binary, operator, &[left, operand])
            }
            Pending::Parenthesis => {
                self.expect(TokenKind::RightParen)?;
                operand
            }
            Pending::Call(_) | Pending::Argument(_) | Pending::Case | Pending::CasePart(..) => {
                pipit_kernel::failed!()
            }
        })
    }

    fn between_and(
        &mut self,
        stack: &mut Stack<'_>,
        tested: Node,
        low: Node,
        min_power: u8,
    ) -> Result<u8, Error> {
        let and = self.advance()?;
        if self.keyword(and) != Keyword::And {
            return Err(Error::new(ErrorCode::ExpectedWord, and.span));
        }
        let low = self.operation(Tag::Binary, Operator::GreaterEqual, &[tested, low]);
        stack.push(Pending::Binary(Operator::And, low), min_power, and)?;
        stack.push(Pending::Binary(Operator::LessEqual, tested), COMPARISON, and)?;
        Ok(COMPARISON)
    }

    /// The `NOT` of `x NOT IN (...)`, `x NOT LIKE p` or `x NOT BETWEEN a AND
    /// b`, which negates the test after it: an error if there's none.
    fn negated_test(&mut self) -> Result<Token, Error> {
        let not = self.advance()?;
        let tested = self.infix(self.current()).map(|(tested, _)| tested);
        if !matches!(tested, Some(Operator::In | Operator::Like | Operator::Between)) {
            return Err(Error::new(ErrorCode::UnexpectedToken, self.current().span));
        }
        Ok(not)
    }

    /// `operand IN (1, -2, 'a')`, from the `IN`. The list holds literals
    /// only.
    fn in_list(&mut self, operand: Node) -> Result<Node, Error> {
        self.advance()?;
        let rhs = self.parens(|parser| {
            if parser.starts_subquery() {
                return parser.query();
            }
            parser.comma_list(|parser| {
                let negative = parser.current().kind == TokenKind::Minus;
                if negative {
                    parser.advance()?;
                }
                let null = !negative && parser.at_word("null");
                let token = parser.advance()?;
                let number = matches!(token.kind, TokenKind::Integer | TokenKind::Float);
                if !number && !null && (negative || token.kind != TokenKind::String) {
                    return Err(Error::new(ErrorCode::ExpectedExpression, token.span));
                }
                let item = if null { Node::leaf(Tag::Word, token.span) } else { leaf(token)? };
                Ok(if negative {
                    parser.operation(Tag::Unary, Operator::Negate, &[item])
                } else {
                    item
                })
            })
        })?;
        Ok(self.operation(Tag::Binary, Operator::In, &[operand, rhs]))
    }

    /// `operand IS NULL` or `operand IS NOT NULL`, from the `IS`.
    fn is_null(&mut self, operand: Node) -> Result<Node, Error> {
        self.advance()?;
        let not = self.at_keyword(Keyword::Not);
        if not {
            self.advance()?;
        }
        if !self.at_keyword(Keyword::Null) {
            return Err(Error::new(ErrorCode::ExpectedWord, self.current().span));
        }
        self.advance()?;
        let operator = if not { Operator::IsNotNull } else { Operator::IsNull };
        Ok(self.operation(Tag::Unary, operator, &[operand]))
    }

    /// Pops a call or `CASE` and its parts off `stack`, writes them to the
    /// tree followed by `last` (and an empty `ELSE` when `empty_else`), and
    /// returns the list node and the binding power to go back to.
    #[inline(never)]
    fn close_list(
        &mut self,
        stack: &mut Stack<'_>,
        tag: Tag,
        last: Node,
        empty_else: bool,
    ) -> (Node, u8) {
        let frames = stack.frames();
        let mut start = frames.len() - 1;
        while matches!(at!(frames, start).pending, Pending::Argument(_) | Pending::CasePart(..)) {
            start -= 1;
        }
        let power = at!(frames, start).min_power;
        let first_child = self.node_count();
        for frame in at!(frames, start..) {
            if let Pending::Call(node) | Pending::Argument(node) | Pending::CasePart(node, _) =
                frame.pending
            {
                self.push(node);
            }
        }
        self.push(last);
        if empty_else {
            self.push(Node::empty());
        }
        stack.truncate(start);
        (Node::list(tag, self.node_count() - first_child, first_child), power)
    }

    /// Pushes `pending`, from `token`, going back to `min_power` once it has
    /// its operand.
    fn push_pending(
        &mut self,
        stack: &mut Stack<'_>,
        pending: Pending,
        min_power: u8,
        token: Token,
    ) -> Result<(), Error> {
        // `DISTINCT` only starts a call's argument.
        let top = stack.frames().last().map(|top| top.pending);
        if let Pending::Unary(Operator::Distinct) = pending
            && !matches!(top, Some(Pending::Call(_) | Pending::Argument(_)))
        {
            return Err(Error::new(ErrorCode::ExpectedExpression, token.span));
        }
        stack.push(pending, min_power, token)?;
        // A `CASE` without a subject starts with `WHEN`. Its subject is empty,
        // where its first condition starts, so errors about it are there.
        if let Pending::Case = pending
            && self.at_keyword(Keyword::When)
        {
            let token = self.advance()?;
            let subject = Node::leaf(Tag::Name, Span { start: self.current().span.start, len: 0 });
            stack.push(Pending::CasePart(subject, Keyword::When), 0, token)?;
        }
        Ok(())
    }

    /// Ends `operand` as an argument of the call, or a part of the `CASE`,
    /// that `frame`, the top of `stack`, is part of, at the token after it:
    /// another follows, or the call or `CASE` closes.
    fn end_part(
        &mut self,
        stack: &mut Stack<'_>,
        frame: Frame,
        operand: Node,
    ) -> Result<Ended, Error> {
        match frame.pending {
            Pending::Case | Pending::CasePart(..) => {
                let token = self.advance()?;
                let keyword = self.keyword(token);
                // What may end this part, by what ended the one before: the
                // subject, a condition, a value, or what `ELSE` gives.
                let before = match frame.pending {
                    Pending::CasePart(_, keyword) => keyword,
                    _ => Keyword::Case,
                };
                let allowed = match before {
                    Keyword::Case => keyword == Keyword::When,
                    Keyword::When => keyword == Keyword::Then,
                    Keyword::Then => {
                        matches!(keyword, Keyword::When | Keyword::Else | Keyword::End)
                    }
                    _ => keyword == Keyword::End,
                };
                if !allowed {
                    return Err(Error::new(ErrorCode::ExpectedWord, token.span));
                }
                if keyword != Keyword::End {
                    stack.push(Pending::CasePart(operand, keyword), 0, token)?;
                    return Ok(Ended::Next);
                }
                let (case, power) =
                    self.close_list(stack, Tag::Case, operand, before != Keyword::Else);
                Ok(Ended::Closed(case, power))
            }
            #[cfg(feature = "cast")]
            Pending::Call(name)
                if self.at_word("as") && same_word(self.bytes(name.span()), b"cast") =>
            {
                self.advance()?;
                let kind = self.advance()?;
                if kind.kind != TokenKind::Identifier {
                    return Err(Error::new(ErrorCode::ExpectedWord, kind.span));
                }
                self.expect(TokenKind::RightParen)?;
                let first_child = self.node_count();
                self.write(&[name, operand, Node::leaf(Tag::Name, kind.span)]);
                stack.truncate(stack.frames().len() - 1);
                Ok(Ended::Closed(Node::list(Tag::Call, 3, first_child), frame.min_power))
            }
            Pending::Call(_) | Pending::Argument(_) => {
                let token = self.advance()?;
                if token.kind == TokenKind::Comma {
                    stack.push(Pending::Argument(operand), 0, token)?;
                    return Ok(Ended::Next);
                }
                if token.kind != TokenKind::RightParen {
                    return Err(Error::expected(TokenKind::RightParen, token.span));
                }
                let (mut call, power) = self.close_list(stack, Tag::Call, operand, false);
                if self.current().kind == TokenKind::Identifier && self.current().span.len == 4 {
                    call = self.over(call)?;
                }
                Ok(Ended::Closed(call, power))
            }
            Pending::Unary(_)
            | Pending::Binary(..)
            | Pending::Concat(..)
            | Pending::Parenthesis => Ok(Ended::No),
        }
    }

    /// Whether the current token is the keyword `keyword`.
    fn at_keyword(&self, keyword: Keyword) -> bool {
        self.keyword(self.current()) == keyword
    }

    /// What `token`, in operand position, does.
    fn prefix(&mut self, token: Token) -> Result<Step, Error> {
        Ok(match token.kind {
            TokenKind::Integer | TokenKind::Float | TokenKind::String | TokenKind::Star => {
                Step::Operand(leaf(token)?)
            }
            TokenKind::Quoted => Step::Operand(self.qualified(token)?),
            TokenKind::Minus => Step::Push(Pending::Unary(Operator::Negate), NEGATE),
            // `(FROM ...)` or `(SELECT ...)`: a query, whose one value is the operand's.
            TokenKind::LeftParen if self.starts_subquery() => {
                let query = self.query()?;
                self.expect(TokenKind::RightParen)?;
                Step::Operand(query)
            }
            TokenKind::LeftParen => Step::Push(Pending::Parenthesis, 0),
            TokenKind::Identifier => match self.keyword(token) {
                // `IS` and `IN` are only keywords after an operand.
                Keyword::None | Keyword::Is | Keyword::In
                    if self.current().kind == TokenKind::LeftParen =>
                {
                    self.advance()?;
                    let name = leaf(token)?;
                    if self.current().kind == TokenKind::RightParen {
                        self.advance()?;
                        let mut call = Node::list(Tag::Call, 1, self.write(&[name]));
                        if self.current().kind == TokenKind::Identifier
                            && self.current().span.len == 4
                        {
                            call = self.over(call)?;
                        }
                        Step::Operand(call)
                    } else {
                        Step::Push(Pending::Call(name), 0)
                    }
                }
                Keyword::None if self.current().kind == TokenKind::Dot => {
                    Step::Operand(self.qualified(token)?)
                }
                Keyword::None | Keyword::Is | Keyword::In => Step::Operand(leaf(token)?),
                Keyword::Null | Keyword::True | Keyword::False => {
                    Step::Operand(Node::leaf(Tag::Word, token.span))
                }
                Keyword::Not => Step::Push(Pending::Unary(Operator::Not), NOT),
                // Of a query, `(FROM ...)`, which compiling checks.
                Keyword::Exists => Step::Push(Pending::Unary(Operator::Exists), NEGATE),
                // Over all that follows, as in `count(DISTINCT a)`.
                Keyword::Distinct => Step::Push(Pending::Unary(Operator::Distinct), 0),
                Keyword::Case => Step::Push(Pending::Case, 0),
                Keyword::And
                | Keyword::Or
                | Keyword::Like
                | Keyword::Between
                | Keyword::When
                | Keyword::Then
                | Keyword::Else
                | Keyword::End => {
                    return Err(Error::new(ErrorCode::ExpectedExpression, token.span));
                }
            },
            _ => return Err(Error::new(ErrorCode::ExpectedExpression, token.span)),
        })
    }

    fn infix(&self, token: Token) -> Option<(Operator, u8)> {
        if token.kind != TokenKind::Identifier {
            return *at!(INFIX, token.kind as usize);
        }
        *at!(KEYWORD_INFIX, self.keyword(token) as usize)
    }

    /// The keyword `token` is, if it's one.
    fn keyword(&self, token: Token) -> Keyword {
        static PACKED: [u64; 17] = [
            packed(b"or"),
            packed(b"is"),
            packed(b"in"),
            packed(b"and"),
            packed(b"end"),
            packed(b"not"),
            packed(b"case"),
            packed(b"when"),
            packed(b"then"),
            packed(b"true"),
            packed(b"null"),
            packed(b"else"),
            packed(b"like"),
            packed(b"false"),
            packed(b"exists"),
            packed(b"between"),
            packed(b"distinct"),
        ];
        static KINDS: [Keyword; 17] = [
            Keyword::Or,
            Keyword::Is,
            Keyword::In,
            Keyword::And,
            Keyword::End,
            Keyword::Not,
            Keyword::Case,
            Keyword::When,
            Keyword::Then,
            Keyword::True,
            Keyword::Null,
            Keyword::Else,
            Keyword::Like,
            Keyword::False,
            Keyword::Exists,
            Keyword::Between,
            Keyword::Distinct,
        ];
        if token.kind != TokenKind::Identifier {
            return Keyword::None;
        }
        let text = self.text(token);
        if text.len() > 8 {
            return Keyword::None;
        }
        // Setting the bit only case changes lowers a letter, and keywords are
        // only letters.
        let word = text.iter().rev().fold(0, |word, &byte| word << 8 | u64::from(byte | 0x20));
        PACKED.iter().position(|&p| p == word).map_or(Keyword::None, |i| *at!(KINDS, i))
    }
}

/// A word of at most 8 bytes, as a number, its first byte lowest.
const fn packed(text: &[u8]) -> u64 {
    let mut word = 0;
    let mut i = text.len();
    while i > 0 {
        i -= 1;
        word = word << 8 | text[i] as u64;
    }
    word
}

pub fn leaf(token: Token) -> Result<Node, Error> {
    if token.span.len > DATA_MAX {
        return Err(Error::new(ErrorCode::TokenTooLong, token.span));
    }
    let tag = match token.kind {
        TokenKind::Integer => Tag::Integer,
        TokenKind::Float => Tag::Float,
        TokenKind::String => Tag::String,
        TokenKind::Star => Tag::Star,
        _ => Tag::Name,
    };
    Ok(Node::leaf(tag, token.span))
}

// Queries: dispatched to whichever registered `Frontend` claims the leading
// token, and composed at query boundaries (`WITH` and subqueries).

impl Parser<'_> {
    /// Whether the current token starts a subquery inside parentheses: `WITH`
    /// or an identifier claimed by any registered `Frontend`.
    fn starts_subquery(&self) -> bool {
        self.current().kind == TokenKind::Identifier
            && self.registry.is_some_and(|r| self.at_word("with") || r.frontend_for(self).is_some())
    }

    /// Parses a top-level query (with optional trailing `;`).
    fn root_query(&mut self) -> Result<Node, Error> {
        let root = self.query()?;
        if self.current().kind == TokenKind::Semicolon {
            self.advance()?;
        }
        self.end(root)
    }

    /// Parses a query (with optional leading `WITH`) using whichever registered
    /// `Frontend` claims its body, returning a `Tag::Query` node (not yet in
    /// the tree).
    pub fn query(&mut self) -> Result<Node, Error> {
        if self.queries == QUERIES_NESTED_MAX {
            return Err(Error::new(ErrorCode::NestingTooDeep, self.current().span));
        }
        self.queries += 1;
        let parsed = self.query_body();
        self.queries -= 1;
        parsed
    }

    fn query_body(&mut self) -> Result<Node, Error> {
        let Some(registry) = self.registry else { pipit_kernel::failed!() };
        let with = if self.eat_word("with")? { self.with_list(false)? } else { Node::empty() };
        let Some(id) = registry.frontend_for(self) else {
            return Err(Error::new(ErrorCode::ExpectedSource, self.current().span));
        };
        let body = registry.frontend(id).parse(self)?;
        Ok(Node::query(id, self.write(&[body, with])))
    }

    /// A query in parentheses.
    pub fn subquery(&mut self) -> Result<Node, Error> {
        self.parens(Self::query)
    }

    /// `a AS [NOT] MATERIALIZED (query), b AS (query)` as a `List` of `Named`s.
    /// When `trailing_comma` is true, a trailing comma before a non-name token
    /// (such as `|>` or `)`) is allowed.
    pub fn with_list(&mut self, trailing_comma: bool) -> Result<Node, Error> {
        self.items_separated(Tag::List, TokenKind::Comma, trailing_comma, &mut |parser, _| {
            let name = parser.name_node()?;
            if !parser.eat_word("as")? {
                return Err(Error::new(ErrorCode::ExpectedAs, parser.current().span));
            }
            let materialization = if parser.eat_word("not")? {
                parser.expect_word("materialized")?;
                CteMaterialization::NotMaterialized
            } else if parser.eat_word("materialized")? {
                CteMaterialization::Materialized
            } else {
                CteMaterialization::Default
            };
            let query = parser.subquery()?;
            Ok(Node::cte(materialization, parser.write(&[query, name])))
        })
    }

    /// Parses `OVER ([PARTITION BY expr, ...] [ORDER BY ordered, ...])` after
    /// `call`, returning `call` unchanged if the current word isn't `OVER`.
    #[inline(never)]
    fn over(&mut self, call: Node) -> Result<Node, Error> {
        if !self.eat_word("over")? {
            return Ok(call);
        }
        self.has_window = true;
        let clauses = self.parens(|parser| {
            let empty = parser.list(Tag::List, &[]);
            let mut clauses = [empty, empty];
            for (i, word) in ["partition", "order"].into_iter().enumerate() {
                if parser.eat_word(word)? {
                    parser.expect_word("by")?;
                    *at_mut!(clauses, i) =
                        parser.comma_list(|p| if i == 0 { p.expression() } else { p.ordered() })?;
                }
            }
            if parser.at_word("rows") || parser.at_word("range") || parser.at_word("groups") {
                return Err(Error::unsupported(
                    crate::error::Unsupported::WindowFrame,
                    parser.current().span,
                ));
            }
            Ok(clauses)
        })?;
        Ok(Node::list(Tag::Over, 3, self.write(&[call, clauses[0], clauses[1]])))
    }

    /// Parses an `ORDER BY` key: `expr [ASC|DESC] [NULLS FIRST|LAST]`, as a
    /// `SortKey`.
    pub fn ordered(&mut self) -> Result<Node, Error> {
        let expression = self.expression()?;
        let descending = self.eat_word("desc")?;
        if !descending {
            self.eat_word("asc")?;
        }
        let nulls_first = if self.eat_word("nulls")? {
            if self.eat_word("first")? {
                true
            } else if self.eat_word("last")? {
                false
            } else {
                return Err(Error::new(ErrorCode::ExpectedWord, self.current().span));
            }
        } else {
            !descending
        };
        Ok(Node::sort_key(descending, nulls_first, self.write(&[expression])))
    }

    /// Whether the current token is `word`, ignoring ASCII case.
    pub fn at_word(&self, word: &str) -> bool {
        let current = self.current();
        current.kind == TokenKind::Identifier && same_word(self.text(current), word.as_bytes())
    }

    /// Consumes `word` (ignoring ASCII case) if it is the current token.
    pub fn eat_word(&mut self, word: &str) -> Result<bool, Error> {
        if !self.at_word(word) {
            return Ok(false);
        }
        self.advance()?;
        Ok(true)
    }

    /// Consumes `word` (ignoring ASCII case) or fails with `ExpectedWord`.
    pub fn expect_word(&mut self, word: &str) -> Result<(), Error> {
        if !self.eat_word(word)? {
            return Err(Error::new(ErrorCode::ExpectedWord, self.current().span));
        }
        Ok(())
    }

    /// Parses `(` `f` `)`.
    pub fn parens<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, Error>) -> Result<T, Error> {
        self.expect(TokenKind::LeftParen)?;
        let value = f(self)?;
        self.expect(TokenKind::RightParen)?;
        Ok(value)
    }

    /// Comma-separated items as a `List` node.
    pub fn comma_list(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<Node, Error>,
    ) -> Result<Node, Error> {
        self.items(Tag::List, TokenKind::Comma, &mut |parser, _| item(parser))
    }

    /// Byte offset where the current token starts, including an opening quote.
    pub fn token_start(&self) -> u32 {
        self.current.span.start - u32::from(self.current.kind == TokenKind::Quoted)
    }

    /// Wraps a non-column `expr` starting at byte offset `start` in `Named`
    /// using its source text as the name (when valid UTF-8).
    pub fn written_name(&mut self, expr: Node, start: u32) -> Result<Node, Error> {
        if matches!(expr.tag(), Tag::Name | Tag::Qualified) {
            return Ok(expr);
        }
        let end = self.previous_end();
        let span = Span { start, len: end - start };
        if core::str::from_utf8(self.bytes(span)).is_ok() {
            let name = leaf(Token { kind: TokenKind::Identifier, span })?;
            return Ok(self.list(Tag::Named, &[expr, name]));
        }
        Ok(expr)
    }

    /// The name `first`, or `first.x` (or `first.*`), column `x` of alias
    /// `first`, as a `Qualified`.
    pub fn qualified(&mut self, first: Token) -> Result<Node, Error> {
        let name = leaf(first)?;
        if self.current().kind != TokenKind::Dot {
            return Ok(name);
        }
        self.advance()?;
        let column = if self.current().kind == TokenKind::Star {
            leaf(self.advance()?)?
        } else {
            leaf(self.name()?)?
        };
        Ok(Node::list(Tag::Qualified, 2, self.write(&[name, column])))
    }

    /// A name, written plainly or in double quotes.
    pub fn name(&mut self) -> Result<Token, Error> {
        if self.current().kind == TokenKind::Quoted {
            return self.advance();
        }
        self.expect(TokenKind::Identifier)
    }

    /// A name as a `Tag::Name` leaf node.
    pub fn name_node(&mut self) -> Result<Node, Error> {
        Ok(Node::leaf(Tag::Name, self.name()?.span))
    }

    /// A column name, optionally qualified (`a` or `t.a`).
    pub fn column_node(&mut self) -> Result<Node, Error> {
        let token = self.name()?;
        self.qualified(token)
    }

    /// Items `item` parses, whether each is the first, separated by
    /// `separator`, as a `tag` node.
    pub fn items(
        &mut self,
        tag: Tag,
        separator: TokenKind,
        item: &mut dyn FnMut(&mut Self, bool) -> Result<Node, Error>,
    ) -> Result<Node, Error> {
        self.items_separated(tag, separator, false, item)
    }

    fn items_separated(
        &mut self,
        tag: Tag,
        separator: TokenKind,
        trailing_before_non_name: bool,
        item: &mut dyn FnMut(&mut Self, bool) -> Result<Node, Error>,
    ) -> Result<Node, Error> {
        let mut items = SpillVec::<Node, LIST_INLINE>::new(self.env, LIST_MAX);
        loop {
            if items.len() == LIST_MAX {
                return Err(Error::new(ErrorCode::ListTooLong, self.current().span));
            }
            let next = item(self, items.is_empty())?;
            items.push(next)?;
            if self.current().kind != separator {
                return Ok(self.list(tag, &items));
            }
            self.advance()?;
            if trailing_before_non_name
                && !matches!(self.current().kind, TokenKind::Identifier | TokenKind::Quoted)
            {
                return Ok(self.list(tag, &items));
            }
        }
    }

    /// Writes `children` to the tree, and returns a `tag` node holding them.
    pub fn list(&mut self, tag: Tag, children: &[Node]) -> Node {
        let first_child = self.write(children);
        Node::list(tag, self.node_count() - first_child, first_child)
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::BLOCK_BYTES;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;

    use super::*;
    use crate::ast::Tag;
    use crate::error::ErrorCode;
    use pipit_kernel::memory::Heap;

    /// Renders the tree as an s-expression.
    fn render(source: &str, ast: &Ast, index: u32) -> String {
        let node = ast.node(index);
        match node.tag() {
            Tag::Unary => {
                format!("({:?} {})", node.operator(), render(source, ast, node.first_child()))
            }
            Tag::Binary => format!(
                "({:?} {} {})",
                node.operator(),
                render(source, ast, node.first_child()),
                render(source, ast, node.first_child() + 1)
            ),
            Tag::Call | Tag::Case | Tag::List => {
                let children = (0..node.child_count())
                    .map(|i| render(source, ast, node.first_child() + i))
                    .collect::<alloc::vec::Vec<_>>();
                format!("({:?} {})", node.tag(), children.join(" "))
            }
            _ => {
                let span = node.span();
                String::from(&source[span.start as usize..(span.start + span.len) as usize])
            }
        }
    }

    fn parse(source: &str) -> String {
        let env = pipit_testing::env();
        let ast = parse_expression(env, source.as_bytes()).unwrap();
        render(source, &ast, ast.root())
    }

    fn error(source: &str) -> (ErrorCode, u32) {
        let env = pipit_testing::env();
        let error = parse_expression(env, source.as_bytes()).err().unwrap();
        (error.code, error.span.start)
    }

    #[test]
    fn running_out_of_memory_comes_before_later_errors() {
        // The first block and the slot table, but not a second block.
        let env = Env::new(pipit_kernel::memory::Memory::new(Heap, 2 * BLOCK_BYTES)).unwrap();
        let source = format!("{}+)", "1+".repeat(BLOCK_BYTES / 8));
        let error = parse_expression(&env, source.as_bytes()).err().unwrap();
        assert_eq!(error.code, ErrorCode::OutOfMemory);
    }

    #[test]
    fn parses_with_precedence() {
        assert_eq!(
            parse("a + b * -c > 1 AND NOT d = 'x' or e"),
            "(Or (And (Greater (Add a (Multiply b (Negate c))) 1) (Not (Equal d 'x'))) e)"
        );
        assert_eq!(
            parse("(a - b) - c * (d / 2.5) % e"),
            "(Subtract (Subtract a b) (Modulo (Multiply c (Divide d 2.5)) e))"
        );
    }

    /// `NOT` after an operand negates its `IN` or `LIKE`, binding tighter
    /// than `AND`.
    #[test]
    fn parses_negated_tests() {
        assert_eq!(parse("a NOT IN (1, 2)"), "(Not (In a (List 1 2)))");
        assert_eq!(parse("a NOT LIKE 'x%' AND b"), "(And (Not (Like a 'x%')) b)");
        assert_eq!(parse("a + 1 NOT LIKE c"), "(Not (Like (Add a 1) c))");
        assert_eq!(error("a NOT b"), (ErrorCode::UnexpectedToken, 6));
    }

    #[test]
    fn parses_in_lists() {
        assert_eq!(
            parse("NOT a IN (-1, 6) AND b in ('x')"),
            "(And (Not (In a (List (Negate 1) 6))) (In b (List 'x')))"
        );
        // Lists hold only literals, and can be as long as other lists.
        let long = (0..1000).map(|i| format!("{i}")).collect::<alloc::vec::Vec<_>>().join(", ");
        assert!(parse(&format!("a IN ({long})")).starts_with("(In a (List 0 1 2 "));
        assert_eq!(error("a IN ()"), (ErrorCode::ExpectedExpression, 6));
        assert_eq!(error("a IN (b)"), (ErrorCode::ExpectedExpression, 6));
        assert_eq!(error("a IN (-'x')"), (ErrorCode::ExpectedExpression, 7));
        assert_eq!(error("a IN (1 2)"), (ErrorCode::ExpectedToken, 8));
        assert_eq!(error("a IN 1"), (ErrorCode::ExpectedToken, 5));
        // `IN` and `IS` are only keywords after an operand.
        assert_eq!(parse("in IN (1) OR is IS NULL"), "(Or (In in (List 1)) (IsNull is))");
    }

    #[test]
    fn parses_between_as_two_comparisons() {
        assert_eq!(
            parse("a BETWEEN 1 AND b + 2 AND c"),
            "(And (And (GreaterEqual a 1) (LessEqual a (Add b 2))) c)"
        );
        assert_eq!(
            parse("a NOT BETWEEN -1 AND 1 OR b"),
            "(Or (Not (And (GreaterEqual a (Negate 1)) (LessEqual a 1))) b)"
        );
        assert_eq!(error("a BETWEEN 1 OR 2"), (ErrorCode::ExpectedWord, 12));
    }

    #[test]
    fn parses_distinct_arguments() {
        assert_eq!(parse("count(DISTINCT a)"), "(Call count (Distinct a))");
        assert_eq!(parse("sum(distinct a + 1)"), "(Call sum (Distinct (Add a 1)))");
        // Only as the start of a call's argument, and errors point at it.
        assert_eq!(error("count((DISTINCT a))"), (ErrorCode::ExpectedExpression, 7));
        assert_eq!(error("count(1 + DISTINCT a)"), (ErrorCode::ExpectedExpression, 10));
        assert_eq!(error("DISTINCT a"), (ErrorCode::ExpectedExpression, 0));
    }

    #[test]
    fn parses_calls() {
        assert_eq!(parse("count(*)"), "(Call count *)");
        assert_eq!(parse("now()"), "(Call now)");
        assert_eq!(
            parse("max(a + 1, f(g(x), y)) * 2"),
            "(Multiply (Call max (Add a 1) (Call f (Call g x) y)) 2)"
        );
    }

    #[test]
    fn parses_past_the_first_block() {
        let env = pipit_testing::env();
        let long = vec!["a"; crate::ast::BLOCK_NODES].join("+");
        let ast = parse_expression(env, long.as_bytes()).unwrap();
        assert_eq!(ast.node_count() as usize, 2 * crate::ast::BLOCK_NODES - 1);
    }

    #[test]
    fn reports_running_out_of_blocks() {
        let nodes_max = crate::ast::BLOCK_NODES * crate::ast::BLOCK_SLOTS;
        if nodes_max > 1 << 16 {
            // Too slow at the default settings. CI runs it with small blocks.
            return;
        }
        let long = vec!["a"; nodes_max / 2 + 1].join("+");
        assert_eq!(error(&long).0, ErrorCode::QueryTooLarge);
    }

    #[test]
    fn reports_errors() {
        assert_eq!(error("a +"), (ErrorCode::ExpectedExpression, 3));
        assert_eq!(error("(a"), (ErrorCode::ExpectedToken, 2));
        assert_eq!(error("a b"), (ErrorCode::UnexpectedToken, 2));
        assert_eq!(error("a AND"), (ErrorCode::ExpectedExpression, 5));
        assert_eq!(
            error(&"(".repeat(NESTING_MAX + 1)),
            (ErrorCode::NestingTooDeep, u32::try_from(NESTING_MAX).unwrap())
        );
        assert_eq!(error("f(a b"), (ErrorCode::ExpectedToken, 4));
        assert_eq!(error("f(a,"), (ErrorCode::ExpectedExpression, 4));
        let many = format!("f({})", vec!["a"; NESTING_MAX + 1].join(","));
        assert_eq!(error(&many).0, ErrorCode::NestingTooDeep);
    }
}
