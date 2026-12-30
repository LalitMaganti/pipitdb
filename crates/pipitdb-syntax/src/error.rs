//! Errors a caller can cause, such as a bad query. They carry no text:
//! The `diagnostics` feature turns them into messages.

use crate::lexer::TokenKind;
use pipit_kernel::allocator::AllocError;
use pipit_kernel::scannable::Unreadable;

/// The bytes `start..start + len` of the query.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    /// Start byte offset in the query text.
    pub start: u32,
    /// Length in bytes.
    pub len: u32,
}

impl Span {
    /// The byte range `start..start + len` in the query text.
    pub const fn range(self) -> core::ops::Range<usize> {
        let start = self.start as usize;
        start..start.saturating_add(self.len as usize)
    }
}

/// Lexing errors: invalid characters, unterminated strings, or malformed literals.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LexError {
    /// A character no token starts with.
    UnexpectedCharacter,
    /// A string with no closing quote.
    UnterminatedString,
    /// A token longer than 16 MiB.
    TokenTooLong,
    /// An integer literal doesn't fit in 64 bits.
    NumberTooLarge,
}

/// Parsing errors: unexpected or missing tokens, clauses, or stages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SyntaxError {
    /// An expression isn't next where one is needed.
    ExpectedExpression,
    /// A token where none of its kind can go.
    UnexpectedToken,
    /// A specific token kind was expected.
    ExpectedToken(Option<TokenKind>),
    /// A stage's keyword names no rule in the registry.
    UnknownStage,
    /// A query must start with a source, such as `FROM`.
    ExpectedSource,
    /// A source can only start a query.
    UnexpectedSource,
    /// `AS` isn't next where a stage needs it.
    ExpectedAs,
    /// A keyword word isn't next where one is required.
    ExpectedWord,
}

/// Name-binding errors: unknown, duplicate, or ambiguous tables, columns, or functions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindError {
    /// `FROM` names a table the catalog doesn't have.
    UnknownTable,
    /// A name isn't one of the columns in scope.
    UnknownColumn,
    /// A table or projection has two columns of one name, ignoring case.
    DuplicateColumn,
    /// A name matches more than one column in scope, ignoring case.
    AmbiguousColumn,
    /// A list names a column twice, ignoring case, where it can only appear once.
    ListedTwice,
    /// `DROP` would leave no columns.
    NoColumnsLeft,
    /// A call names no registered function.
    UnknownFunction,
    /// A computed column has no alias where one is required.
    ExpectedName,
}

/// Type and argument errors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TypeError {
    /// Arithmetic on a string.
    ExpectedNumber,
    /// `%` with a float on either side.
    ExpectedInteger,
    /// A comparison or `IN` list mixing numbers and strings.
    ExpectedOneKind,
    /// `LIKE` of a number.
    ExpectedString,
    /// A call has more or fewer arguments than its function takes.
    ArgumentCount,
    /// Arguments of `coalesce`, `iif`, or `CASE` that mix strings and numbers.
    ChoicesOfOneType,
    /// A string used as a boolean condition.
    NumberCondition,
    /// An argument of a type its function doesn't take.
    ArgumentType,
    /// An argument value a function can't take (e.g. non-literal or invalid regex).
    InvalidArgument,
    /// A set operation's inputs have different numbers of columns.
    ColumnCount,
}

/// Parsed queries that use a feature or column type pipitdb doesn't support yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnsupportedError {
    /// A SQL/PipeSQL feature that isn't supported yet.
    Feature(Option<Unsupported>),
    /// A table column whose physical/logical type can't be read yet.
    UnreadableColumn(Option<Unreadable>),
}

/// Structural limits exceeded while parsing or compiling a query.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LimitError {
    /// Query text or AST exceeds maximum size.
    QueryTooLarge,
    /// Expression, call, or query nesting exceeds maximum depth.
    NestingTooDeep,
    /// A list of stages, items, or CTEs exceeds maximum length.
    ListTooLong,
    /// A filter condition exceeds maximum predicate nodes.
    ConditionTooLarge,
    /// An expression exceeds maximum expression nodes.
    ExpressionTooLarge,
}

/// Structured classification of a syntax or compile [`Error`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ErrorKind {
    /// Lexing failed.
    Lex(LexError),
    /// Parsing failed.
    Syntax(SyntaxError),
    /// Name binding failed.
    Bind(BindError),
    /// Type or argument checking failed.
    Type(TypeError),
    /// Unsupported feature or column type.
    Unsupported(UnsupportedError),
    /// Structural limit exceeded.
    Limit(LimitError),
    /// Memory ran out while parsing or compiling.
    OutOfMemory,
}

/// Codes start at 1 and have no gaps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum ErrorCode {
    /// A query too large to parse: its text past 4 GiB, or more nodes than
    /// its tree can hold.
    QueryTooLarge = 1,
    /// A character no token starts with.
    UnexpectedCharacter = 2,
    /// A string with no closing quote.
    UnterminatedString = 3,
    /// A token longer than a leaf can hold, 16 MiB.
    TokenTooLong = 4,
    /// An expression isn't next where one is needed.
    ExpectedExpression = 5,
    /// A token where none of its kind can go.
    UnexpectedToken = 6,
    /// `detail` is the `TokenKind` that was expected.
    ExpectedToken = 7,
    /// An expression nested too deeply, or a call with too many arguments,
    /// for the parser's stack.
    NestingTooDeep = 8,
    /// An allocation failed.
    OutOfMemory = 9,
    /// A stage's keyword names no rule in the registry.
    UnknownStage = 10,
    /// A query must start with a source, like `FROM`.
    ExpectedSource = 11,
    /// A source, like `FROM`, can only start a query.
    UnexpectedSource = 12,
    /// A list of more than `LIST_MAX` items.
    ListTooLong = 13,
    /// `FROM` names a table the catalog doesn't have.
    UnknownTable = 14,
    /// A name isn't one of the columns so far.
    UnknownColumn = 15,
    /// Parsed, but not compiled yet. `detail` is the `Unsupported` it is.
    Unsupported = 16,
    /// An integer doesn't fit in 64 bits.
    NumberTooLarge = 17,
    /// A condition has more than `PREDICATE_NODES_MAX` parts.
    ConditionTooLarge = 18,
    /// A table has two columns of one name, ignoring case.
    DuplicateColumn = 19,
    /// A name names more than one column, ignoring case.
    AmbiguousColumn = 20,
    /// `AS` isn't next where a stage needs it, as in `RENAME a AS b`.
    ExpectedAs = 21,
    /// A list names a column twice, ignoring case, where it can only once,
    /// as `DROP a, a`.
    ListedTwice = 22,
    /// `DROP` would leave no columns.
    NoColumnsLeft = 23,
    /// A word an expression or a stage needs isn't next, as `NULL` after
    /// `IS`.
    ExpectedWord = 24,
    /// A call names no function there is.
    UnknownFunction = 25,
    /// An expression has more than `EXPR_NODES_MAX` parts.
    ExpressionTooLarge = 26,
    /// Arithmetic on a string.
    ExpectedNumber = 27,
    /// A computed column has no name, as `x + 1` without `AS y`.
    ExpectedName = 28,
    /// `%` with a float on either side.
    ExpectedInteger = 29,
    /// A comparison of a number with a string.
    ExpectedOneKind = 30,
    /// `LIKE` of a number.
    ExpectedString = 31,
    /// A call has more or fewer arguments than its function takes.
    ArgumentCount = 32,
    /// Arguments of `coalesce` or `iif` that mix strings and numbers.
    ChoicesOfOneType = 33,
    /// A string as `iif`'s condition.
    NumberCondition = 34,
    /// An argument of a type its function doesn't take.
    ArgumentType = 35,
    /// An argument a function can't take, such as a pattern that isn't a
    /// string literal, or isn't valid.
    InvalidArgument = 36,
    /// A column the table skipped because its type can't be read yet.
    /// `detail` is the `Unreadable` kind.
    UnreadableColumn = 37,
    /// A set operation's inputs have different numbers of columns.
    ColumnCount = 38,
}

/// What an `Unsupported` error is about. Only ever added to, as codes are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum Unsupported {
    /// An expression that isn't arithmetic on columns, integers and `NULL`.
    SelectExpression = 1,
    /// A condition that isn't comparisons of a column with a number,
    /// combined with `AND`, `OR` and `NOT`.
    Where = 2,
    /// An integer compared with a float column that can't hold it exactly.
    NumberType = 3,
    /// A number with a decimal point, which can't be read yet.
    Decimal = 4,
    /// A `LIMIT` or `OFFSET` that isn't one integer.
    Limit = 5,
    /// An item of `AGGREGATE` that isn't a call of an aggregate function,
    /// or `COUNT(*)`.
    Aggregate = 6,
    /// An aggregate of a column whose type it can't take, such as a string's
    /// sum.
    AggregateType = 7,
    /// An `ORDER BY` key that's a column's position.
    OrderBy = 9,
    /// A join, which can't be run yet.
    Join = 10,
    /// A query `WITH` named, read a second time: each read would run it
    /// again, where it should be built once and read by each.
    ReadTwice = 12,
    /// A subquery that names a column of the query it's in, or used as a
    /// value or with `IN` but of more than one column, or in a stage that
    /// takes none, such as `LIMIT`.
    Subquery = 13,
    /// A window frame clause (`ROWS`, `RANGE`, or `GROUPS`) inside `OVER (...)`.
    WindowFrame = 14,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Error {
    /// What went wrong.
    pub code: ErrorCode,
    /// Depends on `code`.
    pub detail: u16,
    /// Where in the query it went wrong.
    pub span: Span,
}

/// Where an error goes until it's placed: one from the kernel, placed by
/// what's compiling the part of the query it's about.
const UNPLACED: Span = Span { start: u32::MAX, len: 0 };

/// The kernel's error, not yet placed.
impl From<pipit_kernel::error::Error> for Error {
    fn from(error: pipit_kernel::error::Error) -> Error {
        use pipit_kernel::error::{Error as Kernel, TypeError};
        let code = match error {
            Kernel::OutOfMemory => ErrorCode::OutOfMemory,
            Kernel::TooLarge => ErrorCode::ExpressionTooLarge,
            Kernel::WrongType(wrong) => match wrong {
                TypeError::Numbers => ErrorCode::ExpectedNumber,
                TypeError::Integers => ErrorCode::ExpectedInteger,
                TypeError::Kinds => ErrorCode::ExpectedOneKind,
                TypeError::Strings => ErrorCode::ExpectedString,
                TypeError::Condition => ErrorCode::NumberCondition,
                TypeError::Choices => ErrorCode::ChoicesOfOneType,
                TypeError::Arguments | TypeError::Parameter => ErrorCode::ArgumentType,
                TypeError::Inexact => return Error::unsupported(Unsupported::NumberType, UNPLACED),
                TypeError::Read => {
                    return Error::unsupported(Unsupported::SelectExpression, UNPLACED);
                }
                TypeError::Aggregated => {
                    return Error::unsupported(Unsupported::AggregateType, UNPLACED);
                }
            },
            _ => failed!(),
        };
        Error::new(code, UNPLACED)
    }
}

/// Running out of memory, which isn't about any one part of the query, so
/// points at its start.
impl From<AllocError> for Error {
    fn from(_: AllocError) -> Error {
        Error::new(ErrorCode::OutOfMemory, Span { start: 0, len: 1 })
    }
}

// `from_u16` gives each code for its own value.
const _: () = {
    let mut value = 0;
    while value <= u16::MAX as usize {
        #[expect(clippy::cast_possible_truncation, reason = "at most `u16::MAX`")]
        if let Some(found) = ErrorCode::from_u16(value as u16) {
            assert!(found as usize == value);
        }
        value += 1;
    }
};

// No code is 0, so `Option<ErrorCode>` uses 0 for `None` and needs no tag.
const _: () = assert!(size_of::<Option<ErrorCode>>() == size_of::<ErrorCode>());

impl ErrorCode {
    /// The code whose value is `value`, if any.
    pub const fn from_u16(value: u16) -> Option<ErrorCode> {
        Some(match value {
            1 => ErrorCode::QueryTooLarge,
            2 => ErrorCode::UnexpectedCharacter,
            3 => ErrorCode::UnterminatedString,
            4 => ErrorCode::TokenTooLong,
            5 => ErrorCode::ExpectedExpression,
            6 => ErrorCode::UnexpectedToken,
            7 => ErrorCode::ExpectedToken,
            8 => ErrorCode::NestingTooDeep,
            9 => ErrorCode::OutOfMemory,
            10 => ErrorCode::UnknownStage,
            11 => ErrorCode::ExpectedSource,
            12 => ErrorCode::UnexpectedSource,
            13 => ErrorCode::ListTooLong,
            14 => ErrorCode::UnknownTable,
            15 => ErrorCode::UnknownColumn,
            16 => ErrorCode::Unsupported,
            17 => ErrorCode::NumberTooLarge,
            18 => ErrorCode::ConditionTooLarge,
            19 => ErrorCode::DuplicateColumn,
            20 => ErrorCode::AmbiguousColumn,
            21 => ErrorCode::ExpectedAs,
            22 => ErrorCode::ListedTwice,
            23 => ErrorCode::NoColumnsLeft,
            24 => ErrorCode::ExpectedWord,
            25 => ErrorCode::UnknownFunction,
            26 => ErrorCode::ExpressionTooLarge,
            27 => ErrorCode::ExpectedNumber,
            28 => ErrorCode::ExpectedName,
            29 => ErrorCode::ExpectedInteger,
            30 => ErrorCode::ExpectedOneKind,
            31 => ErrorCode::ExpectedString,
            32 => ErrorCode::ArgumentCount,
            33 => ErrorCode::ChoicesOfOneType,
            34 => ErrorCode::NumberCondition,
            35 => ErrorCode::ArgumentType,
            36 => ErrorCode::InvalidArgument,
            37 => ErrorCode::UnreadableColumn,
            38 => ErrorCode::ColumnCount,
            _ => return None,
        })
    }
}

impl Unsupported {
    /// The `Unsupported` variant whose value is `value`, if any.
    pub const fn from_u16(value: u16) -> Option<Unsupported> {
        Some(match value {
            1 => Unsupported::SelectExpression,
            2 => Unsupported::Where,
            3 => Unsupported::NumberType,
            4 => Unsupported::Decimal,
            5 => Unsupported::Limit,
            6 => Unsupported::Aggregate,
            7 => Unsupported::AggregateType,
            9 => Unsupported::OrderBy,
            10 => Unsupported::Join,
            12 => Unsupported::ReadTwice,
            13 => Unsupported::Subquery,
            14 => Unsupported::WindowFrame,
            _ => return None,
        })
    }
}

impl Error {
    pub fn new(code: ErrorCode, span: Span) -> Error {
        Error { code, detail: 0, span }
    }

    /// Classifies this error into its typed category and subtype.
    pub fn kind(self) -> ErrorKind {
        match self.code {
            ErrorCode::UnexpectedCharacter => ErrorKind::Lex(LexError::UnexpectedCharacter),
            ErrorCode::UnterminatedString => ErrorKind::Lex(LexError::UnterminatedString),
            ErrorCode::TokenTooLong => ErrorKind::Lex(LexError::TokenTooLong),
            ErrorCode::NumberTooLarge => ErrorKind::Lex(LexError::NumberTooLarge),
            ErrorCode::ExpectedExpression => ErrorKind::Syntax(SyntaxError::ExpectedExpression),
            ErrorCode::UnexpectedToken => ErrorKind::Syntax(SyntaxError::UnexpectedToken),
            ErrorCode::ExpectedToken => ErrorKind::Syntax(SyntaxError::ExpectedToken(
                u8::try_from(self.detail).ok().and_then(TokenKind::from_u8),
            )),
            ErrorCode::UnknownStage => ErrorKind::Syntax(SyntaxError::UnknownStage),
            ErrorCode::ExpectedSource => ErrorKind::Syntax(SyntaxError::ExpectedSource),
            ErrorCode::UnexpectedSource => ErrorKind::Syntax(SyntaxError::UnexpectedSource),
            ErrorCode::ExpectedAs => ErrorKind::Syntax(SyntaxError::ExpectedAs),
            ErrorCode::ExpectedWord => ErrorKind::Syntax(SyntaxError::ExpectedWord),
            ErrorCode::UnknownTable => ErrorKind::Bind(BindError::UnknownTable),
            ErrorCode::UnknownColumn => ErrorKind::Bind(BindError::UnknownColumn),
            ErrorCode::DuplicateColumn => ErrorKind::Bind(BindError::DuplicateColumn),
            ErrorCode::AmbiguousColumn => ErrorKind::Bind(BindError::AmbiguousColumn),
            ErrorCode::ListedTwice => ErrorKind::Bind(BindError::ListedTwice),
            ErrorCode::NoColumnsLeft => ErrorKind::Bind(BindError::NoColumnsLeft),
            ErrorCode::UnknownFunction => ErrorKind::Bind(BindError::UnknownFunction),
            ErrorCode::ExpectedName => ErrorKind::Bind(BindError::ExpectedName),
            ErrorCode::ExpectedNumber => ErrorKind::Type(TypeError::ExpectedNumber),
            ErrorCode::ExpectedInteger => ErrorKind::Type(TypeError::ExpectedInteger),
            ErrorCode::ExpectedOneKind => ErrorKind::Type(TypeError::ExpectedOneKind),
            ErrorCode::ExpectedString => ErrorKind::Type(TypeError::ExpectedString),
            ErrorCode::ArgumentCount => ErrorKind::Type(TypeError::ArgumentCount),
            ErrorCode::ChoicesOfOneType => ErrorKind::Type(TypeError::ChoicesOfOneType),
            ErrorCode::NumberCondition => ErrorKind::Type(TypeError::NumberCondition),
            ErrorCode::ArgumentType => ErrorKind::Type(TypeError::ArgumentType),
            ErrorCode::InvalidArgument => ErrorKind::Type(TypeError::InvalidArgument),
            ErrorCode::ColumnCount => ErrorKind::Type(TypeError::ColumnCount),
            ErrorCode::Unsupported => ErrorKind::Unsupported(UnsupportedError::Feature(
                Unsupported::from_u16(self.detail),
            )),
            ErrorCode::UnreadableColumn => ErrorKind::Unsupported(
                UnsupportedError::UnreadableColumn(Unreadable::from_u16(self.detail)),
            ),
            ErrorCode::QueryTooLarge => ErrorKind::Limit(LimitError::QueryTooLarge),
            ErrorCode::NestingTooDeep => ErrorKind::Limit(LimitError::NestingTooDeep),
            ErrorCode::ListTooLong => ErrorKind::Limit(LimitError::ListTooLong),
            ErrorCode::ConditionTooLarge => ErrorKind::Limit(LimitError::ConditionTooLarge),
            ErrorCode::ExpressionTooLarge => ErrorKind::Limit(LimitError::ExpressionTooLarge),
            ErrorCode::OutOfMemory => ErrorKind::OutOfMemory,
        }
    }

    /// `Unsupported`, for what isn't.
    pub fn unsupported(what: Unsupported, span: Span) -> Error {
        Error { code: ErrorCode::Unsupported, detail: what as u16, span }
    }

    /// It, at `span` if it isn't placed yet.
    pub fn at(self, span: Span) -> Error {
        if self.span == UNPLACED { Error { span, ..self } } else { self }
    }

    /// `ExpectedToken`, where `kind` was expected.
    pub(crate) fn expected(kind: crate::lexer::TokenKind, span: Span) -> Error {
        Error { code: ErrorCode::ExpectedToken, detail: u16::from(kind as u8), span }
    }
}
