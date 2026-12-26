//! Errors a caller can cause, such as a bad query. They carry no text:
//! The `diagnostics` feature turns them into messages.

use pipit_kernel::allocator::AllocError;

/// The bytes `start..start + len` of the query.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    pub start: u32,
    pub len: u32,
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
            _ => return None,
        })
    }
}

impl Error {
    pub fn new(code: ErrorCode, span: Span) -> Error {
        Error { code, detail: 0, span }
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
