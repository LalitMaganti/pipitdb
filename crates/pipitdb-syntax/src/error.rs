//! TODO(#1087)

use pipit_kernel::allocator::AllocError;

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum ErrorCode {
    /// TODO(#1087)
    QueryTooLarge = 1,
    /// TODO(#1087)
    UnexpectedCharacter = 2,
    /// TODO(#1087)
    UnterminatedString = 3,
    /// TODO(#1087)
    TokenTooLong = 4,
    /// TODO(#1087)
    ExpectedExpression = 5,
    /// TODO(#1087)
    UnexpectedToken = 6,
    /// TODO(#1087)
    ExpectedToken = 7,
    /// TODO(#1087)
    NestingTooDeep = 8,
    /// TODO(#1087)
    OutOfMemory = 9,
    /// TODO(#1087)
    UnknownStage = 10,
    /// TODO(#1087)
    ExpectedSource = 11,
    /// TODO(#1087)
    UnexpectedSource = 12,
    /// TODO(#1087)
    ListTooLong = 13,
    /// TODO(#1087)
    UnknownTable = 14,
    /// TODO(#1087)
    UnknownColumn = 15,
    /// TODO(#1087)
    Unsupported = 16,
    /// TODO(#1087)
    NumberTooLarge = 17,
    /// TODO(#1087)
    ConditionTooLarge = 18,
    /// TODO(#1087)
    DuplicateColumn = 19,
    /// TODO(#1087)
    AmbiguousColumn = 20,
    /// TODO(#1087)
    ExpectedAs = 21,
    /// TODO(#1087)
    ListedTwice = 22,
    /// TODO(#1087)
    NoColumnsLeft = 23,
    /// TODO(#1087)
    ExpectedWord = 24,
    /// TODO(#1087)
    UnknownFunction = 25,
    /// TODO(#1087)
    ExpressionTooLarge = 26,
    /// TODO(#1087)
    ExpectedNumber = 27,
    /// TODO(#1087)
    ExpectedName = 28,
    /// TODO(#1087)
    ExpectedInteger = 29,
    /// TODO(#1087)
    ExpectedOneKind = 30,
    /// TODO(#1087)
    ExpectedString = 31,
    /// TODO(#1087)
    ArgumentCount = 32,
    /// TODO(#1087)
    ChoicesOfOneType = 33,
    /// TODO(#1087)
    NumberCondition = 34,
    /// TODO(#1087)
    ArgumentType = 35,
    /// TODO(#1087)
    InvalidArgument = 36,
    /// TODO(#1087)
    UnreadableColumn = 37,
    /// TODO(#1087)
    ColumnCount = 38,
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u16)]
pub enum Unsupported {
    /// TODO(#1087)
    SelectExpression = 1,
    /// TODO(#1087)
    Where = 2,
    /// TODO(#1087)
    NumberType = 3,
    /// TODO(#1087)
    Decimal = 4,
    /// TODO(#1087)
    Limit = 5,
    /// TODO(#1087)
    Aggregate = 6,
    /// TODO(#1087)
    AggregateType = 7,
    /// TODO(#1087)
    OrderBy = 9,
    /// TODO(#1087)
    Join = 10,
    /// TODO(#1087)
    ReadTwice = 12,
    /// TODO(#1087)
    Subquery = 13,
    /// TODO(#1087)
    WindowFrame = 14,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Error {
    /// TODO(#1087)
    pub code: ErrorCode,
    /// TODO(#1087)
    pub detail: u16,
    /// TODO(#1087)
    pub span: Span,
}

/// Where an error goes until it's placed: one from the kernel, placed by
/// what's compiling the part of the query it's about.
const UNPLACED: Span = Span { start: u32::MAX, len: 0 };

/// TODO(#1087)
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

/// TODO(#1087)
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
    /// TODO(#1087)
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

    /// TODO(#1087)
    pub fn unsupported(what: Unsupported, span: Span) -> Error {
        Error { code: ErrorCode::Unsupported, detail: what as u16, span }
    }

    /// TODO(#1087)
    pub fn at(self, span: Span) -> Error {
        if self.span == UNPLACED { Error { span, ..self } } else { self }
    }

    /// `ExpectedToken`, where `kind` was expected.
    pub(crate) fn expected(kind: crate::lexer::TokenKind, span: Span) -> Error {
        Error { code: ErrorCode::ExpectedToken, detail: u16::from(kind as u8), span }
    }
}
