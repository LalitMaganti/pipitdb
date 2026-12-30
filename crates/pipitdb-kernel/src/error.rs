//! TODO(#1087)

use crate::allocator::AllocError;
use crate::lower::LowerError;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// TODO(#1087)
    OutOfMemory,
    /// TODO(#1087)
    Io,
    /// TODO(#1087)
    Corrupt,
    /// TODO(#1087)
    Unsupported,
    /// TODO(#1087)
    Overflow,
    /// TODO(#1087)
    WrongSession,
    /// TODO(#1087)
    WrongType(TypeError),
    /// TODO(#1087)
    TooDeep,
    /// TODO(#1087)
    TooLarge,
    /// TODO(#1087)
    NotInScope,
    /// TODO(#1087)
    TooManyRows,
    /// TODO(#1087)
    ParameterCount,
    /// TODO(#1087)
    NegativeLimit,
    /// TODO(#1087)
    Pending,
}

/// TODO(#1087)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TypeError {
    /// TODO(#1087)
    Numbers,
    /// TODO(#1087)
    Integers,
    /// TODO(#1087)
    Kinds,
    /// TODO(#1087)
    Inexact,
    /// TODO(#1087)
    Strings,
    /// TODO(#1087)
    Condition,
    /// TODO(#1087)
    Choices,
    /// TODO(#1087)
    Arguments,
    /// TODO(#1087)
    Parameter,
    /// TODO(#1087)
    Read,
    /// TODO(#1087)
    Aggregated,
}

impl From<AllocError> for Error {
    fn from(_: AllocError) -> Error {
        Error::OutOfMemory
    }
}

impl From<LowerError> for Error {
    fn from(error: LowerError) -> Error {
        match error {
            LowerError::OutOfMemory => Error::OutOfMemory,
            LowerError::WrongType(_) => Error::WrongType(TypeError::Read),
            LowerError::TooDeep => Error::TooDeep,
        }
    }
}
