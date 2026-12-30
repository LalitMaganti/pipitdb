//! TODO(#1087)

use pipit_kernel::query::Value;

use crate::ast::Node;
use crate::compile::Compiler;
use crate::error::Error;
use crate::expression::{CallFunction, call_function, no_function};
use crate::keywords::same_word;
use crate::parser::Parser;

/// TODO(#1087)
pub trait Frontend: Sync {
    /// TODO(#1087)
    fn starts(&self, parser: &Parser<'_>) -> bool;

    /// TODO(#1087)
    fn parse(&self, parser: &mut Parser<'_>) -> Result<Node, Error>;

    /// TODO(#1087)
    fn compile(&self, compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error>;
}

/// TODO(#1087)
#[derive(Clone, Copy)]
pub struct FunctionRule {
    /// TODO(#1087)
    pub name: &'static str,
    /// TODO(#1087)
    pub compile: fn(&mut Compiler<'_, '_>, Node, usize) -> Result<Value, Error>,
}

/// TODO(#1087)
pub struct Registry {
    /// The registered query language frontends, checked in order.
    frontends: &'static [&'static dyn Frontend],
    /// The scalar functions, in sets.
    functions: &'static [&'static [FunctionRule]],
    /// Compiles a call of a function, which only a registry with functions
    /// can: so one without doesn't pay for the code.
    pub(crate) call: CallFunction,
}

impl Registry {
    pub const fn new(frontends: &'static [&'static dyn Frontend]) -> Registry {
        assert!(frontends.len() <= u16::MAX as usize, "too many frontends");
        Registry { frontends, functions: &[], call: no_function }
    }

    /// TODO(#1087)
    pub const fn with_functions(self, functions: &'static [&'static [FunctionRule]]) -> Registry {
        Registry { functions, call: call_function, ..self }
    }

    /// TODO(#1087)
    pub fn function(&self, name: &[u8]) -> Option<&'static FunctionRule> {
        self.functions
            .iter()
            .flat_map(|set| set.iter())
            .find(|f| same_word(f.name.as_bytes(), name))
    }

    /// TODO(#1087)
    pub fn frontend_for(&self, parser: &Parser<'_>) -> Option<u16> {
        for (i, frontend) in self.frontends.iter().enumerate() {
            if frontend.starts(parser) {
                #[expect(clippy::cast_possible_truncation, reason = "checked in Registry::new")]
                return Some(i as u16);
            }
        }
        None
    }

    /// TODO(#1087)
    pub fn frontend(&self, id: u16) -> &'static dyn Frontend {
        *at!(self.frontends, usize::from(id))
    }
}
