//! Query language frontends and scalar functions registered for parsing and
//! compiling queries.
//!
//! `Registry` is language-agnostic: each query language (such as PipeSQL or
//! plain SQL) implements `Frontend` and is composed into a `Registry` slice.
//! Frontends compose cleanly at query boundaries (`WITH` CTEs and subqueries).

use pipit_kernel::query::Value;

use crate::ast::Node;
pub use crate::choices::CHOICES;
use crate::compile::Compiler;
use crate::error::Error;
use crate::expression::{CallFunction, call_function, no_function};
use crate::keywords::same_word;
use crate::parser::Parser;

/// A query language frontend registered on a `Registry` (e.g. PipeSQL or
/// plain SQL).
pub trait Frontend: Sync {
    /// Whether a query starting at `parser.current()` belongs to this frontend.
    fn starts(&self, parser: &Parser<'_>) -> bool;

    /// Parses one query of this frontend into an AST node.
    fn parse(&self, parser: &mut Parser<'_>) -> Result<Node, Error>;

    /// Compiles the node returned by `parse` into `compiler`.
    fn compile(&self, compiler: &mut Compiler<'_, '_>, node: Node) -> Result<(), Error>;
}

/// A scalar function queries can call, which a crate adds by registering it.
#[derive(Clone, Copy)]
pub struct FunctionRule {
    /// What queries call it, matched ignoring ASCII case.
    pub name: &'static str,
    /// Builds the `Call` node passed, `depth` deep, and returns its value:
    /// of what the kernel has, as `iif`'s `CASE`, or a call of a function
    /// bound to the statement, which `call_bound` builds.
    pub compile: fn(&mut Compiler<'_, '_>, Node, usize) -> Result<Value, Error>,
}

/// Registered query language frontends and scalar functions.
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

    /// It, with the functions of `functions` too.
    pub const fn with_functions(self, functions: &'static [&'static [FunctionRule]]) -> Registry {
        Registry { functions, call: call_function, ..self }
    }

    /// The function called `name`, ignoring ASCII case.
    pub fn function(&self, name: &[u8]) -> Option<&'static FunctionRule> {
        self.functions
            .iter()
            .flat_map(|set| set.iter())
            .find(|f| same_word(f.name.as_bytes(), name))
    }

    /// The index of the first frontend that claims `parser.current()`.
    pub(crate) fn frontend_for(&self, parser: &Parser<'_>) -> Option<u16> {
        for (i, frontend) in self.frontends.iter().enumerate() {
            if frontend.starts(parser) {
                #[expect(clippy::cast_possible_truncation, reason = "checked in Registry::new")]
                return Some(i as u16);
            }
        }
        None
    }

    /// Frontend `id`, as returned by `frontend_for`.
    pub fn frontend(&self, id: u16) -> &'static dyn Frontend {
        *at!(self.frontends, usize::from(id))
    }
}
