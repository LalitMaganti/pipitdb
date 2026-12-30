//! Query language frontends and scalar functions registered for parsing and
//! compiling queries.
//!
//! `Registry` is language-agnostic: each query language (such as PipeSQL or
//! plain SQL) implements `Frontend` and is composed into a `Registry` slice.
//! Frontends compose cleanly at query boundaries (`WITH` CTEs and subqueries).

use pipit_kernel::batch::DataType;
use pipit_kernel::function::{DynAggregate, DynWindowFunction};
use pipit_kernel::memory::{AllocError, Env};
use pipit_kernel::query::{Column, Expr, Extension, Value};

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

/// An aggregate function queries can call, which a crate adds by registering it.
#[derive(Clone, Copy)]
pub struct AggregateRule {
    /// What queries call it, matched ignoring ASCII case.
    pub name: &'static str,
    /// Binds the aggregate to the type of what it reads (`None` for `*`), or
    /// returns `Ok(None)` if it does not accept that input.
    pub bind: fn(&Env, Option<DataType>) -> Result<Option<DynAggregate>, AllocError>,
}

/// Output of compiling a window function call: the bound window function,
/// its optional `(input, default)` columns, and its optional offset expression.
pub type CompiledWindow = (DynWindowFunction, [Option<Column>; 2], Option<Expr>);

/// A window function queries can call, which a crate adds by registering it.
#[derive(Clone, Copy)]
pub struct WindowRule {
    /// What queries call it, matched ignoring ASCII case.
    pub name: &'static str,
    /// Compiles one `fn(...)` call inside `OVER (...)`.
    pub compile: fn(&mut Compiler<'_, '_>, Node, &mut Extension) -> Result<CompiledWindow, Error>,
}

/// Registered query language frontends, scalar functions, aggregate functions,
/// and window functions.
pub struct Registry {
    /// The registered query language frontends, checked in order.
    frontends: &'static [&'static dyn Frontend],
    /// The scalar functions, in sets.
    functions: &'static [&'static [FunctionRule]],
    /// The aggregate functions, in sets.
    aggregates: &'static [&'static [AggregateRule]],
    /// The window functions, in sets.
    windows: &'static [&'static [WindowRule]],
    /// Compiles a call of a function, which only a registry with functions
    /// can: so one without doesn't pay for the code.
    pub(crate) call: CallFunction,
}

impl Registry {
    pub const fn new(frontends: &'static [&'static dyn Frontend]) -> Registry {
        assert!(frontends.len() <= u16::MAX as usize, "too many frontends");
        Registry { frontends, functions: &[], aggregates: &[], windows: &[], call: no_function }
    }

    /// It, with the scalar functions of `functions` too.
    pub const fn with_functions(self, functions: &'static [&'static [FunctionRule]]) -> Registry {
        Registry { functions, call: call_function, ..self }
    }

    /// It, with the aggregate functions of `aggregates` too.
    pub const fn with_aggregates(
        self,
        aggregates: &'static [&'static [AggregateRule]],
    ) -> Registry {
        Registry { aggregates, ..self }
    }

    /// It, with the window functions of `windows` too.
    pub const fn with_windows(self, windows: &'static [&'static [WindowRule]]) -> Registry {
        Registry { windows, ..self }
    }

    /// The scalar function called `name`, ignoring ASCII case.
    pub fn function(&self, name: &[u8]) -> Option<&'static FunctionRule> {
        self.functions
            .iter()
            .flat_map(|set| set.iter())
            .find(|f| same_word(f.name.as_bytes(), name))
    }

    /// The aggregate function called `name`, ignoring ASCII case.
    pub fn aggregate(&self, name: &[u8]) -> Option<&'static AggregateRule> {
        self.aggregates
            .iter()
            .flat_map(|set| set.iter())
            .find(|a| same_word(a.name.as_bytes(), name))
    }

    /// The window function called `name`, ignoring ASCII case.
    pub fn window(&self, name: &[u8]) -> Option<&'static WindowRule> {
        self.windows.iter().flat_map(|set| set.iter()).find(|w| same_word(w.name.as_bytes(), name))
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
