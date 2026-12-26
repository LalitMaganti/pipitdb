//! `iif`, `ifnull` and `coalesce`: functions that choose between their
//! arguments, so compile to `CASE`, as SQL's does. An embedder registers
//! them as the set `CHOICES`.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::query::Value;

use crate::ast::Node;
use crate::compile::Compiler;
use crate::error::Error;
use crate::expression::compile_arguments;
use crate::registry::FunctionRule;

pub const CHOICES: &[FunctionRule] = &[
    // `iif(c, a, b)`: `a` where `c` is true, else `b`.
    FunctionRule { name: "iif", compile: |c, node, depth| choose(c, (node, depth), (3, 3), true) },
    // `ifnull(a, b)`: `a`, or `b` where `a` is null.
    FunctionRule {
        name: "ifnull",
        compile: |c, node, depth| choose(c, (node, depth), (2, 2), false),
    },
    // `coalesce(a, b, …)`: the first argument that isn't null.
    FunctionRule {
        name: "coalesce",
        compile: |c, node, depth| choose(c, (node, depth), (2, u32::MAX), false),
    },
];

/// Chooses from the arguments of the call `node`, `depth` deep, of which it
/// has from `fewest` to `most`: if `conditions`, the value after the first
/// that's true, else the first that isn't null; or else the last.
fn choose(
    compiler: &mut Compiler<'_, '_>,
    (node, depth): (Node, usize),
    (fewest, most): (u32, u32),
    conditions: bool,
) -> Result<Value, Error> {
    let values = compile_arguments(compiler, (node, depth), fewest, most)?;
    // At least two, as `compile_arguments` checked.
    let Some((otherwise, tested)) = values.split_last() else { pipit_kernel::failed!() };
    let step = 1 + usize::from(conditions);
    let branches = SmallVec::fixed_in(compiler.plan_env(), tested.len() / step)?;
    for i in (0..tested.len()).step_by(step) {
        let condition = conditions.then(|| *at!(tested, i));
        branches.push((condition, *at!(tested, i + step - 1)))?;
    }
    Ok(compiler.builder.case(branches, *otherwise)?)
}
