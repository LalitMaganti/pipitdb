//! Shared aggregate function lookup and post-aggregate expression helpers,
//! used by both PipeSQL's `AGGREGATE` stage and plain SQL's `GROUP BY`.

use pipit_kernel::column::DataType;
use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::DynAggregate;
use pipit_kernel::function::aggregates::{Avg, Count, Max, Min, Sum};
use pipit_kernel::query::Column;
use pipit_kernel::query::{Extension, Grouping};
use pipit_kernel::{Error as KernelError, TypeError};

use crate::ast::{Node, Operator, Tag};
use crate::compile::Compiler;
use crate::error::{Error, Unsupported};
use crate::expression::compile_expr;
use crate::keywords::same_word;

/// Binds an aggregate function to the type of what it reads, or to rows for
/// `*`, or says it can't read them.
pub type BindAggregate = fn(Option<DataType>) -> Option<DynAggregate>;

/// The aggregate functions, by name.
const AGGREGATES: [(&str, BindAggregate); 5] = [
    ("count", |input| Some(Count::new(input).into())),
    ("sum", |input| Some(Sum::new(input?)?.into())),
    ("min", |input| Some(Min::new(input?).into())),
    ("max", |input| Some(Max::new(input?).into())),
    ("avg", |input| Some(Avg::new(input?)?.into())),
];

/// The aggregate function called `name`, ignoring case, and its canonical name.
pub fn aggregate(name: &[u8]) -> Option<(&'static str, BindAggregate)> {
    AGGREGATES.iter().find(|(f, _)| same_word(f.as_bytes(), name)).copied()
}

/// One `GROUP BY` key: its AST node (for structural matching), its pre-group
/// column (for `Name`/`Qualified` resolution), and its post-group column.
#[derive(Clone, Copy)]
pub struct GroupKey {
    /// The key's AST node.
    pub node: Node,
    /// The input column if the key was a direct column reference.
    pub input_column: Option<Column>,
    /// The column produced by `GROUP BY`.
    pub column: Column,
}

/// Computes a `GROUP BY` key, returning `(Some(col), col)` if it is a direct
/// column reference or `(None, computed_col)` if computed.
pub fn compute_group_key(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    extension: &mut Extension,
) -> Result<(Option<Column>, Column), Error> {
    if matches!(node.tag(), Tag::Name | Tag::Qualified) {
        let found = compiler.find_column(node)?;
        return Ok((Some(found.column), found.column));
    }
    let expr = compile_expr(compiler, node)?;
    let col = compiler.builder.compute(extension, expr)?;
    Ok((None, col))
}

/// Walks `node` before `GROUP BY` runs, recording every aggregate call (adding
/// it to `grouping`) and every `GROUP BY` key reference into `subs`.
pub fn collect_post_agg(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    group_keys: &[GroupKey],
    pre_ext: &mut Extension,
    grouping: &mut Grouping,
    subs: &mut SmallVec<(Node, Column)>,
) -> Result<(), Error> {
    if node.is_empty() || node.tag() == Tag::Query {
        return Ok(());
    }
    for key in group_keys {
        if nodes_equal(compiler, node, key.node) {
            subs.push((node, key.column))?;
            return Ok(());
        }
    }
    if matches!(node.tag(), Tag::Name | Tag::Qualified) {
        if let Ok(found) = compiler.find_column(node)
            && let Some(key) = group_keys.iter().find(|k| k.input_column == Some(found.column))
        {
            subs.push((node, key.column))?;
        }
        return Ok(());
    }
    let mut start = 0;
    if node.tag() == Tag::Over {
        let call = compiler.child(node, 0);
        for i in 1..call.child_count() {
            collect_post_agg(
                compiler,
                compiler.child(call, i),
                group_keys,
                pre_ext,
                grouping,
                subs,
            )?;
        }
        start = 1;
    } else if node.tag() == Tag::Call {
        let called = compiler.child(node, 0).span();
        if let Some((function_name, bind)) = aggregate(compiler.bytes(called)) {
            if node.child_count() == 2 && has_aggregate(compiler, compiler.child(node, 1)) {
                return Err(Error::unsupported(Unsupported::Aggregate, compiler.span(node)));
            }
            let col =
                compile_aggregate_call(compiler, node, function_name, bind, pre_ext, grouping)?;
            subs.push((node, col))?;
            return Ok(());
        }
    }
    for i in start..child_count_of(node) {
        if node.tag() == Tag::Named && i == 1 {
            continue;
        }
        collect_post_agg(compiler, compiler.child(node, i), group_keys, pre_ext, grouping, subs)?;
    }
    Ok(())
}

/// Binds an aggregate call (`count(*)`, `sum(DISTINCT x + 1)`, etc.), computing
/// its argument into `pre_ext` if needed.
#[inline(never)]
pub(crate) fn bind_aggregate_call(
    compiler: &mut Compiler<'_, '_>,
    call: Node,
    function_name: &'static str,
    bind: BindAggregate,
    allow_distinct: bool,
    pre_ext: &mut Extension,
) -> Result<(DynAggregate, Option<Column>, bool), Error> {
    let span = compiler.span(call);
    let unsupported = Error::unsupported(Unsupported::Aggregate, span);
    if call.child_count() != 2 {
        return Err(unsupported);
    }
    let mut argument = compiler.child(call, 1);
    let distinct = argument.tag() == Tag::Unary && argument.operator() == Operator::Distinct;
    if distinct {
        if !allow_distinct {
            return Err(unsupported);
        }
        argument = compiler.child(argument, 0);
    }
    let input = match argument.tag() {
        Tag::Star if function_name == "count" && !distinct => None,
        Tag::Star => return Err(unsupported),
        _ => Some(compiler.compile_column(argument, pre_ext)?),
    };
    let input_type = input.map(|c| compiler.builder.column_type(c));
    let Some(function) = bind(input_type) else {
        return Err(compiler.at(KernelError::WrongType(TypeError::Aggregated), call));
    };
    Ok((function, input, distinct))
}

/// Compiles a single aggregate call (`count(*)`, `sum(DISTINCT x + 1)`, etc.)
/// into `pre_ext` and `grouping`.
#[inline(never)]
pub fn compile_aggregate_call(
    compiler: &mut Compiler<'_, '_>,
    call: Node,
    function_name: &'static str,
    bind: BindAggregate,
    pre_ext: &mut Extension,
    grouping: &mut Grouping,
) -> Result<Column, Error> {
    let (function, input, distinct) =
        bind_aggregate_call(compiler, call, function_name, bind, true, pre_ext)?;
    compiler
        .builder
        .aggregate(grouping, function, input, distinct)
        .map_err(|e| compiler.at(e, call))
}

/// Whether `node` contains any aggregate function call outside subqueries.
pub fn has_aggregate(compiler: &Compiler<'_, '_>, node: Node) -> bool {
    count_aggregates(compiler, node) > 0
}

/// Counts aggregate function calls in `node`, not descending into subqueries.
pub fn count_aggregates(compiler: &Compiler<'_, '_>, node: Node) -> usize {
    if node.is_empty() || node.tag() == Tag::Query {
        return 0;
    }
    let mut total = 0;
    let mut start = 0;
    if node.tag() == Tag::Over {
        let call = compiler.child(node, 0);
        for i in 1..call.child_count() {
            total += count_aggregates(compiler, compiler.child(call, i));
        }
        start = 1;
    } else if node.tag() == Tag::Call
        && aggregate(compiler.bytes(compiler.child(node, 0).span())).is_some()
    {
        return 1;
    }
    for i in start..child_count_of(node) {
        if node.tag() == Tag::Named && i == 1 {
            continue;
        }
        total += count_aggregates(compiler, compiler.child(node, i));
    }
    total
}

/// Structural equality of two AST expressions (ignoring ASCII case on names).
pub(crate) fn nodes_equal(compiler: &Compiler<'_, '_>, a: Node, b: Node) -> bool {
    if a.tag() != b.tag() {
        return false;
    }
    if a.is_leaf() {
        let (ab, bb) = (compiler.bytes(a.span()), compiler.bytes(b.span()));
        return if matches!(a.tag(), Tag::Name | Tag::Word) { same_word(ab, bb) } else { ab == bb };
    }
    if matches!(a.tag(), Tag::Unary | Tag::Binary) && a.operator() != b.operator() {
        return false;
    }
    let count = child_count_of(a);
    if count != child_count_of(b) {
        return false;
    }
    (0..count).all(|i| nodes_equal(compiler, compiler.child(a, i), compiler.child(b, i)))
}

/// Number of children of `node` (0 for leaves and opaque frontend/query nodes).
#[inline(never)]
pub(crate) fn child_count_of(node: Node) -> u32 {
    match node.tag() {
        Tag::Unary | Tag::SortKey => 1,
        Tag::Binary | Tag::Named | Tag::Qualified => 2,
        Tag::Over => 3,
        Tag::Call | Tag::Case | Tag::List => node.child_count(),
        Tag::Name
        | Tag::Integer
        | Tag::Float
        | Tag::String
        | Tag::Star
        | Tag::Word
        | Tag::Custom
        | Tag::Query => 0,
    }
}
