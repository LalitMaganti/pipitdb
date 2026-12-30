//! TODO(#1087)

use pipit_kernel::column::DataType;
use pipit_kernel::containers::SmallVec;
use pipit_kernel::error::{Error as KernelError, TypeError};
use pipit_kernel::ops::aggregates::{Avg, Count, Max, Min, Sum};
use pipit_kernel::ops::{Aggregate, Compute, DynAggregate, Extension, Grouping};
use pipit_kernel::query::Column;

use crate::ast::{Node, Operator, Tag};
use crate::compile::Compiler;
use crate::error::{Error, Unsupported};
use crate::expression::compile_expr;
use crate::keywords::same_word;

/// TODO(#1087)
pub type BindAggregate = fn(Option<DataType>) -> Option<DynAggregate>;

/// The aggregate functions, by name.
const AGGREGATES: [(&str, BindAggregate); 5] = [
    ("count", |input| Some(Count::new(input).into())),
    ("sum", |input| Some(Sum::new(input?)?.into())),
    ("min", |input| Some(Min::new(input?).into())),
    ("max", |input| Some(Max::new(input?).into())),
    ("avg", |input| Some(Avg::new(input?)?.into())),
];

/// TODO(#1087)
pub fn aggregate(name: &[u8]) -> Option<(&'static str, BindAggregate)> {
    AGGREGATES.iter().find(|(f, _)| same_word(f.as_bytes(), name)).copied()
}

/// TODO(#1087)
#[derive(Clone, Copy)]
pub struct GroupKey {
    /// TODO(#1087)
    pub node: Node,
    /// TODO(#1087)
    pub input_column: Option<Column>,
    /// TODO(#1087)
    pub column: Column,
}

/// TODO(#1087)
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

/// TODO(#1087)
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

/// TODO(#1087)
#[inline(never)]
pub fn bind_aggregate_call(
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

/// TODO(#1087)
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

/// TODO(#1087)
pub fn has_aggregate(compiler: &Compiler<'_, '_>, node: Node) -> bool {
    count_aggregates(compiler, node) > 0
}

/// TODO(#1087)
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

/// TODO(#1087)
pub fn nodes_equal(compiler: &Compiler<'_, '_>, a: Node, b: Node) -> bool {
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

/// TODO(#1087)
#[inline(never)]
pub fn child_count_of(node: Node) -> u32 {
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
