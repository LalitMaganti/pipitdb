//! Shared window function compilation for SQL and PipeSQL.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::DynWindowFunction;
use pipit_kernel::query::SMALL_VEC_MAX;
use pipit_kernel::query::{Extension, Nulls, Order, Windowing};

use crate::aggregate::{aggregate, bind_aggregate_call, child_count_of};
use crate::ast::{Node, Tag};
use crate::compile::Compiler;
use crate::error::{Error, ErrorCode, Unsupported};

/// Compiles every window function expression (`Tag::Over`) inside `roots` and
/// records `(over_node, output_column)` in `compiler.substitutions`.
#[inline(never)]
pub fn compile_windows(compiler: &mut Compiler<'_, '_>, roots: &[Node]) -> Result<(), Error> {
    if !compiler.has_window() {
        return Ok(());
    }
    let overs = SmallVec::<Node>::new_in(compiler.scoped(), SMALL_VEC_MAX)?;
    for &root in roots {
        collect_overs(compiler, root, false, overs)?;
    }
    for &over in overs.iter() {
        compile_one_window(compiler, over)?;
    }
    Ok(())
}

fn collect_overs(
    compiler: &Compiler<'_, '_>,
    node: Node,
    inside_over: bool,
    out: &mut SmallVec<Node>,
) -> Result<(), Error> {
    if node.is_empty() || node.tag() == Tag::Query {
        return Ok(());
    }
    let is_over = node.tag() == Tag::Over;
    if is_over && inside_over {
        return Err(Error::unsupported(Unsupported::SelectExpression, compiler.span(node)));
    }
    for i in 0..child_count_of(node) {
        if node.tag() == Tag::Named && i == 1 {
            continue;
        }
        collect_overs(compiler, compiler.child(node, i), inside_over || is_over, out)?;
    }
    if is_over {
        out.push(node)?;
    }
    Ok(())
}

fn compile_one_window(compiler: &mut Compiler<'_, '_>, over: Node) -> Result<(), Error> {
    let call = compiler.child(over, 0);
    let partition_list = compiler.child(over, 1);
    let order_list = compiler.child(over, 2);
    let total_keys = (partition_list.child_count() + order_list.child_count()) as usize;

    let mut pre_ext = compiler.builder.extend(total_keys + 2)?;
    let name_node = compiler.child(call, 0);
    let name = compiler.bytes(name_node.span());

    let (func, [input_col, default_col], offset_expr) =
        if let Some(rule) = compiler.registry().window(name) {
            (rule.compile)(compiler, call, &mut pre_ext)?
        } else {
            let Some(rule) = aggregate(compiler, name) else {
                return Err(Error::new(ErrorCode::UnknownFunction, name_node.span()));
            };
            let (agg, input, _) = bind_aggregate_call(compiler, call, rule, false, &mut pre_ext)?;
            let func = DynWindowFunction::from_aggregate(compiler.env(), agg)?;
            (func, [input, None], None)
        };

    let mut windowing = compiler.builder.window(total_keys, func)?;
    compile_window_keys(compiler, partition_list, order_list, &mut pre_ext, &mut windowing)?;
    if let Some(col) = input_col {
        windowing.input(col);
    }
    if let Some(col) = default_col {
        windowing.default(col);
    }
    if let Some(expr) = offset_expr {
        windowing.offset(expr);
    }

    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, pre_ext)?;
    let (rows, col) =
        compiler.builder.windowed(rows, windowing).map_err(|e| compiler.at(e, over))?;
    compiler.set_rows(rows);
    compiler.substitutions.push((over, col))?;
    Ok(())
}

fn compile_window_keys(
    compiler: &mut Compiler<'_, '_>,
    partition_list: Node,
    order_list: Node,
    pre_ext: &mut Extension,
    windowing: &mut Windowing,
) -> Result<(), Error> {
    for i in 0..partition_list.child_count() {
        let col = compiler.compile_column(compiler.child(partition_list, i), pre_ext)?;
        windowing.partition_by(col)?;
    }
    for i in 0..order_list.child_count() {
        let key = compiler.child(order_list, i);
        let col = compiler.compile_column(compiler.child(key, 0), pre_ext)?;
        let order = if key.descending() { Order::Descending } else { Order::Ascending };
        let nulls = if key.nulls_first() { Nulls::First } else { Nulls::Last };
        windowing.order_by(col, order, nulls)?;
    }
    Ok(())
}
