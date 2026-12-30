//! Shared window function compilation for SQL and PipeSQL.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::DynWindowFunction;
use pipit_kernel::function::windows::{DenseRank, Lag, Lead, Rank, RowNumber, WindowAggregate};
use pipit_kernel::query::SMALL_VEC_MAX;
use pipit_kernel::query::{Extension, Nulls, Order, Windowing};

use crate::aggregate::{aggregate, bind_aggregate_call, child_count_of};
use crate::ast::{Node, Tag};
use crate::compile::Compiler;
use crate::error::{Error, ErrorCode, Unsupported};
use crate::expression::is_null;
use crate::keywords::same_word;

const WINDOW_FUNCS: [&[u8]; 5] = [b"row_number", b"rank", b"dense_rank", b"lag", b"lead"];
const RANKS: [pipit_kernel::query::Ranking; 3] = [RowNumber::new(), Rank::new(), DenseRank::new()];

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
    let argc = call.child_count() - 1;
    let mut input_col = None;
    let mut default_col = None;
    let mut offset_expr = None;

    let func: DynWindowFunction = match WINDOW_FUNCS.iter().position(|w| same_word(name, w)) {
        Some(idx @ 0..=2) => {
            if argc != 0 {
                return Err(Error::new(ErrorCode::ArgumentCount, compiler.span(call)));
            }
            (*at!(RANKS, idx)).into()
        }
        Some(idx) => {
            if !(1..=3).contains(&argc) {
                return Err(Error::new(ErrorCode::ArgumentCount, compiler.span(call)));
            }
            let val_col = compiler.compile_column(compiler.child(call, 1), &mut pre_ext)?;
            let val_type = compiler.builder.column_type(val_col);
            input_col = Some(val_col);
            if argc >= 2 {
                offset_expr = Some(compiler.compile_count_expr(compiler.child(call, 2))?);
            }
            if argc == 3 {
                let def_node = compiler.child(call, 3);
                if !is_null(compiler, def_node) {
                    let def_col = compiler.compile_column(def_node, &mut pre_ext)?;
                    if compiler.builder.column_type(def_col) != val_type {
                        return Err(Error::new(ErrorCode::ArgumentType, compiler.span(def_node)));
                    }
                    default_col = Some(def_col);
                }
            }
            if idx == 3 { Lag::new(val_type).into() } else { Lead::new(val_type).into() }
        }
        None => {
            let Some((agg_name, bind)) = aggregate(name) else {
                return Err(Error::new(ErrorCode::UnknownFunction, name_node.span()));
            };
            let (agg, input, _) =
                bind_aggregate_call(compiler, call, agg_name, bind, false, &mut pre_ext)?;
            input_col = input;
            WindowAggregate::new(agg).into()
        }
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
