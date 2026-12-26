//! Shared window function compilation for SQL and PipeSQL.

use pipit_kernel::containers::SmallVec;
use pipit_kernel::ops::windows::{DenseRank, Lag, Lead, Rank, RowNumber, WindowAggregate};
use pipit_kernel::ops::{Compute, DynWindowFunction, Extension, Nulls, Order, Sort, Window};
use pipit_kernel::query::{Column, SMALL_VEC_MAX};

use crate::aggregate::{aggregate, bind_aggregate_call, child_count_of};
use crate::ast::{Node, Tag};
use crate::compile::Compiler;
use crate::error::{Error, ErrorCode, Unsupported};
use crate::expression::{compile_expr, is_null};
use crate::keywords::same_word;

const WINDOW_FUNCS: [&[u8]; 5] = [b"row_number", b"rank", b"dense_rank", b"lag", b"lead"];
const RANKS: [pipit_kernel::window_builtin::Ranking; 3] =
    [RowNumber::new(), Rank::new(), DenseRank::new()];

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

#[inline(never)]
pub(crate) fn column_of(
    compiler: &mut Compiler<'_, '_>,
    node: Node,
    ext: &mut Extension,
) -> Result<Column, Error> {
    if let Some(col) = compiler.substitute(node) {
        return Ok(col);
    }
    if matches!(node.tag(), Tag::Name | Tag::Qualified) {
        return Ok(compiler.find_column(node)?.column);
    }
    let expr = compile_expr(compiler, node)?;
    Ok(compiler.builder.compute(ext, expr)?)
}

fn compile_one_window(compiler: &mut Compiler<'_, '_>, over: Node) -> Result<(), Error> {
    let call = compiler.child(over, 0);
    let partition_list = compiler.child(over, 1);
    let order_list = compiler.child(over, 2);
    let part_count = partition_list.child_count() as usize;
    let total_keys = part_count + order_list.child_count() as usize;

    let mut pre_ext = compiler.builder.extend(total_keys + 2)?;
    let name_node = compiler.child(call, 0);
    let name = compiler.bytes(name_node.span());
    let argc = call.child_count() - 1;
    let mut inputs = [None; 2];
    let mut scalar = None;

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
            let val_col = column_of(compiler, compiler.child(call, 1), &mut pre_ext)?;
            let val_type = compiler.builder.column_type(val_col);
            inputs[0] = Some(val_col);
            if argc >= 2 {
                scalar = Some(compiler.compile_count_expr(compiler.child(call, 2))?);
            }
            if argc == 3 {
                let def_node = compiler.child(call, 3);
                if !is_null(compiler, def_node) {
                    let def_col = column_of(compiler, def_node, &mut pre_ext)?;
                    if compiler.builder.column_type(def_col) != val_type {
                        return Err(Error::new(ErrorCode::ArgumentType, compiler.span(def_node)));
                    }
                    inputs[1] = Some(def_col);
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
            inputs[0] = input;
            WindowAggregate::new(agg).into()
        }
    };

    let keys = compile_window_keys(compiler, partition_list, order_list, &mut pre_ext)?;
    let rows = compiler.rows();
    let rows = compiler.builder.extended(rows, pre_ext)?;
    #[expect(clippy::cast_possible_truncation, reason = "at most `LIST_MAX`")]
    let (rows, col) = compiler
        .builder
        .window(rows, part_count as u16, keys, func, inputs, scalar)
        .map_err(|e| compiler.at(e, over))?;
    compiler.set_rows(rows);
    compiler.substitutions.push((over, col))?;
    Ok(())
}

fn compile_window_keys(
    compiler: &mut Compiler<'_, '_>,
    partition_list: Node,
    order_list: Node,
    pre_ext: &mut Extension,
) -> Result<pipit_kernel::ops::Sorting, Error> {
    let part_count = partition_list.child_count() as usize;
    let total_keys = part_count + order_list.child_count() as usize;
    let mut keys = compiler.builder.sort(total_keys)?;
    for i in 0..total_keys {
        #[expect(clippy::cast_possible_truncation, reason = "at most `LIST_MAX`")]
        let (node, order, nulls) = if i < part_count {
            (compiler.child(partition_list, i as u32), Order::Ascending, Nulls::First)
        } else {
            let key = compiler.child(order_list, (i - part_count) as u32);
            (
                compiler.child(key, 0),
                if key.descending() { Order::Descending } else { Order::Ascending },
                if key.nulls_first() { Nulls::First } else { Nulls::Last },
            )
        };
        let col = column_of(compiler, node, pre_ext)?;
        keys.by_nulls(col, order, nulls)?;
    }
    Ok(keys)
}
