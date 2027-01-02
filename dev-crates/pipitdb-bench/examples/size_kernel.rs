//! Kernel-only binary size example: exercises every built-in kernel operator,
//! expression, aggregate, and window function over an in-memory `Table`,
//! without any query frontend or file reader.

#![allow(unsafe_code)]
#![no_std]

use core::alloc::{GlobalAlloc, Layout};

use pipit_kernel::batch::{ColumnView, DataType, EvalContext, Forms, Selection};
use pipit_kernel::containers::SmallVec;
use pipit_kernel::function::{
    Aggregate, AggregateInfo, DynAggregate, DynWindowFunction, WindowArgs, WindowFunction,
    WindowInfo, WindowPartitions,
};
use pipit_kernel::memory::{AllocError, Env, Heap, Memory};
use pipit_kernel::query::{Binary, Builder, JoinKind, Named, Nulls, Order, Unary};
use pipit_kernel::query::{Prepared, Session, Step};
use pipit_kernel::table::DynScannable;
use pipit_kernel::table::Table;

struct CountRows;
impl Aggregate for CountRows {
    type State = SmallVec<i64>;
    fn info(&self) -> AggregateInfo {
        AggregateInfo {
            output: DataType::Int64,
            nullable: false,
            ignores_distinct: false,
            from_summary: None,
        }
    }
    fn open(&self, env: &Env) -> Result<SmallVec<i64>, AllocError> {
        SmallVec::new(env, 1 << 20)
    }
    fn update(
        &self,
        _: &mut EvalContext,
        counts: &mut SmallVec<i64>,
        group_count: u32,
        groups: Option<&[u32]>,
        selection: &Selection,
        _: &[&ColumnView],
    ) -> Result<(), pipit_kernel::Error> {
        let need = group_count as usize;
        if counts.len() < need {
            counts.extend_zeroed(need - counts.len())?;
        }
        match groups {
            None => counts[0] += i64::from(selection.len()),
            Some(g) => {
                for &id in g {
                    counts[id as usize] += 1;
                }
            }
        }
        Ok(())
    }
    fn finalize(
        &self,
        ctx: &mut EvalContext,
        counts: &mut SmallVec<i64>,
        groups: &[u32],
    ) -> Result<ColumnView, pipit_kernel::Error> {
        let mut out = ctx.values::<i64>(groups.len())?;
        for &g in groups {
            out.push(counts.get(g as usize).copied().unwrap_or(0));
        }
        Ok(ColumnView::new(ctx, DataType::Int64, out.finish(), None)?)
    }
}

struct RowNum;
impl WindowFunction for RowNum {
    type State = ();
    fn info(&self) -> WindowInfo {
        WindowInfo { output: DataType::Int64, nullable: false, needs_ties: false }
    }
    fn open(&self, _: &Env) -> Result<(), AllocError> {
        Ok(())
    }
    fn emit(
        &self,
        ctx: &mut EvalContext,
        (): &mut (),
        part: &mut WindowPartitions<'_>,
        _: WindowArgs,
    ) -> Result<ColumnView, pipit_kernel::Error> {
        let mut out = ctx.values::<i64>(part.count() as usize)?;
        for i in 0..part.count() {
            out.push(i64::from(part.first() + i) + 1);
        }
        Ok(ColumnView::new(ctx, DataType::Int64, out.finish(), None)?)
    }
}

/// Runs a kernel-only query over `count` `i64` values in `budget` bytes and
/// returns a hash of every output value, or `u64::MAX` on error.
///
/// # Safety
///
/// `rows` must be valid for `count` `i64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn run_kernel(
    rows: *const i64,
    count: usize,
    mode: u32,
    budget: usize,
) -> u64 {
    // SAFETY: guaranteed by the caller.
    let input = unsafe { core::slice::from_raw_parts(rows, count) };
    let Ok(env) = Env::new(Memory::new(Heap, budget)) else { return u64::MAX };
    run(&env, input, mode).unwrap_or(u64::MAX)
}

fn kernel_table<'e>(env: &'e Env, input: &[i64]) -> Option<DynScannable<'e>> {
    let mut ctx = EvalContext::new(env);
    let mut ints = ctx.values::<i64>(input.len()).ok()?;
    ints.extend_from_slice(input);
    let int_col = ColumnView::new(&mut ctx, DataType::Int64, ints.finish(), None).ok()?;
    let mut floats = ctx.values::<f64>(input.len()).ok()?;
    for &val in input {
        #[expect(clippy::cast_precision_loss, reason = "size example")]
        floats.push(val as f64);
    }
    let float_col = ColumnView::new(&mut ctx, DataType::Float64, floats.finish(), None).ok()?;
    let table = Table::new(
        env,
        &[("k", DataType::Int64), ("v", DataType::Float64)],
        &[&[int_col, float_col]],
    )
    .ok()?;
    DynScannable::new(env, table).ok()
}

#[expect(clippy::too_many_lines, reason = "exercises every kernel op in one plan")]
fn run(env: &Env, input: &[i64], mode: u32) -> Option<u64> {
    let scannable = kernel_table(env, input)?;

    let mut builder = Builder::new(env).ok()?;
    let (r0, c0) = builder.scan(&scannable).ok()?;
    let mut i0 = c0.iter();
    let (k0, v0) = (i0.next()?, i0.next()?);
    let cte = builder.define_cte(r0, &[k0, v0]).ok()?;
    let (r1, c1) = builder.read_cte(cte).ok()?;
    let (r2, c2) = builder.read_cte(cte).ok()?;
    let mut i1 = c1.iter();
    let (k1, v1) = (i1.next()?, i1.next()?);
    let mut i2 = c2.iter();
    let (k2, v2) = (i2.next()?, i2.next()?);

    let kind = match mode & 3 {
        0 => JoinKind::Inner,
        1 => JoinKind::Left,
        _ => JoinKind::Mark,
    };
    let joining =
        builder.join(kind, (r1, [k1, v1].into_iter()), (r2, [k2, v2].into_iter())).ok()?;
    let lhs = builder.column_value(k1).ok()?;
    let rhs = builder.column_value(k2).ok()?;
    builder.binary(Binary::Equal, lhs, rhs).ok()?;
    let cond = builder.expr().ok()?;
    let mut rel = builder.joined(joining, Some(cond)).ok()?;

    let kv = builder.column_value(k1).ok()?;
    let zero = builder.int(0).ok()?;
    let gt = builder.binary(Binary::Greater, kv, zero).ok()?;
    let mut list = builder.in_list(kv);
    builder.list_int(&mut list, 1).ok()?;
    builder.list_int(&mut list, 2).ok()?;
    let in_l = builder.listed(list).ok()?;
    let not_null = builder.unary(Unary::IsNotNull, kv).ok()?;
    let pred = builder.binary(Binary::Or, gt, in_l).ok()?;
    builder.binary(Binary::And, pred, not_null).ok()?;
    let fcond = builder.expr().ok()?;
    rel = builder.filter(rel, fcond).ok()?;

    let mut ext = builder.extend(1).ok()?;
    let vv = builder.column_value(v1).ok()?;
    let one = builder.double(1.0).ok()?;
    builder.binary(Binary::Add, vv, one).ok()?;
    let expr = builder.expr().ok()?;
    let c_add = builder.compute(&mut ext, expr).ok()?;
    rel = builder.extended(rel, ext).ok()?;

    let wf: DynWindowFunction = match (mode >> 2) & 1 {
        0 => DynWindowFunction::new(env, RowNum).ok()?,
        _ => {
            DynWindowFunction::from_aggregate(env, DynAggregate::new(env, CountRows).ok()?).ok()?
        }
    };
    let mut win = builder.window(2, wf).ok()?;
    win.partition_by(k1).ok()?;
    win.order_by(c_add, Order::Ascending, Nulls::First).ok()?;
    let (wrel, wcol) = builder.windowed(rel, win).ok()?;
    rel = wrel;

    let mut grp = builder.group(1, 2).ok()?;
    builder.group_by(&mut grp, k1).ok()?;
    let _ =
        builder.aggregate(&mut grp, DynAggregate::new(env, CountRows).ok()?, None, false).ok()?;
    let agg_col = builder
        .aggregate(&mut grp, DynAggregate::new(env, CountRows).ok()?, Some(wcol), true)
        .ok()?;
    rel = builder.grouped(rel, grp).ok()?;

    let mut out_cols = [k1, agg_col];
    if mode & 64 != 0 {
        let (r3, c3) = builder.scan(&scannable).ok()?;
        let mut i3 = c3.iter();
        let (k3, v3) = (i3.next()?, i3.next()?);
        rel = builder.union_all(rel, &mut out_cols, r3, &[k3, v3]).ok()?;
    }

    let mut sort = builder.sort(1).ok()?;
    sort.by(out_cols[1], Order::Descending).ok()?;
    rel = builder.sorted(rel, sort).ok()?;
    builder.int(10).ok()?;
    let lim = builder.expr().ok()?;
    rel = builder.limit(rel, lim, None).ok()?;

    let k_name = builder.names_mut().add("k").ok()?;
    let avg_name = builder.names_mut().add("avg").ok()?;
    let outputs = SmallVec::fixed_from(
        env,
        [
            Named { name: k_name, column: out_cols[0] },
            Named { name: avg_name, column: out_cols[1] },
        ]
        .into_iter(),
    )
    .ok()?;
    let plan = builder.finish(rel, outputs).ok()?;
    let mut session = Session::new(env);
    let prepared = session.prepare(plan).ok()?;
    hash_rows(env, &mut session, &prepared)
}

fn hash_rows(env: &Env, session: &mut Session<'_>, prepared: &Prepared<'_>) -> Option<u64> {
    let mut rows = prepared.run(session).ok()?;
    let mut context = EvalContext::new(env);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |word: u64| hash = (hash ^ word).wrapping_mul(0x0100_0000_01b3);
    loop {
        let batch = match rows.step().ok()? {
            Step::NeedBytes(_) => return None,
            Step::Batch(batch) => batch,
            Step::Done => break,
        };
        for column in prepared.columns() {
            let mut values = batch.column(column.position).clone();
            values.make_in(&mut context, Forms::FLAT).ok()?;
            let selection = batch.selection();
            for row in (0..selection.len()).map(|i| selection.kept().row(i)) {
                if values.is_null(row) {
                    mix(u64::MAX);
                    continue;
                }
                match values.data_type() {
                    DataType::Int64 => mix(values.int64s()[row as usize].cast_unsigned()),
                    DataType::Float64 => mix(values.float64s()[row as usize].to_bits()),
                    DataType::String => {
                        for &byte in values.string_values().get(row as usize) {
                            mix(u64::from(byte));
                        }
                    }
                }
            }
        }
    }
    Some(hash)
}

#[cfg_attr(target_arch = "wasm32", link(wasm_import_module = "env"))]
#[cfg_attr(not(target_arch = "wasm32"), link(name = "c"))]
unsafe extern "C" {
    fn aligned_alloc(align: usize, size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
}

struct LibcAllocator;

// SAFETY: `aligned_alloc` returns memory valid for the layout.
unsafe impl GlobalAlloc for LibcAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let layout = layout.pad_to_align();
        // SAFETY: the alignment is a power of two and divides the size.
        unsafe { aligned_alloc(layout.align(), layout.size()) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _: Layout) {
        // SAFETY: `ptr` came from `aligned_alloc`.
        unsafe { free(ptr) }
    }
}

#[global_allocator]
static ALLOCATOR: LibcAllocator = LibcAllocator;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
