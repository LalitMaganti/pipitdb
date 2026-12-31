//! What an embedder ships: SQL over Parquet files, compiled, planned and run
//! within a memory budget, and every value of its result read. CI measures
//! its size, built as a library as `dev-crates/pipitdb-bench/check_size.sh` does, so a
//! feature counts once SQL can reach it.

#![allow(unsafe_code)]
#![no_std]

use core::alloc::{GlobalAlloc, Layout};

use pipit_kernel::batch::EvalContext;
use pipit_kernel::batch::{DataType, Forms};
use pipit_kernel::containers::SmallVec;
use pipit_kernel::memory::Heap;
use pipit_kernel::memory::{Env, Memory};
use pipit_kernel::query::{Session, Step};
use pipit_kernel::table::{Catalog, DynScannable};
use pipit_parquet::{ParquetOpen, ParquetTable, Uncompressed};
use pipit_pipesql::stages::{AGGREGATION, JOINS, RELATIONAL};
use pipit_syntax::compile::compile;
use pipit_syntax::registry::CHOICES;
use pipit_syntax::registry::Registry;

/// Every stage and function PipeSQL comes with, and plain SQL and the string,
/// math and date functions if their features are on.
static PIPESQL: pipit_pipesql::PipeSql =
    pipit_pipesql::PipeSql::new(&[RELATIONAL, AGGREGATION, JOINS]);
static REGISTRY: Registry = Registry::new(&[
    &PIPESQL,
    #[cfg(feature = "sql")]
    &pipit_sql::SQL,
])
.with_functions(&[
    CHOICES,
    #[cfg(feature = "strings")]
    pipit_builtins::STRING_FUNCTIONS,
    #[cfg(feature = "math")]
    pipit_builtins::MATH_FUNCTIONS,
    #[cfg(feature = "dates")]
    pipit_builtins::DATE_FUNCTIONS,
])
.with_aggregates(&[pipit_builtins::AGGREGATE_FUNCTIONS])
.with_windows(&[pipit_builtins::WINDOW_FUNCTIONS]);

/// A table a query can read: its name, and its Parquet file.
#[repr(C)]
pub struct TableFile {
    pub name: *const u8,
    pub name_len: usize,
    pub data: *const u8,
    pub len: usize,
}

/// The tables, by name.
struct Tables<'a> {
    names: SmallVec<&'a str>,
    tables: SmallVec<DynScannable<'a>>,
}

impl Catalog for Tables<'_> {
    fn find(&self, name: &str) -> Option<&DynScannable<'_>> {
        let at = self.names.iter().position(|&table| table == name)?;
        self.tables.get(at)
    }
}

/// Runs `query`, of `query_len` bytes, over the `count` tables of `tables`,
/// in `budget` bytes, and returns a hash of every value of its result, or
/// `u64::MAX` if it fails.
///
/// # Safety
///
/// `tables` must be valid for `count` tables, each of whose names and files
/// valid for their lengths, and `query` for `query_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn run_query(
    tables: *const TableFile,
    count: usize,
    query: *const u8,
    query_len: usize,
    budget: usize,
) -> u64 {
    // SAFETY: guaranteed by the caller.
    let (files, query) = unsafe {
        (core::slice::from_raw_parts(tables, count), core::slice::from_raw_parts(query, query_len))
    };
    let Ok(env) = Env::new(Memory::new(Heap, budget)) else { return u64::MAX };
    run(&env, files, query).unwrap_or(u64::MAX)
}

/// Opens one in-memory table (CSV or Parquet) as a sans-I/O `DynScannable`.
fn open_table<'e>(env: &'e Env, id: u32, source: &[u8]) -> Option<DynScannable<'e>> {
    #[cfg(feature = "csv")]
    if !source.starts_with(b"PAR1") {
        let options = pipit_csv::Options::default();
        let file = pipit_csv::CsvFile { id, len: source.len() as u64 };
        let open = pipit_csv::CsvTable::open(env, &[file], options).ok()?;
        let table = pipit_kernel::io::drive(open, pipit_csv::CsvOpen::step, |req| {
            if req.copy_from(source) { Ok(()) } else { Err(pipit_csv::Error::Io) }
        })
        .ok()?;
        return DynScannable::new(env, table).ok();
    }
    let open = ParquetTable::open(env, &Uncompressed, &[(id, source.len() as u64)]).ok()?;
    let table = pipit_kernel::io::drive(open, ParquetOpen::step, |req| {
        if req.copy_from(source) { Ok(()) } else { Err(pipit_parquet::Error::Io) }
    })
    .ok()?;
    DynScannable::new(env, table).ok()
}

/// As `run_query`, with every allocation from `env`.
fn run(env: &Env, files: &[TableFile], query: &[u8]) -> Option<u64> {
    // The files, which their tables borrow for the query.
    let mut sources: SmallVec<&[u8]> = SmallVec::fixed(env, files.len()).ok()?;
    let mut tables = Tables {
        names: SmallVec::fixed(env, files.len()).ok()?,
        tables: SmallVec::fixed(env, files.len()).ok()?,
    };
    for file in files {
        // SAFETY: guaranteed by `run_query`'s caller.
        let (name, bytes) = unsafe {
            (
                core::slice::from_raw_parts(file.name, file.name_len),
                core::slice::from_raw_parts(file.data, file.len),
            )
        };
        tables.names.push(core::str::from_utf8(name).ok()?).ok()?;
        sources.push(bytes).ok()?;
    }
    for (id, &source) in sources.iter().enumerate() {
        let id = u32::try_from(id).ok()?;
        tables.tables.push(open_table(env, id, source)?).ok()?;
    }
    let mut session = Session::new(env);
    let prepared = session.prepare(compile(env, &REGISTRY, &tables, query).ok()?).ok()?;
    let mut rows = prepared.run(&mut session).ok()?;
    let mut context = EvalContext::new(env);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |word: u64| hash = (hash ^ word).wrapping_mul(0x0100_0000_01b3);
    loop {
        let batch = match rows.step().ok()? {
            Step::NeedBytes(mut req) => {
                let bytes = sources[req.file() as usize];
                let start = usize::try_from(req.offset()).ok()?;
                let dst = req.dst();
                dst.copy_from_slice(bytes.get(start..start + dst.len())?);
                req.complete();
                continue;
            }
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
        // `aligned_alloc` needs the size to be a multiple of the alignment.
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
