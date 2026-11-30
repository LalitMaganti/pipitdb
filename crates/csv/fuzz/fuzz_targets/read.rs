//! Any bytes, read as CSV with a buffer size and options the first byte
//! picks, either read or fail with an error: never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pipit_csv::{CsvTable, Options};
use pipit_kernel::allocator::Heap;
use pipit_kernel::column::Forms;
use pipit_kernel::context::Context;
use pipit_kernel::env::{Env, Memory};
use pipit_kernel::row_batch::RowBatch;
use pipit_kernel::scannable::Scannable;

fuzz_target!(|data: &[u8]| {
    let Some((&pick, bytes)) = data.split_first() else { return };
    let options = Options {
        buffer_size: [1, 7, 64, 4096][usize::from(pick & 3)],
        decimal_separator: if pick & 4 == 0 { b'.' } else { b',' },
        ignore_errors: pick & 8 != 0,
        null_padding: pick & 128 != 0,
        header: [None, Some(true), Some(false), None][usize::from(pick >> 4 & 3)],
        ..Options::default()
    };
    let budget = if pick & 64 == 0 { 8 << 20 } else { 512 << 10 };
    let Ok(env) = Env::new(Memory::new(Heap, budget)) else { return };
    let Ok(table) = CsvTable::open(&env, &[&bytes], &options) else { return };
    let mut context = Context::new(&env, None);
    let columns: Vec<(u32, Forms)> = (0..table.column_count()).map(|c| (c, Forms::FLAT)).collect();
    let Ok(mut state) = table.open(&mut context, &columns) else { return };
    let mut batch = RowBatch::new();
    while let Ok(true) = table.next(&mut context, &mut state, &mut batch) {}
});
