#![no_main]

libfuzzer_sys::fuzz_target!(|bytes: &[u8]| {
    let Some((&chance, bytes)) = bytes.split_first() else { return };
    pipitdb_fuzz::check_pending(bytes, u32::from(chance));
});
