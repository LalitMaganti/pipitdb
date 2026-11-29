fn main() {
    #[cfg(not(target_family = "wasm"))]
    pipitdb_fuzz::cli::main();
}
