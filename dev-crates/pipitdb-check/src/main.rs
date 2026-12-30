//! CLI entrypoint for `pipitdb-check`.
//!
//! Usage:
//! - `pipitdb-check --worker` (internal isolated worker mode)
//! - `pipitdb-check run <corpus-dir>... [--jobs N] [--timeout-ms MS] [--budget BYTES] [--out DIR]`

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(not(target_family = "wasm"))]
fn main() {
    if let Err(err) = native::run() {
        eprintln!("pipitdb-check: {err}");
        std::process::exit(1);
    }
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use std::env;
    use std::io;
    use std::path::PathBuf;
    use std::thread;
    use std::time::{Duration, Instant};

    use pipitdb_check::report::write_outputs;
    use pipitdb_check::runner::{RunConfig, run_all};
    use pipitdb_check::worker::run_worker_loop;

    pub fn run() -> io::Result<()> {
        let mut args = env::args().skip(1);
        let Some(cmd) = args.next() else {
            return Err(usage());
        };
        if cmd == "--worker" {
            return run_worker_loop();
        }
        if cmd != "run" {
            return Err(usage());
        }

        let default_jobs = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let mut inputs = Vec::new();
        let mut jobs = default_jobs;
        let mut timeout_ms: u64 = 5_000;
        let mut budget_bytes: Option<usize> = None;
        let mut out_dir = PathBuf::from("pipitdb-check-out");

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--jobs" | "-j" => {
                    let val = args.next().ok_or_else(usage)?;
                    jobs = val.parse().map_err(|_| usage())?;
                }
                "--timeout-ms" => {
                    let val = args.next().ok_or_else(usage)?;
                    timeout_ms = val.parse().map_err(|_| usage())?;
                }
                "--budget" => {
                    let val = args.next().ok_or_else(usage)?;
                    budget_bytes = Some(val.parse().map_err(|_| usage())?);
                }
                "--out" | "-o" => {
                    out_dir = PathBuf::from(args.next().ok_or_else(usage)?);
                }
                _ => inputs.push(PathBuf::from(arg)),
            }
        }
        if inputs.is_empty() {
            return Err(usage());
        }

        let worker_exe = env::current_exe()?;
        let config = RunConfig {
            inputs,
            jobs,
            timeout: Duration::from_millis(timeout_ms),
            budget_bytes,
            worker_exe,
        };

        let start = Instant::now();
        let results = run_all(&config)?;
        let scorecard = write_outputs(&out_dir, &results)?;
        let elapsed = start.elapsed();

        eprintln!(
            "Checked {} cases in {:.2}s ({} workers) -> {}",
            scorecard.total,
            elapsed.as_secs_f64(),
            jobs,
            out_dir.display()
        );
        for (bucket, count) in &scorecard.totals {
            eprintln!("  {bucket:18} {count}");
        }
        Ok(())
    }

    fn usage() -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: pipitdb-check run <corpus-dir>... [--jobs N] [--timeout-ms MS] [--budget BYTES] [--out DIR]",
        )
    }
}
