//! Parallel replay runner with isolated `--worker` subprocesses, per-query
//! timeouts, crash/abort recovery, and Parquet blame isolation.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use crate::compare::compare_rows;
use crate::schema::{Bucket, Case, DuckDbOutcome, Mode, WorkerOutcome, WorkerRequest};

/// Configuration for a replay run.
#[derive(Clone, Debug)]
pub struct RunConfig {
    /// Corpus directories (or individual `.jsonl` shard files) to replay.
    pub inputs: Vec<PathBuf>,
    /// Number of parallel worker processes.
    pub jobs: usize,
    /// Hard per-query timeout.
    pub timeout: Duration,
    /// Optional memory budget in bytes for spill/OOM sweeps.
    pub budget_bytes: Option<usize>,
    /// Path to the `pipitdb-check` executable (defaults to current exe).
    pub worker_exe: PathBuf,
}

/// Evaluation result for a single case.
#[derive(Clone, Debug)]
pub struct CaseResult {
    /// Original case.
    pub case: Case,
    /// Final classification bucket.
    pub bucket: Bucket,
    /// Grouping key for deduplication / frequency rankings.
    pub group_key: String,
    /// Detailed diff, error message, or stderr backtrace.
    pub detail: String,
}

/// Loaded case together with its corpus base directory (for resolving relative
/// table paths).
struct LoadedCase {
    base_dir: PathBuf,
    case: Case,
}

/// Loads all cases from the configured corpus directories and `.jsonl` files.
pub fn load_cases(inputs: &[PathBuf]) -> io::Result<Vec<(PathBuf, Case)>> {
    let mut shards = Vec::new();
    for input in inputs {
        collect_shards(input, &mut shards)?;
    }
    shards.sort();

    let mut cases = Vec::new();
    for (base_dir, shard_path) in shards {
        let file = fs::File::open(&shard_path)?;
        let reader = BufReader::new(file);
        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let case: Case = serde_json::from_str(&line).map_err(|err| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}:{}: {err}", shard_path.display(), line_no + 1),
                )
            })?;
            cases.push((base_dir.clone(), case));
        }
    }
    Ok(cases)
}

fn collect_shards(path: &Path, out: &mut Vec<(PathBuf, PathBuf)>) -> io::Result<()> {
    if path.is_file() {
        let base = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        out.push((base, path.to_path_buf()));
        return Ok(());
    }
    let shards_dir = path.join("shards");
    if shards_dir.is_dir() {
        for entry in fs::read_dir(&shards_dir)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                out.push((path.to_path_buf(), p));
            }
        }
        return Ok(());
    }
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_shards(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            out.push((path.to_path_buf(), p));
        }
    }
    Ok(())
}

/// Runs all loaded cases in parallel across `config.jobs` isolated worker
/// subprocesses.
pub fn run_all(config: &RunConfig) -> io::Result<Vec<CaseResult>> {
    let loaded: Vec<LoadedCase> = load_cases(&config.inputs)?
        .into_iter()
        .map(|(base_dir, case)| LoadedCase { base_dir, case })
        .collect();

    // Run `table_check` cases first so Parquet-reader failures are known
    // before evaluating downstream queries (blame isolation).
    let (table_checks, regular): (Vec<LoadedCase>, Vec<LoadedCase>) =
        loaded.into_iter().partition(|lc| lc.case.table_check.is_some());

    let mut results = execute_batch(config, table_checks, &HashSet::new())?;

    let mut broken_tables = HashSet::new();
    for res in &results {
        if matches!(res.bucket, Bucket::ParquetErr | Bucket::ParquetMismatch)
            && let Some(path) = res.case.table_check.as_ref()
        {
            broken_tables.insert(path.clone());
        }
    }

    let regular_results = execute_batch(config, regular, &broken_tables)?;
    results.extend(regular_results);
    Ok(results)
}

fn execute_batch(
    config: &RunConfig,
    cases: Vec<LoadedCase>,
    broken_tables: &HashSet<String>,
) -> io::Result<Vec<CaseResult>> {
    if cases.is_empty() {
        return Ok(Vec::new());
    }
    let jobs = config.jobs.max(1).min(cases.len());
    let queue = Arc::new(Mutex::new(cases.into_iter()));
    let out = Arc::new(Mutex::new(Vec::new()));
    let broken = Arc::new(broken_tables.clone());

    let mut handles = Vec::with_capacity(jobs);
    for _ in 0..jobs {
        let queue = Arc::clone(&queue);
        let out = Arc::clone(&out);
        let broken = Arc::clone(&broken);
        let exe = config.worker_exe.clone();
        let timeout = config.timeout;
        let budget = config.budget_bytes;
        handles.push(thread::spawn(move || -> io::Result<()> {
            let mut worker = WorkerHandle::spawn(&exe)?;
            loop {
                let next = {
                    let mut guard = queue.lock().map_err(|_| io::Error::other("queue poisoned"))?;
                    guard.next()
                };
                let Some(loaded) = next else {
                    break;
                };
                let res = evaluate_case(&mut worker, &exe, &loaded, timeout, budget, &broken)?;
                let mut guard = out.lock().map_err(|_| io::Error::other("results poisoned"))?;
                guard.push(res);
            }
            worker.shutdown();
            Ok(())
        }));
    }

    for handle in handles {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err),
            Err(_) => return Err(io::Error::other("worker manager thread panicked")),
        }
    }

    let guard = out.lock().map_err(|_| io::Error::other("results poisoned"))?;
    Ok(guard.clone())
}

fn resolve_tables(base_dir: &Path, tables: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    tables
        .iter()
        .map(|(name, rel)| {
            let p = Path::new(rel);
            let resolved = if p.is_absolute() {
                rel.clone()
            } else {
                base_dir.join(p).to_string_lossy().into_owned()
            };
            (name.clone(), resolved)
        })
        .collect()
}

fn evaluate_case(
    worker: &mut WorkerHandle,
    exe: &Path,
    loaded: &LoadedCase,
    timeout: Duration,
    budget_bytes: Option<usize>,
    broken_tables: &HashSet<String>,
) -> io::Result<CaseResult> {
    let case = &loaded.case;

    // Skip DuckDB integer overflow cases (lazy evaluation makes overflow
    // unspecified, matching pipitdb's semantics).
    if let DuckDbOutcome::Err { kind, message } = &case.duckdb
        && kind == "overflow"
    {
        return Ok(CaseResult {
            case: case.clone(),
            bucket: Bucket::SkippedOverflow,
            group_key: "duckdb:overflow".into(),
            detail: message.clone(),
        });
    }

    // If any referenced table already failed its Parquet sanity check, tag
    // this query as Parquet-blocked instead of blaming the query engine.
    if case.table_check.is_none() {
        for rel in case.tables.values() {
            if broken_tables.contains(rel) {
                return Ok(CaseResult {
                    case: case.clone(),
                    bucket: Bucket::ParquetErr,
                    group_key: format!("table:{rel}"),
                    detail: format!("table `{rel}` failed Parquet sanity check"),
                });
            }
        }
    }

    let req = WorkerRequest {
        tables: resolve_tables(&loaded.base_dir, &case.tables),
        query: case.query.clone(),
        mode: case.mode,
        budget_bytes,
    };

    match worker.call(&req, timeout) {
        WorkerCall::Response(outcome) => Ok(classify(case, outcome)),
        WorkerCall::Crashed(stderr) => {
            *worker = WorkerHandle::spawn(exe)?;
            let fingerprint = panic_fingerprint(&stderr);
            Ok(CaseResult {
                case: case.clone(),
                bucket: Bucket::Panic,
                group_key: fingerprint,
                detail: stderr,
            })
        }
        WorkerCall::TimedOut => {
            worker.kill();
            *worker = WorkerHandle::spawn(exe)?;
            Ok(CaseResult {
                case: case.clone(),
                bucket: Bucket::Timeout,
                group_key: format!("timeout:{}", case.corpus),
                detail: format!("exceeded {} ms", timeout.as_millis()),
            })
        }
    }
}

fn classify(case: &Case, outcome: WorkerOutcome) -> CaseResult {
    match (&case.duckdb, outcome) {
        (
            DuckDbOutcome::Ok { row_count: exp_count, rows: exp_rows, hash: exp_hash },
            WorkerOutcome::Ok { row_count: act_count, rows: act_rows, hash: act_hash },
        ) => classify_ok(
            case,
            *exp_count,
            exp_rows.as_deref(),
            exp_hash.as_deref(),
            act_count,
            act_rows.as_deref(),
            &act_hash,
        ),
        (
            DuckDbOutcome::Ok { .. },
            WorkerOutcome::Err { category, subtype, token, message, .. },
        ) => {
            let bucket = match category.as_str() {
                "open" => Bucket::ParquetErr,
                "lex" => Bucket::LexErr,
                "syntax" => Bucket::SyntaxErr,
                "bind" => Bucket::BindErr,
                "type" => Bucket::TypeErr,
                "unsupported" | "run_unsupported" => Bucket::UnsupportedErr,
                "limit" => Bucket::LimitErr,
                "oom" => Bucket::OomErr,
                "overflow" => Bucket::SkippedOverflow,
                _ => Bucket::RuntimeErr,
            };
            let group_key = match token {
                Some(tok) if !tok.is_empty() => format!("{subtype}:{}", normalize_token(&tok)),
                _ => format!("{category}:{subtype}"),
            };
            CaseResult { case: case.clone(), bucket, group_key, detail: message }
        }
        (DuckDbOutcome::Err { kind, message }, WorkerOutcome::Ok { row_count, .. }) => CaseResult {
            case: case.clone(),
            bucket: Bucket::UnexpectedOk,
            group_key: format!("duckdb_{kind}"),
            detail: format!(
                "duckdb errored ({kind}: {message}), pipitdb returned {row_count} rows"
            ),
        },
        (DuckDbOutcome::Err { .. }, WorkerOutcome::Err { .. }) => pass_result(case),
    }
}

fn pass_result(case: &Case) -> CaseResult {
    CaseResult {
        case: case.clone(),
        bucket: Bucket::Pass,
        group_key: String::new(),
        detail: String::new(),
    }
}

fn classify_ok(
    case: &Case,
    exp_count: usize,
    exp_rows: Option<&[Vec<String>]>,
    exp_hash: Option<&str>,
    act_count: usize,
    act_rows: Option<&[Vec<String>]>,
    act_hash: &str,
) -> CaseResult {
    if case.mode == Mode::Parse {
        return pass_result(case);
    }
    let diff = if let (Some(er), Some(ar)) = (exp_rows, act_rows) {
        compare_rows(er, ar, case.ordered)
    } else if exp_count != act_count {
        Err(format!("row count mismatch: duckdb={exp_count} pipitdb={act_count}"))
    } else if let Some(eh) = exp_hash
        && eh != act_hash
    {
        Err(format!("hash mismatch ({act_count} rows): duckdb={eh} pipitdb={act_hash}"))
    } else {
        Ok(())
    };
    match diff {
        Ok(()) => pass_result(case),
        Err(msg) => CaseResult {
            case: case.clone(),
            bucket: if case.table_check.is_some() {
                Bucket::ParquetMismatch
            } else {
                Bucket::WrongResult
            },
            group_key: if let Some(t) = case.table_check.as_ref() {
                format!("parquet_mismatch:{t}")
            } else {
                format!("wrong_result:{}", case.id)
            },
            detail: msg,
        },
    }
}

fn normalize_token(tok: &str) -> String {
    let trimmed = tok.trim();
    if trimmed.chars().count() > 32 {
        let prefix: String = trimmed.chars().take(32).collect();
        format!("{prefix}...")
    } else {
        trimmed.to_ascii_lowercase()
    }
}

fn panic_fingerprint(stderr: &str) -> String {
    // Prefer the first crate frame outside `check.rs` so all aborts at the
    // same `check!` call site deduplicate regardless of worker PID/thread ID.
    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(loc) = trimmed.strip_prefix("at ./crates/")
            && !loc.starts_with("pipitdb-kernel/src/check.rs")
        {
            return format!("crates/{loc}");
        }
    }
    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(idx) = trimmed.find("panicked at ") {
            return trimmed[idx..].to_string();
        }
    }
    stderr
        .lines()
        .find(|l| !l.trim().is_empty())
        .map_or_else(|| "abort:unknown".into(), |l| l.trim().to_string())
}

enum WorkerCall {
    Response(WorkerOutcome),
    Crashed(String),
    TimedOut,
}

struct WorkerHandle {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<io::Result<Option<String>>>,
    stderr_handle: Option<thread::JoinHandle<String>>,
}

impl WorkerHandle {
    fn spawn(exe: &Path) -> io::Result<WorkerHandle> {
        let mut child = Command::new(exe)
            .arg("--worker")
            .env("RUST_BACKTRACE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdin = child.stdin.take().ok_or_else(|| io::Error::other("missing worker stdin"))?;
        let stdout =
            child.stdout.take().ok_or_else(|| io::Error::other("missing worker stdout"))?;
        let mut stderr =
            child.stderr.take().ok_or_else(|| io::Error::other("missing worker stderr"))?;

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Ok(Some(line))).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        break;
                    }
                }
            }
        });

        let stderr_handle = thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        });

        Ok(WorkerHandle { child, stdin, rx, stderr_handle: Some(stderr_handle) })
    }

    fn call(&mut self, req: &WorkerRequest, timeout: Duration) -> WorkerCall {
        let Ok(payload) = serde_json::to_string(req) else {
            return WorkerCall::Crashed("failed to serialize request".into());
        };
        if writeln!(self.stdin, "{payload}").is_err() || self.stdin.flush().is_err() {
            return WorkerCall::Crashed(self.collect_crash());
        }
        match self.rx.recv_timeout(timeout) {
            Ok(Ok(Some(line))) => match serde_json::from_str::<WorkerOutcome>(&line) {
                Ok(outcome) => WorkerCall::Response(outcome),
                Err(err) => WorkerCall::Crashed(format!("bad worker JSON: {err}\nline: {line}")),
            },
            Ok(Ok(None) | Err(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                WorkerCall::Crashed(self.collect_crash())
            }
            Err(mpsc::RecvTimeoutError::Timeout) => WorkerCall::TimedOut,
        }
    }

    fn collect_crash(&mut self) -> String {
        let status = self.child.wait().ok();
        let stderr = self.stderr_handle.take().and_then(|h| h.join().ok()).unwrap_or_default();
        if stderr.is_empty() { format!("worker exited abnormally ({status:?})") } else { stderr }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn shutdown(mut self) {
        drop(self.stdin);
        let _ = self.child.wait();
    }
}
