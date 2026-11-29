//! The command line: a parent running workers, each a process running a
//! batch of cases, so a panic ends one batch, not the run.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::case::{self, Case, Class, Outcome, Runner};
use crate::pipit;
use crate::query::sql;
use crate::shrink;
use crate::value::show_row;

const USAGE: &str = "usage: pipitdb-fuzz COMMAND [OPTIONS]

  run       Runs cases in worker processes until --minutes or --cases.
              --seed N --jobs N --minutes N --cases N --out DIR --no-oracle
  repro     Runs one case and says what it found.
              --seed N --case N | --file CASE.json, [--no-run]
  shrink    Shrinks a failing case, each try in a process of its own.
              --seed N --case N | --file CASE.json, and --out DIR
";

struct Args(Vec<String>);

impl Args {
    fn value(&self, name: &str) -> Option<&str> {
        let at = self.0.iter().position(|a| a == name)?;
        self.0.get(at + 1).map(String::as_str)
    }

    fn number(&self, name: &str, default: u64) -> u64 {
        self.value(name).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    fn flag(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }

    fn out(&self) -> PathBuf {
        self.value("--out").map_or_else(|| std::env::temp_dir().join("pipitdb-fuzz"), PathBuf::from)
    }

    fn case(&self) -> Case {
        if let Some(file) = self.value("--file") {
            let text = std::fs::read_to_string(file).expect("reads the case");
            return serde_json::from_str(&text).expect("parses the case");
        }
        let oracle = !self.flag("--no-oracle");
        case::generate(self.number("--seed", 0), self.number("--case", 0), oracle)
    }

    fn runner(&self, dir: PathBuf) -> Runner {
        Runner::new(dir, !self.flag("--no-oracle"))
    }
}

pub fn main() {
    let args = Args(std::env::args().skip(1).collect());
    match args.0.first().map(String::as_str) {
        Some("run") => run(&args),
        Some("worker") => worker(&args),
        Some("eval") => eval(&args),
        Some("repro") => repro(&args),
        Some("shrink") => shrink_command(&args),
        _ => {
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    }
}

fn tag(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Pass => "pass".into(),
        Outcome::Skip(why) => format!("skip:{why}"),
        Outcome::Unsupported(why) => format!("unsupported:{why}"),
        Outcome::Known(why) => format!("known:{why}"),
        Outcome::Fail { class, signature, .. } => format!("fail:{class:?}:{signature}"),
    }
}

/// One line about each case: `START i` before it, and `DONE i outcome`
/// after.
fn worker(args: &Args) {
    let seed = args.number("--seed", 0);
    let start = args.number("--start", 0);
    let mut runner = args.runner(args.out());
    let oracle = runner.duck.is_some();
    let mut stdout = std::io::stdout();
    for index in start..start + args.number("--count", 100) {
        let case = case::generate(seed, index, oracle);
        let _ = writeln!(stdout, "START {index}");
        let _ = stdout.flush();
        let outcome = runner.run(&case);
        let _ = writeln!(stdout, "DONE {index} {}", tag(&outcome));
        let _ = stdout.flush();
    }
}

/// Runs a case alone and prints its outcome, for a shrinker in another
/// process, which a panic here doesn't end.
fn eval(args: &Args) {
    let mut runner = args.runner(args.out());
    println!("OUTCOME {}", tag(&runner.run(&args.case())));
}

fn repro(args: &Args) {
    let case = args.case();
    let mut runner = args.runner(args.out().join("repro"));
    print!("{}", describe(&mut runner, &case, !args.flag("--no-run")));
}

/// A case as text: its tables and queries, and if `run`, what each engine
/// gave and what the check found.
fn describe(runner: &mut Runner, case: &Case, run: bool) -> String {
    let mut out = format!(
        "check: {:?}\nlayout: {:?}\nswarm: {}\n",
        case.check,
        case.layout,
        case.swarm.show()
    );
    for t in &case.tables {
        let columns: Vec<String> =
            t.columns.iter().map(|c| format!("{} {:?}", c.name, c.ty)).collect();
        let _ = writeln!(out, "table {} ({} rows): {}", t.name, t.rows, columns.join(", "));
        for row in 0..t.rows.min(40) {
            let cells: Vec<_> = t.columns.iter().map(|c| c.values[row].clone()).collect();
            let _ = writeln!(out, "  {}", show_row(&cells));
        }
    }
    let _ = writeln!(out, "PipeSQL: {}", case.query.pipesql());
    let sql = sql(&case.tables, &case.query);
    if let Some(sql) = &sql {
        let _ = writeln!(out, "SQL: {}", sql.text);
    }
    if !run {
        return out;
    }
    let show = |rows: &[Vec<crate::value::Value>]| {
        let lines: Vec<String> = rows.iter().take(30).map(|r| show_row(r)).collect();
        format!("{} rows: {}", rows.len(), lines.join(" "))
    };
    let outcome = match runner.run(case) {
        Outcome::Fail { class, signature, detail } => {
            format!("outcome: {class:?}: {signature}\n{detail}\n")
        }
        other => format!("outcome: {other:?}\n"),
    };
    if let Ok(stored) = runner.stored(&case.tables, case.layout) {
        let ours = pipit::run(&stored, &case.query.pipesql(), usize::MAX);
        let _ = writeln!(out, "pipitdb: {}", ours.map_or_else(|e| e.0, |o| show(&o.rows)));
        if let (Some(duck), Some(sql)) = (&runner.duck, &sql) {
            let _ = writeln!(
                out,
                "DuckDB: {}",
                duck.query(&sql.text).map_or_else(|e| e, |rows| show(&rows))
            );
        }
    }
    out + &outcome
}

/// What a crash's stderr says, as a signature: where it panicked, and why.
fn crash_signature(stderr: &str) -> String {
    let Some(at) = stderr.find("panicked at ") else {
        let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no output");
        return format!("abort: {}", strip_digits(last));
    };
    let mut lines = stderr[at + "panicked at ".len()..].lines();
    // The file and line, not the column.
    let place = lines.next().unwrap_or("").trim_end_matches(':');
    let place = place.rsplit_once(':').map_or(place, |(p, _)| p);
    let message: String = lines.next().unwrap_or("").chars().take(100).collect();
    // A `failed!()` panics in check.rs: the backtrace says whose it is.
    let place = if place.contains("check.rs:") {
        let caller = stderr
            .lines()
            .filter_map(|l| l.trim().strip_prefix("at ./"))
            .find(|l| !l.contains("check.rs") && l.starts_with("crates/"))
            .map_or(place, |l| l.rsplit_once(':').map_or(l, |(p, _)| p));
        format!("failed!() from {caller}")
    } else {
        place.to_string()
    };
    format!("panic at {place}: {}", strip_digits(&message))
}

fn strip_digits(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '0'..='9' if out.ends_with('N') => {}
            '0'..='9' => out.push('N'),
            c => out.push(c),
        }
    }
    out
}

/// What a case fails with: its class and signature.
type Failure = (Class, String);

/// Runs `case` in a process of its own: what it fails with, if it does.
fn eval_in_process(exe: &Path, dir: &Path, case: &Case) -> Option<Failure> {
    let file = dir.join("try.json");
    std::fs::write(&file, serde_json::to_string(case).ok()?).ok()?;
    let mut child = Command::new(exe)
        .env("RUST_BACKTRACE", "1")
        .args(["eval", "--file"])
        .arg(&file)
        .arg("--out")
        .arg(dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let start = Instant::now();
    while child.try_wait().ok()?.is_none() {
        if start.elapsed() > Duration::from_secs(30) {
            let _ = child.kill();
            let _ = child.wait();
            return Some((Class::Timeout, "timeout".into()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let output = child.wait_with_output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let Some(line) = stdout.lines().find_map(|l| l.strip_prefix("OUTCOME ")) else {
        return Some((Class::Crash, crash_signature(&String::from_utf8_lossy(&output.stderr))));
    };
    let (class, signature) = line.strip_prefix("fail:")?.split_once(':')?;
    let class = match class {
        "WrongResult" => Class::WrongResult,
        "Error" => Class::Error,
        _ => Class::MissedError,
    };
    Some((class, signature.to_string()))
}

/// Shrinks a failing case, and writes it as JSON and a report beside it.
fn shrink_command(args: &Args) {
    let case = args.case();
    let out = args.out();
    let dir = out.join(format!("shrink-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let exe = std::env::current_exe().expect("knows its path");
    let Some(failure) = eval_in_process(&exe, &dir, &case) else {
        println!("passes: nothing to shrink");
        return;
    };
    let limit = Duration::from_secs(args.number("--seconds", 600));
    let (small, tries) =
        shrink::shrink(&case, &failure, limit, &mut |c| eval_in_process(&exe, &dir, c));
    let failures = out.join("failures");
    let _ = std::fs::create_dir_all(&failures);
    let name = failures.join(format!("{}-{}", case.seed, case.index));
    let json = name.with_extension("json");
    let _ = std::fs::write(&json, serde_json::to_string(&small).unwrap_or_default());
    let command = "cargo run --profile fuzz -p pipitdb-fuzz --features oracle -- repro";
    let mut report = format!(
        "{:?}: {}\nrepro: {command} --seed {} --case {}\nshrunk: {command} --file {}\n",
        failure.0,
        failure.1,
        case.seed,
        case.index,
        json.display()
    );
    // A crash can't be described in this process, which it would end.
    let run = !matches!(failure.0, Class::Crash | Class::Timeout);
    report.push_str(&describe(&mut Runner::new(dir.clone(), true), &small, run));
    let path = name.with_extension("txt");
    let _ = std::fs::write(&path, report);
    let _ = std::fs::remove_dir_all(&dir);
    println!("{:?} {} after {tries} tries: {}", failure.0, failure.1, path.display());
}

// The parent.

enum Event {
    Line(usize, String),
    Exit(usize),
}

struct Worker {
    /// Its process.
    child: Child,
    /// The case running, and when it started.
    current: Option<(u64, Instant)>,
    /// Whether it was killed for taking too long.
    timed_out: bool,
    /// The case after the last of its batch.
    end: u64,
}

#[derive(Default)]
struct Tally {
    /// Cases run.
    cases: u64,
    /// How many cases had each outcome.
    outcomes: BTreeMap<String, u64>,
    /// How many of each failure, and its first case, being shrunk.
    failures: BTreeMap<String, (u64, u64)>,
    /// The processes shrinking them.
    shrinkers: Vec<Child>,
}

impl Tally {
    /// Counts a failure of case `index`, shrinking it if it's the first.
    fn fail(&mut self, exe: &Path, args: &Args, index: u64, group: &str) {
        let entry = self.failures.entry(group.to_string()).or_insert((0, index));
        entry.0 += 1;
        if entry.0 > 1 {
            return;
        }
        eprintln!("new failure: {group} (case {index})");
        let out = args.out();
        let log = std::fs::File::create(out.join(format!("shrink-{index}.log")));
        let mut command = Command::new(exe);
        command
            .args([
                "shrink",
                "--seed",
                &args.number("--seed", 0).to_string(),
                "--case",
                &index.to_string(),
            ])
            .arg("--out")
            .arg(&out)
            .stdout(log.map_or_else(|_| Stdio::null(), Stdio::from))
            .stderr(Stdio::null());
        if args.flag("--no-oracle") {
            command.arg("--no-oracle");
        }
        self.shrinkers.extend(command.spawn().ok());
    }

    fn report(&self, started: Instant, out: &Path) {
        let seconds = started.elapsed().as_secs_f64();
        let rate = self.cases as f64 / seconds.max(1e-9);
        let mut text =
            format!("{} cases in {seconds:.0} s: {rate:.1} cases/s\n\noutcomes:\n", self.cases);
        for (outcome, n) in &self.outcomes {
            let _ = writeln!(text, "  {n:8}  {outcome}");
        }
        let _ = writeln!(text, "\nfailures: {}", self.failures.len());
        for (group, (n, index)) in &self.failures {
            let _ = writeln!(text, "  {n:6}  {group}\n          case {index}");
        }
        let _ = std::fs::write(out.join("summary.txt"), &text);
    }
}

fn spawn(
    exe: &Path,
    args: &Args,
    id: usize,
    start: u64,
    count: u64,
    events: &mpsc::Sender<Event>,
) -> Worker {
    let dir = args.out().join(format!("worker-{id}"));
    let _ = std::fs::create_dir_all(&dir);
    let stderr = std::fs::File::create(dir.join("stderr")).expect("creates stderr");
    let mut command = Command::new(exe);
    command
        .args(["worker", "--seed", &args.number("--seed", 0).to_string()])
        .args(["--start", &start.to_string(), "--count", &count.to_string()])
        .arg("--out")
        .arg(&dir)
        .env("RUST_BACKTRACE", "1")
        .stdout(Stdio::piped())
        .stderr(stderr);
    if args.flag("--no-oracle") {
        command.arg("--no-oracle");
    }
    let mut child = command.spawn().expect("spawns a worker");
    let stdout = child.stdout.take().expect("has stdout");
    let events = events.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if events.send(Event::Line(id, line)).is_err() {
                return;
            }
        }
        let _ = events.send(Event::Exit(id));
    });
    Worker { child, current: None, timed_out: false, end: start + count }
}

fn run(args: &Args) {
    let jobs =
        args.number("--jobs", std::thread::available_parallelism().map_or(4, |n| n.get() as u64));
    let minutes = args.number("--minutes", 0);
    let total = args.number("--cases", if minutes > 0 { u64::MAX } else { 1000 });
    let out = args.out();
    let _ = std::fs::create_dir_all(&out);
    let exe = std::env::current_exe().expect("knows its path");
    let deadline = Instant::now()
        + Duration::from_secs(if minutes > 0 { minutes * 60 } else { u64::MAX >> 8 });
    let (send, receive) = mpsc::channel();
    let mut workers: HashMap<usize, Worker> = HashMap::new();
    let mut next = 0_u64;
    let mut tally = Tally::default();
    let started = Instant::now();
    let mut more = |id: usize, workers: &mut HashMap<usize, Worker>| {
        if next < total && Instant::now() < deadline {
            let count = 500.min(total - next);
            workers.insert(id, spawn(&exe, args, id, next, count, &send));
            next += count;
        }
    };
    for id in 0..jobs as usize {
        more(id, &mut workers);
    }
    let mut last_report = Instant::now();
    while !workers.is_empty() {
        let event = receive.recv_timeout(Duration::from_secs(1));
        // A case running too long is a timeout: its worker is killed.
        for worker in workers.values_mut() {
            if let Some((index, since)) = worker.current
                && !worker.timed_out
                && since.elapsed() > Duration::from_secs(60)
            {
                let _ = worker.child.kill();
                worker.timed_out = true;
                tally.fail(&exe, args, index, "Timeout timeout");
            }
        }
        if last_report.elapsed() > Duration::from_secs(60) {
            last_report = Instant::now();
            tally.report(started, &out);
        }
        match event {
            Ok(Event::Line(id, line)) => {
                let Some(worker) = workers.get_mut(&id) else { continue };
                let mut words = line.splitn(3, ' ');
                let (kind, index) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
                let index: u64 = index.parse().unwrap_or(0);
                let outcome = words.next().unwrap_or("");
                if kind == "START" {
                    worker.current = Some((index, Instant::now()));
                } else if kind == "DONE" {
                    worker.current = None;
                    tally.cases += 1;
                    *tally
                        .outcomes
                        .entry(outcome.split(':').take(2).collect::<Vec<_>>().join(":"))
                        .or_default() += 1;
                    if let Some(group) = outcome.strip_prefix("fail:") {
                        tally.fail(&exe, args, index, &group.replacen(':', " ", 1));
                    }
                }
            }
            Ok(Event::Exit(id)) => {
                let Some(mut worker) = workers.remove(&id) else { continue };
                let crashed = worker.child.wait().is_ok_and(|s| !s.success());
                match worker.current {
                    Some((index, _)) if crashed => {
                        if !worker.timed_out {
                            let stderr = args.out().join(format!("worker-{id}/stderr"));
                            let signature = crash_signature(
                                &std::fs::read_to_string(stderr).unwrap_or_default(),
                            );
                            tally.fail(&exe, args, index, &format!("Crash {signature}"));
                        }
                        tally.cases += 1;
                        let class = if worker.timed_out { "fail:Timeout" } else { "fail:Crash" };
                        *tally.outcomes.entry(class.into()).or_default() += 1;
                        if index + 1 < worker.end {
                            workers.insert(
                                id,
                                spawn(&exe, args, id, index + 1, worker.end - index - 1, &send),
                            );
                            continue;
                        }
                        more(id, &mut workers);
                    }
                    _ => more(id, &mut workers),
                }
            }
            Err(_) => {}
        }
    }
    eprintln!("waiting for {} shrinkers", tally.shrinkers.len());
    for mut s in std::mem::take(&mut tally.shrinkers) {
        let _ = s.wait();
    }
    tally.report(started, &out);
    print!("{}", std::fs::read_to_string(out.join("summary.txt")).unwrap_or_default());
}
