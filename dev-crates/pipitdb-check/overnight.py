#!/usr/bin/env python3
"""Overnight runner for pipitdb-check.

1. Builds pipitdb-check with --profile profiling (check-lines + backtraces).
2. Records any missing static corpora into DATA_DIR/corpora/.
3. Runs static sweep + tight-memory-budget spill sweep.
4. Loops for --hours N generating fresh synthetic SQL fuzz batches, recording
   them with DuckDB, and replaying/stress-testing them in pipitdb-check,
   writing a consolidated morning summary into DATA_DIR/runs/<timestamp>/.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pipitdb-check overnight sweep and fuzzing.")
    parser.add_argument("--data-dir", default="/agent/pipitdb-check")
    parser.add_argument("--python", default="/agent/pipitdb-check/venv/bin/python")
    parser.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--spill-budget", type=int, default=512 * 1024)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = data_dir / "runs" / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "overnight.log"

    def log(msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # 1. Build pipitdb-check with profiling profile
    if not args.skip_build:
        log("Building pipitdb-check (--profile profiling)...")
        run_cmd(
            ["cargo", "build", "--profile", "profiling", "-p", "pipitdb-check"],
            cwd=REPO_ROOT,
        )
    check_bin = REPO_ROOT / "target" / "profiling" / "pipitdb-check"

    # 2. Ensure static corpora exist
    static_corpora = ["parquet-matrix", "tpch", "duckdb-web", "duckdb-tests"]
    missing = [c for c in static_corpora if not (data_dir / "corpora" / c / "shards").is_dir()]
    if missing:
        log(f"Recording missing static corpora: {', '.join(missing)}")
        run_cmd(
            [
                args.python,
                str(SCRIPT_DIR / "record.py"),
                "--data-dir",
                str(data_dir),
                "--corpora",
                ",".join(missing),
                "--jobs",
                str(args.jobs),
            ]
        )

    corpus_dirs = [str(data_dir / "corpora" / c) for c in static_corpora if (data_dir / "corpora" / c / "shards").is_dir()]

    # 3. Static sweep (unbounded)
    static_out = run_dir / "static"
    log(f"Running static sweep across {len(corpus_dirs)} corpora ({args.jobs} workers)...")
    run_cmd([str(check_bin), "run", *corpus_dirs, "--jobs", str(args.jobs), "--out", str(static_out)])

    # 4. Tight-budget spill sweep over parquet-matrix + tpch
    spill_inputs = [
        str(data_dir / "corpora" / c)
        for c in ("parquet-matrix", "tpch")
        if (data_dir / "corpora" / c / "shards").is_dir()
    ]
    if spill_inputs:
        spill_out = run_dir / "spill-sweep"
        log(f"Running tight-budget spill sweep (--budget {args.spill_budget})...")
        run_cmd(
            [
                str(check_bin),
                "run",
                *spill_inputs,
                "--jobs",
                str(args.jobs),
                "--budget",
                str(args.spill_budget),
                "--out",
                str(spill_out),
            ]
        )

    # 5. Continuous overnight synthetic fuzz batches
    deadline = time.monotonic() + args.hours * 3600.0
    batch_idx = 0
    total_fuzz_cases = 0
    total_fuzz_panics = 0
    total_fuzz_wrong = 0
    all_findings = run_dir / "fuzz-findings"
    all_findings.mkdir(parents=True, exist_ok=True)

    while time.monotonic() < deadline:
        batch_idx += 1
        seed = int(time.time()) + batch_idx * 997
        cname = f"fuzz-batch-{batch_idx:04d}"
        log(f"Batch {batch_idx}: recording {args.batch_size} synthetic SQL queries (seed={seed})...")
        run_cmd(
            [
                args.python,
                str(SCRIPT_DIR / "record.py"),
                "--data-dir",
                str(data_dir),
                "--corpora",
                "synthetic-fuzz",
                "--jobs",
                str(args.jobs),
                "--fuzz-count",
                str(args.batch_size),
                "--fuzz-seed",
                str(seed),
                "--fuzz-name",
                cname,
            ]
        )
        batch_corpus = data_dir / "corpora" / cname
        batch_out = run_dir / "fuzz-batches" / cname
        run_cmd(
            [
                str(check_bin),
                "run",
                str(batch_corpus),
                "--jobs",
                str(args.jobs),
                "--out",
                str(batch_out),
            ]
        )

        sc = json.loads((batch_out / "scorecard.json").read_text(encoding="utf-8"))
        total_fuzz_cases += sc.get("total", 0)
        panics = sc.get("totals", {}).get("panic", 0)
        wrongs = sc.get("totals", {}).get("wrong_result", 0)
        total_fuzz_panics += panics
        total_fuzz_wrong += wrongs
        log(
            f"Batch {batch_idx} done: total={sc.get('total', 0)} pass={sc.get('totals', {}).get('pass', 0)} "
            f"panic={panics} wrong={wrongs}"
        )

        # Preserve unique findings (capped to avoid unbounded inode growth),
        # then clean up temporary batch corpus to save disk.
        bf = batch_out / "findings"
        if bf.is_dir():
            existing = len(list(all_findings.iterdir()))
            for finding in bf.iterdir():
                if existing >= 500 and not finding.name.startswith("panic-"):
                    continue
                dst = all_findings / finding.name
                if not dst.exists():
                    shutil.copytree(finding, dst)
                    existing += 1
        shutil.rmtree(batch_corpus, ignore_errors=True)

        # Update morning summary after every batch so progress is always visible.
        summary = (
            f"# Overnight pipitdb-check Summary ({ts})\n\n"
            f"- Static report: `{static_out / 'report.md'}`\n"
            f"- Spill sweep report: `{run_dir / 'spill-sweep' / 'report.md'}`\n"
            f"- Fuzz batches completed: **{batch_idx}**\n"
            f"- Total fuzz cases checked: **{total_fuzz_cases}**\n"
            f"- Total fuzz panics: **{total_fuzz_panics}**\n"
            f"- Total fuzz wrong results: **{total_fuzz_wrong}**\n"
            f"- Deduplicated fuzz findings: `{all_findings}` ({len(list(all_findings.iterdir()))} unique)\n"
        )
        (run_dir / "morning-summary.md").write_text(summary, encoding="utf-8")

    log(f"Overnight run finished. Summary at {run_dir / 'morning-summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
