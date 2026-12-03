#!/usr/bin/env python3
"""Measures what a hash join costs, in instructions, on this machine: the
constants of the join planner's cost.

It makes build tables of 1M rows, each a key and 1 to 28 words or 1 or 4
strings, and a probe table of 8M rows whose keys are the build's, with
DuckDB. Filters keep 10k to 1M build rows and 30% to all probe rows. Each
query runs alone under `perf stat`. A join's instructions, less those of
scans of its two sides that read the same columns, and plus an empty run's, are fitted with non-negative coefficients,
weighted by relative error, to rows built, bytes built, rows probed, rows
joined and the bytes joined rows copy from the build side. Bytes are the
planner's: 8 a word, 40 a string.

Usage: crates/pipitdb-bench/build_cost.py [DIR]
DIR keeps the tables between runs; a temporary one by default. Needs the
DuckDB CLI and perf on PATH, and builds the `suite` example with
`--profile speed`.
"""

import itertools
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).parent.parent.parent
# Thousandths of the build table kept, and percents of the probe table.
BUILDS = (10, 30, 100, 300, 1000)
PROBES = (30, 60, 100)
# Each build table's row bytes to the planner, by its columns past the key.
WIDTHS = {"w1": 8, "w2": 16, "w4": 32, "w8": 64, "w16": 128, "w28": 224, "s1": 48, "s4": 168}
TERMS = ("row built", "byte built", "row probed", "row joined", "byte joined")

TABLES = {
    "probe": "SELECT (((hash(j) % 1048576)::BIGINT * 2654435761) % 16777216)::BIGINT"
    " AS pk, (hash(j + 7) % 100)::BIGINT AS pf, j AS pv FROM range(8388608) t(j)",
}


def columns(kind):
    """How many columns a build table of `kind` has past its key."""
    return int(kind[1:]) - (kind[0] == "w")


for kind in WIDTHS:
    value = "i + {}" if kind[0] == "w" else "md5((i + {})::VARCHAR)"
    kept = "".join(f", {value.format(c)} AS c{c}" for c in range(columns(kind)))
    TABLES[f"build_{kind}"] = (
        f"SELECT (i * 2654435761) % 16777216 AS bk, i % 1000 AS bf{kept}"
        " FROM range(1048576) t(i) ORDER BY hash(i)"
    )


def reads(kind):
    """Aggregates that read every column a build table of `kind` keeps."""
    return "".join(f"max(c{c}), " for c in range(columns(kind))) + "count(*)"


def duckdb(sql):
    command = ["duckdb", "-csv", "-noheader", "-c", sql]
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(run.stderr)
    return run.stdout


def instructions(suite, data, sql, files):
    """The user-space instructions of a process that runs `sql` once."""
    path = data / "query.tsv"
    path.write_text(f"Q\t{sql}\t\n")
    command = ["perf", "stat", "-x,", "-e", "instructions:u", suite, path, *files]
    run = subprocess.run(command, env={"QUIET": "1"}, capture_output=True, text=True)
    line = next(line for line in run.stderr.splitlines() if "instructions" in line)
    return int(line.split(",")[0])


def solve(a, y):
    """The least-squares solution of `a x = y`."""
    n = len(a[0])
    m = [
        [sum(r[i] * r[j] for r in a) for j in range(n)] + [sum(r[i] * v for r, v in zip(a, y))]
        for i in range(n)
    ]
    for i in range(n):
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * z for x, z in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def non_negative(a, y):
    """The non-negative `x` that best solves `a x = y` relative to `y`: the
    best least-squares solution of any subset of the terms."""
    a = [[v / t for v in r] for r, t in zip(a, y)]
    best = (float("inf"), [])
    for n in range(1, len(a[0]) + 1):
        for kept in itertools.combinations(range(len(a[0])), n):
            x = solve([[r[i] for i in kept] for r in a], [1.0] * len(a))
            if min(x) < 0:
                continue
            full = [0.0] * len(a[0])
            for i, v in zip(kept, x):
                full[i] = v
            error = sum((sum(c * v for c, v in zip(r, full)) - 1) ** 2 for r in a)
            best = min(best, (error, full))
    return best[1]


def main():
    data = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    data.mkdir(parents=True, exist_ok=True)
    for name, sql in TABLES.items():
        if not (data / f"{name}.parquet").exists():
            duckdb(f"COPY ({sql}) TO '{data / name}.parquet' (FORMAT parquet, COMPRESSION snappy)")
    build = ["cargo", "build", "-q", "--profile", "speed", "--example", "suite"]
    subprocess.run([*build, "-p", "pipitdb-bench"], cwd=ROOT, check=True)
    suite = ROOT / "target/speed/examples/suite"
    probe = data / "probe.parquet"
    count = "FROM probe |> WHERE pf < {} |> AGGREGATE max(pk), count(*)"
    empty = instructions(suite, data, count.format(0), [probe])
    scans = {p: instructions(suite, data, count.format(p), [probe]) for p in PROBES}
    a, y = [], []
    print("width  build  probe    built   probed   joined  instructions")
    for kind, width in WIDTHS.items():
        table = data / f"build_{kind}.parquet"
        for b in BUILDS:
            sql = f"FROM build_{kind} |> WHERE bf < {b} |> AGGREGATE max(bk), {reads(kind)}"
            scan = instructions(suite, data, sql, [table])
            for p in PROBES:
                counts = duckdb(
                    f"SELECT (SELECT count(*) FROM '{table}' WHERE bf < {b}),"
                    f" (SELECT count(*) FROM '{probe}' WHERE pf < {p}),"
                    f" (SELECT count(*) FROM '{probe}' JOIN '{table}' ON pk = bk"
                    f" WHERE bf < {b} AND pf < {p})"
                )
                built, probed, joined = (int(n) for n in counts.strip().split(","))
                # The executor builds the side of fewer words: keep it this one.
                if built * (columns(kind) + 2) * 2 > probed * 2:
                    continue
                sql = (
                    f"FROM probe |> WHERE pf < {p} |> JOIN build_{kind} ON pk = bk"
                    f" |> WHERE bf < {b} |> AGGREGATE {reads(kind)}"
                )
                cost = instructions(suite, data, sql, [probe, table]) - scan - scans[p] + empty
                a.append([built, built * width, probed, joined, joined * width])
                y.append(cost)
                print(f"{kind:5} {b:6} {p:5} {built:8} {probed:8} {joined:8} {cost:13}")
    x = non_negative(a, y)
    print(", ".join(f"{c:.3g} a {t}" for c, t in zip(x, TERMS)), "(instructions)")
    for r, t in zip(a, y):
        print(f"  {r[0]:8} {r[2]:8} {r[4] // max(r[3], 1):4} B  predicted / measured"
              f" {sum(c * v for c, v in zip(r, x)) / t:.2f}")


if __name__ == "__main__":
    main()
