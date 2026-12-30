#!/usr/bin/env python3
"""Writes, or checks, the numbers a pull request's description gives: how its
change moves the sizes in dev-crates/pipitdb-bench/sizes and the instruction counts in
dev-crates/pipitdb-bench/instructions/ci.json, which CI checks against the build. They're
written between markers in the description, so they're never typed by hand.

Usage:
  dev-crates/pipitdb-bench/numbers.py BASE HEAD
      Prints the numbers HEAD's files give over those where it branched
      off BASE, so a change behind BASE isn't credited with BASE's.
  dev-crates/pipitdb-bench/numbers.py BASE HEAD --check DESCRIPTION
      Fails unless the file DESCRIPTION holds exactly those numbers.
"""

import argparse
import json
import subprocess
import sys

BEGIN = "<!-- numbers: written by dev-crates/pipitdb-bench/numbers.py, checked by CI -->"
END = "<!-- /numbers -->"
# Changes smaller than this, in percent, aren't listed.
SHOWN_PCT = 0.1
SHOWN_MAX = 4
TARGETS = {
    "x86_64-unknown-linux-gnu": "x86_64 Linux",
    "aarch64-unknown-linux-gnu": "aarch64 Linux",
    "wasm32-unknown-unknown": "wasm32",
}


TIERS = ["kernel", "core"]


def show(ref, path):
    for prefix in ("dev-crates/pipitdb-bench/", "crates/pipitdb-bench/", "crates/bench/"):
        candidate = path.replace("dev-crates/pipitdb-bench/", prefix, 1)
        out = subprocess.run(["git", "show", f"{ref}:{candidate}"], capture_output=True, text=True)
        if out.returncode == 0:
            return out.stdout
    return ""


def sizes(ref):
    result = {}
    for line in show(ref, "dev-crates/pipitdb-bench/sizes").splitlines():
        words = line.split()
        if len(words) == 2:
            # Before size tiers: one budget per target, which is `core`.
            result[(words[0], "core")] = int(words[1])
        elif len(words) == 3:
            result[(words[0], words[1])] = int(words[2])
    return result


def counts(ref):
    text = show(ref, "dev-crates/pipitdb-bench/instructions/ci.json")
    return json.loads(text) if text else {}


def numbers(base, head):
    before, after = sizes(base), sizes(head)
    size_lines = []
    for tier in TIERS:
        changes = [
            (name, after[(t, tier)] - before.get((t, tier), after[(t, tier)]))
            for t, name in TARGETS.items()
            if (t, tier) in after
        ]
        if any(change != 0 for _, change in changes):
            delta = ", ".join(f"{change:+d} B on {name}" for name, change in changes)
            size_lines.append(f"Size ({tier}): {delta}.")
    if not size_lines:
        size_lines = ["Size: unchanged."]

    before, after = counts(base), counts(head)
    moved = [
        (100 * (after[q] - before[q]) / before[q], q)
        for q in sorted(after)
        if q in before and before[q] and abs(after[q] - before[q]) * 100 >= SHOWN_PCT * before[q]
    ]
    fewer = sorted(m for m in moved if m[0] < 0)[:SHOWN_MAX]
    more = sorted((m for m in moved if m[0] > 0), reverse=True)[:SHOWN_MAX]
    lines = [*size_lines, ""]
    if not moved:
        lines.append(f"Instructions: no query changes by {SHOWN_PCT}% or more.")
    else:
        lines.append("Instructions:")
        lines += [f"- `{q}` takes {-pct:.2f}% fewer;" for pct, q in fewer]
        lines += [f"- `{q}` takes {pct:.2f}% more;" for pct, q in more]
        lines[-1] = lines[-1][:-1] + "."
        if len(moved) > len(fewer) + len(more):
            lines.append(f"\n{len(moved) - len(fewer) - len(more)} more change by {SHOWN_PCT}% or more.")
    added = sorted(set(after) - set(before))
    if added:
        lines.append("\nNew benchmarks: " + ", ".join(f"`{q}`" for q in added) + ".")
    return "\n".join([BEGIN, *lines, END])


parser = argparse.ArgumentParser()
parser.add_argument("base")
parser.add_argument("head")
parser.add_argument("--check", metavar="DESCRIPTION")
args = parser.parse_args()
fork = subprocess.run(
    ["git", "merge-base", args.base, args.head], capture_output=True, text=True, check=True
).stdout.strip()
expected = numbers(fork, args.head)
if not args.check:
    print(expected)
    sys.exit(0)

description = open(args.check, encoding="utf-8").read().replace("\r\n", "\n")
start, end = description.find(BEGIN), description.find(END)
if start < 0 or end < start:
    print("The description has no numbers. Add these, from dev-crates/pipitdb-bench/numbers.py:\n")
    print(expected)
    sys.exit(1)
if description[start : end + len(END)] != expected:
    print("The description's numbers aren't this change's. Replace them with:\n")
    print(expected)
    sys.exit(1)
print(expected)
