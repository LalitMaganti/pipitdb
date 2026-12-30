#!/usr/bin/env python3
"""Offline DuckDB golden-corpus recorder for pipitdb-check.

Fetches or generates raw SQL/Parquet corpora into DATA_DIR/sources/ and
records DuckDB's golden outputs into sharded JSONL files under
DATA_DIR/corpora/<name>/shards/*.jsonl so pipitdb-check can replay them
repeatedly at full Rust speed without re-running DuckDB.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import decimal
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
from typing import Any

MAX_STORED_ROWS = 10_000
SHARD_SIZE = 1_000

NONDETERMINISTIC_RE = re.compile(
    r"\b(random|now|current_timestamp|current_date|current_time|uuid|gen_random_uuid|today)\s*\(",
    re.IGNORECASE,
)
ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)
FENCED_SQL_RE = re.compile(r"```sql\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)


def encode_cell(v: Any) -> str:
    if v is None:
        return "n"
    if isinstance(v, bool):
        return f"i{int(v)}"
    if isinstance(v, int):
        if -(1 << 63) <= v < (1 << 63):
            return f"i{v}"
        return "d" + struct.pack(">d", float(v)).hex()
    if isinstance(v, float):
        if v == 0.0:
            v = 0.0
        return "d" + struct.pack(">d", v).hex()
    if isinstance(v, decimal.Decimal):
        f = float(v)
        if f == 0.0:
            f = 0.0
        return "d" + struct.pack(">d", f).hex()
    if isinstance(v, (bytes, bytearray, memoryview)):
        return "s" + bytes(v).hex()
    if isinstance(v, (datetime.date, datetime.datetime)):
        return "s" + v.isoformat().encode("utf-8").hex()
    return "s" + str(v).encode("utf-8").hex()


def hash_row(encoded_row: list[str]) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for cell in encoded_row:
        for b in cell.encode("utf-8"):
            h ^= b
            h = (h * 0x0100000001B3) & mask
        h ^= 0xFF
        h = (h * 0x0100000001B3) & mask
    return h


def multiset_hash(rows: list[list[str]]) -> str:
    acc = 0
    mask = 0xFFFFFFFFFFFFFFFF
    for r in rows:
        acc = (acc + hash_row(r)) & mask
    return f"{acc:016x}"


def classify_duckdb_error(msg: str) -> str:
    low = msg.lower()
    if "out of range" in low or "overflow" in low:
        return "overflow"
    if "parser error" in low or "syntax error" in low:
        return "parse"
    if "binder error" in low or "catalog error" in low:
        return "bind"
    return "runtime"


def is_nondeterministic(sql: str) -> bool:
    return bool(NONDETERMINISTIC_RE.search(sql))


def is_ordered(sql: str) -> bool:
    return bool(ORDER_BY_RE.search(sql))


def run_duckdb_query(con: Any, sql: str, max_rows: int = 100_000) -> dict[str, Any]:
    try:
        rel = con.execute(sql)
        encoded_stored: list[list[str]] = []
        row_count = 0
        acc = 0
        mask = 0xFFFFFFFFFFFFFFFF
        while True:
            chunk = rel.fetchmany(2048)
            if not chunk:
                break
            for row in chunk:
                enc = [encode_cell(v) for v in row]
                if row_count < MAX_STORED_ROWS:
                    encoded_stored.append(enc)
                acc = (acc + hash_row(enc)) & mask
                row_count += 1
                if row_count > max_rows:
                    return {
                        "status": "err",
                        "kind": "too_many_rows",
                        "message": f"exceeded {max_rows} rows",
                    }
        return {
            "status": "ok",
            "row_count": row_count,
            "rows": encoded_stored if row_count <= MAX_STORED_ROWS else None,
            "hash": f"{acc:016x}",
        }
    except Exception as e:
        msg = str(e).replace("\n", " ")
        return {"status": "err", "kind": classify_duckdb_error(msg), "message": msg}


def write_shards(corpus_dir: Path, cases: list[dict[str, Any]]) -> None:
    shards_dir = corpus_dir / "shards"
    if shards_dir.exists():
        shutil.rmtree(shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(cases), SHARD_SIZE):
        shard = shards_dir / f"{i // SHARD_SIZE:04d}.jsonl"
        with shard.open("w", encoding="utf-8") as f:
            for c in cases[i : i + SHARD_SIZE]:
                f.write(json.dumps(c, separators=(",", ":")) + "\n")


def git_clone_or_update(url: str, dest: Path, sparse_paths: list[str] | None = None) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sparse_paths:
        subprocess.run(
            ["git", "clone", "--depth=1", "--filter=blob:none", "--sparse", url, str(dest)],
            check=True,
        )
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *sparse_paths], check=True)
    else:
        subprocess.run(["git", "clone", "--depth=1", url, str(dest)], check=True)


# ---------------------------------------------------------------------------
# Corpus 1: Parquet Interop Matrix (apache/parquet-testing + DuckDB/PyArrow/Polars)
# ---------------------------------------------------------------------------


def build_cross_writer_parquets(tables_dir: Path) -> list[Path]:
    import duckdb
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_files: list[Path] = []
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Rich edge-case dataset (ints, floats with NaN/-0/inf, nulls, unicode, empty strings).
    n = 128
    ints = [None if i % 11 == 0 else (i - 64) * 1000003 for i in range(n)]
    ints[1] = (1 << 63) - 1
    ints[2] = -(1 << 63) + 1
    ints[3] = 0
    floats = [
        None if i % 13 == 0 else (float("nan") if i == 5 else (-0.0 if i == 6 else (i - 50) * 0.25))
        for i in range(n)
    ]
    strings = [
        None
        if i % 7 == 0
        else ["", "a", "A", "é", "日本", " k1 ", "k1", "hello\nworld", "x" * 64][i % 9]
        for i in range(n)
    ]
    low_card = [None if i % 17 == 0 else f"grp_{i % 5}" for i in range(n)]

    # 1. PyArrow writer variants
    pa_table = pa.table({"a": ints, "x": floats, "s": strings, "g": low_card})
    for name, kwargs in [
        ("pyarrow_v1_uncompressed.parquet", {"version": "1.0", "compression": "NONE"}),
        ("pyarrow_v1_snappy.parquet", {"version": "1.0", "compression": "SNAPPY"}),
        ("pyarrow_v1_zstd.parquet", {"version": "1.0", "compression": "ZSTD"}),
        ("pyarrow_v2_zstd_nodict.parquet", {"version": "2.6", "compression": "ZSTD", "use_dictionary": False}),
        ("pyarrow_v2_small_rg.parquet", {"version": "2.6", "compression": "SNAPPY", "row_group_size": 7}),
    ]:
        p = tables_dir / name
        pq.write_table(pa_table, p, **kwargs)
        out_files.append(p)

    # 2. Polars writer variants
    pl_df = pl.DataFrame({"a": ints, "x": floats, "s": strings, "g": low_card})
    for name, comp in [
        ("polars_uncompressed.parquet", "uncompressed"),
        ("polars_snappy.parquet", "snappy"),
        ("polars_zstd.parquet", "zstd"),
    ]:
        p = tables_dir / name
        pl_df.write_parquet(p, compression=comp, row_group_size=19)
        out_files.append(p)

    # 3. DuckDB writer variants
    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.register("src_arrow", pa_table)
    for name, opts in [
        ("duckdb_uncompressed.parquet", "COMPRESSION UNCOMPRESSED"),
        ("duckdb_snappy.parquet", "COMPRESSION SNAPPY"),
        ("duckdb_zstd.parquet", "COMPRESSION ZSTD"),
        ("duckdb_small_rg.parquet", "COMPRESSION SNAPPY, ROW_GROUP_SIZE 7"),
        ("duckdb_v2_zstd.parquet", "COMPRESSION ZSTD, PARQUET_VERSION V2"),
    ]:
        p = tables_dir / name
        con.execute(f"COPY (SELECT * FROM src_arrow) TO '{p}' (FORMAT PARQUET, {opts})")
        out_files.append(p)

    # 4. Empty (0-row) and 1-row Parquet files
    for name, limit in [("duckdb_empty.parquet", 0), ("duckdb_one_row.parquet", 1)]:
        p = tables_dir / name
        con.execute(f"COPY (SELECT * FROM src_arrow LIMIT {limit}) TO '{p}' (FORMAT PARQUET)")
        out_files.append(p)

    con.close()
    return out_files


def record_parquet_matrix(data_dir: Path) -> int:
    import duckdb

    corpus_dir = data_dir / "corpora" / "parquet-matrix"
    tables_dir = corpus_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    pq_repo = data_dir / "sources" / "parquet-testing"
    try:
        git_clone_or_update("https://github.com/apache/parquet-testing.git", pq_repo)
    except Exception as e:
        print(f"[parquet-matrix] warning: could not clone parquet-testing: {e}", file=sys.stderr)

    parquet_files: list[tuple[str, Path]] = []
    for p in build_cross_writer_parquets(tables_dir):
        parquet_files.append((f"cross/{p.name}", p))

    if (pq_repo / "data").is_dir():
        for p in sorted((pq_repo / "data").glob("*.parquet")):
            dst = tables_dir / f"apache_{p.name}"
            if not dst.exists():
                shutil.copy2(p, dst)
            parquet_files.append((f"apache/{p.name}", dst))

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '512MB'")
    cases: list[dict[str, Any]] = []

    for label, pq_path in parquet_files:
        rel_path = f"tables/{pq_path.name}"
        try:
            # Materialize into a DuckDB table so golden answers reflect the
            # actual rows rather than DuckDB's Parquet page-index pushdown quirks.
            con.execute(f"CREATE OR REPLACE TABLE t AS SELECT * FROM read_parquet('{pq_path}')")
            cols = [row[0] for row in con.execute("DESCRIBE t").fetchall()]
        except Exception:
            # Skip files DuckDB itself cannot read (corrupt/unsupported test fixtures).
            continue

        # 1. Table sanity check: SELECT * FROM t
        duck_all = run_duckdb_query(con, "SELECT * FROM t")
        if duck_all["status"] != "ok":
            continue
        cases.append(
            {
                "id": f"parquet/{label}/select_star",
                "corpus": "parquet-matrix",
                "tables": {"t": rel_path},
                "query": "SELECT * FROM t",
                "mode": "exec",
                "ordered": False,
                "table_check": rel_path,
                "duckdb": duck_all,
            }
        )
        # 2. COUNT(*)
        cases.append(
            {
                "id": f"parquet/{label}/count_star",
                "corpus": "parquet-matrix",
                "tables": {"t": rel_path},
                "query": "SELECT COUNT(*) FROM t",
                "mode": "exec",
                "ordered": False,
                "duckdb": run_duckdb_query(con, "SELECT COUNT(*) FROM t"),
            }
        )
        # 3. IS NULL / IS NOT NULL on first column
        if cols:
            c0 = cols[0].replace('"', '""')
            for tag, pred in [("is_null", "IS NULL"), ("is_not_null", "IS NOT NULL")]:
                q = f'SELECT COUNT(*) FROM t WHERE "{c0}" {pred}'
                cases.append(
                    {
                        "id": f"parquet/{label}/{tag}",
                        "corpus": "parquet-matrix",
                        "tables": {"t": rel_path},
                        "query": q,
                        "mode": "exec",
                        "ordered": False,
                        "duckdb": run_duckdb_query(con, q),
                    }
                )

    con.close()
    write_shards(corpus_dir, cases)
    return len(cases)


# ---------------------------------------------------------------------------
# Corpus 2: TPC-H (scale 0.01, all 22 official DuckDB queries)
# ---------------------------------------------------------------------------


def record_tpch(data_dir: Path, scale: float = 0.01) -> int:
    import duckdb

    corpus_dir = data_dir / "corpora" / "tpch"
    tables_dir = corpus_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("INSTALL tpch; LOAD tpch;")
    con.execute(f"CALL dbgen(sf={scale})")

    table_names = [
        "customer",
        "lineitem",
        "nation",
        "orders",
        "part",
        "partsupp",
        "region",
        "supplier",
    ]
    tables_map: dict[str, str] = {}
    cases: list[dict[str, Any]] = []

    for name in table_names:
        # Cast DECIMAL columns to DOUBLE so TPC-H tests SQL execution rather
        # than blocking every query on Parquet DECIMAL support (which
        # parquet-matrix already tracks).
        desc = con.execute(f"DESCRIBE {name}").fetchall()
        proj = ", ".join(
            f'CAST("{col}" AS DOUBLE) AS "{col}"' if "DECIMAL" in ty.upper() else f'"{col}"'
            for col, ty, *_ in desc
        )
        pq_path = tables_dir / f"{name}.parquet"
        con.execute(f"COPY (SELECT {proj} FROM {name}) TO '{pq_path}' (FORMAT PARQUET)")
        con.execute(f"CREATE OR REPLACE VIEW {name}_pq AS SELECT * FROM read_parquet('{pq_path}')")
        rel_path = f"tables/{name}.parquet"
        tables_map[name] = rel_path
        cases.append(
            {
                "id": f"tpch/table/{name}",
                "corpus": "tpch",
                "tables": {name: rel_path},
                "query": f"SELECT * FROM {name}",
                "mode": "exec",
                "ordered": False,
                "table_check": rel_path,
                "duckdb": run_duckdb_query(con, f"SELECT * FROM {name}_pq"),
            }
        )
        con.execute(f"DROP TABLE {name}; CREATE VIEW {name} AS SELECT * FROM read_parquet('{pq_path}')")

    for qid, qsql in con.execute("SELECT query_nr, query FROM tpch_queries() ORDER BY query_nr").fetchall():
        cases.append(
            {
                "id": f"tpch/q{qid:02d}",
                "corpus": "tpch",
                "tables": tables_map,
                "query": qsql.strip(),
                "mode": "exec",
                "ordered": is_ordered(qsql),
                "duckdb": run_duckdb_query(con, qsql),
            }
        )

    con.close()
    write_shards(corpus_dir, cases)
    return len(cases)


# ---------------------------------------------------------------------------
# Corpus 3: DuckDB Docs & Blog Posts (duckdb/duckdb-web)
# ---------------------------------------------------------------------------


def record_duckdb_web(data_dir: Path) -> int:
    import duckdb

    corpus_dir = data_dir / "corpora" / "duckdb-web"
    repo_dir = data_dir / "sources" / "duckdb-web"
    git_clone_or_update("https://github.com/duckdb/duckdb-web.git", repo_dir)

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '256MB'")
    con.execute("SET enable_external_access = false")

    seen: set[str] = set()
    cases: list[dict[str, Any]] = []

    for md_path in sorted(repo_dir.rglob("*.md")):
        rel = md_path.relative_to(repo_dir).as_posix()
        try:
            text = md_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for idx, match in enumerate(FENCED_SQL_RE.finditer(text)):
            sql = match.group(1).strip()
            if not sql or len(sql) > 8192:
                continue
            # Filter out DDL/DML-only snippets: keep snippets that look like queries.
            if not re.search(r"\b(select|from|with)\b", sql, re.IGNORECASE):
                continue
            h = hashlib.sha1(sql.encode("utf-8")).hexdigest()[:12]
            if h in seen:
                continue
            seen.add(h)

            # Verify DuckDB itself parses it via json_serialize_sql.
            try:
                ser = con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
                parsed = json.loads(ser)
                if parsed.get("error"):
                    continue
                stmts = parsed.get("statements") or []
                if not stmts:
                    continue
                # Only keep SELECT / query statements (skip CREATE/INSERT/PRAGMA/SET/COPY/ATTACH).
                if not all(s.get("node", {}).get("type") == "SELECT_NODE" or "node" in s for s in stmts):
                    pass
                stmt_types = {
                    s.get("node", {}).get("type") or s.get("type", "") for s in stmts
                }
                if any(
                    t
                    and t not in ("SELECT_NODE", "SET_OPERATION_NODE", "CTE_NODE", "SELECT_STATEMENT")
                    for t in stmt_types
                ):
                    continue
            except Exception:
                continue

            case_id = f"web/{rel}#{idx}"
            cases.append(
                {
                    "id": case_id,
                    "corpus": "duckdb-web",
                    "tables": {},
                    "query": sql,
                    "mode": "parse",
                    "ordered": False,
                    "duckdb": {"status": "ok", "row_count": 0, "rows": None, "hash": None},
                }
            )

            # If self-contained (runs in DuckDB with no external tables) and deterministic,
            # also record an exec case!
            if not is_nondeterministic(sql):
                exec_res = run_duckdb_query(con, sql)
                if exec_res["status"] == "ok":
                    cases.append(
                        {
                            "id": f"web-exec/{rel}#{idx}",
                            "corpus": "duckdb-web-exec",
                            "tables": {},
                            "query": sql,
                            "mode": "exec",
                            "ordered": is_ordered(sql),
                            "duckdb": exec_res,
                        }
                    )

    con.close()
    write_shards(corpus_dir, cases)
    return len(cases)


# ---------------------------------------------------------------------------
# Corpus 4: DuckDB test/sql/ sqllogictest suite
# ---------------------------------------------------------------------------


def parse_sqllogictest(path: Path) -> list[tuple[str, str]]:
    """Extracts (kind, sql) pairs from a DuckDB .test file."""
    entries: list[tuple[str, str]] = []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("statement ok"):
            i += 1
            buf = []
            while i < len(lines) and lines[i].strip() != "" and not lines[i].startswith("----"):
                buf.append(lines[i])
                i += 1
            sql = "\n".join(buf).strip()
            if sql:
                entries.append(("statement", sql))
        elif line.startswith("query "):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("----") and lines[i].strip() != "":
                buf.append(lines[i])
                i += 1
            sql = "\n".join(buf).strip()
            if sql:
                entries.append(("query", sql))
            # Skip expected results until blank line.
            while i < len(lines) and lines[i].strip() != "":
                i += 1
        else:
            i += 1
    return entries


def _record_one_test_file(args: tuple[str, str, str]) -> list[dict[str, Any]]:
    import duckdb

    test_path_str, rel_name, tables_dir_str = args
    test_path = Path(test_path_str)
    tables_dir = Path(tables_dir_str)
    entries = parse_sqllogictest(test_path)
    if not entries:
        return []

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '256MB'")
    timer = threading.Timer(10.0, con.interrupt)
    timer.daemon = True
    timer.start()
    file_hash = hashlib.sha1(rel_name.encode("utf-8")).hexdigest()[:10]
    cases: list[dict[str, Any]] = []
    exported: dict[str, str] = {}
    exported_version = 0
    dirty = True

    try:
        for idx, (kind, sql) in enumerate(entries):
            if kind == "statement":
                try:
                    con.execute(sql)
                    dirty = True
                except Exception:
                    return cases
                continue

            if is_nondeterministic(sql):
                continue

            # Export any current DuckDB tables to Parquet before recording queries.
            if dirty:
                try:
                    tbls = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
                except Exception:
                    break
                exported = {}
                exported_version += 1
                for tname in tbls:
                    safe = re.sub(r"[^A-Za-z0-9_]", "_", tname)
                    fname = f"{file_hash}_v{exported_version}_{safe}.parquet"
                    pq_path = tables_dir / fname
                    try:
                        con.execute(f'COPY "{tname}" TO \'{pq_path}\' (FORMAT PARQUET)')
                        exported[tname] = f"tables/{fname}"
                    except Exception:
                        pass
                dirty = False

            res = run_duckdb_query(con, sql)
            if res["status"] != "ok":
                if "interrupt" in res.get("message", "").lower():
                    break
                continue
            cases.append(
                {
                    "id": f"duckdb-test/{rel_name}#{idx}",
                    "corpus": "duckdb-tests",
                    "tables": dict(exported),
                    "query": sql,
                    "mode": "exec",
                    "ordered": is_ordered(sql),
                    "duckdb": res,
                }
            )
    finally:
        timer.cancel()
        con.close()
    return cases


def record_duckdb_tests(data_dir: Path, jobs: int) -> int:
    corpus_dir = data_dir / "corpora" / "duckdb-tests"
    tables_dir = corpus_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = data_dir / "sources" / "duckdb"
    subdirs = [
        "test/sql/select",
        "test/sql/aggregate",
        "test/sql/join",
        "test/sql/subquery",
        "test/sql/window",
        "test/sql/order",
        "test/sql/setops",
        "test/sql/cte",
        "test/sql/cast",
        "test/sql/function/string",
        "test/sql/function/numeric",
        "test/sql/function/date",
    ]
    git_clone_or_update("https://github.com/duckdb/duckdb.git", repo_dir, sparse_paths=subdirs)

    test_files: list[tuple[str, str, str]] = []
    for sub in subdirs:
        root = repo_dir / sub
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.test")):
            rel = p.relative_to(repo_dir / "test/sql").as_posix()
            test_files.append((str(p), rel, str(tables_dir)))

    cases: list[dict[str, Any]] = []
    pool = ProcessPoolExecutor(max_workers=jobs)
    try:
        futs = [pool.submit(_record_one_test_file, item) for item in test_files]
        try:
            for fut in as_completed(futs, timeout=60):
                try:
                    cases.extend(fut.result())
                except Exception:
                    pass
        except TimeoutError:
            pass
    finally:
        for proc in getattr(pool, "_processes", {}).values():
            try:
                proc.kill()
            except Exception:
                pass
        pool.shutdown(wait=False, cancel_futures=True)

    cases.sort(key=lambda c: c["id"])
    write_shards(corpus_dir, cases)
    return len(cases)


# ---------------------------------------------------------------------------
# Corpus 5: Synthetic SQL differential fuzz batch (joins, aggs, windows, etc.)
# ---------------------------------------------------------------------------


def _gen_expr(rng: random.Random, cols: list[tuple[str, str]], depth: int) -> tuple[str, str]:
    if depth <= 0 or rng.random() < 0.45:
        kind = rng.choice(["col", "col", "lit", "null"])
        if kind == "col":
            name, ty = rng.choice(cols)
            return name, ty
        if kind == "null":
            ty = rng.choice(["int", "double", "str"])
            cast = {"int": "BIGINT", "double": "DOUBLE", "str": "VARCHAR"}[ty]
            return f"CAST(NULL AS {cast})", ty
        ty = rng.choice(["int", "double", "str"])
        if ty == "int":
            return str(rng.choice([0, 1, -1, 2, 7, 100, -42])), "int"
        if ty == "double":
            return rng.choice(["0.5", "2.0", "-0.25", "0.0"]), "double"
        return rng.choice(["''", "'a'", "'A'", "'k1'", "'é'", "'日本'"]), "str"

    choice = rng.choice(["arith", "case", "strfn", "mathfn", "coalesce"])
    if choice == "arith":
        a, ta = _gen_expr(rng, [c for c in cols if c[1] in ("int", "double")] or cols, depth - 1)
        b, tb = _gen_expr(rng, [c for c in cols if c[1] in ("int", "double")] or cols, depth - 1)
        if ta not in ("int", "double") or tb not in ("int", "double"):
            return "a", "int"
        op = rng.choice(["+", "-", "*"])
        ty = "double" if "double" in (ta, tb) else "int"
        return f"({a} {op} {b})", ty
    if choice == "strfn":
        s_cols = [c for c in cols if c[1] == "str"]
        if not s_cols:
            return "'a'", "str"
        s, _ = _gen_expr(rng, s_cols, depth - 1)
        fn = rng.choice(["lower", "upper", "trim", "length", "octet_length"])
        if fn in ("length", "octet_length"):
            return f"{fn}({s})", "int"
        return f"{fn}({s})", "str"
    if choice == "mathfn":
        n_cols = [c for c in cols if c[1] in ("int", "double")]
        if not n_cols:
            return "1.0", "double"
        x, _ = _gen_expr(rng, n_cols, depth - 1)
        fn = rng.choice(["abs", "floor", "ceil", "round"])
        return f"{fn}({x})", "double"
    if choice == "coalesce":
        ty = rng.choice(["int", "double", "str"])
        typed = [c for c in cols if c[1] == ty] or cols
        e1, _ = _gen_expr(rng, typed, depth - 1)
        e2, _ = _gen_expr(rng, typed, depth - 1)
        return f"COALESCE({e1}, {e2})", ty
    # CASE
    cond = _gen_pred(rng, cols, depth - 1)
    ty = rng.choice(["int", "double", "str"])
    typed = [c for c in cols if c[1] == ty] or cols
    t_expr, _ = _gen_expr(rng, typed, depth - 1)
    f_expr, _ = _gen_expr(rng, typed, depth - 1)
    return f"CASE WHEN {cond} THEN {t_expr} ELSE {f_expr} END", ty


def _gen_pred(rng: random.Random, cols: list[tuple[str, str]], depth: int) -> str:
    if depth > 0 and rng.random() < 0.3:
        op = rng.choice(["AND", "OR"])
        return f"({_gen_pred(rng, cols, depth - 1)} {op} {_gen_pred(rng, cols, depth - 1)})"
    if depth > 0 and rng.random() < 0.2:
        return f"(NOT ({_gen_pred(rng, cols, depth - 1)}))"

    kind = rng.choice(["cmp", "isnull", "like", "in", "between"])
    c_name, c_ty = rng.choice(cols)
    if kind == "isnull":
        return f"{c_name} IS {'NOT ' if rng.random() < 0.5 else ''}NULL"
    if kind == "like" and c_ty == "str":
        pat = rng.choice(["'%'", "'k%'", "'%1'", "'_'", "'%a%'", "'日本'"])
        return f"{c_name} LIKE {pat}"
    if kind == "in":
        if c_ty == "int":
            vals = ", ".join(str(rng.choice([0, 1, -1, 2, 7])) for _ in range(3))
            return f"{c_name} IN ({vals})"
        if c_ty == "str":
            return f"{c_name} IN ('a', 'k1', '')"
    if kind == "between" and c_ty == "int":
        return f"{c_name} BETWEEN -5 AND 50"
    op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
    typed = [c for c in cols if c[1] == c_ty]
    rhs, _ = _gen_expr(rng, typed, max(0, depth - 1))
    return f"({c_name} {op} {rhs})"


def generate_sql_query(rng: random.Random) -> tuple[str, bool]:
    cols = [("a", "int"), ("b", "int"), ("x", "double"), ("y", "double"), ("s", "str")]
    shape = rng.choice(["select", "agg", "join", "window", "setop", "cte", "subquery"])

    if shape == "select":
        e1, _ = _gen_expr(rng, cols, 2)
        e2, _ = _gen_expr(rng, cols, 1)
        pred = _gen_pred(rng, cols, 2)
        dist = "DISTINCT " if rng.random() < 0.25 else ""
        order = ""
        ordered = False
        if rng.random() < 0.35:
            order = f" ORDER BY 1 {'DESC' if rng.random() < 0.5 else 'ASC'} NULLS LAST, 2 ASC NULLS LAST"
            ordered = True
        limit = f" LIMIT {rng.choice([1, 5, 20])}" if ordered and rng.random() < 0.5 else ""
        return f"SELECT {dist}{e1} AS c1, {e2} AS c2 FROM t1 WHERE {pred}{order}{limit}", ordered

    if shape == "agg":
        gcol = rng.choice(["b", "s"])
        agg = rng.choice(
            [
                "COUNT(*)",
                "COUNT(a)",
                "COUNT(DISTINCT a)",
                "SUM(a)",
                "MIN(a)",
                "MAX(a)",
                "MIN(s)",
                "MAX(s)",
                "AVG(x)",
            ]
        )
        pred = _gen_pred(rng, cols, 1)
        having = f" HAVING COUNT(*) > {rng.choice([0, 1, 2])}" if rng.random() < 0.4 else ""
        return f"SELECT {gcol}, {agg} AS m FROM t1 WHERE {pred} GROUP BY {gcol}{having}", False

    if shape == "join":
        jkind = rng.choice(["INNER", "LEFT", "RIGHT"])
        pred = _gen_pred(rng, [("t1.a", "int"), ("t2.b", "int"), ("t1.s", "str")], 1)
        return (
            f"SELECT t1.a, t2.b, t1.s FROM t1 {jkind} JOIN t2 ON t1.b = t2.b WHERE {pred}",
            False,
        )

    if shape == "window":
        wfn = rng.choice(
            [
                "ROW_NUMBER() OVER (PARTITION BY b ORDER BY a ASC NULLS LAST, s ASC NULLS LAST)",
                "RANK() OVER (PARTITION BY b ORDER BY a ASC NULLS LAST)",
                "SUM(a) OVER (PARTITION BY b)",
                "COUNT(*) OVER (PARTITION BY s)",
            ]
        )
        pred = _gen_pred(rng, cols, 1)
        return f"SELECT a, b, {wfn} AS w FROM t1 WHERE {pred}", False

    if shape == "setop":
        op = rng.choice(["UNION ALL", "UNION", "INTERSECT", "EXCEPT"])
        p1 = _gen_pred(rng, cols, 1)
        p2 = _gen_pred(rng, cols, 1)
        return f"SELECT a, s FROM t1 WHERE {p1} {op} SELECT a, s FROM t2 WHERE {p2}", False

    if shape == "cte":
        p1 = _gen_pred(rng, cols, 1)
        p2 = _gen_pred(rng, [("k", "int"), ("n", "int")], 1)
        return (
            f"WITH c AS (SELECT b AS k, COUNT(*) AS n FROM t1 WHERE {p1} GROUP BY b) "
            f"SELECT k, n FROM c WHERE {p2}",
            False,
        )

    # subquery
    sub = rng.choice(
        [
            "a IN (SELECT b FROM t2 WHERE x IS NOT NULL)",
            "EXISTS (SELECT 1 FROM t2 WHERE b = 0)",
            "a > (SELECT MIN(b) FROM t2)",
        ]
    )
    return f"SELECT a, s FROM t1 WHERE {sub}", False


def _record_fuzz_worker(args: tuple[int, int, int, str, str, str]) -> list[dict[str, Any]]:
    import duckdb

    worker_id, seed, count, t1_path, t2_path, corpus_name = args
    rng = random.Random(seed + worker_id * 1_000_003)
    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute(f"CREATE TABLE t1 AS SELECT * FROM read_parquet('{t1_path}')")
    con.execute(f"CREATE TABLE t2 AS SELECT * FROM read_parquet('{t2_path}')")

    tables_map = {"t1": "tables/t1.parquet", "t2": "tables/t2.parquet"}
    cases: list[dict[str, Any]] = []
    for i in range(count):
        q, ordered = generate_sql_query(rng)
        res = run_duckdb_query(con, q)
        if res["status"] == "err" and res["kind"] != "overflow":
            continue
        cases.append(
            {
                "id": f"{corpus_name}/w{worker_id:02d}_{i:06d}",
                "corpus": corpus_name,
                "tables": tables_map,
                "query": q,
                "mode": "exec",
                "ordered": ordered,
                "duckdb": res,
            }
        )
    con.close()
    return cases


def record_synthetic_fuzz(
    data_dir: Path, jobs: int, count: int, seed: int, corpus_name: str = "synthetic-fuzz"
) -> int:
    import duckdb

    corpus_dir = data_dir / "corpora" / corpus_name
    tables_dir = corpus_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads = 1")
    t1_path = tables_dir / "t1.parquet"
    t2_path = tables_dir / "t2.parquet"

    con.execute(
        f"""
        COPY (
            SELECT
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 1) % 40) AS BIGINT) - 20 END AS a,
                CASE WHEN i % 9 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 2) % 7) AS BIGINT) - 3 END AS b,
                CASE WHEN i % 13 = 0 THEN NULL
                     WHEN i = 5 THEN CAST('NaN' AS DOUBLE)
                     WHEN i = 6 THEN -0.0
                     ELSE CAST((hash(i, {seed}, 3) % 100) AS DOUBLE) * 0.25 - 12.5 END AS x,
                CASE WHEN i % 15 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 4) % 50) AS DOUBLE) * 0.5 END AS y,
                CASE WHEN i % 7 = 0 THEN NULL
                     ELSE ['', 'a', 'A', 'é', '日本', ' k1 ', 'k1'][CAST(hash(i, {seed}, 5) % 7 AS BIGINT) + 1] END AS s
            FROM range(250) t(i)
        ) TO '{t1_path}' (FORMAT PARQUET, ROW_GROUP_SIZE 31)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                CASE WHEN i % 10 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 11) % 40) AS BIGINT) - 20 END AS a,
                CASE WHEN i % 8 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 12) % 7) AS BIGINT) - 3 END AS b,
                CASE WHEN i % 12 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 13) % 100) AS DOUBLE) * 0.25 END AS x,
                CASE WHEN i % 14 = 0 THEN NULL ELSE CAST((hash(i, {seed}, 14) % 50) AS DOUBLE) * 0.5 END AS y,
                CASE WHEN i % 6 = 0 THEN NULL
                     ELSE ['', 'a', 'A', 'é', '日本', ' k1 ', 'k1'][CAST(hash(i, {seed}, 15) % 7 AS BIGINT) + 1] END AS s
            FROM range(120) t(i)
        ) TO '{t2_path}' (FORMAT PARQUET, ROW_GROUP_SIZE 17)
        """
    )
    con.close()

    per_worker = max(1, count // jobs)
    tasks = [
        (w, seed, per_worker, str(t1_path), str(t2_path), corpus_name) for w in range(jobs)
    ]
    cases: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for batch in pool.map(_record_fuzz_worker, tasks):
            cases.extend(batch)

    write_shards(corpus_dir, cases)
    return len(cases)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record DuckDB golden corpora for pipitdb-check.")
    parser.add_argument("--data-dir", default="/agent/pipitdb-check", help="Directory for sources and recorded corpora.")
    parser.add_argument(
        "--corpora",
        default="parquet-matrix,tpch,duckdb-web,duckdb-tests",
        help="Comma-separated corpora to record (parquet-matrix,tpch,duckdb-web,duckdb-tests,synthetic-fuzz).",
    )
    parser.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--fuzz-count", type=int, default=20_000)
    parser.add_argument("--fuzz-seed", type=int, default=1)
    parser.add_argument("--fuzz-name", default="synthetic-fuzz")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    selected = [c.strip() for c in args.corpora.split(",") if c.strip()]

    for corpus in selected:
        if corpus == "parquet-matrix":
            n = record_parquet_matrix(data_dir)
        elif corpus == "tpch":
            n = record_tpch(data_dir)
        elif corpus == "duckdb-web":
            n = record_duckdb_web(data_dir)
        elif corpus == "duckdb-tests":
            n = record_duckdb_tests(data_dir, jobs=args.jobs)
        elif corpus == "synthetic-fuzz":
            n = record_synthetic_fuzz(
                data_dir,
                jobs=args.jobs,
                count=args.fuzz_count,
                seed=args.fuzz_seed,
                corpus_name=args.fuzz_name,
            )
        else:
            print(f"unknown corpus: {corpus}", file=sys.stderr)
            return 1
        print(f"Recorded {corpus}: {n} cases -> {data_dir / 'corpora' / corpus}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
