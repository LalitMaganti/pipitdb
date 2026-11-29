#!/usr/bin/env python3
"""DuckDB, as the fuzzer's oracle: runs the SQL it's sent and returns rows.

Reads one request a line, `run SQL`, `rows SQL` or `quit`, with newlines in
SQL escaped as `\\n`. Answers `ok`, `error MESSAGE`, `many` if there are more
than ROWS_MAX rows, or each row as a line of tab-separated values, `n` for
NULL, `i` an integer, `d` a double's bits in hex, `s` a string's UTF-8 in
hex, then `end`.
"""

import struct
import sys

import duckdb

# More rows than this are compared by a summary, as sending them is slow.
ROWS_MAX = 1000

db = duckdb.connect()
db.execute("SET threads = 1")


def value(v):
    if v is None:
        return "n"
    if isinstance(v, bool):
        return f"i{int(v)}"
    if isinstance(v, int):
        return f"i{v}"
    if isinstance(v, float):
        return "d" + struct.pack(">d", v).hex()
    return "s" + str(v).encode().hex()


out = sys.stdout
for line in sys.stdin:
    command, _, sql = line.rstrip("\n").partition(" ")
    sql = sql.replace("\\n", "\n")
    if command == "quit":
        break
    try:
        if command == "run":
            db.execute(sql)
            out.write("ok\n")
        else:
            rows = db.execute(sql).fetchmany(ROWS_MAX + 1)
            if len(rows) > ROWS_MAX:
                out.write("many\n")
            else:
                for row in rows:
                    out.write("\t".join(value(v) for v in row) + "\n")
                out.write("end\n")
    except duckdb.Error as e:
        out.write("error " + str(e).replace("\n", " ") + "\n")
    out.flush()
