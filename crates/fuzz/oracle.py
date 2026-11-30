#!/usr/bin/env python3
"""DuckDB, as the fuzzer's oracle: runs each line it's sent as SQL.

Answers with each row of the result as a line of tab-separated values, `n`
for NULL, `i` an integer, `d` a double's bits in hex, `s` a string's UTF-8
in hex, then `end`; or `error MESSAGE`.
"""

import struct
import sys

import duckdb

db = duckdb.connect()
db.execute("SET threads = 1")
# Its rewrites take `x * -1` compared with the smallest BIGINT as false, and
# its fast path for ASCII strings gets `substr` before the start wrong.
db.execute("SET disabled_optimizers = 'expression_rewriter,statistics_propagation'")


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


for line in sys.stdin:
    try:
        for row in db.execute(line).fetchall():
            sys.stdout.write("\t".join(value(v) for v in row) + "\n")
        sys.stdout.write("end\n")
    except duckdb.Error as e:
        sys.stdout.write("error " + str(e).replace("\n", " ") + "\n")
    sys.stdout.flush()
