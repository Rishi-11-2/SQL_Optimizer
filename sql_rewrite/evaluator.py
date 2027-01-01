"""Read-only, bounded differential checking and paired warm-cache measurements."""
import math
import re
import sqlite3
import statistics
import time
from collections import Counter

# Allow only the fixture tables, ordinary SELECT operations, and deterministic
# built-ins needed by these tasks. Reject extension functions and catalog access.
FUNCTIONS = set("count sum total avg min max substr substring coalesce ifnull nullif length lower upper abs round cast like glob row_number rank dense_rank".split())

# Ignore quoted tokens and comments while locating the outer query's clauses.
_TOKENS = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|\w+|[()]""",
    re.S,
)

def has_outer_order(sql):
    depth = 0
    previous = ""
    for match in _TOKENS.finditer(sql):
        token = match.group().upper()
        if token.startswith(("--", "/*")):
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and previous == "ORDER" and token == "BY":
            return True
        previous = token
    return False

def authorize(action, a, b, database, source):
    if action == sqlite3.SQLITE_READ:
        allowed = a in ("orders","customers") and database in ("main", None)
    elif action == sqlite3.SQLITE_FUNCTION:
        allowed = b.lower() in FUNCTIONS
    else:
        allowed = action == sqlite3.SQLITE_SELECT
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

def guard(db):
    # Bound work even for syntactically valid but impractical model output.
    if hasattr(db, "setlimit"):
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 32_768)
    db.set_authorizer(authorize)

def execute(db, sql, seconds=3, explain=False):
    if len(sql) > 32768 or not re.match(r"\s*(SELECT|WITH)\b",sql,re.I):
        raise ValueError("expected a single SELECT or WITH query")
    limit = time.monotonic() + seconds
    db.set_progress_handler(lambda: time.monotonic() >= limit, 2000)
    try:
        cur = db.execute(("EXPLAIN QUERY PLAN " if explain else "") + sql)
        names = tuple(col[0] for col in cur.description)
        rows = cur.fetchmany(100001)
        if len(rows) > 100000:
            raise ValueError("result row limit exceeded")
        return names, rows
    finally:
        db.set_progress_handler(None, 0)

def typed(row):
    fields = []
    for value in row:
        data = value
        if isinstance(value, bytes):
            data = value.hex()
        elif isinstance(value, float) and not math.isfinite(value):
            data = str(value)
        fields.append((type(value).__name__, data))
    return tuple(fields)

def difference(expected, actual, ordered):
    cols, rows = expected
    other_cols, other_rows = actual
    if cols != other_cols:
        return {"kind":"columns", "expected":cols, "actual":other_cols}
    if ordered:
        for i, (x,y) in enumerate(zip(rows, other_rows)):
            if typed(x) != typed(y):
                return {"kind":"order_or_value", "index":i, "expected":typed(x), "actual":typed(y)}
    left, right = Counter(map(typed,rows)), Counter(map(typed,other_rows))
    if left != right:
        return {"kind":"row_multiset", "expected_count":len(rows), "actual_count":len(other_rows),
                "missing_examples":list((left-right).items())[:2], "extra_examples":list((right-left).items())[:2]}
    return None

def measure(db, sql, loops):
    start = time.perf_counter_ns()
    for _ in range(loops):
        execute(db,sql)
    return (time.perf_counter_ns()-start)/1e6/loops

def benchmark(db, original, candidate):
    # Calibrate each query independently so point lookups are not clock-noise tests.
    loops = [min(200, max(1, math.ceil(12 / max(measure(db,s,1),0.001)))) for s in (original,candidate)]
    samples = [[],[]]
    for i in range(10):
        for j in ((0,1) if i%2==0 else (1,0)):
            samples[j].append(measure(db,(original,candidate)[j],loops[j]))
    ratios = [a/b for a,b in zip(*samples)]
    a,b = map(statistics.median,samples)
    return {"original_ms":a, "candidate_ms":b, "speedup":a/b, "paired_wins":sum(r>1 for r in ratios),
            "faster":a/b>=1.10 and sum(r>1 for r in ratios)>=8,
            "samples_ms":{"original":samples[0],"candidate":samples[1]}, "loops":loops}

def evaluate(case, candidate, fixtures):
    checked = []
    result = {"original":case.sql, "candidate":candidate, "checked":checked}
    if case.ordered and not has_outer_order(candidate):
        return dict(result, status="rejected", error="required outer ORDER BY is missing")
    for label,db in fixtures.items():
        expected = execute(db,case.sql)
        try:
            actual = execute(db,candidate)
        except (sqlite3.Error,ValueError) as exc:
            return dict(result,status="rejected", fixture=label, error=str(exc))
        mismatch = difference(expected,actual,case.ordered)
        if mismatch:
            return dict(result,status="rejected", fixture=label, counterexample=mismatch)
        checked.append(label)
    db = fixtures["scale"]
    result["plans"] = {k:execute(db,s,explain=True)[1] for k,s in (("original",case.sql),("candidate",candidate))}
    result["timing"] = benchmark(db,case.sql,candidate)
    return dict(result,status="accepted" if result["timing"]["faster"] else "no_reliable_gain")
