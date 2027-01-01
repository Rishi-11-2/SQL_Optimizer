"""Separate sensitivity check for every BIRD timeout and result-size exception.

Use the same choices as the frozen run. Do not modify the primary timings.
"""
from collections import Counter
import hashlib
import json
import sqlite3
from statistics import median
import time
from .bird_data import stream
from .bird_test import ARMS,decision
from .evaluator import has_outer_order,typed
from .join_filter import JoinFilter
from .spider_benchmark import OUT,elapsed,save


def fetch(db,sql,ordered,reference=None,verify=True):
    """Time only execution and fetching. Compare rows outside the SQL clock."""
    start = time.perf_counter_ns()
    db.set_progress_handler(lambda: elapsed(start)>90000,5000)
    try:
        cur = db.execute(sql)
        labels = tuple(x[0] for x in cur.description)
        duration = elapsed(start)
        if reference is not None and labels!=reference[0]:
            raise ValueError("labels")
        n = 0
        data = [] if ordered else Counter()
        while True:
            t = time.perf_counter_ns()
            chunk = cur.fetchmany(2048)
            duration += elapsed(t)
            if not chunk:
                break
            n += len(chunk)
            if n>2000000:
                raise ValueError("over two million rows")
            if verify:
                if ordered:
                    data.extend(map(typed,chunk))
                else:
                    data.update(map(typed,chunk))
        if reference is not None and data!=reference[1]:
            raise ValueError("rows")
        return duration,n,(labels,data)
    finally:
        db.set_progress_handler(None,0)


def run(weights,ids):
    output = {}
    for name,db,queries in stream(True):
        for sql,idx in queries.items():
            if idx not in ids:
                continue
            row = output[idx] = {"database":name,"hash":hashlib.sha256(sql.encode()).hexdigest()}
            try:
                ordered = has_outer_order(sql)
                times = {}
                queries_by_arm = {"sqlite":sql}
                costs = {"sqlite":0.}
                for arm in ARMS:
                    q,kind,ms,_ = decision(JoinFilter(db,weights),arm,sql)
                    row[arm] = kind
                    queries_by_arm[arm],costs[arm] = q,ms
                print("checking",idx,name,row["rule"],row["model"],flush=True)
                t,n,ref = fetch(db,sql,ordered)
                row.update(original_ms=t,rows=n)
                times[sql] = [t]
                print("baseline",idx,n,t,flush=True)
                for q in dict.fromkeys(queries_by_arm.values()):
                    if q==sql:
                        continue
                    t,_,data = fetch(db,q,ordered,ref)
                    del data
                    times[q] = [t]
                del ref
                # Ten samples for new policy disagreements. Shared slow actions use
                # the same single measured cost in both arms.
                if queries_by_arm["model"]!=queries_by_arm["rule"]:
                    for i in range(9):
                        for q in (times if i%2 else reversed(times)):
                            times[q].append(fetch(db,q,ordered,verify=False)[0])
                row["costs"] = costs
                row["times"] = {k:times[q] for k,q in queries_by_arm.items()}
                row["ms"] = {k:median(times[q])+costs[k] for k,q in queries_by_arm.items()}
            except (ValueError,sqlite3.Error,OverflowError) as e:
                row["error"] = str(e)[:120]
            print(idx,row.get("ms",row.get("error")),flush=True)
            save(OUT/"retry.json",output)
    assert set(ids)==set(output)
