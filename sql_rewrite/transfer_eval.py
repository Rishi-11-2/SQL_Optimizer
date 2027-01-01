"""Two independently ordered, end-to-end Kaggle CPU replications on held-out SQL."""
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from statistics import median
import time

from .transfer_data import NEW,REV,corpus,signature
from .transfer import Transfer
from .evaluator import execute,difference,has_outer_order

PRIMARY = ("authors","menu","shooting")
ARMS = ("rule","model")
ERRORS = (ValueError,sqlite3.Error,OverflowError)
OUT = Path("/kaggle/working")


def elapsed(t):
    return (time.perf_counter_ns()-t)/1e6


def benchmark(policies,idx,sql,rng,*,fetch=execute):
    row = dict(id=idx,hash=signature(sql),rejected={},first_ms={},actions={},plans={})
    db = policies["rule"].db
    seq = list(ARMS)
    rng.shuffle(seq)
    choices = {}
    for arm in seq:
        t = time.perf_counter_ns()
        choices[arm],row["actions"][arm] = policies[arm].choose(sql,arm)
        row["first_ms"][arm] = elapsed(t)
    try:
        t = time.perf_counter_ns()
        ref = fetch(db,sql,seconds=10)
        row["original_once_ms"] = elapsed(t)
        row["n"] = len(ref[1])
    except ERRORS as e:
        row["error"] = str(e)[:100]
        return row
    for variant in dict.fromkeys(choices.values()):
        if sql==variant:
            continue
        try:
            d = difference(ref,fetch(db,variant,seconds=10),has_outer_order(sql))
            if d:
                raise ValueError(d["kind"])
        except ERRORS as exc:
            for arm in ARMS:
                if choices[arm]==variant:
                    row["rejected"][arm] = str(exc)[:100]
                    choices[arm] = sql
    row["different"] = choices["model"]!=choices["rule"]
    row["changed"] = [arm for arm in ARMS if choices[arm]!=sql]
    for arm,q in choices.items():
        row["plans"][arm] = signature(q)
    row["total_ms"] = times = {k:[] for k in ARMS}
    row["decision_ms"] = costs = {k:[] for k in ARMS}
    # No sharing of decisions, execution, or row fetching in the primary result.
    # Adjacent forward/reverse rounds balance the order of each pair.
    for _ in range(5 if row["different"] else 2):
        rng.shuffle(seq)
        for order in (seq,reversed(seq)):
            for arm in order:
                t = time.perf_counter_ns()
                variant,_ = policies[arm].choose(sql,arm)
                costs[arm].append(elapsed(t))
                if arm in row["rejected"]:
                    variant = sql
                assert variant==choices[arm]
                try:
                    out = fetch(db,variant,seconds=15)
                except ERRORS as exc:
                    row["error"] = "timing "+str(exc)[:100]
                    return row
                times[arm].append(elapsed(t))
                assert len(out[1])==row["n"] and out[0]==ref[0]
                del out
    return row


def summary(rows):
    scored = [r for r in rows if "error" not in r]
    diff = [r for r in scored if r["different"]]
    s = dict(total=len(rows),scored=len(scored),different=len(diff))
    for k in ARMS:
        s[k] = dict(ms=sum(median(r["total_ms"][k]) for r in scored),
                    diff_ms=sum(median(r["total_ms"][k]) for r in diff),
                    planning_ms=sum(median(r["decision_ms"][k]) for r in scored),
                    changed=sum(k in r["changed"] for r in scored),
                    rejected=sum(k in r["rejected"] for r in scored))
    if scored:
        s["saved_pct"] = 100*(1-s["model"]["ms"]/s["rule"]["ms"])
    return s


def run(weights,seed,names=PRIMARY):
    assert weights["revision"]==REV and set(names)<=set(NEW) and not set(NEW).intersection(weights["train"])
    digest = hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    print("weights",digest,"seed",seed,"SQLite",sqlite3.sqlite_version,flush=True)
    rng = random.Random(seed)
    results = dict(seed=seed,weights=digest,sqlite=sqlite3.sqlite_version,revision=REV,databases={})
    rows = []
    for name,db,queries in corpus(names):
        policies = {k:Transfer(db,weights) for k in ARMS}
        rng.shuffle(queries)
        group = []
        for idx,sql in queries:
            group.append(benchmark(policies,idx,sql,rng))
            if len(group)%25==0:
                print(name,len(group),"of",len(queries),flush=True)
        results["databases"][name] = group
        print(name,summary(group),flush=True)
        rows.extend(group)
        (OUT/"bench.json").write_text(json.dumps(results))
    assert set(names)==set(results["databases"])
    results["summary"] = summary(rows)
    (OUT/"bench.json").write_text(json.dumps(results))
    print(results["summary"],flush=True)
