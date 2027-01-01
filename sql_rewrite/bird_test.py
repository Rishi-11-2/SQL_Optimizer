"""Frozen BIRD evaluation. Share identical executions, never share policy decisions."""
from collections import Counter
import hashlib
import json
import random
import sqlite3
from statistics import median
import time

from .bird_data import stream, SHA, TRAIN
from .evaluator import difference, execute, has_outer_order
from .join_filter import JoinFilter
from .spider_benchmark import OUT, elapsed, measured, save

ARMS = ("rule","model")
ERRORS = (sqlite3.Error,ValueError,OverflowError)


def decision(policy,arm,sql):
    start = time.perf_counter_ns()
    options = policy.options(sql)
    p = policy.rule(options,policy.weights["rule"]) if arm=="rule" else policy.model(options)
    q = p.query if p else sql
    return q,p.kind if p else "keep",elapsed(start),len(options)


def compare(db,policies,qid,sql,rng):
    row = {"id":qid,"hash":hashlib.sha256(sql.encode()).hexdigest(),"rejected":{}}
    order = list(ARMS)
    rng.shuffle(order)
    actions,costs = {},{arm:[] for arm in ARMS}
    for i in range(10):
        for arm in (order if i%2 else reversed(order)):
            q,kind,ms,n = decision(policies[arm],arm,sql)
            assert actions.setdefault(arm,q)==q and row.setdefault("available",n)==n
            row[arm] = kind
            costs[arm].append(ms)
    row["decision_ms"] = costs
    start = time.perf_counter_ns()
    try:
        expected = execute(db,sql,seconds=5)
    except ERRORS as e:
        row["error"] = str(e)[:120]
        return row
    baseline = elapsed(start)
    choices = list(dict.fromkeys([sql,actions["rule"],actions["model"]]))
    for cand in choices[1:]:
        try:
            error = difference(expected,execute(db,cand,seconds=5),has_outer_order(sql))
        except ERRORS as e:
            error = {"kind":str(e)[:100]}
        if error:
            for arm in ARMS:
                if actions[arm]==cand:
                    row["rejected"][arm] = error["kind"]
                    actions[arm] = sql
    timings = {q:[] for q in dict.fromkeys([sql,*actions.values()])}
    if len(timings)==1:
        # Common cost measured once. No spurious wins credited on identical queries.
        timings[sql].append(baseline)
    else:
        try:
            loops = {q:min(20,max(1,round(.5/max(.001,measured(db,q,seconds=5))))) for q in timings}
            for i in range(5):
                seq = list(timings)
                rng.shuffle(seq)
                for run in (seq,reversed(seq)):
                    for q in run:
                        timings[q].append(measured(db,q,loops[q],seconds=5))
        except ERRORS as e:
            row["timing_error"] = str(e)[:100]
            actions = {k:sql for k in ARMS}
            timings = {sql:[baseline]}
    row["sql_ms"] = {"sqlite":timings[sql],**{k:timings[actions[k]] for k in ARMS}}
    row["changed"] = [k for k in ARMS if actions[k]!=sql]
    row["differ"] = actions["model"]!=actions["rule"]
    return row


def samples(row,arm):
    a = row["sql_ms"][arm]
    if arm=="sqlite":
        return a
    return [v+a[i%len(a)] for i,v in enumerate(row["decision_ms"][arm])]


def summary(rows):
    valid = [r for r in rows if "sql_ms" in r]
    result = {"all":len(rows),"executed":len(valid),"eligible":sum(bool(r["available"]) for r in rows),
              "timing_errors":sum("timing_error" in r for r in rows),
              "differ":sum(r["differ"] for r in valid)}
    for k in ("sqlite",*ARMS):
        result[k] = sum(median(samples(r,k)) for r in valid)
        if k!="sqlite":
            result[k+"_changed"] = sum(k in r["changed"] for r in valid)
            result[k+"_rejected"] = sum(k in r["rejected"] for r in valid)
    return result


def run(weights,shard):
    assert weights["sha"]==SHA and set(weights["train"])==TRAIN
    report = {"shard":shard,"sqlite":sqlite3.sqlite_version,"archive":SHA,
              "weights":hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest(),"databases":{}}
    rng = random.Random(2703+shard)
    print("Frozen",report["weights"],flush=True)
    for name,db,queries in stream(True,shard):
        policies = {k:JoinFilter(db,weights) for k in ARMS}
        rows = []
        report["databases"][name] = rows
        for sql,qid in queries.items():
            rows.append(compare(db,policies,qid,sql,rng))
            if len(rows)%25==0:
                print(name,len(rows),"/",len(queries),flush=True)
        print(name,json.dumps(summary(rows)),flush=True)
        save(OUT/f"held_{shard}.json",report)
    combined = [r for rows in report["databases"].values() for r in rows]
    report["summary"] = summary(combined)
    print("Finished",report["summary"],flush=True)
    save(OUT/f"held_{shard}.json",report)
