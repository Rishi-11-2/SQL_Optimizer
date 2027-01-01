"""Frozen comparison with shared execution on ties and direct paired timing on disagreements."""
from collections import Counter
import gzip
import hashlib
import json
import random
import sqlite3
from statistics import median
import time

from .evaluator import execute, difference, has_outer_order
from .nested import NestedSelector
from .nested_corpus import corpus, REV, DEV
from .nested_work import scenarios
from .spider_benchmark import OUT, elapsed, save

ARMS = ("rule","model")
ERRORS = (ValueError,sqlite3.Error,OverflowError)


def faster(a,b):
    return median(a)*1.1<=median(b) and sum(x<y for x,y in zip(a,b))>=8


def trial(db,policies,sql,rng):
    digest = hashlib.sha256(sql.encode()).hexdigest()
    r = {"hash":digest,"rejected":{}}
    choices = {}
    costs = {k:[] for k in ARMS}
    order = list(ARMS)
    rng.shuffle(order)
    for arm in order:
        start = time.perf_counter_ns()
        choices[arm],r[arm] = policies[arm].select(sql,arm)
        costs[arm].append(elapsed(start))
    ordered = has_outer_order(sql)
    try:
        start = time.perf_counter_ns()
        original = execute(db,sql,seconds=5)
        r["sqlite_ms"] = elapsed(start)
    except ERRORS as e:
        r["error"] = str(e)[:100]
        return r
    times = {sql:r["sqlite_ms"]}
    for q in dict.fromkeys(choices.values()):
        if q==sql:
            continue
        try:
            start = time.perf_counter_ns()
            actual = execute(db,q,seconds=5)
            times[q] = elapsed(start)
            err = difference(original,actual,ordered)
            if err:
                raise ValueError(err["kind"])
        except ERRORS as e:
            for arm in ARMS:
                if choices[arm]==q:
                    r["rejected"][arm] = str(e)[:100]
                    choices[arm] = sql
    r["changed"] = [k for k in ARMS if choices[k]!=sql]
    r["differ"] = choices["model"]!=choices["rule"]
    direct = {a:[] for a in ARMS}
    if r["differ"]:
        for _ in range(5):
            rng.shuffle(order)
            for seq in (order,reversed(order)):
                for arm in seq:
                    start = time.perf_counter_ns()
                    q,_ = policies[arm].select(sql,arm)
                    choose = elapsed(start)
                    if arm in r["rejected"]:
                        q = sql
                    execute(db,q,seconds=5)
                    direct[arm].append(elapsed(start))
                    costs[arm].append(choose)
                    assert q==choices[arm]
        r["samples"] = direct
    else:
        # Both systems execute identical SQL. Share the measured fetch, but
        # measure both decisions independently, alternating evaluation order.
        for i in range(4):
            for arm in (order if i%2 else reversed(order)):
                start = time.perf_counter_ns()
                q,_ = policies[arm].select(sql,arm)
                costs[arm].append(elapsed(start))
                assert arm in r["rejected"] or q==choices[arm]
                direct[arm].append(costs[arm][-1]+times[choices[arm]])
    for k in ARMS:
        r[k+"_ms"] = median(direct[k])
        r[k+"_decision_us"] = 1000*median(costs[k][1:])
        r[k+"_first_ms"] = costs[k][0]
    return r


def summary(rows):
    valid = [r for r in rows if "error" not in r]
    diff = [r for r in valid if r["differ"]]
    stats = {"queries":len(rows),"valid":len(valid),"different":len(diff),
             "errors":dict(Counter(r["error"] for r in rows if "error" in r)),
             "sqlite_once_ms":sum(r["sqlite_ms"] for r in valid)}
    for k,other in (("model","rule"),("rule","model")):
        decisions = sorted(r[k+"_decision_us"] for r in valid)
        stats[k] = {"total_ms":sum(r[k+"_ms"] for r in valid),
                    "direct_ms":sum(r[k+"_ms"] for r in diff),
                    "changes":sum(k in r["changed"] for r in valid),
                    "actions":dict(Counter(r[k] for r in valid)),
                    "rejected":sum(k in r["rejected"] for r in valid),
                    "wins":sum(faster(r["samples"][k],r["samples"][other]) for r in diff),
                    "median_us":median(decisions) if decisions else None,
                    "p95_us":decisions[int(.95*len(decisions))] if decisions else None}
    if valid:
        stats["saved_pct"] = 100*(1-stats["model"]["total_ms"]/stats["rule"]["total_ms"])
    return stats


def run(weights,label,exclude=()):
    assert label in ("published","stress")
    wide = weights.get("compact",False)
    bounds = weights.get("bounds",False)
    data = corpus(True,exclude,large=wide) if label=="published" else scenarios(True,wide,bounds)
    rng = random.Random(472)
    rows,dbs,seen = [],{},set()
    signature = hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    print("weights",signature,flush=True)
    with gzip.open(OUT/(label+".jsonl.gz"),"wt",compresslevel=3) as f:
        for name,db,queries in data:
            assert name not in DEV
            policies = {arm:NestedSelector(db,weights) for arm in ARMS}
            if bounds:
                reference = NestedSelector(db,dict(weights,bounds=False))
            group = []
            for i,sql in enumerate(queries):
                row = trial(db,policies,sql,rng)
                if bounds:
                    for arm in ARMS:
                        assert policies[arm].select(sql,arm)==reference.select(sql,arm)
                row["db"] = name
                row["idx"] = queries[sql] if isinstance(queries,dict) else i
                if label=="stress":
                    assert row["hash"] not in seen
                seen.add(row["hash"])
                group.append(row)
                f.write(json.dumps(row)+"\n")
            rows.extend(group)
            dbs[name] = summary(group)
            print(label,name,len(rows),len(group),dbs[name]["different"],flush=True)
    if label=="stress":
        assert len(seen)==10240
    total = summary(rows)
    print(json.dumps(total)[:2000],flush=True)
    save(OUT/(label+".json"),dict(total=total,databases=dbs,distinct_texts=len(seen),
                                  weights=signature,revision=REV,sqlite=sqlite3.sqlite_version))
