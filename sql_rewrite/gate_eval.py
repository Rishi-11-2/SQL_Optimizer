"""Direct paired measurements. Every arm pays for its own planning and fetch."""
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .evaluator import execute,difference,has_outer_order
from .transfer_data import signature
from .two_stage import TwoStage

OUT = Path("/kaggle/working")
ARMS = ("rule","fast_rule","matched_rule","model","sqlite")
ERRORS = (ValueError,sqlite3.Error,OverflowError,IndexError,KeyError)


def checksum(w):
    return hashlib.sha256(json.dumps(w,sort_keys=True).encode()).hexdigest()


def trial(policies,rng,sql,verify_seconds=2,timing_seconds=3,slow=False):
    db = policies["model"].db
    order = list(ARMS)
    rng.shuffle(order)
    picked = {}
    r = {"hash":signature(sql),"rejected":{},"first":{},"actions":{}}
    for k in order:
        start = perf_counter_ns()
        q,kind = (sql,"keep") if k=="sqlite" else policies[k].choose(sql,k)
        r["first"][k] = perf_counter_ns()-start
        r["actions"][k] = kind
        picked[k] = q
    if hasattr(policies["model"],"path"):
        r["path"] = policies["model"].path
    ref = execute(db,sql,seconds=verify_seconds)
    r["n"] = len(ref[1])
    for q in dict.fromkeys(picked.values()):
        if q==sql:
            continue
        try:
            error = difference(ref,execute(db,q,seconds=verify_seconds),has_outer_order(sql))
            if error:
                raise ValueError(error["kind"])
        except ERRORS as e:
            for k in ARMS:
                if picked[k]==q:
                    picked[k]=sql
                    r["rejected"][k]=str(e)[:100]
    sql_ids = {q:i for i,q in enumerate(dict.fromkeys([sql,*picked.values()]))}
    r["choice"] = {k:sql_ids[v] for k,v in picked.items()}
    dur = {k:[] for k in ARMS}
    dec = {k:[] for k in ARMS}
    # Two for explicitly labelled slow retries, ten for changes and four otherwise.
    for _ in range(1 if slow else (5 if len(sql_ids)>1 else 2)):
        rng.shuffle(order)
        for seq in (order,reversed(order)):
            for k in seq:
                start = perf_counter_ns()
                if k=="sqlite":
                    q = sql
                    cost = 0
                else:
                    q,_ = policies[k].choose(sql,k)
                    cost = perf_counter_ns()-start
                if k in r["rejected"]:
                    q = sql
                out = execute(db,q,seconds=timing_seconds)
                elapsed = perf_counter_ns()-start
                assert q==picked[k] and out[0]==ref[0] and len(out[1])==r["n"]
                del out
                dur[k].append(elapsed)
                dec[k].append(cost)
    r["ns"] = dur
    r["decision"] = {k:median(v) for k,v in dec.items()}
    return r


def measure(db,weights,rng,queries,sink,name,policy=TwoStage):
    policies = {k:policy(db,weights) for k in ARMS if k!="sqlite"}
    count=error=routed=changed=rejected=0
    for i,sql in queries:
        try:
            r = trial(policies,rng,sql)
            routed += r["actions"]["model"]!="skip"
            changed += r["choice"]["model"]!=0
            rejected += "model" in r["rejected"]
        except ERRORS as exc:
            r = dict(hash=signature(sql),error=str(exc)[:100])
            error+=1
        r.update(db=name,id=i)
        sink.write(json.dumps(r,separators=(",",":"))+"\n")
        count+=1
    return dict(total=count,errors=error,routed=routed,changed=changed,rejected=rejected)
