"""Direct, independently timed paired trials on held-out snapshots."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import hashlib
import json
import random
import sqlite3
from statistics import median
from time import perf_counter_ns

from .cost_data import OUT,DEV,TEST,database
from .cost_model import Access
from .cost_queries import queries,signature
from .evaluator import difference

ARMS = ("rule","model","sqlite")


def digest(weights):
    return hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()


def validate(db,q,other):
    def fetch(sql):
        cur = db.execute(sql)
        return tuple(c[0] for c in cur.description),cur.fetchall()
    ref = fetch(q)
    for sql in set(other):
        mismatch = difference(ref,fetch(sql),True)
        if mismatch:
            raise ValueError((signature(q),mismatch["kind"]))
    return len(ref[1])


def trial(db,policies,q,rng):
    picked = {}
    decisions = {}
    order = list(ARMS)
    rng.shuffle(order)
    for k in order:
        if k=="sqlite":
            picked[k] = (q,-1)
            continue
        picked[k] = policies[k].choose(q,k)
        assert picked[k][1]>=0
    n = validate(db,q,[picked[a][0] for a in policies])
    assert (picked["model"][0]==picked["rule"][0])==(picked["model"][1]==picked["rule"][1])
    ns = {k:[] for k in ARMS}
    dec = {k:[] for k in ARMS}
    repeats = 2 if picked["rule"][1]==picked["model"][1] else 5
    for _ in range(repeats):
        rng.shuffle(order)
        for seq in (order,reversed(order)):
            for k in seq:
                t = perf_counter_ns()
                if k=="sqlite":
                    sql,p = q,-1
                    cost = 0
                else:
                    sql,p = policies[k].choose(q,k)
                    cost = perf_counter_ns()-t
                result = db.execute(sql).fetchall()
                elapsed = perf_counter_ns()-t
                assert (sql,p)==picked[k] and len(result)==n
                del result
                ns[k].append(elapsed)
                dec[k].append(cost)
    return dict(hash=signature(q),shape=signature(" ".join(
        "?" if w[0] in "-0123456789" else w for w in q.replace(" INNER JOIN "," JOIN ").split())),
        ordered=" ORDER BY " in q,n=n,choice=[picked[k][1] for k in ARMS],
        decision=[median(dec[k]) for k in ARMS],times=[ns[k] for k in ARMS])


def block(item,source=database,policy=Access,balanced=False):
    idx,name,meta,count,weights,seed = item
    rng = random.Random(seed+idx)
    db,tables = source(name,meta)
    out = {"name":name,"count":count,"setup":{},"tables":tables,"sha":meta["sha"]}
    with closing(db),gzip.open(OUT/f"q{idx:02}.jsonl.gz","wt",compresslevel=2) as sink:
        instances = {}
        arms = ["model","rule"]
        if (idx+seed)%2:
            arms.reverse()
        for key in arms:
            t = perf_counter_ns()
            instances[key]=policy(db,tables,weights)
            out["setup"][key] = perf_counter_ns()-t
        batch = list(queries(db,tables,name,count,balanced=balanced))
        assert len(batch)==count
        rng.shuffle(batch)
        changes = 0
        for i,q in batch:
            row = trial(db,instances,q,rng)
            row["id"] = i
            changes+=row["choice"][0]!=row["choice"][1]
            sink.write(json.dumps(row,separators=(",",":"))+"\n")
        out["different"] = changes
        print(idx,name,count,changes,flush=True)
        return idx,out


def run(payload,shard,seed):
    catalog,w = payload["catalog"],payload["weights"]
    assert digest(w)==payload["fit"]["weights"]
    names = [k for k in TEST if len(catalog[k]["cols"])>=4]
    assert len(names)==30 and not set(names)&set(w["train"])
    assert {k.split("/")[0] for k in names}.isdisjoint(k.split("/")[0] for k in DEV)
    assert len({catalog[k]["sha"] for k in names+w["train"]})==50
    jobs = [(i,n,catalog[n],3333+int(i<10),w,seed) for i,n in enumerate(names) if i%3==shard]
    out = dict(weights=digest(w),shard=shard,seed=seed,sqlite=sqlite3.sqlite_version,parts={})
    print(shard,seed,digest(w),flush=True)
    with ProcessPoolExecutor(2) as pool:
        for i,stats in pool.map(block,jobs):
            out["parts"][i]=stats
            (OUT/"manifest.json").write_text(json.dumps(out,indent=2))
