"""A secondary, controlled workload with a real choice on every statement."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import hashlib
import json
import random
import sqlite3

from .scale_eval import FROZEN,shape
from .transfer_data import signature
from .transfer_eval import OUT,ARMS,benchmark
from .transfer import Transfer


def layout(db,i,rng):
    n = rng.choice([128,384,640,1024,1536,2400,3200])
    size = rng.choice([24,80,200,480,800,1400])
    dims = 1+i%3
    db.execute(f"CREATE TABLE event_{i}(v INTEGER, grp INTEGER, a INTEGER, b INTEGER, c INTEGER)")
    for j in range(dims):
        key = "INTEGER PRIMARY KEY" if (i+j)%2 else "INT UNIQUE"
        db.execute(f"CREATE TABLE lookup_{j}(id {key},score INTEGER, category INTEGER, label TEXT)")
        db.executemany(f"INSERT INTO lookup_{j} VALUES (?,?,?,?)",
            ((k,None if k%41==0 else rng.randrange(1000),rng.randrange(21),
              "z"*rng.choice([0,4,12,64,160])) for k in range(size)))
    def fk(x):
        if rng.random()<.04:
            return None
        if i%4==1:
            return min(size-1,int(size*x/1000))
        if i%4==2 and rng.random()<.83:
            return rng.randrange(5)
        return rng.randrange(size+size//10)
    def events():
        for k in range(n):
            x = rng.randrange(1000)
            yield x,k%13,fk(x),fk(999-x),fk(x)
    db.executemany(f"INSERT INTO event_{i} VALUES(?,?,?,?,?)",events())
    db.commit()
    db.execute("PRAGMA query_only=ON")
    return dict(n=n,size=size,dims=dims)


def statements(i,dims,rng):
    seen = set()
    while True:
        count = rng.randint(1,dims)
        targets = rng.sample(range(dims),count)
        chain = f"event_{i} AS f"
        for t in targets:
            k = "abc"[t]
            edge = f"d{t}.id=f.{k}" if rng.randrange(2) else f"f.{k}=d{t}.id"
            chain += rng.choice([" JOIN "," INNER JOIN "])+f"lookup_{t} d{t} ON "+edge
        alias = f"d{targets[0]}"
        predicates = []
        for j in targets:
            if j!=targets[0] and rng.random()<.45:
                continue
            predicates.append(f"d{j}.score"+rng.choice(["<",">="])+str(rng.randrange(1,1000)))
            if rng.random()<.30:
                predicates.append(f"d{j}.category"+rng.choice(["=","<>","<"])+str(rng.randrange(1,21)))
        if rng.random()<.8:
            predicates.append("f.v"+rng.choice(["<=",">"])+str(rng.randrange(1,999)))
        if rng.random()<.33:
            predicates.append("f.grp"+rng.choice(["=","<",">="])+str(rng.randrange(1,13)))
        rng.shuffle(predicates)
        projection,end = rng.choice([
            ("COUNT(*)",""),(f"COUNT(DISTINCT {alias}.category)",""),
            (f"MIN(f.v),MAX({alias}.score),SUM(f.v)",""),
            (f"f.grp,COUNT(*),SUM({alias}.score)"," GROUP BY f.grp"),
            (f"{alias}.category,MAX(f.v)",f" GROUP BY {alias}.category ORDER BY {alias}.category"),
            (f"COUNT({alias}.label),SUM(f.v)",""),("SUM(f.v),COUNT(DISTINCT f.a)",""),
            (f"DISTINCT f.grp,{alias}.category",f" ORDER BY f.grp,{alias}.category LIMIT 5")])
        q = f"SELECT {projection} FROM {chain} WHERE "+" AND ".join(predicates)+end
        h = signature(q)
        if h not in seen:
            seen.add(h)
            yield q


def evaluate(args):
    i,weights = args
    stats = Counter()
    data_rng = random.Random(41819+i)
    timing_rng = random.Random(76137+i)
    with closing(sqlite3.connect(":memory:")) as db, gzip.open(
            OUT/f"stress-{i:03d}.jsonl.gz","wt",compresslevel=2) as out:
        meta = layout(db,i,data_rng)
        policies = {k:Transfer(db,weights) for k in ARMS}
        eligible = Transfer(db,weights)
        for idx,q in enumerate(statements(i,meta["dims"],data_rng)):
            if idx>=4000:
                raise ValueError("insufficient eligible plans")
            if not eligible.alternatives(q):
                stats["unsupported"]+=1
                continue
            row = benchmark(policies,f"{i}-{idx}",q,timing_rng)
            row.update(db=f"generated_{i}",join=True,shape=shape(q),eligible=True)
            out.write(json.dumps(row,separators=(",",":"))+"\n")
            stats["total"]+=1
            if "error" in row:
                stats["error"]+=1
            else:
                stats["scored"]+=1
                stats["different"]+=int(row["different"])
                stats["rejected"]+=bool(row["rejected"])
            if stats["total"]==1000:
                break
    return i,{**meta,**stats}


def run(weights,job):
    digest = hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    assert digest==FROZEN
    report = dict(weights=digest,sqlite=sqlite3.sqlite_version,job=job,parts={})
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,meta in pool.map(evaluate,((i,weights) for i in range(job,100,2))):
            report["parts"][i]=meta
            print(i,meta,flush=True)
            (OUT/"stress.json").write_text(json.dumps(report,indent=2))
