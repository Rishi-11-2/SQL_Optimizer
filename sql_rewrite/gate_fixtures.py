"""100k new filtered join statements on pinned public SQLite sample databases."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import tempfile

from .gate_eval import OUT,checksum,measure
from .gate_sources import fetch
from .plan_model import quote
from .transfer_data import signature

NAMES = ("chinook","northwind","employees","sakila")


def relations(db,sizes):
    names = {t.lower():t for t in sizes}
    graph = defaultdict(list)
    for src in sorted(sizes):
        if sizes[src]<1:
            continue
        keys = list(db.execute(f"PRAGMA foreign_key_list({quote(src)})"))
        for k,seq,target,x,y,*_ in keys:
            dest = names.get(target.lower())
            if not dest or not y or dest==src or not sizes[dest] or sum(e[0]==k for e in keys)>1:
                continue
            graph[src].append((x,dest,y))
        graph[src].sort()
    return graph


def catalog(db,sizes,graph):
    # Literal pools derived from the database only. No timing labels or choices.
    values = {}
    for t in sorted(set(graph)|{dest for edges in graph.values() for _,dest,_ in edges}):
        pool = {}
        for _,col,typ,*_ in db.execute(f"PRAGMA table_info({quote(t)})"):
            if "BLOB" in typ.upper():
                continue
            expr = quote(col)
            samples = list(db.execute(f"SELECT DISTINCT {expr} FROM {quote(t)} "
                               f"WHERE {expr} IS NOT NULL ORDER BY {expr} LIMIT 384"))
            vals = []
            for v, in samples:
                if isinstance(v,(int,float)) and math.isfinite(v):
                    vals.append(str(v))
                elif isinstance(v,str) and len(v)<=64 and "\x00" not in v:
                    vals.append("'"+v.replace("'","''")+"'")
            if len(vals)>=2:
                pool[expr] = vals
        if pool:
            values[t] = pool
    return values


def generate(db,meta,name,limit=25000):
    sizes = meta["sizes"]
    graph = relations(db,sizes)
    fields = catalog(db,sizes,graph)
    roots = sorted(t for t,edges in graph.items() if edges and t in fields and sizes[t]>=200)
    if not roots:
        raise ValueError(name)
    rng = random.Random(830723+NAMES.index(name))
    seen = set()
    while len(seen)<limit:
        root = rng.choice(roots)
        tables = [root]
        chain = quote(root)+" AS t0"
        for j in range(1,rng.choice([2,3,3,4,5])):
            choices = [(i,x,dest,y) for i,t in enumerate(tables) for x,dest,y in graph[t]
                       if dest not in tables and dest in fields]
            if not choices:
                break
            i,x,dest,y = rng.choice(choices)
            a,b = f"t{i}.{quote(x)}",f"t{j}.{quote(y)}"
            tables.append(dest)
            chain += rng.choice([" JOIN "," INNER JOIN "])+quote(dest)+f" AS t{j} ON {a} = {b}"
        if len(tables)==1:
            continue
        def column(i):
            return rng.choice(list(fields[tables[i]]))
        def predicate(i):
            c = column(i)
            vals = fields[tables[i]][c]
            op = rng.choice(["=",">=","<=","<",">","<>","="])
            if op in ("<","<="):
                v = rng.choice(vals[1:])
            elif op in (">",">="):
                v = rng.choice(vals[:-1])
            else:
                v = rng.choice(vals)
            return f"t{i}.{c} {op} {v}"
        idx = rng.randrange(1,len(tables))
        preds = [predicate(idx)]
        if rng.random()<.68:
            preds.append(predicate(0))
        if rng.random()<.4:
            preds.append(predicate(rng.randrange(len(tables))))
        rng.shuffle(preds)
        key = f"t{idx}."+column(idx)
        value = "t0."+column(0)
        projection,end = rng.choice([
            ("COUNT(*)",""),(f"COUNT(DISTINCT {key})",""),
            (f"MIN({value}),MAX({key})",""),(f"COUNT({value}),MIN({key})",""),
            (f"{key},COUNT(*)",f" GROUP BY {key} ORDER BY {key} LIMIT 12"),
            (f"{key},MAX({value})",f" GROUP BY {key} HAVING COUNT(*)>1 ORDER BY {key} LIMIT 20"),
            (f"DISTINCT {key},{value}",f" ORDER BY {key},{value} LIMIT 8")])
        sql = f"SELECT {projection} FROM {chain} WHERE "+" AND ".join(preds)+end
        h = signature(sql)
        if h in seen:
            continue
        seen.add(h)
        yield len(seen),sql


def block(args):
    path,name,queries,seed,weights = args
    db = sqlite3.connect(Path(path).as_uri()+"?mode=ro&immutable=1",uri=True)
    with closing(db),gzip.open(OUT/f"rows-{name}-{seed}.jsonl.gz","wt",compresslevel=2) as sink:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        if "router" in weights:
            from .router import Router
            return measure(db,weights,random.Random(seed),queries,sink,name,Router)
        return measure(db,weights,random.Random(seed),queries,sink,name)


def run(payload,index,count):
    w = payload["model"]
    out = dict(worker=index,count=count,sqlite=sqlite3.sqlite_version,weights=checksum(w),parts={})
    print("worker",index,out["weights"],flush=True)
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(max_workers=2) as pool:
        for name in NAMES:
            meta = payload["sources"][name]
            data = fetch(meta["url"])
            assert hashlib.sha256(data).hexdigest()==meta["sha"]
            path = Path(tmp)/(name+".db")
            path.write_bytes(data)
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                offset = 25000 if "router" in w else 0
                qs = [p for p in generate(db,meta,name,offset+25000)
                      if p[0]>offset and (p[0]-1)%count==index]
            args = [(str(path),name,qs[j::2],3309+2*index+j,w) for j in range(2)]
            out["parts"][name] = list(pool.map(block,args))
            print(name,out["parts"][name],flush=True)
            (OUT/"manifest.json").write_text(json.dumps(out,indent=2))
