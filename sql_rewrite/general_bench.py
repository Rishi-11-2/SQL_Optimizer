"""Additional open-data mixed SQL probe. Train and test on different UCI IDs."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import random
from statistics import median
from time import perf_counter_ns as clock

from .cost_eval import digest
from .cost_queries import signature
from .evaluator import difference, has_outer_order
from .general_model import General, LazyGeneral, ACTIONS, extract, catalog
from .open_data import split, TRAIN, TEST, database, OUT

FAMILIES = ("range", "distinct", "group", "membership", "join", "group_join",
            "anti", "disjunction", "count_distinct", "correlated")


def mixed(db,tables,name,count):
    rng = random.Random("new-forms-1712/"+name)
    vals = {c:[r[0] for r in db.execute(f"SELECT {c} FROM {t} WHERE {c} IS NOT NULL ORDER BY rid")]
            for t in tables for c in tables[t]}
    seen = set()
    for _ in range(100*count):
        a,b = rng.sample(list(tables),2)
        x,z = rng.sample(tables[a],2)
        y,w = rng.sample(tables[b],2)
        def term(t,c):
            return t+"."+c+rng.choice(["<=",">=","<",">","="])+repr(rng.choice(vals[c]))
        l,r,h = term("a",x), term("b",y),term("a",z)
        join = f"FROM {a} a JOIN {b} b ON a.rid=b.rid"
        sqls = (
            f"SELECT min(a.{z}),count(*) FROM {a} a WHERE {l}",
            f"SELECT DISTINCT a.{z} FROM {a} a WHERE {l} ORDER BY a.{z}",
            f"SELECT a.{z}, count(*) FROM {a} a WHERE {l} GROUP BY a.{z}",
            f"SELECT count(*) FROM {a} a WHERE {l} AND a.{z} IN (SELECT DISTINCT b.{w} FROM {b} b WHERE {r})",
            f"SELECT count(*) {join} WHERE {l} AND {h} AND {r}",
            f"SELECT b.{w}, count(*) {join} WHERE {l} AND {r} GROUP BY b.{w}",
            f"SELECT count(*) FROM {a} a WHERE {l} AND a.{z} NOT IN (SELECT DISTINCT b.{w} FROM {b} b WHERE {r})",
            f"SELECT count(*) FROM {a} a WHERE {h} OR {l}",
            f"SELECT count(DISTINCT a.{z}) FROM {a} a WHERE {l}",
            f"SELECT count(*) FROM {a} a WHERE {l} AND EXISTS (SELECT 1 FROM {b} b WHERE b.rid=a.rid AND {r})"
        )
        i = len(seen)%len(sqls)
        if sqls[i] not in seen:
            seen.add(sqls[i])
            yield FAMILIES[i],sqls[i]
            if len(seen)==count:
                return
    raise ValueError(name)


def check(db,q,choices):
    def read(s):
        cur = db.execute(s)
        return tuple(c[0] for c in cur.description),cur.fetchall()
    ref = read(q)
    for s in choices:
        if s!=q and difference(ref,read(s),has_outer_order(q)):
            raise ValueError((q,s))
    return len(ref[1])


def worker(job):
    name,meta,weights,*mode = job
    db,tables = database(name,meta)
    rng = random.Random("pairs/"+name)
    with closing(db):
        rows = []
        if weights is None:
            sizes = catalog(db)
            for family,q in mixed(db,tables,name,400):
                x,opts = extract(db,q,sizes)
                if not opts:
                    continue
                choices = {"keep":q,**{k:v.sql for k,v in opts.items()}}
                check(db,q,choices.values())
                order = list(choices)
                rng.shuffle(order)
                times = {k:[] for k in order}
                for seq in [order,order[::-1]]:
                    for k in seq:
                        start = clock()
                        out = db.execute(choices[k]).fetchall()
                        times[k].append(clock()-start)
                        del out
                rows.append((x,[median(times[k]) if k in times else None for k in ACTIONS]))
            print("train",name,len(rows),flush=True)
            return rows
        start = clock()
        policy = (LazyGeneral if mode else General)(db,weights)
        setup = clock()-start
        for i,(family,q) in enumerate(mixed(db,tables,name,1300 if mode else 300)):
            if mode and i<300:
                continue
            picked,action = policy.choose(q)
            n = check(db,q,[picked])
            times = [[],[]]
            decisions = []
            for _ in range(2):
                order = [0,1]
                rng.shuffle(order)
                for seq in [order,order[::-1]]:
                    for k in seq:
                        t = clock()
                        if k:
                            s,p = policy.choose(q)
                            decision = clock()-t
                        else:
                            s = q
                        out = db.execute(s).fetchall()
                        times[k].append(clock()-t)
                        assert len(out)==n
                        del out
                        if k:
                            assert (s,p)==(picked,action)
                            decisions.append(decision)
            rows.append([family,signature(q),action,*map(median,times),median(decisions)])
        print("test",name,len(rows),flush=True)
        return dict(setup=setup,rows=rows)


def run(payload):
    import numpy as np
    from .cost_fit import tree
    c = payload["catalog"]
    train,test = split(c,TRAIN),split(c,TEST)
    assert len(train)==20 and len(test)==15 and len({c[n]["sha"] for n in train+test})==35
    with ProcessPoolExecutor(2) as pool:
        rows = [row for part in pool.map(worker,[(n,c[n],None) for n in train]) for row in part]
        x = np.array([row[0] for row in rows],dtype=float)
        # Missing actions fall back to SQLite. Charge a margin for changing plans.
        cost = np.array([[v if v is not None else y[0] for v in y] for _,y in rows])
        cost[:,1:] *= 1.05
        loss = np.minimum(cost-cost.min(axis=1,keepdims=True),4e6)
        weights = dict(tree=tree(x,loss,7,32),train=train,examples=len(rows))
        (OUT/"weights.json").write_text(json.dumps(weights))
        print("locked",digest(weights),flush=True)
        result = dict(zip(test,pool.map(worker,[(n,c[n],weights) for n in test])))
        (OUT/"general.json").write_text(json.dumps(dict(weights=digest(weights),results=result)))
        print("completed",sum(len(d["rows"]) for d in result.values()),flush=True)
