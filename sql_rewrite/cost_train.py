"""Profile alternative physical plans on the development split only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from statistics import median
from time import perf_counter_ns
import json
import random

from .cost_data import DEV,TEST,OUT,database
from .cost_queries import queries,signature
from .cost_model import Access
from .evaluator import difference


def observed(db,q):
    cur = db.execute(q)
    return tuple(c[0] for c in cur.description),cur.fetchall()


def train_one(args,source=database,count=600,balanced=False):
    name,meta = args
    db,tables = source(name,meta)
    rows = []
    rng = random.Random("timing/"+name)
    with closing(db):
        access = Access(db,tables)
        for i,q in queries(db,tables,name,count,balanced=balanced):
            m,x = access.analyze(q)
            ref = observed(db,q)
            opts = [access.render(m,p) for p in range(5 if m["z"] else 4)]
            for sql in opts:
                assert not difference(ref,observed(db,sql),True)
            times = [[] for _ in opts]
            order = list(range(len(opts)))
            for _ in range(2):
                rng.shuffle(order)
                for p in order:
                    t = perf_counter_ns()
                    out = db.execute(opts[p]).fetchall()
                    times[p].append(perf_counter_ns()-t)
                    del out
            cost = [median(t) for t in times]
            if not m["z"]:
                cost.append(cost[2]*2)
            rows.append([name,signature(q),x,cost])
    print(name,len(rows),flush=True)
    return rows


def run(payload):
    catalog = payload["catalog"]
    assert not {k.split("/")[0] for k in DEV}&{k.split("/")[0] for k in TEST}
    todo = [(n,catalog[n]) for n in DEV if len(catalog[n]["cols"])>=4]
    assert len(todo)==20
    with ProcessPoolExecutor(2) as pool:
        rows = [r for part in pool.map(train_one,todo) for r in part]
    (OUT/"train.json").write_text(json.dumps(rows,separators=(",",":")))
