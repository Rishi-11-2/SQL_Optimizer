"""Train cost-sensitive trees and tune an independent formula on open development sources."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import product
import json
import random
from statistics import median
from time import perf_counter_ns as clock

from .cost_eval import digest,validate
from .cost_model import Access
from .cost_queries import queries
from .open_data import split,TRAIN,TEST,database,OUT
from .projection import materialize,render,vector


def worker(item):
    name,meta=item
    db,tables=database(name,meta)
    rng=random.Random("measure/"+name)
    with closing(db):
        db.execute("PRAGMA query_only=OFF")
        materialize(db,tables)
        db.execute("PRAGMA query_only=ON")
        a=Access(db,tables)
        results=[]
        for i,q in queries(db,tables,name,800,balanced=True):
            m,x=a.analyze(q)
            variants=[render(m,k) for k in range(3+int(bool(m["z"])))]
            validate(db,q,variants)
            order=list(range(len(variants)))
            times=[[] for _ in order]
            rng.shuffle(order)
            for seq in [order,order[::-1]]:
                for p in seq:
                    start=clock()
                    out=db.execute(variants[p]).fetchall()
                    times[p].append(clock()-start)
                    del out
            results.append([vector(x),list(map(median,times))])
        print(name,len(results),flush=True)
        return results


def fit(rows,ordered):
    from .cost_fit import tree
    import numpy as np
    chosen=[r for r in rows if bool(r[0][10])==ordered]
    x=np.array([r[0] for r in chosen],float)
    raw=np.array([r[1] for r in chosen])
    assert len(raw)==8000
    y=np.minimum(raw-raw.min(axis=1,keepdims=True),4e6)
    a,b,j,d=x[:,:4].T
    idx=np.arange(len(x))
    best=float("inf")
    for scan,bias in product([.35,.5,.65,.8,.9,1,1.1,1.5,2],[.65,.8,.9,1,1.1,1.25,1.5]):
        costs=np.stack([a,b*bias,np.full_like(a,scan)])
        base=costs.min(axis=0)
        act=costs.argmin(axis=0)
        losses=y[idx,act]
        for sort in ([0,.25,.5,1,2,4,8,16,32,64] if ordered else [0]):
            for order in ([.25,.5,.75,1,1.25,1.5,2,3,4,6] if ordered else [1]):
                v=np.where(d*order-j*sort<base,y[:,3],losses).sum() if ordered else losses.sum()
                if v<best:
                    best=v
                    params=[scan,sort,order,bias]
    return dict(tree=tree(x,y,8,32),params=params)


def run(payload):
    c=payload["catalog"]
    names=split(c,TRAIN)
    assert len(names)==20 and len({c[n]["sha"] for n in names+split(c,TEST)})==35
    with ProcessPoolExecutor(2) as pool:
        rows=[r for part in pool.map(worker,[(n,c[n]) for n in names]) for r in part]
    w=dict(train=names,aggregate=fit(rows,False),topk=fit(rows,True))
    print(digest(w),w["aggregate"]["params"],w["topk"]["params"],flush=True)
    (OUT/"weights.json").write_text(json.dumps(w))
    (OUT/"projection_train.json").write_text(json.dumps(rows))
