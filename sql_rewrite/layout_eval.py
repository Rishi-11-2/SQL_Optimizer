"""End-to-end batch timer. Every repetition actually builds and tears down its choice."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip,json,random,sqlite3
from time import perf_counter_ns as clock

from .cost_eval import digest
from .layout import Advisor
from .layout_work import check,fetch,execute,workloads,signature
from .open_data import OUT,TRAIN,TEST,split,database

FROZEN="e7244a8ef7e3728ec4e506dbacf55b06ef64232c7d99df3fd72490ba7876ce8c"
ARMS=("rule","model")


def trial(db,advisor,weights,arm,sql):
    t=clock()
    batch=advisor.summarize(sql)
    parsed=clock()
    pick=advisor.decide(batch,weights,arm)
    d=batch.choices[pick]
    selected=clock()
    out,parts=execute(db,advisor,batch,d)
    del batch
    elapsed=clock()-t
    return out,[elapsed,parsed-t,selected-parsed,*parts],(pick,d.join,d.indexes)


def measure(db,tables,payload,groups,seed):
    rng=random.Random(seed)
    advisors,weights,setup={},{},{}
    w=payload["weights"]
    order=list(ARMS)
    rng.shuffle(order)
    for arm in order:
        policies={k:payload[k] for k in ("base","cover")}
        policies["weights"]={"rule":w["rule"]} if arm=="rule" else {"forest":w["forest"]}
        raw=json.dumps(policies,separators=(",",":"))
        t=clock()
        obj=json.loads(raw)
        weights[arm]=obj.pop("weights")
        advisors[arm]=Advisor(db,tables,obj)
        setup[arm]=clock()-t
    results=[]
    for queries in groups:
        references=[fetch(db,q) for q in queries]
        record=dict(hashes=[signature(q) for q in queries],ordered=sum(" ORDER BY " in q for q in queries),
                    counts=[len(r[1]) for r in references],choices={},timings={arm:[] for arm in ARMS})
        for _ in range(2):
            rng.shuffle(order)
            for seq in [order,order[::-1]]:
                for arm in seq:
                    rows,timing,choice=trial(db,advisors[arm],weights[arm],arm,queries)
                    assert record["choices"].setdefault(arm,choice)==choice
                    check(references,rows)
                    del rows
                    record["timings"][arm].append(timing)
        results.append(record)
    return dict(setup=setup,batches=results)


def worker(job):
    i,name,payload,seed=job
    meta=payload["catalog"][name]
    db,tables=database(name,meta)
    count=6666+2*int(i<5)
    with closing(db):
        # Only the isolated fixture permits temporary DDL. No source writes.
        db.execute("PRAGMA query_only=OFF")
        groups=workloads(db,tables,name,count,2*count)
        assert sum(map(len,groups))==count
        log=measure(db,tables,payload,groups,seed+i)
        assert not db.execute("SELECT name FROM temp.sqlite_schema WHERE name='opt_join'").fetchall()
    with gzip.open(OUT/f"db{i:02d}.json.gz","wt") as f:
        json.dump(log,f,separators=(",",":"))
    print(i,name,len(groups),count,flush=True)
    return i,dict(name=name,sha=meta["sha"],queries=count,groups=len(groups),tables=tables)


def run(payload,shard,seed):
    c,w=payload["catalog"],payload["weights"]
    names=split(c,TEST)
    assert digest(w)==FROZEN
    assert len(names)==15 and set(split(c,TRAIN))==set(w["train"])
    assert len({c[n]["sha"] for n in names+w["train"]})==35
    assert not set(names)&set(w["train"])
    result=dict(seed=seed,shard=shard,weights=FROZEN,sqlite=sqlite3.sqlite_version,parts={})
    jobs=[(i,n,payload,seed) for i,n in enumerate(names) if i%3==shard]
    with ProcessPoolExecutor(2) as pool:
        for i,info in pool.map(worker,jobs):
            result["parts"][i]=info
    (OUT/"manifest.json").write_text(json.dumps(result))
