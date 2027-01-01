"""End-to-end batch timer. Every repetition actually builds and tears down its choice."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip,json,random,sqlite3
from time import perf_counter_ns as clock

from .cost_eval import digest
from .dispatch import Dispatcher, ARMS, parameters
from .layout_work import check,fetch,workloads,signature
from .open_data import OUT,TRAIN,TEST,split,database

FROZEN="d4b64151fb2aaf234e519d5cfcd10f7ee6294d025dc952b8459ce86a4910d5df"


def measure(db,tables,payload,groups,seed):
    rng=random.Random(seed)
    advisors,setup={},{}
    order=list(ARMS)
    rng.shuffle(order)
    for arm in order:
        policies=parameters(payload,arm)
        raw=json.dumps(policies,separators=(",",":"))
        t=clock()
        obj=json.loads(raw)
        advisors[arm]=Dispatcher(db,tables,obj,arm)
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
                    rows,timing,choice=advisors[arm].trial(db,queries)
                    assert record["choices"].setdefault(arm,choice)==choice
                    check(references,rows)
                    assert not db.execute("SELECT 1 FROM temp.sqlite_schema").fetchone()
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
        groups=workloads(db,tables,name,count,3*count)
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
    assert digest([w,payload["base"],payload["cover"]])==FROZEN
    assert len(names)==15 and set(split(c,TRAIN))==set(w["train"])
    assert len({c[n]["sha"] for n in names+w["train"]})==35
    assert not set(names)&set(w["train"])
    for k in ("base","cover"):
        assert set(payload[k]["train"])==set(w["train"])
    result=dict(seed=seed,shard=shard,weights=FROZEN,sqlite=sqlite3.sqlite_version,parts={})
    jobs=[(i,n,payload,seed) for i,n in enumerate(names) if i%3==shard]
    with ProcessPoolExecutor(2) as pool:
        for i,info in pool.map(worker,jobs):
            result["parts"][i]=info
    (OUT/"manifest.json").write_text(json.dumps(result))
