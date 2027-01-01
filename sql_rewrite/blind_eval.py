"""Disjoint UCI panels, four paired policies, balanced positions and predecessors."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip,json,random,sqlite3
from time import perf_counter_ns as clock
from .dispatch import Dispatcher,parameters
from .dispatch_eval import FROZEN,digest
from .layout_work import check,fetch,workloads,signature
from .open_data import OUT,TRAIN,TEST,database

CATALOG="5db61c95619b2acf247a5ab5dd762de607837c67c510e02b874066268c353168"
ARMS=("rule","gate","specialists","model")
SEEDS=(12203,45077)


def orders(rng):
    labels=list(ARMS)
    rng.shuffle(labels)
    design=[[labels[(i+j)%4] for j in (0,1,3,2)] for i in range(4)]
    rng.shuffle(design)
    return design


def measure(db,tables,payload,groups,seed):
    rng=random.Random(seed)
    advisors,setup={},{}
    for arm in rng.sample(ARMS,4):
        raw=json.dumps(parameters(payload,arm),separators=(",",":"))
        t=clock()
        advisors[arm]=Dispatcher(db,tables,json.loads(raw),arm)
        setup[arm]=clock()-t
    records=[]
    for queries in groups:
        refs=[fetch(db,q) for q in queries]
        row=dict(hashes=[signature(q) for q in queries],ordered=sum(" ORDER BY " in q for q in queries),
                 counts=[len(ref[1]) for ref in refs],choices={},timings={a:[] for a in ARMS},order=orders(rng))
        for order in row["order"]:
            for arm in order:
                results,timing,decision=advisors[arm].trial(db,queries)
                assert row["choices"].setdefault(arm,decision)==decision
                check(refs,results)
                del results
                assert not db.execute("SELECT 1 FROM temp.sqlite_schema").fetchone()
                row["timings"][arm].append(timing)
        records.append(row)
    return dict(setup=setup,batches=records)


def worker(job):
    i,name,payload,seed=job
    meta=payload["catalog"][name]
    db,tables=database(name,meta)
    count=6666+2*int(i<5)
    with closing(db):
        db.execute("PRAGMA query_only=OFF")
        groups=workloads(db,tables,name,count,0)
        assert sum(map(len,groups))==count
        log=measure(db,tables,payload,groups,seed+i)
    with gzip.open(OUT/f"db{i:02d}.json.gz","wt") as f:
        json.dump(log,f,separators=(",",":"))
    print(i,name,len(groups),count,flush=True)
    return i,dict(name=name,sha=meta["sha"],queries=count,groups=len(groups),tables=tables)


def panel(c,seed):
    assert digest(c)==CATALOG and len({x["sha"] for x in c.values()})==30
    assert not set(map(int,c))&set(TRAIN+TEST)
    return sorted(c,key=int)[15*SEEDS.index(seed):][:15]


def run(payload,shard,seed):
    c=payload["catalog"]
    names=panel(c,seed)
    assert digest([payload[k] for k in ("weights","base","cover")])==FROZEN
    for k in ("weights","base","cover"):
        assert not set(payload[k]["train"])&set(c)
    result=dict(seed=seed,shard=shard,weights=FROZEN,catalog=CATALOG,sqlite=sqlite3.sqlite_version,parts={})
    jobs=[(i,n,payload,seed) for i,n in enumerate(names) if i%3==shard]
    with ProcessPoolExecutor(2) as pool:
        for i,info in pool.map(worker,jobs):
            result["parts"][i]=info
    (OUT/"manifest.json").write_text(json.dumps(result))
