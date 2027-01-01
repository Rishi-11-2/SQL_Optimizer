"""Same 15 held-out UCI sources. Next disjoint 100k generated statements."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip,json,random,sqlite3
from statistics import median
from time import perf_counter_ns as clock

from .cost_eval import digest,validate
from .cost_queries import queries,signature
from .open_data import database,split,TRAIN,TEST,OUT
from .open_model import Specialists
from .projection import Projection,materialize

ARMS=("original_rules","cover_rules","cover_model")


def trial(db,arms,q,rng):
    options=[p.choose(q,a) for p,a in arms]
    assert all(v[1]>=0 for v in options)
    n=validate(db,q,[v[0] for v in options])
    times=[[] for _ in arms]
    decisions=[[] for _ in arms]
    order=list(range(len(arms)))
    for _ in range(2 if options[1]==options[2] else 5):
        rng.shuffle(order)
        for seq in [order,order[::-1]]:
            for i in seq:
                p,arm=arms[i]
                start=clock()
                s,act=p.choose(q,arm)
                decision=clock()-start
                out=db.execute(s).fetchall()
                times[i].append(clock()-start)
                decisions[i].append(decision)
                assert (s,act)==options[i] and len(out)==n
                del out
    return dict(hash=signature(q),n=n,actions=[v[1] for v in options],
                times=times,decisions=list(map(median,decisions)))


def worker(job):
    i,name,c,weights,original,seed=job
    count=6666+2*int(i<5)
    db,tables=database(name,c)
    rng=random.Random(seed+i)
    with closing(db), gzip.open(OUT/f"q{i:02}.jsonl.gz","wt",compresslevel=2) as fp:
        start=clock()
        db.execute("PRAGMA query_only=OFF")
        materialize(db,tables)
        db.execute("PRAGMA query_only=ON")
        build=clock()-start
        storage=db.execute("PRAGMA temp.page_count").fetchone()[0]*db.execute("PRAGMA temp.page_size").fetchone()[0]
        setup=[0]*3
        arms=[None]*3
        order=[0,1,2]
        rng.shuffle(order)
        for j in order:
            start=clock()
            p=Projection(db,tables,weights) if j else Specialists(db,tables,original)
            setup[j]=clock()-start
            arms[j]=(p,"model" if j==2 else "rule")
        batch=[(k,q) for k,q in queries(db,tables,name,2*count,balanced=True) if k>count]
        assert len(batch)==count
        rng.shuffle(batch)
        for k,q in batch:
            result=trial(db,arms,q,rng)
            result["id"]=k
            fp.write(json.dumps(result,separators=(",",":"))+"\n")
        print(i,name,count,build,storage,flush=True)
        return i,dict(n=count,name=name,sha=c["sha"],build=build,setup=setup,bytes=storage)


def run(payload,shard,seed):
    c,w,baseline=payload["catalog"],payload["weights"],payload["original"]
    names=split(c,TEST)
    assert len(names)==15 and set(split(c,TRAIN))==set(w["train"])==set(baseline["train"])
    assert len({c[n]["sha"] for n in names+w["train"]})==35
    jobs=[(i,n,c[n],w,baseline,seed) for i,n in enumerate(names) if i%3==shard]
    result=dict(seed=seed,shard=shard,weights=digest(w),original=digest(baseline),
                arms=ARMS,sqlite=sqlite3.sqlite_version,parts={})
    print(seed,shard,digest(w),flush=True)
    with ProcessPoolExecutor(2) as pool:
        for i,r in pool.map(worker,jobs):
            result["parts"][i]=r
            (OUT/"manifest.json").write_text(json.dumps(result,indent=2))
