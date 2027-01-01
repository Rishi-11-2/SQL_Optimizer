"""Separate diagnostic. Measure only execution differences on model shortcut batches."""
from contextlib import closing
import gzip,json,random
from time import perf_counter_ns as clock,sleep
from .blind_eval import SEEDS,panel,digest,FROZEN,Dispatcher,parameters,workloads,fetch,check,signature,OUT,database
from .open_model import Specialists


def changed(db,tables,payload,groups,seed):
    router=Dispatcher(db,tables,parameters(payload,"model"),"model")
    rng=random.Random(seed)
    for queries in groups:
        if not router.fast(len(queries)):
            continue
        for q in queries:
            plans=[Specialists.choose(router.access,q,p) for p in ("rule","model")]
            if plans[0][1]==plans[1][1]:
                continue
            expected=[fetch(db,q)]
            timings=[[],[]]
            for _ in range(2):
                first=rng.randrange(2)
                for i in (first,1-first):
                    t=clock()
                    output=fetch(db,plans[i][0])
                    timings[i].append(clock()-t)
                    check(expected,[output])
            yield [signature(q),"ordered" if " ORDER BY " in q else "aggregate",
                   plans[0][1],plans[1][1],*timings]


def run(payload):
    from requests.exceptions import RequestException
    c=payload["catalog"]
    assert digest([payload[k] for k in ("weights","base","cover")])==FROZEN
    with gzip.open(OUT/"changed.jsonl.gz","wt") as f:
        for seed in SEEDS:
            for i,name in enumerate(panel(c,seed)):
                for attempt in range(5):
                    try:
                        db,tables=database(name,c[name])
                        break
                    except RequestException:
                        if attempt==4:
                            raise
                        sleep(2**attempt)
                with closing(db):
                    groups=workloads(db,tables,name,6666+2*int(i<5),0)
                    n=0
                    for row in changed(db,tables,payload,groups,seed+i):
                        print(json.dumps([name,*row]),file=f)
                        n+=1
                    print(name,n,flush=True)
