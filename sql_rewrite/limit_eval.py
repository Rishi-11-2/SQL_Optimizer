"""Paired ordered-only trial over a second query block, using the original indexes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from statistics import median
from time import perf_counter_ns as clock,sleep
import gzip,json,random,sqlite3
from .cost_model import Access
from .open_model import ordered
from .limit_gate import choose
from .layout_work import fetch,check,queries,signature
from .open_data import OUT,database
from .blind_eval import panel,SEEDS,digest,CATALOG


class LimitAccess(Access):
    def plan(self,sql):
        m,x=self.analyze(sql,defer_rank=True)
        params=self.weights["params"]
        if "w" in self.weights:
            p=choose(x,params,self.weights["w"],self.m)
        else:
            p=ordered(x,5,params,self.m)
        return self.render(m,p),p


def measure(db,policies,q,rng):
    ref=[fetch(db,q)]
    stats=[[],[]]
    pick=[None,None]
    for _ in range(2):
        first=rng.randrange(2)
        for a in (first,1-first,1-first,first):
            t=clock()
            sql,p=policies[a].plan(q)
            selected=clock()
            output=fetch(db,sql)
            elapsed=clock()-t
            check(ref,[output])
            del output
            assert pick[a] in (None,p)
            pick[a]=p
            stats[a].append((elapsed,selected-t))
    return [signature(q),pick,*[[median(x) for x in zip(*v)] for v in stats]]


def worker(job):
    from requests.exceptions import RequestException
    idx,name,meta,w=job
    for attempt in range(5):
        try:
            db,tables=database(name,meta)
            break
        except RequestException:
            if attempt==4:
                raise
            sleep(2**attempt)
    count=3333+int(idx<10)
    skip=6666+2*int(idx%15<5)
    rng=random.Random(43151+idx)
    with closing(db),gzip.open(OUT/f"limit{idx:02}.jsonl.gz","wt") as sink:
        setup=[0,0]
        policies=[None,None]
        for arm in rng.sample([0,1],2):
            spec=dict(params=w["params"])
            if arm:
                spec["w"]=w["weights"]
            raw=json.dumps(spec)
            t=clock()
            policies[arm]=LimitAccess(db,tables,json.loads(raw))
            setup[arm]=clock()-t
        batch=[q for i,q in queries(db,tables,name,skip+2*count,balanced=True)
               if i>skip and " ORDER BY " in q]
        assert len(batch)==count
        rng.shuffle(batch)
        for q in batch:
            print(json.dumps(measure(db,policies,q,rng)),file=sink)
    print(idx,name,count,flush=True)
    return idx,dict(name=name,sha=meta["sha"],setup=setup,count=count)


def run(payload,shard):
    c,w=payload["catalog"],payload["w"]
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    assert not set(names)&set(w["train"])
    jobs=[(i,n,c[n],w) for i,n in enumerate(names) if i%3==shard]
    m=dict(weights=digest(w),shard=shard,sqlite=sqlite3.sqlite_version,catalog=CATALOG,parts={})
    with ProcessPoolExecutor(2) as pool:
        for i,v in pool.map(worker,jobs):
            m["parts"][i]=v
    (OUT/"manifest.json").write_text(json.dumps(m))
