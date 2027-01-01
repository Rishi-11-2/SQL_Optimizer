"""Measure every distinct candidate on development batches only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import random,json
from .layout import Advisor
from .layout_work import workloads,execute,check,fetch
from .open_data import database,split,TRAIN,TEST,OUT


def worker(job):
    name,meta,base,cover=job
    db,tables=database(name,meta)
    rng=random.Random("development/"+name)
    rows=[]
    with closing(db):
        db.execute("PRAGMA query_only=OFF")
        advisor=Advisor(db,tables,dict(base=base,cover=cover))
        for sql in workloads(db,tables,name,2000,1200):
            batch=advisor.summarize(sql)
            ref=[fetch(db,q) for q in sql]
            options=list(dict.fromkeys(batch.choices))
            rng.shuffle(options)
            timings={d:[] for d in options}
            for seq in (options,options[::-1]):
                for d in seq:
                    result,parts=execute(db,advisor,batch,d)
                    check(ref,result)
                    timings[d].append(sum(parts))
                    del result
            rows.append(dict(name=name,x=batch.features,costs=batch.costs,
                             widths=[len(d.indexes) for d in batch.choices],
                             times=[timings[d] for d in batch.choices]))
    print(name,len(rows),sum(r["x"][0] for r in rows),flush=True)
    return rows


def run(payload,shard):
    c=payload["catalog"]
    names=split(c,TRAIN)
    assert len(names)==20 and set(names)==set(payload["base"]["train"])==set(payload["cover"]["train"])
    assert len(set(c[n]["sha"] for n in names+split(c,TEST)))==35
    jobs=[(n,c[n],payload["base"],payload["cover"]) for n in names[shard::4]]
    with ProcessPoolExecutor(2) as pool:
        data=[r for part in pool.map(worker,jobs) for r in part]
    assert sum(r["x"][0] for r in data)==10000
    (OUT/f"train{shard}.json").write_text(json.dumps(data,separators=(",",":")))
