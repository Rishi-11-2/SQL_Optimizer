"""Two paired runs over disjoint UCI test sources."""
from concurrent.futures import ProcessPoolExecutor
import sqlite3,json
from .open_data import TEST,TRAIN,OUT,split,database
from .cost_eval import block,digest
from .open_model import Specialists


def worker(args):
    return block(args,database,Specialists,True)


def run(payload,shard,seed):
    c,w = payload["catalog"],payload["weights"]
    names = split(c,TEST)
    assert len(names)==15 and set(w["train"])==set(split(c,TRAIN))
    assert len({c[n]["sha"] for n in w["train"]+names})==35
    assert digest(w)==payload["fit"]["weights"]
    jobs = [(i,n,c[n],6666+2*int(i<5),w,seed) for i,n in enumerate(names) if i%3==shard]
    out = dict(weights=digest(w),shard=shard,seed=seed,sqlite=sqlite3.sqlite_version,parts={})
    print(shard,seed,digest(w),flush=True)
    with ProcessPoolExecutor(2) as pool:
        for i,stats in pool.map(worker,jobs):
            out["parts"][i]=stats
            (OUT/"manifest.json").write_text(json.dumps(out,indent=2))
