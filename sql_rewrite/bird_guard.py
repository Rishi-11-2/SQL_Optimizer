"""Post-hoc replay of both guarded policies. Measure decisions again on Kaggle.

The guard may only replace a previous decision with KEEP. Check this invariant
before reusing any SQL measurements from the first run or the exception audit.
"""
import hashlib
import json
import random
import time
from .bird_data import stream
from .bird_test import ARMS,decision
from .join_filter import JoinFilter
from .spider_benchmark import elapsed,save,OUT


def run(weights):
    output = {}
    rng = random.Random(667)
    for name,db,queries in stream(True):
        planners = {k:JoinFilter(db,weights) for k in ARMS}
        for sql,idx in queries.items():
            row = {"hash":hashlib.sha256(sql.encode()).hexdigest(),"db":name}
            output[idx] = row
            order = list(ARMS)
            rng.shuffle(order)
            for i in range(10):
                for k in (order if i%2 else reversed(order)):
                    start = time.perf_counter_ns()
                    query,action,_ = planners[k].select(sql,k)
                    ms = elapsed(start)
                    row.setdefault(k+"_ms",[]).append(ms)
                    assert row.setdefault(k,action)==action
                    if i==9:
                        old,old_action,_,_ = decision(planners[k],k,sql)
                        row[k+"_previous"] = old_action
                        assert query==old or query==sql
                        assert (query==sql)==(action=="keep" or action.endswith("_guard"))
        print(name,len(output),flush=True)
    save(OUT/"guarded.json",output)
