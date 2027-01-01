"""Finish the common unchanged query that exceeded the extended execution cap."""
import hashlib
import time
from .bird_data import stream
from .join_filter import JoinFilter
from .evaluator import execute
from .spider_benchmark import OUT,elapsed,save


def run(weights,ids):
    for name,db,queries in stream(True):
        for q,idx in queries.items():
            if idx not in ids:
                continue
            model = JoinFilter(db,weights)
            assert all(model.select(q,arm)[0]==q for arm in ("rule","model"))
            print("Timing common KEEP",idx,flush=True)
            start = time.perf_counter_ns()
            _,rows = execute(db,q,seconds=480)
            ms = elapsed(start)
            print("Completed",idx,ms,flush=True)
            save(OUT/"common.json",{"id":idx,"hash":hashlib.sha256(q.encode()).hexdigest(),
                                    "rows":len(rows),"ms":ms})
            return
