"""Re-run the two slow originals on Kaggle, independent of the new holdout."""
import hashlib
from statistics import median
import time

from .bird_data import stream
from .nested import NestedSelector,materializations
from .evaluator import execute,difference,has_outer_order
from .plan_model import plan
from .spider_benchmark import OUT,elapsed,save


def run(weights=None):
    results = {}
    for dbname,db,queries in stream(True):
        for sql,idx in queries.items():
            if idx not in (518,701):
                continue
            (kind,candidate), = materializations(sql)
            before,after = plan(db,sql),plan(db,candidate)
            print(idx,kind,before,after,flush=True)
            actual = execute(db,candidate,seconds=30)
            if weights is not None:
                times = {}
                for arm in ("rule","model"):
                    policy = NestedSelector(db,weights)
                    times[arm] = []
                    for _ in range(10):
                        start = time.perf_counter_ns()
                        q,action = policy.select(sql,arm)
                        out = execute(db,q,seconds=30)
                        times[arm].append(elapsed(start))
                        assert q==candidate and action==kind
                        assert difference(actual,out,has_outer_order(sql)) is None
                results[idx] = dict(hash=hashlib.sha256(sql.encode()).hexdigest(),
                                    action=kind,rows=len(actual[1]),times_ms=times)
                print(idx,kind,len(actual[1]),median(times["model"]),flush=True)
                save(OUT/"guard.json",results)
                continue
            t = time.perf_counter_ns()
            base = execute(db,sql,seconds=1200)
            base_ms = elapsed(t)
            assert difference(base,actual,has_outer_order(sql)) is None
            times = []
            for _ in range(10):
                start = time.perf_counter_ns()
                (_,q), = materializations(sql)
                execute(db,q,seconds=30)
                times.append(elapsed(start))
            results[idx] = {"db":dbname,"hash":hashlib.sha256(sql.encode()).hexdigest(),
                           "action":kind,"plans":[before,after],"rows":len(base[1]),"equivalent":True,
                           "original_ms":base_ms,"rewrite_ms":times,"speedup":base_ms/median(times)}
            print(idx,base_ms,median(times),flush=True)
            save(OUT/"regression.json",results)
