"""Inspect plans and mismatch type for the shared exceptions, without writing row values."""
import json
from .bird_data import stream
from .join_filter import JoinFilter
from .plan_model import plan
from .evaluator import execute,difference,has_outer_order
from .spider_benchmark import OUT,save


def run(weights,ids):
    report = {}
    for name,db,queries in stream(True):
        for sql,qid in queries.items():
            if qid not in ids:
                continue
            p = JoinFilter(db,weights)
            opt = p.model(p.options(sql))
            r = {"db":name,"plan":plan(db,sql),"chosen":opt.kind if opt else "keep"}
            report[qid] = r
            print(qid,sql,r,flush=True)
            if opt:
                r["new_plan"] = plan(db,opt.query)
                print(qid,opt.query,r["new_plan"],flush=True)
            if qid==596 and opt:
                a = execute(db,sql,seconds=45)
                b = execute(db,opt.query,seconds=45)
                err = difference(a,b,has_outer_order(sql))
                r["error"] = err["kind"] if err else None
                r["types"] = [[type(x).__name__ for x in out[1][0]] if out[1] else [] for out in (a,b)]
                r["different_columns"] = [i for i,(x,y) in enumerate(zip(a[1][0],b[1][0])) if x!=y] if a[1] and b[1] else []
                print("difference",r,flush=True)
            save(OUT/"diagnostic.json",report)
