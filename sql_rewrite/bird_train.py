"""Fit an interpretable join selector and calibrate a competing rule on training only."""
from collections import Counter
from itertools import product
import json
import math
import sqlite3
from statistics import median
import time

from .bird_data import TRAIN, stream, SHA
from .evaluator import execute, difference, has_outer_order
from .join_filter import JoinFilter, Option
from .spider_benchmark import OUT, elapsed, save, measured


def collect():
    rows = []
    stats = {}
    for name,db,queries in stream():
        policy = JoinFilter(db)
        counts = Counter(queries=len(queries))
        for sql,idx in queries.items():
            start = time.perf_counter_ns()
            options = policy.options(sql)
            overhead = elapsed(start)
            if not options:
                continue
            counts["eligible"] += 1
            try:
                baseline = execute(db,sql,seconds=5)
            except (ValueError,sqlite3.Error,OverflowError):
                counts["base_errors"]+=1
                continue
            raw = []
            for opt in options:
                try:
                    out = execute(db,opt.query,seconds=5)
                    if difference(baseline,out,has_outer_order(sql)):
                        counts["mismatches"]+=1
                        continue
                    a,b = [],[]
                    for repeat in range(3):
                        for q,values in ([(sql,a),(opt.query,b)] if repeat%2==0 else [(opt.query,b),(sql,a)]):
                            values.append(measured(db,q,seconds=5))
                except (ValueError,sqlite3.Error,OverflowError):
                    counts["errors"] += 1
                    continue
                raw.append({"kind":opt.kind,"x":opt.features,"a":median(a),"b":median(b)})
                counts[opt.kind]+=1
            if raw:
                rows.append({"db":name,"id":idx,"choices":raw,"decision_ms":overhead})
        stats[name] = dict(counts)
        print(name,stats[name],flush=True)
        save(OUT/"pairs.json",{"stats":stats,"rows":rows})
    return rows


def menu(row):
    return [Option(c["kind"],i,c["x"]) for i,c in enumerate(row["choices"])]


def relative_cost(row,choice):
    if choice is None:
        return 0.
    p = row["choices"][choice.query]
    # A single exceptionally slow query should not determine every threshold.
    return math.log((p["b"]+row["decision_ms"])/(p["a"]+row["decision_ms"])) * min(10,math.sqrt(p["a"]))


def calibrate(rows):
    pairs = [(r,menu(r)) for r in rows]
    grid = product((0,256,2048,8192,32768),(.125,.5,1.,4.),(.01,.1,.25,.5), (1.,2.,5.))
    return min(grid,key=lambda p:sum(relative_cost(r,JoinFilter.rule(opts,p)) for r,opts in pairs))


def fit(rows,depth):
    from sklearn.ensemble import ExtraTreesRegressor
    x,y,w = [],[],[]
    for r in rows:
        for c in r["choices"]:
            x.append(c["x"])
            a,b = c["a"],c["b"]
            y.append(max(-2.5,min(2.5,math.log(a/(b+r["decision_ms"])))))
            w.append(max(.25,min(6,math.sqrt(a))))
    model = ExtraTreesRegressor(n_estimators=32,max_depth=depth,min_samples_leaf=2,
                                random_state=251,n_jobs=1).fit(x,y,sample_weight=w)
    def export(tree,i=0):
        if tree.children_left[i]<0:
            return {"leaf":float(tree.value[i,0,0])}
        return {"key":int(tree.feature[i]),"cut":float(tree.threshold[i]),
                "left":export(tree,tree.children_left[i]),"right":export(tree,tree.children_right[i])}
    params = {"threshold":0.,"trees":[export(est.tree_) for est in model.estimators_]}
    test = JoinFilter(None,params)
    for features,score in zip(x,model.predict(x)):
        for tiny in (-1e-7,1e-7):
            params["threshold"] = float(score)+tiny
            assert bool(test.model([Option("check","",features)]))==(tiny<0)
    return params


def train(rows):
    assert {r["db"] for r in rows}==TRAIN
    costs = Counter()
    for name in sorted(TRAIN):
        train = [r for r in rows if r["db"]!=name]
        valid = [(r,menu(r)) for r in rows if r["db"]==name]
        for depth in (3,6):
            spec = fit(train,depth)
            policy = JoinFilter(None,spec)
            for threshold in (0.,.05,.15,.25):
                spec["threshold"] = threshold
                costs[depth,threshold] += sum(relative_cost(r,policy.model(opts)) for r,opts in valid)
    depth,threshold = min(costs,key=costs.get)
    weights = fit(rows,depth)
    weights.update(threshold=threshold,depth=depth,rule=calibrate(rows),train=sorted(TRAIN),sha=SHA)
    print("calibrated",weights["rule"],"depth",depth,"threshold",threshold,"cv",dict(costs),flush=True)
    return weights


def run():
    rows = collect()
    weights = train(rows)
    save(OUT/"join_tree.json",weights)
