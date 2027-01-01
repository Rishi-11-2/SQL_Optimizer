"""Fit the router using only the existing 26 BIRD training databases."""
import hashlib
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import median
import time

from .transfer_data import corpus,signature,REV
from .transfer_fit import fit,export,menu
from .transfer import Transfer
from .two_stage import TwoStage,score,FEATURES,size_rule

OUT = Path("/kaggle/working")


def crossfit(pairs,names):
    # The ranker predicting a training query has never seen its database.
    names = sorted(names)
    random.Random(412).shuffle(names)
    lookup = {}
    for i in range(5):
        hold = set(names[i::5])
        est = fit([r for r in pairs if r["db"] not in hold],4)
        model = Transfer(None,dict(threshold=0.,trees=[export(t.tree_) for t in est.estimators_]))
        for name in hold:
            lookup[name] = model
    return lookup


def train_samples(w,data):
    labels = {r["hash"]:r for r in data["rows"]}
    names = w["train"]
    oof = crossfit(data["rows"],names)
    rows = []
    for name,db,queries in corpus(names):
        ranker = TwoStage(db,w)
        start = len(rows)
        for idx,q in queries:
            x = ranker.features(q)
            if x is None:
                continue
            r = labels.get(signature(q))
            if r:
                assert name==r["db"]
            row = dict(db=name,hash=signature(q),x=x)
            for arm in ("model","rule"):
                costs = []
                for _ in range(3):
                    t = time.perf_counter_ns()
                    ranker.choose(q,"always" if arm=="model" else "rule")
                    costs.append((time.perf_counter_ns()-t)/1e6)
                gain = 0.
                if r is not None:
                    opts = menu(r)
                    pick = oof[name].model(opts) if arm=="model" else ranker.rule(opts,w["rule"])
                    if pick:
                        choice = r["choices"][pick.query]
                        gain = choice["a"]-choice["b"]
                # Limit leverage of a single long scan. A query with no
                # verified improvement still incurs the full planning cost.
                row[arm] = max(-15.,min(15.,gain-median(costs)))
            rows.append(row)
        print(name,len(rows)-start,len(rows),flush=True)
    return rows


def tree(rows,depth):
    from sklearn.tree import DecisionTreeRegressor
    x = [r["x"] for r in rows]
    est = DecisionTreeRegressor(max_depth=depth,min_samples_leaf=35,random_state=804)
    est.fit(x,[r["model"] for r in rows])
    spec = export(est.tree_)
    for a,b in zip(x,est.predict(x)):
        assert abs(score(spec,a)-b)<1e-7
    return spec


def run(payload):
    w,data = payload["model"],payload["pairs"]
    assert w["revision"]==data["revision"]==REV and set(w["train"])==set(data["stats"])
    rows = train_samples(w,data)
    names = sorted(w["train"])
    random.Random(861).shuffle(names)
    values = {}
    for depth in [1,2,3,4]:
        value = 0.
        for i in range(5):
            valid = set(names[i::5])
            g = tree([r for r in rows if r["db"] not in valid],depth)
            value += sum(r["model"] for r in rows if r["db"] in valid and score(g,r["x"])>0)
        values[depth]=value
    depth = max(values,key=values.get)
    g = tree(rows,depth)
    sizes = [0,128,512,1024,2048,4096,8192,16384,32768,65536,131072,262144]
    def value(t):
        return sum(r["rule"] for r in rows if size_rule(r["x"],t))
    thresholds = [math.log1p(n) for n in sizes]
    cut = max(product(thresholds,repeat=2),key=value)
    w["gate"] = dict(features=FEATURES,tree=g,cutoffs=cut)
    report = dict(n=len(rows),depth=depth,cv=values,cutoff_rows=[sizes[thresholds.index(k)] for k in cut],
                  routed=sum(score(g,r["x"])>0 for r in rows),
                  rule_routed=sum(size_rule(r["x"],cut) for r in rows))
    report["weights"] = hashlib.sha256(json.dumps(w,sort_keys=True).encode()).hexdigest()
    (OUT/"model.json").write_text(json.dumps(w,separators=(",",":")))
    (OUT/"gate.json").write_text(json.dumps(report,indent=2))
    (OUT/"labels.json").write_text(json.dumps(rows))
    print(report,g,flush=True)
