"""Database-grouped cross fitting for CPU-only SQLite plan selection."""
import json
import math
from itertools import product
from pathlib import Path
import random

from .join_filter import JoinFilter,Option
from .transfer_data import NEW, REV

OUT = Path("/kaggle/working")
LEGACY = [0,.5,.5,1.]


def menu(r):
    return [Option(t["kind"],i,t["x"]) for i,t in enumerate(r["choices"])]


def loss(r,choice):
    if choice is None:
        return 0.
    c = r["choices"][choice.query]
    # Clip outliers while retaining the scale of absolute savings in ms.
    return max(-150.,min(150.,c["b"]-c["a"]))


def tune_rules(rows):
    pairs = [(r,menu(r)) for r in rows]
    grid = product((0,512,2048,8192,32768,131072),(.0625,.125,.25,.5,1.,2.,4.),
                   (.01,.05,.1,.25,.5,.75),(1.,2.,5.,10.))
    def cost(params):
        return sum(loss(r,JoinFilter.rule(opts,params)) for r,opts in pairs)
    best = min(grid,key=cost)
    return best,cost(best),cost(LEGACY)


def fit(rows,depth):
    from sklearn.ensemble import ExtraTreesRegressor
    x,y,w = [],[],[]
    for r in rows:
        for c in r["choices"]:
            a,b = c["a"],c["b"]
            x.append(c["x"])
            # Predict log speedup, penalizing changes too small to cover
            # decision cost. Put more weight on costly queries.
            y.append(max(-3.,min(3.,math.log(a/(b+min(.5,r["decision_ms"]))))))
            w.append(min(12.,max(.15,math.sqrt(max(a,b)))))
    return ExtraTreesRegressor(n_estimators=32,max_depth=depth,min_samples_leaf=4,
                               n_jobs=1,random_state=775).fit(x,y,sample_weight=w)


def export(t,i=0):
    if t.children_left[i]<0:
        return {"leaf":float(t.value[i,0,0])}
    return {"key":int(t.feature[i]),"cut":float(t.threshold[i]),
            "left":export(t,t.children_left[i]),"right":export(t,t.children_right[i])}


def run(data):
    assert data["revision"]==REV and not set(NEW).intersection(data["stats"])
    rows = data["rows"]
    names = sorted(data["stats"])
    random.Random(412).shuffle(names)
    assert all(r["db"] in names for r in rows)
    rule,rule_ms,old_ms = tune_rules(rows)
    print("rule",rule,rule_ms,old_ms,flush=True)
    cv = {}
    for depth in (4,7,10):
        for i in range(5):
            val = set(names[i::5])
            train = [r for r in rows if r["db"] not in val]
            test = [r for r in rows if r["db"] in val]
            if not test:
                continue
            model = fit(train,depth)
            pred = iter(model.predict([c["x"] for r in test for c in r["choices"]]))
            for r in test:
                score,option = max(((float(next(pred)),o) for o in menu(r)),key=lambda z:z[0])
                for t in (0.,.025,.06,.12,.22):
                    cv[depth,t] = cv.get((depth,t),0.)+(loss(r,option) if score>t else 0.)
    depth,t = min(cv,key=cv.get)
    model = fit(rows,depth)
    weights = dict(rule=list(rule),legacy=LEGACY,train=sorted(names),depth=depth,threshold=t,
                   trees=[export(est.tree_) for est in model.estimators_],revision=REV)
    policy = JoinFilter(None,weights)
    x = [c["x"] for r in rows for c in r["choices"]]
    for features,p in zip(x,model.predict(x)):
        for e in (-1e-7,1e-7):
            weights["threshold"] = float(p)+e
            assert bool(policy.model([Option("check","",features)]))==(e<0)
    weights["threshold"] = t
    print("frozen",len(rows),len(x),depth,t,cv,flush=True)
    (OUT/"model.json").write_text(json.dumps(weights,separators=(",",":")))
    (OUT/"fit.json").write_text(json.dumps(dict(cv={str(k):v for k,v in cv.items()},
                n=len(rows),pairs=len(x),rule=rule,depth=depth,threshold=t,
                rule_ms=rule_ms,legacy_ms=old_ms,importance=list(map(float,model.feature_importances_))),indent=2))
