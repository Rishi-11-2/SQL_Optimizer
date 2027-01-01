"""Fit the crossover between filtering first and taking rows in index order."""
import json
from pathlib import Path
import numpy as np
from .cost_fit import tree
from .cost_model import predict,rule
from .cost_eval import digest
from .open_fit import tune
from .open_model import crossover


def run(payload):
    w=payload["weights"]
    rows=[r for r in json.loads(next(Path("/kaggle/input").rglob("train.json")).read_text()) if r[2][10]]
    names=np.array([r[0] for r in rows])
    x=np.array([r[2] for r in rows],dtype=float)
    raw=np.array([r[3] for r in rows])
    y=np.minimum(raw-raw.min(axis=1,keepdims=True),4e6)
    keys=[(depth,leaf) for depth in (4,6,8,10) for leaf in (8,32,80)]
    scores={key:0. for key in keys}
    control=0.
    for fold in range(4):
        v=np.isin(names,sorted(set(names))[fold::4])
        p=tune(x[~v],y[~v],True)
        z=np.array([crossover(*r[:4],r[5],*r[6:11],p) for r in x])
        ids=np.flatnonzero(v)
        control+=sum(y[i,rule(x[i],p)] for i in ids)
        for key in keys:
            t=tree(z[~v],y[~v],*key)
            scores[key]+=sum(y[i,predict(t,z[i])] for i in ids)
        print(fold,control/1e6,min(scores.values())/1e6,flush=True)
    key=min(keys,key=scores.get)
    p=w["topk"]["params"]
    z=np.array([crossover(*r[:4],r[5],*r[6:11],p) for r in x])
    w["topk"]["tree"]=tree(z,y,*key)
    report=dict(best=key,cv_ms={str(k):v/1e6 for k,v in scores.items()},rule_ms=control/1e6,weights=digest(w))
    print(report,flush=True)
    out=Path("/kaggle/working")
    (out/"weights.json").write_text(json.dumps(w))
    (out/"fit.json").write_text(json.dumps(report,indent=2))
