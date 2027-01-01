"""Learn when to terminate planning early and when to defer to the formula."""
from pathlib import Path
import json
import numpy as np
from .cost_fit import tree
from .cost_model import predict,rule
from .cost_eval import digest
from .open_fit import tune


def run(payload):
    w=payload["weights"]
    rows=[r for r in json.loads(next(Path("/kaggle/input").rglob("train.json")).read_text()) if r[2][10]]
    names=np.array([r[0] for r in rows])
    x=np.array([r[2][:11] for r in rows],dtype=float)
    raw=np.array([r[3] for r in rows])
    y=np.minimum(raw-raw.min(axis=1,keepdims=True),4e6)
    keys=[(depth,leaf) for depth in (3,5,7,9) for leaf in (10,40)]
    scores={key:0. for key in keys}
    control=0.
    features=np.column_stack([x,x[:,2]*x[:,9]/x[:,10],x[:,0]/x[:,1]])
    def objective(p):
        chosen=np.array([rule(v,p) for v in x])
        d=y[np.arange(len(x)),chosen]
        # 1.5 us to finish pricing plus an estimated 2 us if a full rank is needed.
        price=1500+2000*(features[:,11]>=1)
        return np.column_stack([y,d+price])
    for fold in range(4):
        v=np.isin(names,sorted(set(names))[fold::4])
        target=objective(tune(x[~v],y[~v],True))
        ids=np.flatnonzero(v)
        control+=target[v,5].sum()
        for key in keys:
            t=tree(features[~v],target[~v],*key)
            scores[key]+=sum(target[i,predict(t,features[i])] for i in ids)
        print(fold,control/1e6,min(scores.values())/1e6,flush=True)
    key=min(keys,key=scores.get)
    target=objective(w["topk"]["params"])
    w["topk"]["tree"]=tree(features,target,*key)
    w["topk"]["kind"]="early"
    report=dict(best=key,cv_ms={str(k):v/1e6 for k,v in scores.items()},rule_ms=control/1e6,weights=digest(w))
    print(report,flush=True)
    out=Path("/kaggle/working")
    (out/"weights.json").write_text(json.dumps(w))
    (out/"fit.json").write_text(json.dumps(report,indent=2))
