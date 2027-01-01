"""Class-specific minimum-regret trees. Cross validation groups whole sources."""
from pathlib import Path
import json
import numpy as np
from .cost_fit import tree
from .cost_model import predict,rule
from .open_model import signals
from .cost_eval import digest


def tune(x,y,ordered):
    # Vectorize evaluation along the cost crossover. For each set of lookup
    # prices the best non-order plan is independent of sorting and early stop.
    a,b,j,d,ca,cb,la,lb,lz,n,k=x[:,:11].T
    best = float("inf")
    idx=np.arange(len(x))
    for probe in [.5,1,2,4,8,12,16,32]:
        for cover in [.5,1,2,3,4,6,8]:
            for locality in [0,.4,.8,1.]:
                costs=np.stack([a*(probe+1+cover*(1-ca)*(1-locality*la)),
                                b*(probe+1+cover*(1-cb)*(1-locality*lb)),
                                1+a*probe,1+b*probe])
                choice=costs.argmin(axis=0)
                base=costs[choice,idx]
                loss=y[idx,choice]
                order_cost=d*(1+cover*(1-locality*lz)+a*probe)
                for sort in ([0.,.5,1.,2.,4.,8.,16.,32.,64.] if ordered else [0.]):
                    for order in ([.4,.65,.85,1.,1.25,1.5,2.,3.,4.] if ordered else [1.]):
                        val=np.where(order_cost*order<base+j*sort,y[:,4],loss).sum() if ordered else loss.sum()
                        if val<best:
                            best=val
                            params=[probe,cover,locality,sort,order]
    return params


def fit(rows,ordered):
    selected = [r for r in rows if bool(r[2][10])==ordered]
    names = np.array([r[0] for r in selected])
    x = np.array([r[2] for r in selected],dtype=float)
    z = np.array([signals(list(v)) for v in x])
    raw = np.array([r[3] for r in selected])
    if not ordered:
        raw[:,4]=raw[:,2]
    y=np.minimum(raw-raw.min(axis=1,keepdims=True),4e6)
    assert len(y)==12000
    candidates=[(d,m) for d in (4,6,8,10,12) for m in (12,48)]
    scores={key:0. for key in candidates}
    baseline=0.
    for fold in range(4):
        v=np.isin(names,sorted(set(names))[fold::4])
        ids=np.flatnonzero(v)
        p=tune(x[~v],y[~v],ordered)
        baseline+=sum(y[i,rule(x[i],p)] for i in ids)
        for key in candidates:
            t=tree(z[~v],y[~v],*key)
            scores[key]+=sum(y[i,predict(t,z[i])] for i in ids)
        print(ordered,fold,min(scores.values())/1e6,baseline/1e6,flush=True)
    key=min(scores,key=scores.get)
    params=tune(x,y,ordered)
    return {"tree":tree(z,y,*key),"params":params},dict(best=key,rule_ms=baseline/1e6,
        cv_ms={str(k):v/1e6 for k,v in scores.items()},params=params)


def run(payload):
    files=list(Path("/kaggle/input").rglob("train.json"))
    assert len(files)==1
    rows=json.loads(files[0].read_text())
    w=dict(train=sorted({r[0] for r in rows}))
    out=Path("/kaggle/working")
    report={}
    for ordered in (False,True):
        name="topk" if ordered else "aggregate"
        w[name],report[name]=fit(rows,ordered)
    report["weights"]=digest(w)
    print(report,flush=True)
    (out/"weights.json").write_text(json.dumps(w))
    (out/"fit.json").write_text(json.dumps(report,indent=2))
