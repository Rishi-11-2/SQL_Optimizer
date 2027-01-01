"""Learn whether a batch warrants physical design search using only cheap inputs."""
from time import perf_counter
import json
import numpy as np
from .cost_fit import tree
from .cost_model import predict
from .cost_eval import digest
from .open_data import OUT


def features(n,w,r):
    return [n,w,r,n/w,n/(w*w),n*r/w,n/r,w/r]


def run(payload):
    rows=[r for j in range(4) for r in payload["t"+str(j)]]
    names=np.array([r["name"] for r in rows])
    x=np.array([features(*r["x"][:3]) for r in rows],float)
    assert len(set(names))==20 and x[:,0].sum()==40000
    prices=payload["params"]
    k,build,index,power,bias,log=prices
    def full(r):
        n,w,db=r["x"][:3]
        price=index*(1+log*(int(db).bit_length()-11)/11)
        scores=[k*r["costs"][0]+n*bias]+[
            v+(build+price*i)*(w/8)**power for v,i in zip(r["costs"][1:],r["widths"][1:])]
        return int(np.argmin(scores))
    raw=np.mean([r["times"] for r in rows],axis=2)
    # Charge the full path a planning proxy per query. Actual evaluation times
    # all paths directly. The shortcut still pays for query-specific decisions.
    y=np.column_stack([raw[:,0],raw[np.arange(len(x)),[full(r) for r in rows]]+12000*x[:,0]])
    loss=y-y.min(axis=1,keepdims=True)
    start=perf_counter()
    best=float("inf")
    for power in [0,.25,.5,.75,1,1.25,1.5,1.75,2]:
        for scale in [-1,-.5,-.25,0,.25,.5,1]:
            v=x[:,0]/((x[:,1]/8)**power*(x[:,2]/3000)**scale)
            for cutoff in [0,*sorted(set(v))]:
                score=np.where(v<=cutoff,loss[:,0],loss[:,1]).sum()
                if score<best:
                    params=[power,scale,float(cutoff)]
                    best=score
    rule_s=perf_counter()-start
    start=perf_counter()
    cv={(d,m):0. for d in [1,2,3,4,6] for m in [3,8,16]}
    for fold in range(5):
        val=np.isin(names,sorted(set(names))[fold::5])
        for key in cv:
            t=tree(x[~val],loss[~val],*key)
            cv[key]+=sum(loss[i,predict(t,x[i])] for i in np.flatnonzero(val))
    key=min(cv,key=cv.get)
    w=dict(train=sorted(set(names)),tree=tree(x,loss,*key),rule=params,prices=prices)
    info=dict(method=key,cv_ms={str(k):s/1e6 for k,s in cv.items()},rule_s=rule_s,
              model_s=perf_counter()-start,weights=digest(w))
    print(info,flush=True)
    (OUT/"weights.json").write_text(json.dumps(w))
    (OUT/"fit.json").write_text(json.dumps(info,indent=2))
