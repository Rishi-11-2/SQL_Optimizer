"""Database-grouped model selection. Same candidate costs for both decisions."""
from itertools import product
from time import perf_counter
import numpy as np
import json
from .cost_fit import tree
from .cost_model import predict
from .cost_eval import digest
from .open_data import OUT
from .layout import MENU


def tune(x,costs,widths,y):
    # Work units are fractions of a full table scan. Row count divides out,
    # apart from the logarithmic scaling for index creation.
    base=costs[:,0]
    n=x[:,0]
    cols=x[:,1]/8
    levels=np.array([int(v).bit_length() for v in x[:,2]])
    ids=np.arange(len(x))
    champion=np.inf
    trials=0
    for scale,log in product([0,.5,1,1.5],[0,1]):
        factor=cols**scale
        per=widths[:,1:]*(1+log*(levels-11)/11)[:,None]
        for index in [.5,1,2,4,6,8,12,16,24,32,48,64]:
            bill=costs[:,1:]+index*per*factor[:,None]
            p=bill.argmin(axis=1)+1
            joined=bill.min(axis=1)
            loss=y[ids,p]
            for k,bias in product([.025,.05,.1,.15,.2,.3,.5,.75,1,1.5,2,4],[0,.05,.1,.2,.3,.5,.8,1,1.5]):
                native=k*base+bias*n
                for build in [0,1,2,4,8,12,16,24,32,48,64,96]:
                    score=np.where(native<=joined+build*factor,y[:,0],loss).sum()
                    trials+=1
                    if score<champion:
                        champion=score
                        params=[k,build,index,scale,bias,log]
    return params,champion,trials


def forest(x,y,leaf):
    from sklearn.ensemble import ExtraTreesRegressor
    t=ExtraTreesRegressor(n_estimators=32,max_depth=8,min_samples_leaf=leaf,
                          max_features=.8,n_jobs=1,random_state=72)
    denom=x[:,0]*x[:,2]
    t.fit(x,y/denom[:,None])
    return t


def export(t,i=0):
    if t.children_left[i]<0:
        return {"regret":t.value[i,:,0].tolist()}
    return [int(t.feature[i]),float(t.threshold[i]),
            export(t,t.children_left[i]),export(t,t.children_right[i])]


def run(payload):
    rows=[r for k in sorted(payload) for r in payload[k]]
    x=np.array([r["x"] for r in rows],dtype=float)
    y=np.array([r["times"] for r in rows],dtype=float).mean(axis=2)
    c=np.array([r["costs"] for r in rows])
    w=np.array([r["widths"] for r in rows])
    labels=np.array([r["name"] for r in rows])
    names=sorted(set(labels))
    assert len(names)==20 and (y>0).all() and all(x[labels==k,0].sum()==2000 for k in names)
    assert y.shape[1]==len(MENU)
    regret=y-y.min(axis=1,keepdims=True)
    start=perf_counter()
    params,loss,trials=tune(x,c,w,regret)
    rule_time=perf_counter()-start
    start=perf_counter()
    scores={k:0. for k in [("tree",l) for l in [2,4,8,16]]+[("forest",l) for l in [1,3,7]]}
    for fold in range(5):
        v=np.isin(labels,names[fold::5])
        for k in scores:
            if k[0]=="tree":
                t=tree(x[~v],regret[~v],8,k[1])
                actions=[predict(t,a) for a in x[v]]
            else:
                model=forest(x[~v],regret[~v],k[1])
                actions=model.predict(x[v]).argmin(axis=1)
            scores[k]+=regret[np.flatnonzero(v),actions].sum()
    best=min(scores,key=scores.get)
    weights=dict(rule=params,train=names,method=list(best))
    if best[0]=="tree":
        weights["tree"]=tree(x,regret,8,best[1])
    else:
        weights["forest"]=[export(t.tree_) for t in forest(x,regret,best[1]).estimators_]
    model_time=perf_counter()-start
    oracle=y.min(axis=1).sum()
    info=dict(batches=len(y),queries=int(x[:,0].sum()),rule_fit_s=rule_time,model_fit_s=model_time,
              trials=trials,rule=params,rule_regret_ms=loss/1e6,best=list(best),
              headroom_pct=100*loss/(oracle+loss),oracle_s=oracle/1e9,
              cv_regret_ms={str(k):v/1e6 for k,v in scores.items()},weights=digest(weights))
    print(info,flush=True)
    (OUT/"weights.json").write_text(json.dumps(weights,separators=(",",":")))
    (OUT/"fit.json").write_text(json.dumps(info,indent=2))
