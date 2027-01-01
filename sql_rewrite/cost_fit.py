"""Fit rules and a tree using measured extra time relative to the best access path."""
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
from .cost_model import augment,estimates,predict,rule


def tune(x,y):
    a,b,j,d,ca,cb,la,lb,lz,n,k = x[:,:11].T
    best = float("inf")
    grid = product([.5,1.,2.,4.,8.,12.,16.,32.],[.5,1.,2.,3.,4.,6.,8.],[0,.4,.8,1.],
                   [0.,.5,1.,2.,4.,8.,16.],[.4,.65,.85,1.,1.25,1.5,2.])
    rows = np.arange(len(x))
    for params in grid:
        probe,cover,cluster,sort,order = params
        penalty = np.where(k>0,j*sort,0.)
        costs = np.stack([a*(probe+1+cover*(1-ca)*(1-cluster*la))+penalty,
                          b*(probe+1+cover*(1-cb)*(1-cluster*lb))+penalty,
                          1+a*probe+penalty,1+b*probe+penalty,
                          np.where(k>0,d*(1+cover*(1-cluster*lz)+a*probe)*order,np.inf)])
        loss = y[rows,np.argmin(costs,axis=0)].sum()
        if loss<best:
            winner,best = params,loss
    return winner


def tree(x,y,limit,minimum):
    # A split pays only for reducing measured regret in its two children.
    def recurse(ids,depth):
        n = len(ids)
        yy = y[ids]
        total = yy.sum(axis=0)
        best = total.min()
        cut = None
        if depth<limit and n>=minimum*2:
            xx = x[ids]
            for j,v in enumerate(xx.T):
                order = np.argsort(v)
                s = v[order]
                valid = np.flatnonzero(s[:-1]<s[1:])
                valid = valid[(valid>=minimum-1)&(valid<n-minimum)]
                if not len(valid):
                    continue
                left = yy[order].cumsum(axis=0)[valid]
                value = left.min(axis=1)+(total-left).min(axis=1)
                i = value.argmin()
                if value[i]<best-1.:
                    best = value[i]
                    q = valid[i]
                    cut = j,float((s[q]+s[q+1])/2),ids[order[:q+1]],ids[order[q+1:]]
        if cut is None:
            return int(total.argmin())
        j,c,l,r = cut
        return [j,c,recurse(l,depth+1),recurse(r,depth+1)]
    return recurse(np.arange(len(y)),0)


def fit(rows):
    name = np.array([r[0] for r in rows])
    x = np.array([r[2] for r in rows],dtype=float)
    cost = np.array([r[3] for r in rows])
    cost[x[:,10]==0,4] = cost[x[:,10]==0,2]
    y = cost-cost.min(axis=1,keepdims=True)
    # Same objective for both policies. Bound occasional preemption outliers.
    y = np.minimum(y,4_000_000)
    names = sorted(set(name))
    assert len(rows)==12000 and len(names)==20
    params = tune(x,y)
    print("rule",params,flush=True)
    # Refit rule parameters in each fold as well as the policy.
    candidates = [(d,m) for d in (4,6,8,10,12) for m in (10,40)]
    scores = {key:0. for key in candidates}
    control = 0.
    for i in range(4):
        valid = np.isin(name,names[i::4])
        p = tune(x[~valid],y[~valid])
        z = np.array([augment(list(v),estimates(v,p)) for v in x])
        ids = np.flatnonzero(valid)
        control += sum(y[k,rule(x[k],p)] for k in ids)
        for key in candidates:
            t = tree(z[~valid],y[~valid],*key)
            scores[key]+=sum(y[k,predict(t,z[k])] for k in ids)
        print(i,control/1e9,min(scores.values())/1e9,flush=True)
    key = min(scores,key=scores.get)
    z = np.array([augment(list(v),estimates(v,params)) for v in x])
    t = tree(z,y,*key)
    weights = dict(params=params,tree=t,train=names)
    digest = hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    report = dict(rows=len(rows),params=params,grid=10976,cv_regret_ms={str(k):v/1e6 for k,v in scores.items()},
                  rule_regret_ms=control/1e6,best=key,weights=digest)
    print(report,flush=True)
    path = Path("/kaggle/working")
    (path/"weights.json").write_text(json.dumps(weights))
    (path/"fit.json").write_text(json.dumps(report,indent=2))


def run(payload):
    paths = list(Path("/kaggle/input").rglob("train.json"))
    assert len(paths)==1,paths
    fit(json.loads(paths[0].read_text()))
