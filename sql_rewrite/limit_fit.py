"""Cross-validate a monotone gate for ordered access, using only development costs."""
import json
from pathlib import Path
from time import perf_counter
from .cost_model import estimates,rule
from .limit_gate import boundary
from .open_data import OUT


def fit(x,times,params):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    p=np.array([min(range(4),key=estimates(v,params).__getitem__) for v in x])
    a,b,j,d,_,cb,la,lb,lz,n,k=x.T
    base=np.array([estimates(v,params)[i]-v[2]*params[3] for i,v in zip(p,x)])
    z=np.column_stack((np.ones(len(x)),base,j,k/n,a,b,np.minimum(a,b),cb,np.minimum(j,k/n),
                       j*np.log2(k+1),-d,-d*a,-d*(1-lz),-d*b))
    delta=times[np.arange(len(p)),p]-times[:,4]
    label=np.sign(delta)
    weight=np.minimum(np.abs(delta),4e6)/1e6
    z*=label[:,None]
    def objective(w):
        v=z@w
        return (weight@np.logaddexp(0.,-v)+.0005*(w@w),
                z.T@(-weight*expit(-v))+.001*w)
    result=minimize(objective,np.zeros(14),jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*10+[(0,None)]*4,options={"maxiter":1000})
    if not result.success:
        raise ValueError(result.message)
    return result.x.tolist()


def run(payload):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .open_fit import tune
    rows=[r for r in json.loads(next(Path("/kaggle/input").rglob("train.json")).read_text()) if r[2][10]]
    names=np.array([r[0] for r in rows])
    assert len(rows)==12000 and set(names)==set(payload["train"])
    x=np.array([r[2][:11] for r in rows])
    raw=np.array([r[3] for r in rows])
    y=np.minimum(raw-raw.min(axis=1,keepdims=True),4e6)
    report={}
    with threadpool_limits(limits=1):
        for fold in range(4):
            val=np.isin(names,sorted(set(names))[fold::4])
            params=tune(x[~val],y[~val],True)
            w=fit(x[~val],raw[~val],params)
            for source in set(names[val]):
                costs=[0.,0.]
                changes=0
                for i in np.flatnonzero(names==source):
                    a,b,j,d,ca,cb,la,lb,lz,n,k=x[i]
                    p,o,s=boundary(a,b,j,cb,la,lb,lz,n,k,params,w)
                    r=rule(x[i],params)
                    m=4 if o>d*s else p
                    changes+=int(m!=r)
                    costs[0]+=raw[i,r]
                    costs[1]+=raw[i,m]
                report[source]=dict(rule_ms=costs[0]/1e6,model_ms=costs[1]/1e6,changed=changes)
        params=payload["topk"]["params"]
        t=perf_counter()
        model=fit(x,raw,params)
        fit_s=perf_counter()-t
    summary=dict(by_source=report,weights=model,params=params,fit_s=fit_s,train=payload["train"])
    (OUT/"limit.json").write_text(json.dumps(summary,indent=2))
    print(sum(v["rule_ms"]-v["model_ms"] for v in report.values()),flush=True)


def package():
    from .layout_package import ROOT,OPEN,write_script,MODULES
    slug="sql-limit-logit"
    out=ROOT/"kaggle/out"/slug
    out.mkdir(parents=True,exist_ok=True)
    write_script(out,"rishi11111111",slug,"Sql Limit Logit",MODULES+["open_model","open_fit","cost_fit","limit_gate"],
                 "limit_fit",json.loads((OPEN/"early/weights.json").read_text()),[],False)
    path=out/"kernel-metadata.json"
    meta=json.loads(path.read_text())
    meta["kernel_sources"]=["rishi11111111/lfm-open-train"]
    path.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package()
