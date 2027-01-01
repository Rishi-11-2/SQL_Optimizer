"""Route batches before parsing, then choose per-query access or a shared layout."""
from time import perf_counter_ns as clock
from .cost_model import predict
from .layout import Advisor
from .layout_work import fetch,execute
from .open_model import Specialists,prepare

ARMS=("rule","model","gate","full","skip")


def features(n,w,r):
    return [n,w,r,n/w,n/(w*w),n*r/w,n/r,w/r]


def parameters(payload,arm):
    if arm not in (*ARMS,"specialists"):
        raise ValueError(arm)
    learned=arm in ("model","specialists")
    w=payload["weights"]
    families=("topk","aggregate")
    base={k:payload["base"][k] if learned else {"params":payload["base"][k]["params"]} for k in families}
    cover={k:{"params":payload["cover"][k]["params"]} for k in families}
    return dict(base=base,cover=cover,rule=w["prices"],gate=w["rule"] if arm in ("rule","specialists")
                else w["tree"] if arm in ("gate","model") else None)


class Dispatcher(Advisor):
    def __init__(self,db,tables,params,arm):
        super().__init__(db,tables,params)
        self.arm=arm
        self.gate=params["gate"]
        self.prices={"rule":params["rule"]}
        self.access.weights=self.base
        if arm in ("model","specialists"):
            self.access.route=prepare(self.base["topk"]["tree"],self.access.m)

    def fast(self,n):
        w,r=len(self.fields),self.access.n
        if self.arm in ("rule","specialists"):
            power,scale,cutoff=self.gate
            return n/((w/8)**power*(r/3000)**scale)<=cutoff
        if self.arm in ("gate","model"):
            return predict(self.gate,features(n,w,r))==0
        return self.arm=="skip"

    def trial(self,db,queries):
        t=clock()
        fast=self.fast(len(queries))
        routed=clock()
        if fast:
            policy="model" if self.arm in ("model","specialists") else "rule"
            plans=[Specialists.choose(self.access,q,policy) for q in queries]
            selected=clock()
            if any(p<0 for _,p in plans):
                raise ValueError("Outside benchmark grammar")
            out=[fetch(db,q) for q,_ in plans]
            read=clock()
            actions=tuple(p for _,p in plans)
            del plans
            parts=[0,read-selected,0]
            decision=(True,0,False,(),actions)
        else:
            b=self.summarize(queries)
            pick=self.decide(b,self.prices,"rule")
            d=b.choices[pick]
            selected=clock()
            out,parts=execute(db,self,b,d)
            del b
            decision=(False,pick,d.join,d.indexes,())
        return out,[clock()-t,routed-t,selected-routed,*parts],decision
