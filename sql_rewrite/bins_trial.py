"""Balanced CPU experiment with full, sampled and adaptive routing costs."""
from contextlib import closing
from time import perf_counter_ns as clock
from statistics import median
import gc,gzip,json,random,tempfile
from .rank_bins import Bins,compile_bins
from .route_trial import fixture, check, fetch, signature, OUT, TRAIN, split, panel, SEEDS

MODES=('walk','tuned','hybrid','tree','bitmap','filter')


def label(policy,q,rng,ref):
    names,args,tail=policy.prepare(q)
    order=rng.sample((6,7,8),3)
    times={m:[] for m in order}
    outputs={}
    for mode in order+order[::-1]+order:
        start=clock()
        n=policy.lib.route(*args,mode,*tail)
        times[mode].append(clock()-start)
        assert 0<=n<=args[8]
        outputs[mode]=policy.out[:n]
    assert outputs[6]==outputs[7]==outputs[8]
    check([ref],[(names,list(zip(*(map(policy.cols[c].__getitem__,outputs[6]) for c in names))))])
    return policy.stats[:],[median(times[i]) for i in (6,7,8)]


def fit(records):
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    t=clock()
    x,ns=map(np.array,zip(*(s for s in records if s[0][0]>=0)))
    # Cap the impact of isolated clock spikes for both selectors.
    penalty=ns-ns.min(axis=1,keepdims=True)
    penalty=np.minimum(penalty,np.quantile(penalty,.995))
    ratio,depth,n,m=x[:,0],x[:,1]*x[:,5],x[:,5],x[:,6]
    w=np.ceil(n/64)
    best=float('inf')
    for r in (.1,.2,.3,.5,.75,1.,1.5,2.,4.,8.):
        base=np.where(ratio>r,penalty[:,1],penalty[:,0])
        for a in (0,1,2,4,8,16,32,64):
            for b in (1,2,4,8,16,32,64):
                cost=np.where((m>a*w)&(depth>b*w),penalty[:,2],base).sum()
                if cost<best:
                    best=cost
                    rule=[r,a,b]
    rule_time=clock()-t
    start=clock()
    # Cost-sensitive regression, choose minimum mean regret at each leaf.
    from sklearn.tree import DecisionTreeRegressor
    tree=DecisionTreeRegressor(max_depth=6,min_samples_leaf=60,random_state=981)
    tree.fit(x,penalty)
    coef=[]
    tr=tree.tree_
    for i in range(tr.node_count):
        if tr.children_left[i]<0:
            coef.extend([-1,int(tr.value[i,:,0].argmin()),0,0])
        else:
            coef.extend([int(tr.feature[i]),float(tr.threshold[i]),int(tr.children_left[i]),int(tr.children_right[i])])
    return dict(hybrid=rule,tree=coef,rule_ns=rule_time,tree_ns=clock()-start,training=len(records),routed=len(x))


def benchmark(db,tables,lib,spec,batch,rng):
    refs=[fetch(db,q) for q in batch]
    enc=[json.dumps(spec.get(m,[])) for m in MODES]
    order=rng.sample(range(6),6)
    design=[[order[(i+j)%6] for j in (0,1,5,2,4,3)] for i in range(6)]
    rng.shuffle(design)
    times={a:[] for a in MODES}
    for row in design:
        for j in row:
            gc.collect()
            gc.disable()
            try:
                start=clock()
                p=Bins(db,tables,lib,j,json.loads(enc[j]))
                built=clock()
                results=[p.read(q) for q in batch]
                end=clock()
                n=p.n
                del p
                dropped=clock()
            finally:
                gc.enable()
            check(refs,results)
            del results
            times[MODES[j]].append([built-start,end-built,dropped-end])
    p=Bins(db,tables,lib,2,spec['hybrid'])
    audit=[label(p,batch[i],rng,refs[i]) for i in rng.sample(range(len(batch)),200)]
    # A separate sample for the in-process native calls including the Python binding.
    sums={a:0 for a in MODES}
    for j,m in enumerate(MODES):
        p=Bins(db,tables,lib,j,json.loads(enc[j]))
        for q in batch[:200]:
            _,args,tail=p.prepare(q)
            r=[]
            for _ in range(3):
                t=clock()
                p.lib.route(*args,j,*tail)
                r.append(clock()-t)
            sums[m]+=median(r)
    return dict(n=n,times=times,order=design,native_ns=sums,hashes=[signature(q) for q in batch],
                sample_min_ns=sum(min(v) for _,v in audit),sample_times=[sum(v[i] for _,v in audit) for i in range(3)])


def run(payload):
    c,dev=payload['catalog'],payload['dev']
    train=split(dev,TRAIN)
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    assert len(train)==20 and not {c[n]['sha'] for n in names}&{dev[n]['sha'] for n in train}
    rng=random.Random(31216)
    with tempfile.TemporaryDirectory() as tmp:
        t=clock()
        lib=compile_bins(tmp)
        start=clock()
        train_rows=[]
        for n in train:
            db,tables,batch=fixture(n,dev[n],600,0,rng)
            with closing(db):
                p=Bins(db,tables,lib,2,[0.,0.,0.])
                train_rows.extend(label(p,q,rng,fetch(db,q)) for q in batch)
        spec=fit(train_rows)
        spec.update(train=train,tuned=payload['rule'],compile_ns=start-t,development_ns=clock()-start)
        (OUT/'bins_fit.json').write_text(json.dumps(spec,indent=2))
        print('frozen',spec['routed'],spec['hybrid'],flush=True)
        dbs={}
        for i,n in enumerate(names):
            count=3333+int(i<10)
            skip=6666+2*int(i%15<5)+12*count
            db,tables,batch=fixture(n,c[n],count,skip,rng)
            with closing(db):
                dbs[n]=benchmark(db,tables,lib,spec,batch,rng)
                dbs[n]['sha']=c[n]['sha']
                print(i,n,dbs[n]['n'],count,flush=True)
        with gzip.open(OUT/'bins.json.gz','wt') as f:
            json.dump(dict(dbs=dbs,fit=spec),f)


if __name__=='__main__':
    from .blind_package import BLIND,ROOT,OPEN,read,write_script,MODULES
    modules=MODULES+['open_model','dispatch','dispatch_eval','blind_eval','limit_gate','limit_eval',
                     'rank_index','rank_snapshot','rank_experiment','rank_controls','rank_walk','rank_route',
                     'route_trial','rank_bins']
    slug='sql-rank-bins'
    path=ROOT/'kaggle/out'/slug
    path.mkdir(exist_ok=True,parents=True)
    write_script(path,'rishi11111111',slug,'Sql Rank Bins',modules,'bins_trial',
                 dict(catalog=read(BLIND/'catalog.json'),dev=read(OPEN/'catalog/catalog.json'),
                      rule=read(BLIND/'rank/route/route_fit.json')['rule']),[],True)
