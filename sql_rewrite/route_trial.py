"""Fit a cost-weighted decision tree on development sources and test both native routes."""
import json,random,gzip,sqlite3,tempfile
from time import perf_counter_ns as clock,sleep
from contextlib import closing
from statistics import median
from .open_data import OUT,TRAIN,split,get,dataset
from .cost_data import from_fields
from .layout_work import check,fetch,queries,signature
from .rank_route import Policy,compile_routes
from .blind_eval import panel,SEEDS


def fixture(n,meta,count,skip,rng):
    from requests.exceptions import RequestException
    assert meta["license"]=="https://creativecommons.org/licenses/by/4.0/"
    for i in range(5):
        try:
            raw=get(meta['url'])
            break
        except RequestException:
            if i==4:
                raise
            sleep(2**i)
    sha,fields=dataset(None,raw=raw)
    assert sha==meta['sha'] and list(fields)==meta['cols']
    db,tables=from_fields('uci_'+n,fields)
    batch=[q for j,q in queries(db,tables,n,skip+2*count,True) if j>skip and ' ORDER BY ' in q]
    assert len(batch)==count
    rng.shuffle(batch)
    # Keep generator position and old schema fixed when growing a fixture.
    _,more=dataset(None,raw=raw,limit=16384)
    if set(fields)<=set(more):
        db.close()
        db,tables=from_fields('uci_'+n,{k:more[k] for k in fields})
    return db,tables,batch


def develop(db,tables,batch,lib,rng):
    policy=Policy(db,tables,lib,3,[])
    examples=[]
    for q in batch:
        names,args=policy.args(q)
        times={3:[],4:[]}
        outputs={}
        modes=rng.sample([3,4],2)
        for m in modes+modes[::-1]+modes:
            t=clock()
            count=lib.route(*args,m,policy.out,policy.coef,policy.stats)
            times[m].append(clock()-t)
            assert 0<=count<=args[8]
            outputs[m]=policy.out[:count]
        assert outputs[3]==outputs[4]
        cols=[policy.cols[c] for c in names]
        check([fetch(db,q)],[(names,list(zip(*(map(c.__getitem__,outputs[3]) for c in cols))))])
        examples.append((policy.stats[:],median(times[3]),median(times[4])))
    return examples


def fit(samples):
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    t=clock()
    x,walk,filt=map(np.array,zip(*samples))
    delta=walk-filt
    weight=np.minimum(abs(delta),np.quantile(abs(delta),.995))
    # Sweep all distinct break-even ratios, including either constant policy.
    order=np.argsort(x[:,0])
    ratios=x[order,0]
    costs=np.cumsum(np.sign(delta[order])*weight[order])
    candidates=np.r_[np.diff(ratios)>0,True]
    best=int(np.argmin(np.where(candidates,costs,np.inf)))
    threshold=float(ratios[best]) if costs[best]<0 else -1.
    tree=DecisionTreeClassifier(max_depth=6,min_samples_leaf=60,random_state=4103)
    tree.fit(x,delta>0,sample_weight=weight)
    r=tree.tree_
    coef=[]
    for i in range(r.node_count):
        if r.children_left[i]<0:
            coef.extend([-1,int(tree.classes_[r.value[i,0].argmax()]),0,0])
        else:
            coef.extend([int(r.feature[i]),float(r.threshold[i]),int(r.children_left[i]),int(r.children_right[i])])
    return dict(tree=coef,rule=[threshold],fit_ns=clock()-t,n=len(samples))


def run(payload):
    c,dev=payload['catalog'],payload['dev']
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    train=split(dev,TRAIN)
    assert len(train)==20 and not {c[n]['sha'] for n in names}&{dev[n]['sha'] for n in train}
    rng=random.Random(65394)
    with tempfile.TemporaryDirectory() as tmp:
        t=clock()
        lib=compile_routes(tmp)
        start=clock()
        samples=[]
        for n in train:
            db,tables,batch=fixture(n,dev[n],600,0,rng)
            with closing(db):
                samples+=develop(db,tables,batch,lib,rng)
        spec=fit(samples)
        spec.update(train=train,compile_ns=start-t,development_ns=clock()-start)
        (OUT/'route_fit.json').write_text(json.dumps(spec,indent=2))
        print('frozen',len(spec['tree'])//4,spec['rule'],flush=True)
        results=dict(sqlite=sqlite3.sqlite_version,fit=spec,dbs={})
        for i,n in enumerate(names):
            count=3333+int(i<10)
            skip=6666+2*int(i%15<5)+10*count
            db,tables,batch=fixture(n,c[n],count,skip,rng)
            with closing(db):
                references=[fetch(db,q) for q in batch]
                modes=['walk','rule','tree']
                encoded=[json.dumps(v) for v in ([],spec['rule'],spec['tree'])]
                times={m:[] for m in modes}
                ordering=rng.sample([0,1,2],3)
                for rep in range(3):
                    for j in ordering[rep:]+ordering[:rep]:
                        t=clock()
                        policy=Policy(db,tables,lib,j,json.loads(encoded[j]))
                        built=clock()
                        answers=[policy.read(q) for q in batch]
                        read=clock()
                        size=policy.n
                        del policy
                        end=clock()
                        check(references,answers)
                        del answers
                        times[modes[j]].append([built-t,read-built,end-read])
                results['dbs'][n]=dict(sha=c[n]['sha'],n=size,times=times,hashes=[signature(q) for q in batch])
                print(i,n,size,count,flush=True)
        with gzip.open(OUT/'route.json.gz','wt') as f:
            json.dump(results,f)


if __name__=='__main__':
    from .blind_package import BLIND,ROOT,OPEN,read,write_script,MODULES
    modules=MODULES+['open_model','dispatch','dispatch_eval','blind_eval','limit_gate','limit_eval',
                     'rank_index','rank_snapshot','rank_experiment','rank_controls','rank_walk','rank_route']
    slug='sql-rank-route'
    path=ROOT/'kaggle/out'/slug
    path.mkdir(exist_ok=True,parents=True)
    write_script(path,'legend1112',slug,'Sql Rank Route',modules,'route_trial',
                 dict(catalog=read(BLIND/'catalog.json'),dev=read(OPEN/'catalog/catalog.json')),[],True)
