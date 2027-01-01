"""Kaggle CPU. Learn and freeze on development sources before loading the test fixtures."""
from contextlib import closing
from statistics import median
from time import perf_counter_ns as clock, sleep
import gzip, json, random, sqlite3

from .blind_eval import digest, panel, SEEDS
from .limit_eval import LimitAccess
from .layout_work import queries, check, fetch, signature
from .open_data import database, OUT, split, TRAIN
from .rank_snapshot import Snapshot

MODES = ('shared','rank','native')


def load(name,meta):
    from requests.exceptions import RequestException
    for i in range(5):
        try:
            return database(name,meta)
        except RequestException:
            if i==4:
                raise
            sleep(2**i)


def open_arm(db,tables,mode,weights):
    if mode=='native':
        return LimitAccess(db,tables,json.loads(weights))
    return Snapshot(db,tables,mode)


def measure(db,tables,batch,params,dev,rng):
    modes = MODES[:2] if dev else MODES
    weights = json.dumps(dict(params=params))
    refs = [fetch(db,q) for q in batch]
    times = {m:[] for m in modes}
    starts = list(modes)
    rng.shuffle(starts)
    # Latin square over whole batches, including construction and dropping the snapshot.
    for i in range(len(modes)):
        for m in starts[i:]+starts[:i]:
            t = clock()
            policy = open_arm(db,tables,m,weights)
            built = clock()
            if m=='native':
                answers = [fetch(db,policy.plan(q)[0]) for q in batch]
            else:
                answers = [policy.read(q) for q in batch]
            read = clock()
            del policy
            end = clock()
            try:
                check(refs,answers)
            except ValueError:
                from .evaluator import difference
                for q,ref,got in zip(batch,refs,answers):
                    if diff:=difference(ref,got,True):
                        raise ValueError((m,q,diff))
                raise
            del answers
            times[m].append([built-t,read-built,end-read])
    return times


def shape(db,tables,queries):
    n = db.execute("SELECT count(*) FROM "+next(iter(tables))).fetchone()[0]
    return (n,sum(map(len,tables.values())),queries)


def features(shape):
    n,c,q = shape
    # Extra permutation work versus expected savings from skipping the final sort.
    work = n*c*(c-1)/q
    return [1.,n/3500,c/12,work/100,work*n/350000,work*c/1200]


def fit(rows):
    import numpy as np
    start = clock()
    observations = []
    for row in rows:
        n,c,_ = row['shape']
        for q in (256,512,1024,2048,3333,5000,8192):
            u,v = [median(a+b*q/row['shape'][2]+d for a,b,d in row['times'][m]) for m in MODES[:2]]
            observations.append((features((n,c,q)), (u-v)/q))
    x,y = zip(*observations)
    thresholds = sorted({0.,1e9,*(v[3] for v in x)})
    threshold = min(thresholds,key=lambda t:sum(d for v,d in observations if v[3]>t))
    a = np.array(x)
    # Regularized regression of per-query savings including the one-time build.
    w = np.linalg.solve(a.T@a+np.eye(len(x[0]))*.25,a.T@np.array(y)).tolist()
    return dict(threshold=threshold,coef=w,fit_ns=clock()-start)


def choose(db,tables,q,raw,model):
    t=clock()
    spec=json.loads(raw)
    v=features(shape(db,tables,q))
    rank=(sum(a*b for a,b in zip(v,spec))>0 if model else v[3]<=spec)
    return ['rank' if rank else 'shared',clock()-t]


def run(payload):
    train=payload['development']
    c=payload['catalog']
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    dev=split(train,TRAIN)
    assert len(dev)==20 and not {c[n]['sha'] for n in names}&{train[n]['sha'] for n in dev}
    rng=random.Random(89855)
    if 'frozen' in payload:
        fit_data=payload['frozen']
        assert digest(fit_data)=='4b46f8f6ccd5ac81dfb7187e9c8e7f01b95a03290cf821a7271d74b15e950caf'
    else:
        samples=[]
        train_start=clock()
        for n in dev:
            db,tables=load(n,train[n])
            with closing(db):
                batch=[q for _,q in queries(db,tables,n,1200,True) if ' ORDER BY ' in q]
                rng.shuffle(batch)
                samples.append(dict(name=n,shape=shape(db,tables,len(batch)),
                                    times=measure(db,tables,batch,None,True,rng)))
        fit_data=fit(samples)
        fit_data.update(training_ns=clock()-train_start,train=dev,development=samples)
    (OUT/'fit.json').write_text(json.dumps(fit_data,indent=2))
    print('frozen',digest(fit_data),flush=True)
    results=dict(fit=digest(fit_data),sqlite=sqlite3.sqlite_version,dbs={})
    # Keep the failed evaluation block out of the fresh test. Reproduce
    # the issue on that retired source and validate the correction first.
    from .cost_model import FORM
    db,tables=load('545',c['545'])
    with closing(db):
        s=Snapshot(db,tables,'shared')
        skipped=6666+2+6666
        changed=0
        for i,q in queries(db,tables,'545',skipped+6666,True):
            if i>skipped and ' ORDER BY ' in q:
                m=FORM.fullmatch(q)
                values=db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
                changed+=values!=(float(m['va']),float(m['vb']))
                check([fetch(db,q)],[s.read(q)])
        results['decimal_drift']=changed
        print('retired block, decimal drift',changed,flush=True)
    for idx,n in enumerate(names):
        db,tables=load(n,c[n])
        with closing(db):
            count=3333+int(idx<10)
            skip=6666+2*int(idx%15<5)+4*count
            batch=[q for i,q in queries(db,tables,n,skip+2*count,True) if i>skip and ' ORDER BY ' in q]
            assert len(batch)==count
            rng.shuffle(batch)
            choices={}
            for k,key in rng.sample([('rule','threshold'),('model','coef')],2):
                choices[k]=choose(db,tables,count,json.dumps(fit_data[key]),k=='model')
            times=measure(db,tables,batch,payload['params'],False,rng)
            results['dbs'][n]=dict(sha=c[n]['sha'],shape=shape(db,tables,count),choices=choices,
                                    times=times,hashes=[signature(q) for q in batch])
            print(idx,n,count,choices,flush=True)
    with gzip.open(OUT/'rank.json.gz','wt') as f:
        json.dump(results,f)


if __name__=='__main__':
    from .blind_package import BLIND,OPEN,ROOT,read,write_script,MODULES
    modules=MODULES+['open_model','dispatch','dispatch_eval','blind_eval','limit_gate','limit_eval',
                     'rank_index','rank_snapshot']
    slug='sql-rank-prune'
    path=ROOT/'kaggle/out'/slug
    path.mkdir(exist_ok=True,parents=True)
    payload=dict(catalog=read(BLIND/'catalog.json'),development=read(OPEN/'catalog/catalog.json'),
                 params=read(BLIND/'limit/limit.json')['params'])
    payload['frozen']=read(BLIND/'rank/v1/fit.json')
    write_script(path,'rishi11111111',slug,'Sql Rank Prune',modules,'rank_experiment',payload,[],True)
