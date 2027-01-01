"""Measure strategy costs, tune the analytic control and fit regret-weighted trees."""
from itertools import product
from .arrival import (OUT, Snapshot, clock, digest, read, generate, rotate, verify,
                      rule_filter, rule_retry, tree_predict)
from .arrival_sources import TRAIN, PILOT
import json
import random


def label(s,q,rng,truth=False):
    x = s.features(q)
    costs = {}
    targets = {}
    state = None
    paths = ['ordered','filtered','restart']
    if truth:
        paths.append('native')
    rng.shuffle(paths)
    for path in paths:
        t = clock()
        if path in ('native','filtered'):
            rows = s.query(path,q)
        else:
            rows,obs,_ = s.ordered(q,x,lambda _: path=='restart')
            if path=='ordered':
                state = obs
        costs[path]=(clock()-t)*1e6
        targets[path] = rows
    for r in targets.values():
        verify(r, targets['filtered'])
    return (x,state,costs)


def estimate(r,knobs):
    x,z,c = r
    if rule_filter(x,knobs):
        return c['filtered']
    return c['restart'] if z is not None and rule_retry(z,knobs) else c['ordered']


def calibrate(records):
    # Independent of model fitting. Includes always filter, never filter and no abort.
    settings = product((0.,.5,1.,2.,3.,5.,9.,16.,32.,1e7),
                       (0.,.5,2.),(0.,100.,400.,1200.),(0.,.5,1.,2.),(50.,500.))
    return min(settings,key=lambda knobs:sum(estimate(r,knobs) for r in records))


def pilot(sources):
    start = clock()
    calibration,first,second=[],[],[]
    for j,name in enumerate(PILOT):
        rows = read(name,sources)
        s = Snapshot(rows,True)
        queries = generate(rows,300,16959+j,False)
        rng = random.Random(99)
        calibration.extend(label(s,q,rng) for q in queries[:100])
        first.extend(label(s,q,rng,True) for q in queries[100:])
        second.extend(label(s,q,rng,True) for q in queries[100:])
        s.close()
    rule = calibrate(calibration)
    all_costs = {a:sum(r[2][a] for r in second) for a in second[0][2]}
    ref = sum(estimate(r,rule) for r in second)
    best = sum(r2[2][min(r1[2],key=r1[2].get)] for r1,r2 in zip(first,second))
    return dict(n=len(second),seconds=clock()-start,rule=rule,rule_us=ref,
                static_us=all_costs,chosen_on_first_us=best,
                optimistic_gain=1-best/min(ref,*all_costs.values()))


def fit_tree(samples):
    from sklearn.tree import DecisionTreeClassifier
    if len({v>0 for x,v in samples})<2:
        return [[-1,int(sum(v for x,v in samples)>0)]]
    clf = DecisionTreeClassifier(max_depth=6,min_samples_leaf=18,random_state=37)
    clf.fit([x for x,v in samples],[int(v>0) for x,v in samples],
            sample_weight=[max(.01,abs(v)) for x,v in samples])
    t=clf.tree_
    return [[-1,int(t.value[i,0].argmax())] if left<0 else
            [int(t.feature[i]),float(t.threshold[i]),int(left),int(t.children_right[i])]
            for i,left in enumerate(t.children_left)]


def fit(records):
    retry=fit_tree([(z,c['ordered']-c['restart']) for _,z,c in records if z is not None])
    start=fit_tree([(x,c['restart' if z and tree_predict(retry,z) else 'ordered']-c['filtered'])
                    for x,z,c in records])
    return [start,retry]


def training(sources):
    p = pilot(sources)
    print('Pilot',p,flush=True)
    (OUT/'pilot.json').write_text(json.dumps(p,indent=2))
    real,extra,shifted = [],[],[]
    durations = []
    sites = {}
    for i,name in enumerate(TRAIN):
        t=clock()
        rows=read(name,sources)
        rng=random.Random(451+i)
        qs=generate(rows,512,90310+i,False)
        s=Snapshot(rows,True)
        a=[label(s,q,rng) for q in qs[:256]]
        common=clock()-t
        t=clock()
        b=[label(s,q,rng) for q in qs[256:]]
        duration=clock()-t
        t=clock()
        s.close()
        both=clock()-t
        t=clock()
        changed=rotate(rows)
        sh=Snapshot(changed,True)
        c=[label(sh,q,rng) for q in qs[:256]]
        sh.close()
        rotation=clock()-t
        # Offline validation outside fitting. The projection changes order, never cardinality.
        def counts(data):
            from collections import Counter
            w=(rows[-1][0]+4)//4
            return Counter((r[0]//w,*r[1:]) for r in data)
        assert counts(rows)==counts(changed)
        flips=sum((u[2]['ordered']<u[2]['filtered'])!=(v[2]['ordered']<v[2]['filtered'])
                  for u,v in zip(a,c))
        sites[name]=dict(qhash=digest(qs),n=256,flips=flips)
        real.extend(a)
        extra.extend(b)
        shifted.extend(c)
        durations.append([common+both,duration,rotation])
        print('measured',name,sites[name],flush=True)
    t=clock()
    rule=calibrate(real+extra)
    rule_time=clock()-t
    # Include the ML dependency import in both ML arms.
    t=clock()
    from sklearn.tree import DecisionTreeClassifier
    startup=clock()-t
    t=clock()
    model=fit(real+shifted)
    model_time=clock()-t
    t=clock()
    control=fit(real+extra)
    real_time=clock()-t
    common,additional,rotation=map(sum,zip(*durations))
    offline=dict(rule=common+additional+rule_time,model=common+rotation+startup+model_time,
                 real=common+additional+startup+real_time,native=0.,timeout=0.)
    info=dict(sites=sites,durations=durations,offline=offline,first_labels=common,
              extra_real=additional,rotated=rotation,ml_import= startup,model_fit=model_time,
              real_fit=real_time,rule_fit=rule_time,rule=rule,pilot=p)
    print('trained',info,flush=True)
    for arm,obj in [('rule',rule),('model',model),('real',control)]:
        (OUT/(arm+'.policy')).write_text(json.dumps(obj))
    (OUT/'training.json').write_text(json.dumps(info,indent=2))
    (OUT/'labels.json').write_text(json.dumps(dict(real=real,extra=extra,shifted=shifted)))
