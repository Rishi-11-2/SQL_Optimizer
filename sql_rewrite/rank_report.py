"""Verify archived workload signatures, paired costs and the locked routing choices."""
from collections import Counter
from statistics import median
import gzip,json,time
from .blind_report import BLIND,compare,read,exclusion,panel,digest,SEEDS,pct
from .rank_experiment import features, MODES

ROOT=BLIND/'rank'


def prior():
    seen=exclusion()
    for p in BLIND.glob("[ab][012]/db*.json.gz"):
        with gzip.open(p) as f:
            for b in json.load(f)["batches"]:
                seen.update(bytes.fromhex(h) for h in b["hashes"])
    assert len(seen)==619500
    for p in BLIND.glob("order[012]/limit*.jsonl.gz"):
        with gzip.open(p) as f:
            for line in f:
                seen.add(bytes.fromhex(json.loads(line)[0]))
                if len(seen)%5000==0:
                    time.sleep(.01)
    assert len(seen)==719500
    return seen


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    catalog=read(BLIND/'catalog.json')
    names=panel(catalog,SEEDS[0])+panel(catalog,SEEDS[1])
    fit=read(ROOT/'v1/fit.json')
    with gzip.open(ROOT/'v2/rank.json.gz') as f:
        data=json.load(f)
    assert digest(fit)==data['fit']=='4b46f8f6ccd5ac81dfb7187e9c8e7f01b95a03290cf821a7271d74b15e950caf'
    assert not set(names)&set(fit['train']) and set(data['dbs'])==set(names)
    seen=prior()
    totals,profile,selection=Counter(),Counter(),Counter()
    dbs={}
    for i,name in enumerate(names):
        d=data['dbs'][name]
        n,c,q=d['shape']
        assert n==catalog[name]['n'] and d['sha']==catalog[name]['sha']
        assert len(d['hashes'])==q==3333+int(i<10)
        for h in d['hashes']:
            key=bytes.fromhex(h)
            assert key not in seen and len(key)==32
            seen.add(key)
        costs={}
        for m in MODES:
            runs=d['times'][m]
            assert len(runs)==3 and all(len(r)==3 and min(r)>0 for r in runs)
            costs[m]=median(sum(r) for r in runs)/1e9
            profile[m]+=median(r[0]+r[2] for r in runs)/1e9
        x=features(d['shape'])
        expected=dict(rule=x[3]<=fit['threshold'],model=sum(a*b for a,b in zip(x,fit['coef']))>0)
        for arm,use_rank in expected.items():
            selected,ns=d['choices'][arm]
            assert selected==('rank' if use_rank else 'shared') and ns>0
            costs[arm]=costs[selected]+ns/1e9
            selection[arm+'_rank']+=int(use_rank)
            selection[arm+'_ms']+=ns/1e6
        selection['changed']+=expected['rule']!=expected['model']
        dbs[name]=costs
        totals.update(costs)
    assert len(seen)==819500
    contrasts={a+'_vs_'+b:compare(dbs,b,a) for a,b in [
        ('model','rule'),('model','native'),('shared','native'),('shared','rank'),('rule','native')]}
    oracle=sum(min(row['rank'],row['shared']) for row in dbs.values())
    out=dict(n=100000,sqlite=data['sqlite'],retired_decimal_drift=data['decimal_drift'],
             best_layout_with_hindsight_s=oracle,router_ceiling_pct=pct(totals['rule'],oracle),
             seconds=totals,construction_teardown_seconds=profile,selection=selection,comparisons=contrasts,
             training_wall_s=fit['training_ns']/1e9,fit_s=fit['fit_ns']/1e9,
             savings_including_fit_pct=pct(totals['rule'],totals['model']+fit['fit_ns']/1e9),
             by_source=dbs)
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='by_source'},indent=2))


if __name__=='__main__':
    main()
