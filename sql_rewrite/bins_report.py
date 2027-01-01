"""Validate six-way ordered-query comparison and native cost sample."""
from statistics import median
from itertools import permutations
from collections import Counter
import gzip,json
from .rank_report import ROOT
from .blind_report import BLIND,panel,SEEDS,compare,read,pct
from .bins_trial import MODES
from .rank_bins import validate


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    old=set()
    for path in ('v2/rank','controls/controls','walk/walk','route/route'):
        with gzip.open(ROOT/(path+'.json.gz')) as f:
            for x in json.load(f)['dbs'].values():
                old.update(bytes.fromhex(h) for h in x['hashes'])
    assert len(old)==400000
    c=read(BLIND/'catalog.json')
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    with gzip.open(ROOT/'bins/bins.json.gz') as f:
        data=json.load(f)
    spec=read(ROOT/'bins/bins_fit.json')
    assert spec==data['fit'] and spec['training']==12000 and set(names)==set(data['dbs'])
    assert len(spec['train'])==20 and set(spec['train']).isdisjoint(names)
    validate(spec['tree'])
    totals,setup,native,paths=Counter(),Counter(),Counter(),Counter()
    dbs={}
    for i,n in enumerate(names):
        r=data['dbs'][n]
        assert r['sha']==c[n]['sha'] and c[n]['n']<=r['n']<=16384
        assert len(r['hashes'])==3333+int(i<10)
        for h in r['hashes']:
            key=bytes.fromhex(h)
            assert len(key)==32 and key not in old
            old.add(key)
        o=r['order']
        assert len(o)==6 and all(sorted(v)==list(range(6)) for v in o+list(zip(*o)))
        assert Counter(e for v in o for e in zip(v,v[1:]))==Counter(permutations(range(6),2))
        dbs[n]={}
        for m in MODES:
            times=r['times'][m]
            assert len(times)==6 and all(len(row)==3 and min(row)>0 for row in times)
            dbs[n][m]=median(sum(row) for row in times)/1e9
            setup[m]+=median(row[0]+row[2] for row in times)/1e9
            native[m]+=r['native_ns'][m]/6000
        assert r['sample_min_ns']<=min(r['sample_times'])
        paths['hindsight']+=r['sample_min_ns']/6000
        for m,t in zip(['walk','filter','bitmap'],r['sample_times']):
            paths[m]+=t/6000
        totals.update(dbs[n])
    assert len(old)==500000
    out=dict(queries=100000,checks=3600000,total_s=totals,setup_s=setup,
             native_mean_ns=native,residual_sample_ns=paths,
             compile_s=spec['compile_ns']/1e9,development_s=spec['development_ns']/1e9,
             model_fit_s=spec['tree_ns']/1e9,rule_fit_s=spec['rule_ns']/1e9,
             tree_vs_hybrid_with_fit=pct(totals['hybrid']+spec['rule_ns']/1e9,totals['tree']+spec['tree_ns']/1e9),
             results={a+'_vs_'+b:compare(dbs,b,a) for a,b in [
                 ('tree','hybrid'),('tree','tuned'),('hybrid','tuned'),('hybrid','walk'),
                 ('bitmap','tuned'),('filter','tuned')]},dbs=dbs)
    (ROOT/'bins_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='dbs'}))


if __name__=='__main__':
    main()
