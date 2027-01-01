"""Recompute routing latency and database-level uncertainty."""
import gzip,json
from statistics import median
from collections import Counter
from .rank_report import ROOT,prior
from .blind_report import BLIND,read,panel,SEEDS,compare,pct
from .rank_route import validate_tree


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    c=read(BLIND/'catalog.json')
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    seen=prior()
    for path in ('v2/rank','controls/controls','walk/walk'):
        with gzip.open(ROOT/(path+'.json.gz')) as f:
            for row in json.load(f)['dbs'].values():
                seen.update(bytes.fromhex(h) for h in row['hashes'])
    assert len(seen)==1019500
    with gzip.open(ROOT/'route/route.json.gz') as f:
        data=json.load(f)
    spec=read(ROOT/'route/route_fit.json')
    assert spec==data['fit'] and spec['n']==12000 and len(spec['train'])==20
    assert not set(names)&set(spec['train']) and set(names)==set(data['dbs'])
    validate_tree(spec['tree'])
    dbs={}
    setup,total=Counter(),Counter()
    sizes={}
    for idx,n in enumerate(names):
        d=data['dbs'][n]
        assert d['sha']==c[n]['sha'] and c[n]['n']<=d['n']<=16384
        sizes[n]=d['n']
        assert len(d['hashes'])==3333+int(idx<10)
        for h in d['hashes']:
            key=bytes.fromhex(h)
            assert key not in seen and len(key)==32
            seen.add(key)
        dbs[n]={}
        for a in ('tree','rule','walk'):
            runs=d['times'][a]
            assert len(runs)==3 and all(len(r)==3 and min(r)>0 for r in runs)
            setup[a]+=median(x[0]+x[2] for x in runs)/1e9
            dbs[n][a]=median(sum(x) for x in runs)/1e9
        total.update(dbs[n])
    assert len(seen)==1119500
    out=dict(queries=100000,checks=900000,sqlite=data['sqlite'],total=total,setup=setup,
             tree_vs_rule=compare(dbs,'rule','tree'),tree_vs_walk=compare(dbs,'walk','tree'),
             rule_vs_walk=compare(dbs,'walk','rule'),compile_s=spec['compile_ns']/1e9,
             fit_s=spec['fit_ns']/1e9,development_s=spec['development_ns']/1e9,
             savings_with_fit_pct=pct(total['rule'],total['tree']+spec['fit_ns']/1e9),
             larger=sum(v>3500 for v in sizes.values()),sizes=sizes,dbs=dbs)
    (ROOT/'route_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='dbs'}))


if __name__=='__main__':
    main()
