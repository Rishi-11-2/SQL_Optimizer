"""Audit the additional controls on the next disjoint 100k ordered block."""
from statistics import median
from collections import Counter
import gzip,json,sys
from itertools import permutations
from .rank_report import ROOT, prior
from .blind_report import read, BLIND, panel, SEEDS, compare


def main(walk=False):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    catalog=read(BLIND/'catalog.json')
    names=panel(catalog,SEEDS[0])+panel(catalog,SEEDS[1])
    seen=prior()
    with gzip.open(ROOT/'v2/rank.json.gz') as f:
        for x in json.load(f)['dbs'].values():
            seen.update(bytes.fromhex(h) for h in x['hashes'])
    assert len(seen)==819500
    if walk:
        with gzip.open(ROOT/'controls/controls.json.gz') as f:
            for x in json.load(f)['dbs'].values():
                seen.update(bytes.fromhex(h) for h in x['hashes'])
        assert len(seen)==919500
    label='walk' if walk else 'controls'
    with gzip.open(ROOT/label/(label+'.json.gz')) as f:
        data=json.load(f)
    assert set(data['dbs'])==set(names)
    arms={'walk','replicated','flags','numpy'} if walk else {'wide','shared','unpruned','vector'}
    times,setup=Counter(),Counter()
    by_db={}
    for idx,n in enumerate(names):
        d=data['dbs'][n]
        assert d['sha']==catalog[n]['sha'] and len(d['hashes'])==3333+int(idx<10)
        for h in d['hashes']:
            key=bytes.fromhex(h)
            assert len(key)==32 and key not in seen
            seen.add(key)
        order=d['order']
        assert len(order)==4 and all(len(o)==4 and set(o)==arms for o in order)
        assert all(set(o)==arms for o in zip(*order))
        assert Counter(e for o in order for e in zip(o,o[1:]))==Counter(permutations(arms,2))
        assert set(d['times'])==arms
        by_db[n]={}
        for a in sorted(arms):
            records=d['times'][a]
            assert len(records)==4 and all(len(v)==3 and min(v)>0 for v in records)
            by_db[n][a]=median(sum(v) for v in records)/1e9
            setup[a]+=median(v[0]+v[2] for v in records)/1e9
        times.update(by_db[n])
    assert len(seen)==919500+100000*walk
    target='walk' if walk else 'shared'
    out=dict(queries=100000,checks=1600000,seconds=times,setup_drop=setup,
             sqlite=data['sqlite'],numpy=data['numpy'],by_db=by_db)
    out[target+'_vs']={a:compare(by_db,a,target) for a in sorted(arms-{target})}
    if walk:
        memory={n:v['memory'] for n,v in data['dbs'].items()}
        for n,m in memory.items():
            w=min(12,len(catalog[n]['cols']))
            rows=catalog[n]['n']
            assert m['replicated']==m['numpy']==rows*w*(8*(w-1)+2)
            assert m['walk']==m['flags']==rows*w*10
        out['compile_s']=data['compile_ns']/1e9
        out['index_peak_bytes']={a:max(v[a] for v in memory.values()) for a in sorted(arms)}
        out['index_sum_bytes']={a:sum(v[a] for v in memory.values()) for a in sorted(arms)}
        out['with_compile_pct']=100*(1-(times['walk']+out['compile_s'])/times['numpy'])
    (ROOT/(label+'_summary.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='by_db'},indent=2))


if __name__=='__main__':
    main('--walk' in sys.argv)
