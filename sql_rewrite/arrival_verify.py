"""Rebuild counts and totals from per-call traces. No imports from the model or scorer."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import random
import statistics

ROOT=Path(__file__).resolve().parents[1]/'results/sql_selector/arrival'


def get(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def samples(data,off_a,off_b):
    """Alternative clustered resampling seed and nearest-rank intervals."""
    gen=random.Random(314159)
    boot=[]
    for _ in range(12000):
        pairs=gen.choices(data,k=len(data))
        boot.append(1-(off_a+sum(a for a,b in pairs))/(off_b+sum(b for a,b in pairs)))
    boot.sort()
    return [boot[300],boot[11699]]


def verify(root=ROOT):
    if not __debug__:
        raise ValueError('This audit requires Python assertions')
    test=root/'test'
    manifest=get(test/'manifest.json')
    qs=get(test/'queries.json')
    source=get(root/'data/sources.json')
    train=get(root/'train/training.json')
    labels=get(root/'train/labels.json')
    assert set(labels)=={'real','extra','shifted'} and all(len(v)==2048 for v in labels.values())
    flips=0
    for x,y in zip(labels['real'],labels['shifted']):
        assert all(x[0][k]==y[0][k] for k in (1,3,7,10,11,12,13,14,15,16,17))
        flips+=(x[2]['ordered']<x[2]['filtered'])!=(y[2]['ordered']<y[2]['filtered'])
    assert flips==sum(s['flips'] for s in train['sites'].values())
    report=get(test/'report.json')
    assert manifest['queries']==digest(qs) and manifest['n']==100000
    assert set(qs)==set('boardgames chess gardening linguistics earthscience emacs aviation pets outdoors fitness'.split())
    assert len(set(source))==len({s['numeric_sha'] for s in source.values()})==20
    assert len(train['sites'])==8 and not set(train['sites']).intersection(qs)
    assert set(source)-set(qs)-set(train['sites'])=={'ham','cogsci'}
    assert all(len(group)==10000 for group in qs.values())
    assert len({tuple(q) for group in qs.values() for q in group})==100000
    assert all(q[-1]>=0 and q[-2]>=0 and q[0]<=q[1] for group in qs.values() for q in group)
    for arm,signature in manifest['policies'].items():
        assert sha256((root/'train'/(arm+'.policy')).read_bytes()).hexdigest()==signature
    arms=['rule','model','real','native','timeout']
    costs={a:[] for a in arms}
    calls={a:[] for a in arms}
    setup=Counter()
    actions={a:Counter() for a in arms}
    matched=defaultdict(lambda:[0,0,0])
    cross=Counter()
    empty=verified=0
    rows=[]
    for j,site in enumerate(qs):
        trace=get(test/(site+'.trace'))
        assert site==trace['db'] and sum(trace['sizes'].values())==10000
        empty+=trace['sizes'].get('0',0)
        blocks=trace['blocks']
        assert len(blocks)==10
        assert [v['arm'] for v in blocks[:5]]==[v['arm'] for v in reversed(blocks[5:])]
        replay=[]
        for cycle in (0,1):
            items=blocks[cycle*5:cycle*5+5]
            assert sorted(v['arm'] for v in items)==sorted(arms)
            perm=list(range(10000))
            random.Random(manifest['seed']+cycle*80+j).shuffle(perm)
            expected=digest(perm)
            for b in items:
                arm=b['arm']
                assert b['order_hash']==expected and b['cycle']==cycle
                assert b['total_ns']==b['loop_ns']+b['setup_ns']+b['close_ns']
                assert len(b['calls_ns'])==len(b['decisions'])==b['verified']==10000
                assert sum(b['calls_ns'])<=b['loop_ns'] and min(b['calls_ns'])>0
                assert Counter(b['decisions'])==Counter({k[0]:v for k,v in b['actions'].items()})
                verified+=b['verified']
                actions[arm].update(b['actions'])
                setup[arm]+=b['setup_ns']+b['close_ns']
                calls[arm].extend(b['calls_ns'])
            rule=next(b for b in items if b['arm']=='rule')
            model=next(b for b in items if b['arm']=='model')
            aligned={a:[0]*len(perm) for a in arms}
            for b in items:
                for idx,t in zip(perm,b['calls_ns']):
                    aligned[b['arm']][idx]=t
            replay.append(aligned)
            for i,(a,b) in enumerate(zip(rule['decisions'],model['decisions'])):
                category=matched[a+'->'+b]
                category[0]+=1
                category[1]+=rule['calls_ns'][i]
                category[2]+=model['calls_ns'][i]
        # Exploratory paired replay. No fitting or tuning uses these readings.
        for learn,score in (replay,replay[::-1]):
            for i in range(10000):
                cross['rule']+=score['rule'][i]
                for key,menu in [('all',arms),('pair',['rule','model'])]:
                    pick=min(menu,key=lambda a:learn[a][i])
                    cross[key]+=score[pick][i]
        row={'site':site}
        for a in arms:
            pair=[b['total_ns']/1e9 for b in blocks if b['arm']==a]
            orig=report['records'][j]
            assert orig['db']==site and orig['verified']==orig['n']==10000
            assert all(math.isclose(v,w) for v,w in zip(orig['times'][a],pair))
            row[a]=statistics.mean(pair)
            costs[a].append(row[a])
        rows.append(row)
    assert verified==1000000
    common,extra,rotated=map(sum,zip(*train['durations']))
    fitted=dict(rule=common+extra+train['rule_fit'],model=common+rotated+train['model_fit']+train['ml_import'],
                real=common+extra+train['real_fit']+train['ml_import'])
    acq=sum(s['seconds'] for s in source.values())
    off={a:acq+train['pilot']['seconds']+fitted[a] if a in fitted else
         sum(source[name]['seconds'] for name in qs) for a in arms}
    stats={}
    for a in arms:
        net=sum(costs[a])
        total=off[a]+net
        assert math.isclose(report['audit']['arms'][a]['all_in_s'],total)
        ordered=sorted(calls[a])
        stats[a]=dict(total_s=total,deploy_s=net,offline_s=off[a],setup_close_s=setup[a]/2e9,
                      p50_us=statistics.median(ordered)/1000,p99_us=ordered[197999]/1000,
                      actions=actions[a])
    comparisons={}
    for a in ('rule','real','native','timeout'):
        pairs=list(zip(costs['model'],costs[a]))
        comparisons[a]=dict(gain=1-stats['model']['total_s']/stats[a]['total_s'],
                            deployment_gain=1-stats['model']['deploy_s']/stats[a]['deploy_s'],
                            ci=samples(pairs,off['model'],off[a]),deploy_ci=samples(pairs,0,0))
    assert math.isclose(comparisons['rule']['gain'],report['audit']['primary']['gain'])
    passed=comparisons['rule']['gain']>=.1 and report['audit']['bootstrap_ci']['lower']>0
    assert passed==report['audit']['criterion']['passed']
    return dict(verified=verified,empty=empty,training_flips=flips,results=stats,vs=comparisons,per_site=rows,
                cross_pass_call_s={k:x/2e9 for k,x in cross.items()},
                cross_pass_gain={k:1-cross[k]/cross['rule'] for k in ('all','pair')},
                by_decision={k:dict(n=n,rule_s=a/2e9,model_s=b/2e9)
                             for k,(n,a,b) in matched.items()},passed=passed)


if __name__=='__main__':
    result=verify()
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['vs'],result['passed'])
