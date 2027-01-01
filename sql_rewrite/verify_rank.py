"""Second audit of latency and order, independent of the report modules."""
import gzip
import json
from collections import defaultdict
from pathlib import Path
from decimal import Decimal
import random

ROOT=Path(__file__).resolve().parents[1]/'results/sql_selector/blind/rank'


def central(xs):
    s=sorted(xs)
    return (s[len(s)//2]+s[(len(s)-1)//2])/Decimal(2)


def audit():
    if not __debug__:
        raise RuntimeError('Requires assertions')
    seen=set()
    output={}
    for label,path,arm,baseline in [('summary','v2/rank','model','rule'),
                                    ('controls_summary','controls/controls','shared','vector'),
                                    ('walk_summary','walk/walk','walk','replicated'),
                                    ('route_summary','route/route','tree','rule'),
                                    ('bins_summary','bins/bins','tree','hybrid')]:
        with gzip.open(ROOT/(path+'.json.gz')) as f:
            raw=json.load(f)
        prior=json.loads((ROOT/(label+'.json')).read_text())
        costs=defaultdict(list)
        checks=count=0
        assert len(raw['dbs'])==30
        for db in raw['dbs'].values():
            for h in db['hashes']:
                assert h not in seen
                seen.add(h)
                count+=1
            for method,trials in db['times'].items():
                totals=[]
                for a,b,c in trials:
                    assert a>0 and b>0 and c>0
                    totals.append(Decimal(a)+b+c)
                    checks+=len(db['hashes'])
                costs[method].append(central(totals))
            for method,(choice,ns) in db.get('choices',{}).items():
                costs[method].append(costs[choice][-1]+ns)
        assert count==100000
        for method,x in costs.items():
            assert len(x)==30
            seconds=float(sum(x)/10**9)
            assert abs(seconds-(prior.get('seconds') or prior.get('total_s') or prior['total'])[method])<1e-9
        base=[float(x) for x in costs[baseline]]
        chosen=[float(x) for x in costs[arm]]
        delta=100*(1-sum(chosen)/sum(base))
        rng=random.Random(41)
        boots=[]
        for _ in range(12000):
            indices=[rng.randrange(30) for j in range(30)]
            boots.append(100*(1-sum(chosen[i] for i in indices)/sum(base[i] for i in indices)))
        boots.sort()
        out=dict(contrast=f"{arm} vs {baseline}",savings_pct=delta,
                 paired_ci=[boots[299],boots[11699]],checks=checks,queries=count)
        output[path]=out
        print(path,out)
    assert len(seen)==500000
    from .rank_report import prior as previous_signatures
    assert seen.isdisjoint(previous_signatures())
    (ROOT/'verification.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    audit()
