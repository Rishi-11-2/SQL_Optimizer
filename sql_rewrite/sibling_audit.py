"""Recompute pilot totals and rule calibration without the benchmark driver."""
from pathlib import Path
import json
from collections import Counter
from .arrival import digest
from .arrival_sources import TRAIN, PILOT

ROOT = Path(__file__).resolve().parents[1]/'results/sql_selector/sibling'


def audit(root=ROOT):
    data = json.loads((root/'pilot.json').read_text())
    examples = data['train_ns']
    assert len(examples)==2048 and set(data['sites'])==set(TRAIN+PILOT)
    assert all(p>0 and a>0 and r>=0 for r,p,a in examples)
    def loss(cut):
        return sum(p if r<=cut else a for r,p,a in examples)
    best = min({-1.,*(r for r,_,_ in examples)},key=lambda cut:(loss(cut),cut))
    assert best==data['threshold']
    report = {}
    total = Counter()
    for site in PILOT:
        meta = data['sites'][site]
        rows = json.loads((root/(site+'.json')).read_text())
        panel = [q for q,*_ in rows]
        assert digest(panel)==meta['queries'] and len(set(map(tuple,panel)))==len(panel)==2000
        assert sum(r[-1]>0 for r in rows)==meta['nonempty']
        costs = Counter()
        counts = Counter()
        for q,ratio,ns,pair,n in rows:
            assert len(q)==7 and len(pair)==2 and n>=0 and ns>0
            assert all(set(t)=={'P','A','native'} and min(t.values())>0 for t in pair)
            counts['P' if ratio<=best else 'A'] += 1
            counts['agreements'] += (pair[0]['P']<=pair[0]['A'])==(pair[1]['P']<=pair[1]['A'])
            for j,t in enumerate(pair):
                other = pair[1-j]
                costs.update(t)
                costs['rule'] += ns + (t['P'] if ratio<=best else t['A'])
                costs['replay'] += ns + (t['P'] if other['P']<=other['A'] else t['A'])
                costs['minimum'] += min(t['P'],t['A'])
                costs['features'] += ns
        times = {k:v/2+(meta['build'] if k!='features' else 0)
                 +(meta['stats'] if k in ('rule','replay') else 0) for k,v in costs.items()}
        assert times==meta['ns']
        total.update(times)
        report[site] = dict(counts=counts,nonempty=meta['nonempty'],ns=times)
    assert dict(total)==data['ns']
    ref = min(total[k] for k in ('P','A','native','rule'))
    assert 1-total['replay']/ref==data['replay_saving']
    assert 1-total['minimum']/ref==data['optimistic_saving']
    report.update(total_ns=total, replay_saving=data['replay_saving'],
                  optimistic_saving=data['optimistic_saving'], screen_passed=data['replay_saving']>=.15)
    return report


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    result = json.dumps(audit(),indent=2)
    print(result)
    (ROOT/'audit.json').write_text(result+'\n')
