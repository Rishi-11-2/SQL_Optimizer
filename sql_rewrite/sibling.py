"""Screen alternate join orders on real one-to-many question and answer links."""
from collections import Counter
import json
import random
import sqlite3
from time import perf_counter_ns as clock

from .arrival import OUT, digest, read
from .arrival_sources import TRAIN, PILOT
from .sibling_stats import Stats

# Inner joins make predicate motion legal. A and B are different answers.
TABLES = {
    'P': 'questions p CROSS JOIN answers a INDEXED BY by_parent CROSS JOIN answers b INDEXED BY by_score',
    'A': 'answers a NOT INDEXED CROSS JOIN questions p CROSS JOIN answers b INDEXED BY by_score',
    'native': 'questions p JOIN answers a JOIN answers b',
}
SQL = {k: 'SELECT count(*) FROM '+v+"""
 WHERE a.parent=p.id AND b.parent=p.id AND a.id<>b.id
 AND p.id BETWEEN ? AND ? AND p.score>=?
 AND a.id BETWEEN ? AND ? AND a.score>=? AND b.score>=?""" for k,v in TABLES.items()}


def queries(rows, n, seed):
    """Two independent widths, half with a shared cursor to include local joins."""
    top = rows[-1][0]
    rng = random.Random(seed)
    result = {}
    def window(anchor):
        width = max(1, round(top*10**rng.uniform(-2.6, -.5)))
        start = max(1, min(top-width+1, anchor-rng.randrange(width)))
        return start, start+width-1
    def score():
        return rng.choice((-1, 0, 1, 2, 5, 10))
    for _ in range(n*10):
        center = rng.randint(1, top)
        lo, hi = window(center)
        start, end = window(center if rng.getrandbits(1) else rng.randint(1, top))
        result[lo, hi, score(), start, end, score(), score()] = None
        if len(result)==n:
            return list(result)
    raise ValueError("insufficient distinct parameters")


class Snapshot:
    def __init__(self, rows):
        self.questions = [(i,s) for i,p,s,k in rows if k==1]
        self.answers = [(i,p,s) for i,p,s,k in rows if k==2 and p is not None]
        c = self.db = sqlite3.connect(':memory:')
        c.execute('CREATE TABLE questions(id INTEGER PRIMARY KEY, score INTEGER)')
        c.execute('CREATE TABLE answers(id INTEGER PRIMARY KEY, parent INTEGER, score INTEGER)')
        c.executemany('INSERT INTO questions VALUES(?,?)', self.questions)
        c.executemany('INSERT INTO answers VALUES(?,?,?)', self.answers)
        c.executescript('CREATE INDEX by_parent ON answers(parent,id,score);'
                        'CREATE INDEX by_score ON answers(parent,score,id); ANALYZE;')
        c.execute('PRAGMA query_only=ON')

    def run(self, path, q):
        return self.db.execute(SQL[path], q).fetchone()[0]


def tune(records):
    """Search every threshold of the analytic cost ratio, including fixed choices."""
    costs = Counter()
    loss = 0
    for ratio, p, a in records:
        loss += a
        costs[ratio] += p-a
    best = loss, -1.
    for ratio, difference in sorted(costs.items()):
        loss += difference
        best = min(best, (loss, ratio))
    return best[1]


def measure(rows, n, seed, repeats):
    t = clock()
    snap = Snapshot(rows)
    build = clock()-t
    t = clock()
    stats = Stats(snap.questions, snap.answers)
    setup = clock()-t
    panel = queries(rows, n, seed)
    plans = {k:[r[3] for r in snap.db.execute('EXPLAIN QUERY PLAN '+sql,panel[0])]
             for k,sql in SQL.items()}
    rng = random.Random(seed+100)
    records = []
    for q in panel:
        start = clock()
        x = stats.features(q)
        ratio = x[0]/max(x[1],1.e-9)
        overhead = clock()-start
        order = list(SQL)
        rng.shuffle(order)
        times = []
        counts = set()
        for i in range(repeats):
            costs = {}
            for k in order:
                t = clock()
                val = snap.run(k,q)
                costs[k] = clock()-t
                counts.add(val)
            times.append(costs)
            order.reverse()
        if len(counts)!=1:
            raise ValueError((q,counts))
        records.append((q,ratio,overhead,times,counts.pop()))
    snap.db.close()
    return records, dict(build=build, stats=setup, plans=plans, queries=digest(panel))


def score(records, metadata, threshold):
    totals = Counter()
    for q,ratio,overhead,pair,count in records:
        assert len(pair)==2
        for chooser, timing in (pair,pair[::-1]):
            for path,ns in timing.items():
                totals[path] += ns
            totals['rule'] += timing['P' if ratio<=threshold else 'A'] + overhead
            totals['replay'] += timing[min(('P','A'),key=chooser.get)] + overhead
            totals['minimum'] += min(timing['P'], timing['A'])
            totals['features'] += overhead
    out = {k:v/2 for k,v in totals.items()}
    for k in ('rule','replay'):
        out[k] += metadata['stats']
    for k in ('P','A','native','rule','replay','minimum'):
        out[k] += metadata['build']
    return out


def pilot(sources):
    train = []
    details = {}
    for i, site in enumerate(TRAIN):
        records, meta = measure(read(site,sources), 256, 774100+i, 1)
        train.extend((r,t[0]['P'],t[0]['A']) for _,r,_,t,_ in records)
        details[site] = meta
    threshold = tune(train)
    totals = Counter()
    for i, site in enumerate(PILOT):
        records, meta = measure(read(site,sources), 2000, 804201+i, 2)
        costs = score(records,meta,threshold)
        totals.update(costs)
        details[site] = dict(**meta, ns=costs, nonempty=sum(c>0 for *_,c in records))
        (OUT/(site+'.json')).write_text(json.dumps(records))
    ref = min(totals[p] for p in ('P','A','native','rule'))
    summary = dict(sqlite=sqlite3.sqlite_version, threshold=threshold, sites=details,
                   train_ns=train, ns=dict(totals), replay_saving=1-totals['replay']/ref,
                   optimistic_saving=1-totals['minimum']/ref)
    (OUT/'pilot.json').write_text(json.dumps(summary,indent=2))
    print(threshold,totals,summary['replay_saving'],flush=True)
