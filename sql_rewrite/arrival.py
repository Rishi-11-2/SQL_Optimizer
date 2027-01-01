"""Ordered join cost experiment on immutable numeric projections of SEqlite."""
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

clock = time.perf_counter
OUT = Path('/kaggle/working')
BINS = 32
STRIDE = 6
NONE = -10**9
SCORES = (NONE,0,2,5)
ARMS = ('rule','model','real','native','timeout')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',',':'),sort_keys=True).encode()).hexdigest()


def read(name, sources):
    f = next(Path('/kaggle/input').rglob(name+'.posts'))
    data = f.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sources[name]['numeric_sha']
    return json.loads(data)


def rotate(rows):
    """Permute only training answers. Keep membership in every cursor region."""
    result = [list(r) for r in rows]
    size = (rows[-1][0]+1+3)//4
    for j in range(4):
        ids = [i for i,r in enumerate(rows) if r[3]==2 and r[0]//size==j]
        delta = len(ids)//2
        for a,b in zip(ids,ids[delta:]+ids[:delta]):
            result[a][1:3] = rows[b][1:3]
    return result


def generate(rows, n, seed, test):
    """Template holdout. Train with one vote predicate, test with two."""
    rng = random.Random(seed)
    top = rows[-1][0]+1
    offset = (top+3)//4
    queries = {}
    while len(queries)<n:
        width = max(4,round(top*10**rng.uniform(-2.65,-.48)))
        lo = rng.randrange(1, top-width)
        rev = rng.randrange(2)
        block = rng.randrange(3)
        cursor = (4-block)*offset-1 if rev else block*offset
        k = rng.choice([1,3,5,10,20,40])
        p = rng.choice(SCORES[1:])
        a = rng.choice(SCORES[1:])
        if not test:
            if rng.randrange(2):
                p = NONE
            else:
                a = NONE
        queries[(lo,lo+width-1,cursor,k,rev,p,a)] = True
    return list(queries)


def sql(path, q):
    lo, hi, cursor, k, rev, parent, child = q
    tables = {'ordered':'posts a NOT INDEXED CROSS JOIN posts p',
              'filtered':'posts p CROSS JOIN posts a INDEXED BY replies',
              'native':'posts a JOIN posts p'}[path]
    where = ['a.parent=p.id','a.kind=2','p.kind=1','p.id BETWEEN ? AND ?',
             'a.id<=?' if rev else 'a.id>=?']
    args = [lo,hi,cursor]
    if parent!=NONE:
        where.append('p.score>=?')
        args.append(parent)
    if child!=NONE:
        where.append('a.score>=?')
        args.append(child)
    args.append(k)
    stmt = ('SELECT a.id,p.id,a.score,p.score FROM '+tables+' WHERE '+' AND '.join(where)
            +' ORDER BY a.id '+('DESC' if rev else 'ASC')+' LIMIT ?')
    return stmt, args


class Snapshot:
    def __init__(self, rows, features):
        c = self.db = sqlite3.connect(':memory:',cached_statements=128)
        c.execute('CREATE TABLE posts(id INTEGER PRIMARY KEY,parent INTEGER,score INTEGER,kind INTEGER)')
        c.executemany('INSERT INTO posts VALUES(?,?,?,?)',rows)
        c.execute('CREATE INDEX replies ON posts(parent,id)')
        c.execute('ANALYZE')
        c.commit()
        c.execute('PRAGMA query_only=ON')
        c.execute('BEGIN')
        self.n = len(rows)
        self.top = rows[-1][0]+1
        self.size = (self.top+BINS-1)//BINS
        if features:
            questions = {i:s for i,_,s,t in rows if t==1}
            self.samples = {(p,a):[[] for _ in range(BINS)] for p in SCORES for a in SCORES}
            for i,key,s,t in rows[::STRIDE]:
                if t==2 and key in questions:
                    for (p,a), bins in self.samples.items():
                        if questions[key]>=p and s>=a:
                            bins[i//self.size].append(key)
            for bins in self.samples.values():
                for keys in bins:
                    keys.sort()

    def close(self):
        self.db.close()
        self.__dict__.clear()

    def query(self, path, q):
        return self.db.execute(*sql(path,q)).fetchall()

    def explain(self, q):
        plans = {}
        for path in ('ordered','filtered','native'):
            stmt, args = sql(path,q)
            plans[path]=[r[-1] for r in self.db.execute('EXPLAIN QUERY PLAN '+stmt,args)]
        return plans

    def features(self, q):
        lo,hi,cursor,k,rev,p,a = q
        start = min(cursor//self.size,BINS-1)
        bins = self.samples[p,a]
        selected = range(start,-1,-1) if rev else range(start,BINS)
        counts = [(bisect_right(bins[j],hi)-bisect_left(bins[j],lo))*STRIDE for j in selected]
        total = sum(counts)
        first = counts[0]
        scanned = 0.
        need = k
        for hits in counts:
            if hits>=need:
                scanned += need/hits
                break
            need -= hits
            scanned += 1
        # Estimate the ordered scan length and the work of range lookup plus sorting.
        span = (hi-lo+1)/self.top
        n = self.n
        distance = scanned*n/BINS
        candidates = span*n
        fraction = (cursor+1)/self.top if rev else (self.top-cursor)/self.top
        return (distance,candidates,total,k,first,sum(counts[:4]),max(counts),n,
                distance/(candidates+1), total/k, fraction, span, rev, lo/self.top,hi/self.top,
                (lo-cursor)/self.top if not rev else (cursor-hi)/self.top,
                p if p!=NONE else -1, a if a!=NONE else -1,
                sum(1 for h in counts if h), counts[-1], k/(total+1))

    def ordered(self, q, x, decide):
        """One in-flight checkpoint. Never release a partial result."""
        con = self.db
        rows = []
        state = None
        cancel = False
        started = clock()
        # SQLite only approximates the VM interval. Do no database work in the callback.
        def progress():
            nonlocal state,cancel
            if state is None:
                done = len(rows)
                advance = abs(rows[-1][0]-q[2])/self.top if done else 0.
                state = x+(done, done/q[3], advance, (clock()-started)*1e6)
                cancel = decide(state)
            return int(cancel)
        stmt, args = sql('ordered',q)
        con.set_progress_handler(progress,4096)
        try:
            for r in con.execute(stmt,args):
                rows.append(r)
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_INTERRUPT or not cancel:
                raise
        finally:
            con.set_progress_handler(None,0)
        if cancel:
            rows = self.query('filtered',q)
        return rows, state, cancel


def tree_predict(nodes, x):
    i = 0
    while nodes[i][0]>=0:
        col, threshold, left, right = nodes[i]
        i = left if x[col] <= threshold else right
    return bool(nodes[i][1])


def rule_filter(x, knobs):
    dist, candidates, total, k = x[:4]
    ratio,sort,margin,bail,progress = knobs
    return dist > ratio*candidates + sort*total + margin


def rule_retry(x, knobs):
    dist, candidates, total, k = x[:4]
    ratio,sort,margin,bail,progress = knobs
    # Shrink the observed prefix rate toward the sampled rate.
    if bail == 0:
        return False
    visited = max(200., x[-2]*x[7])
    prior = k/max(dist,1)
    rate = (x[-4] + progress*prior)/(visited+progress)
    left = min(max(0.,x[7]*x[10]-visited), (k-x[-4])/max(rate,1e-8))
    return left > bail*(ratio*candidates + sort*total + margin)


def execute(s, q, arm, policy):
    if arm=='native':
        return s.query('native',q), 'native'
    if arm=='timeout':
        out,state,retry = s.ordered(q,(),lambda _: True)
    else:
        x = s.features(q)
        if arm=='rule':
            filtered = rule_filter(x,policy)
            decide = lambda z: rule_retry(z,policy)
        else:
            filtered = tree_predict(policy[0],x)
            decide = lambda z: tree_predict(policy[1],z)
        if filtered:
            return s.query('filtered',q), 'filtered'
        if arm=='rule' and policy[3]==0:
            return s.query('ordered',q), 'ordered'
        out,state,retry = s.ordered(q,x,decide)
    return out, 'retry' if retry else ('continue' if state else 'early')


def verify(actual, expected):
    assert actual == expected and all(
        all(type(v) is int for v in r) for r in actual), (actual[:2],expected[:2])
