"""Stronger execution controls for the immutable ordered fixtures only."""
from contextlib import closing
import gzip, json, random, sqlite3
from time import perf_counter_ns as clock

from .rank_experiment import load
from .rank_snapshot import Snapshot
from .cost_model import COL, FORM, PLAIN
from .layout_work import fetch, check, queries, signature
from .open_data import OUT
from .blind_eval import panel, SEEDS


def parse(q,tables):
    m=FORM.fullmatch(q)
    if not m or not m['z'] or not PLAIN.fullmatch(m['proj']):
        raise ValueError(q)
    a,b=m['a'],m['b']
    fields=COL.findall(m['proj'])
    if (a==b or m['z'] in (m['x'],m['y'])
            or m['x'] not in tables[a] or m['y'] not in tables[b] or m['z'] not in tables[a]
            or any(c!='rid' and c not in tables[a if t=='a' else b] for t,c in fields)):
        raise ValueError(q)
    return m,tuple(c for _,c in fields)


class Vector:
    """Two contiguous comparisons over rows already stored in the requested order."""
    def __init__(self,db,tables):
        import numpy as np
        self.np=np
        self.db,self.tables=db,tables
        self.ops={"=":np.equal, "<=":np.less_equal, ">=":np.greater_equal}
        self.cols={}
        for t,fields in tables.items():
            rows=db.execute(f"SELECT {','.join(fields)} FROM {t} ORDER BY rid").fetchall()
            self.cols.update(zip(fields,zip(*rows)))
        arrays={k:np.array(v,dtype=np.float64) for k,v in self.cols.items()}
        self.by_order={}
        for z,col in arrays.items():
            order=np.argsort(np.where(np.isnan(col),-np.inf,col),kind="stable")
            self.by_order[z]=order,{k:v[order] for k,v in arrays.items() if k!=z}
        self.cols["rid"]=range(1,len(rows)+1)

    def read(self,q):
        m,names=parse(q,self.tables)
        vx,vy=self.db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
        order,values=self.by_order[m['z']]
        mask=self.ops[m['ap']](values[m['x']],vx) & self.ops[m['bp']](values[m['y']],vy)
        indices=self.np.flatnonzero(mask)
        if m['direction']=='DESC':
            indices=indices[::-1]
        ids=order[indices[:int(m['k'])]].tolist()
        cols=[self.cols[c] for c in names]
        return names,[tuple(v[i] for v in cols) for i in ids]


class Wide:
    """Build and index an in-memory temp table on our private disposable fixture."""
    def __init__(self,db,tables):
        self.db,self.tables=db,tables
        a,b=tables
        fields=tables[a]+tables[b]
        db.execute("PRAGMA query_only=OFF")
        try:
            db.execute("CREATE TEMP TABLE wide(rid INTEGER PRIMARY KEY,"+
                       ",".join(c+" REAL" for c in fields)+")")
            db.execute(f"INSERT INTO wide SELECT rid,{','.join(fields)} FROM {a} JOIN {b} USING(rid)")
            for c in fields:
                db.execute(f"CREATE INDEX temp.idx_{c} ON wide({c})")
            db.execute("ANALYZE temp.wide")
            db.commit()
        finally:
            db.execute("PRAGMA query_only=ON")

    def read(self,q):
        m,names=parse(q,self.tables)
        tail=m['tail'].replace('a.','').replace('b.','')
        return fetch(self.db,f"SELECT {','.join(names)} FROM wide {tail}")

    def close(self):
        self.db.execute("PRAGMA query_only=OFF")
        try:
            self.db.execute("DROP TABLE temp.wide")
        finally:
            self.db.execute("PRAGMA query_only=ON")


def trial(db,tables,batch,rng):
    modes=['shared','unpruned','wide','vector']
    ref=[fetch(db,q) for q in batch]
    results={m:[] for m in modes}
    rng.shuffle(modes)
    # Balanced for position and first-order carry-over.
    design=[[modes[(i+j)%4] for j in (0,1,3,2)] for i in range(4)]
    rng.shuffle(design)
    for row in design:
        for m in row:
            t=clock()
            if m=='wide':
                policy=Wide(db,tables)
            elif m=='vector':
                policy=Vector(db,tables)
            else:
                policy=Snapshot(db,tables,m)
            built=clock()
            out=[policy.read(q) for q in batch]
            read=clock()
            if m=='wide':
                policy.close()
            del policy
            end=clock()
            check(ref,out)
            del out
            results[m].append([built-t,read-built,end-read])
    return dict(times=results,order=design,hashes=[signature(q) for q in batch])


def run(payload):
    import numpy as np
    c=payload['catalog']
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    rng=random.Random(19332)
    results=dict(sqlite=sqlite3.sqlite_version,numpy=np.__version__,dbs={})
    for idx,n in enumerate(names):
        db,tables=load(n,c[n])
        with closing(db):
            count=3333+int(idx<10)
            skip=6666+2*int(idx%15<5)+6*count
            batch=[q for i,q in queries(db,tables,n,skip+2*count,True) if i>skip and ' ORDER BY ' in q]
            assert len(batch)==count
            rng.shuffle(batch)
            data=trial(db,tables,batch,rng)
            data.update(sha=c[n]['sha'])
            results['dbs'][n]=data
            print(idx,n,count,flush=True)
    with gzip.open(OUT/'controls.json.gz','wt') as f:
        json.dump(results,f)


if __name__=='__main__':
    from .blind_package import BLIND,ROOT,read,write_script,MODULES
    modules=MODULES+['open_model','dispatch','dispatch_eval','blind_eval','limit_gate','limit_eval',
                     'rank_index','rank_snapshot','rank_experiment']
    slug='sql-rank-controls'
    path=ROOT/'kaggle/out'/slug
    path.mkdir(exist_ok=True,parents=True)
    write_script(path,'legend1112',slug,'Sql Rank Controls',modules,'rank_controls',
                 dict(catalog=read(BLIND/'catalog.json')),[],True)
