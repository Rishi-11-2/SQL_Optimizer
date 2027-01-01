"""Benchmark full ordered copies against one indirect sort permutation per field."""
from contextlib import closing
import ctypes as ct
import gzip
import json
import random
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock

from .rank_controls import parse, load, panel, SEEDS, OUT, queries, check, fetch, signature

CODE = r"""
#include <stdint.h>
#include <stddef.h>
static inline int passes(double value, int op, double bound) {
    return op==0 ? value<=bound : op==1 ? value>=bound : value==bound;
}
/* Python supplies aligned contiguous arrays, owned for the whole call.
   NaNs never match, even on equality. Do not use fast-math. */
int top(const double *x, const double *y, const uint16_t *order,
        double vx, double vy, int ox, int oy, int n, int k, int desc,
        int mode, uint16_t *out) {
    if (!x || !y || !order || !out || n<1 || n>4096 || k<1 || k>n) return -1;
    int hits=0;
    uint8_t flags[4096];
    if (mode==2) {
        for (int i=0;i<n;i++)
            flags[i]=passes(x[i],ox,vx) & passes(y[i],oy,vy);
    }
    for (int t=0;t<n;t++) {
        int pos=desc ? n-t-1 : t;
        int i=order[pos];
        if (i>=n) return -1;
        int j=mode==0 ? pos : i;
        int accept=mode==2 ? flags[i] : (passes(x[j],ox,vx) & passes(y[j],oy,vy));
        if (accept) {
            out[hits++]=i;
            if (hits==k) break;
        }
    }
    return hits;
}
"""
MODES=('numpy','replicated','walk','flags')
OPS={'<=':0,'>=':1,'=':2}


def library(folder):
    path=Path(folder)/'walk.so'
    subprocess.run(['gcc','-std=c11','-O3','-march=native','-fPIC','-shared','-x','c','-','-o',str(path)],
                   input=CODE,text=True,check=True)
    lib=ct.CDLL(str(path))
    lib.top.argtypes=[ct.c_void_p]*3+[ct.c_double]*2+[ct.c_int]*6+[ct.c_void_p]
    lib.top.restype=ct.c_int
    return lib


class Walk:
    def __init__(self,db,tables,mode,lib):
        import numpy as np
        self.np,self.db,self.tables,self.mode,self.lib=np,db,tables,mode,lib
        self.ops={"=":np.equal, "<=":np.less_equal, ">=":np.greater_equal}
        self.cols={}
        self.n=None
        for t,fields in tables.items():
            rows=db.execute(f"SELECT rid,{','.join(fields)} FROM {t} ORDER BY rid").fetchall()
            if self.n is None:
                self.n=len(rows)
            if not (1<=self.n<=4096 and len(rows)==self.n and all(r[0]==i for i,r in enumerate(rows,1))):
                raise ValueError("Invalid row IDs")
            self.cols.update(zip(fields,list(zip(*rows))[1:]))
        vectors={k:np.array(v,dtype=np.float64) for k,v in self.cols.items()}
        if any(np.isinf(v).any() for v in vectors.values()):
            raise ValueError("Only finite numeric fields and NULL are supported")
        self.cols['rid']=range(1,self.n+1)
        self.by_order={}
        self.addresses={}
        self.out=(ct.c_uint16*self.n)()
        self.nbytes=0
        replicated=mode in ('replicated','numpy')
        if not replicated:
            self.nbytes=sum(v.nbytes for v in vectors.values())
        for z,col in vectors.items():
            order=np.argsort(np.where(np.isnan(col),-np.inf,col),kind="stable").astype(np.uint16)
            values={k:v[order] for k,v in vectors.items() if k!=z} if replicated else vectors
            self.by_order[z]=order,values
            self.addresses[z]=(order.ctypes.data,{k:v.ctypes.data for k,v in values.items()})
            self.nbytes+=order.nbytes
            if replicated:
                self.nbytes+=sum(v.nbytes for v in values.values())
        self.native_mode=MODES.index(mode)-1

    def read(self,q):
        m,names=parse(q,self.tables)
        vx,vy=self.db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
        x,y,z,ox,oy=(m[key] for key in ('x','y','z','ap','bp'))
        desc=m['direction']=='DESC'
        k=min(self.n,int(m['k']))
        if self.mode=='numpy':
            order,values=self.by_order[z]
            mask=self.ops[ox](values[x],vx) & self.ops[oy](values[y],vy)
            ranks=self.np.flatnonzero(mask)
            if desc:
                ranks=ranks[::-1]
            ids=order[ranks[:k]].tolist()
        else:
            ptr,addrs=self.addresses[z]
            length=self.lib.top(addrs[x],addrs[y],ptr,vx,vy,OPS[ox],OPS[oy],
                                self.n,k,desc,self.native_mode,self.out)
            if not 0<=length<=k:
                raise ValueError("Invalid count")
            ids=self.out[:length]
        return names,list(zip(*(map(self.cols[c].__getitem__,ids) for c in names)))


def run(payload):
    import numpy as np
    c=payload['catalog']
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    rng=random.Random(61007)
    with tempfile.TemporaryDirectory() as folder:
        t=clock()
        lib=library(folder)
        results=dict(compile_ns=clock()-t,sqlite=sqlite3.sqlite_version,numpy=np.__version__,dbs={})
        for idx,n in enumerate(names):
            db,tables=load(n,c[n])
            with closing(db):
                count=3333+int(idx<10)
                skip=6666+2*int(idx%15<5)+8*count
                batch=[q for i,q in queries(db,tables,n,skip+2*count,True) if i>skip and ' ORDER BY ' in q]
                assert len(batch)==count
                rng.shuffle(batch)
                refs=[fetch(db,q) for q in batch]
                modes=rng.sample(MODES,4)
                design=[[modes[(i+j)%4] for j in (0,1,3,2)] for i in range(4)]
                rng.shuffle(design)
                times={m:[] for m in modes}
                memory={}
                for row in design:
                    for mode in row:
                        start=clock()
                        policy=Walk(db,tables,mode,lib)
                        built=clock()
                        out=[policy.read(q) for q in batch]
                        read=clock()
                        memory[mode]=policy.nbytes
                        del policy
                        end=clock()
                        check(refs,out)
                        del out
                        times[mode].append([built-start,read-built,end-read])
                results['dbs'][n]=dict(sha=c[n]['sha'],times=times,order=design,memory=memory,
                                       hashes=[signature(q) for q in batch])
                print(idx,n,count,flush=True)
    with gzip.open(OUT/'walk.json.gz','wt') as f:
        json.dump(results,f)


if __name__=='__main__':
    from .blind_package import BLIND,ROOT,read,write_script,MODULES
    modules=MODULES+['open_model','dispatch','dispatch_eval','blind_eval','limit_gate','limit_eval',
                     'rank_index','rank_snapshot','rank_experiment','rank_controls']
    slug='sql-rank-walk'
    path=ROOT/'kaggle/out'/slug
    path.mkdir(exist_ok=True,parents=True)
    write_script(path,'rishichowdhury11',slug,'Sql Rank Walk',modules,'rank_walk',
                 dict(catalog=read(BLIND/'catalog.json')),[],True)
