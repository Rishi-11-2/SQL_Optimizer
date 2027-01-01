"""Two native plans for each ordered query and a low-overhead routing decision."""
import ctypes as ct
import subprocess
from pathlib import Path
from .rank_controls import parse
from .rank_walk import OPS


CODE = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef struct { double *v; uint16_t *idx, *rank; int start; } Col;
static inline int passes(double x, int op, double bound) {
    return op==0 ? x<=bound : op==1 ? x>=bound : x==bound;
}
static int bound(Col *c,int n,double v,int upper) {
    int lo=c->start,hi=n;
    while(lo<hi){
        int mid=(lo+hi)>>1;
        double x=c->v[c->idx[mid]];
        if (x<v || (upper && x==v)) lo=mid+1;
        else hi=mid;
    }
    return lo;
}
int route(Col *x, Col *y, Col *z, double vx, double vy, int ox, int oy,
          int n, int k, int rev, int mode, uint16_t *out, const double *coef,double *stats) {
    if(n<=0 || n>16384 || k<1 || k>n) return -1;
    int l=0,h=n, use_filter=0;
    if(mode){
        l=ox==0 ? x->start : bound(x,n,vx,0);
        h=ox==1 ? n : bound(x,n,vx,1);
        int l2=oy==0 ? y->start : bound(y,n,vy,0);
        int h2=oy==1 ? n : bound(y,n,vy,1);
        int m=h-l,b=h2-l2;
        if(m>b){
            Col *tmp=x; x=y; y=tmp;
            double v=vx; vx=vy; vy=v;
            int op=ox; ox=oy; oy=op;
            l=l2; h=h2;
            int count=m; m=b; b=count;
        }
        double depth=(double)k*n*n/((double)m*b+1.);
        if(depth>n) depth=n;
        double ratio=depth/(m+n/64.+1.);
        double f[]={ratio,depth/n,(double)m/n,(double)b/n,(double)k/n,n,m,k,rev,ox==2,oy==2};
        if(mode==1) use_filter=ratio>coef[0];
        else if(mode==2) {
            int node=0;
            for(int j=0;j<=6;j++){
                int col=(int)coef[4*node];
                if(col<0){use_filter=(int)coef[4*node+1]; break;}
                node=(int)coef[4*node+(f[col]<=coef[4*node+1]?2:3)];
            }
        } else {
            use_filter=mode==4;
            memcpy(stats,f,sizeof(f));
        }
    }
    int hits=0;
    if(!use_filter){
        for(int t=0;t<n;t++){
            int i=z->idx[rev?n-1-t:t];
            if(passes(x->v[i],ox,vx) & passes(y->v[i],oy,vy)){
                out[hits++]=i;
                if(hits==k) break;
            }
        }
    } else {
        uint64_t bits[256];
        int words=(n+63)/64;
        memset(bits,0,words*sizeof(uint64_t));
        for(int j=l;j<h;j++){
            int i=x->idx[j];
            if(passes(y->v[i],oy,vy)){
                int r=z->rank[i];
                bits[r/64]|=UINT64_C(1)<<(r%64);
            }
        }
        for(int t=0;t<words;t++){
            int w=rev?words-1-t:t;
            uint64_t mask=bits[w];
            while(mask){
                int bit=rev?63-__builtin_clzll(mask):__builtin_ctzll(mask);
                out[hits++]=z->idx[w*64+bit];
                if(hits==k) return hits;
                mask^=UINT64_C(1)<<bit;
            }
        }
    }
    return hits;
}
"""


class Column(ct.Structure):
    _fields_=[('v',ct.c_void_p),('idx',ct.c_void_p),('rank',ct.c_void_p),('start',ct.c_int)]


def compile_routes(folder):
    path=Path(folder)/'route.so'
    subprocess.run(['gcc','-std=c11','-O3','-march=native','-fPIC','-shared','-x','c','-','-o',str(path)],
                   input=CODE,text=True,check=True)
    lib=ct.CDLL(str(path))
    lib.route.argtypes=[ct.POINTER(Column)]*3+[ct.c_double]*2+[ct.c_int]*6+[ct.c_void_p]*3
    lib.route.restype=ct.c_int
    return lib


def validate_tree(values):
    if len(values)%4 or len(values)>4*127:
        raise ValueError('Invalid tree size')
    def visit(node,level):
        if level>6 or not 0<=node<len(values)//4:
            raise ValueError('Invalid tree reference')
        col,value,left,right=values[4*node:4*node+4]
        if col==-1 and value in (0,1):
            return
        if col not in range(11) or left!=int(left) or right!=int(right):
            raise ValueError('Invalid split')
        visit(int(left),level+1)
        visit(int(right),level+1)
    visit(0,0)


class Policy:
    def __init__(self,db,tables,lib,mode,values):
        import numpy as np
        self.mode,self.lib,self.tables,self.db=mode,lib,tables,db
        if mode==2:
            validate_tree(values)
        if mode==1 and len(values)!=1:
            raise ValueError("Expected one rule threshold")
        self.coef=(ct.c_double*len(values))(*values)
        self.cols={}
        self.refs=[]
        self.ptr={}
        self.n=None
        for t,fields in tables.items():
            rows=db.execute(f"SELECT rid,{','.join(fields)} FROM {t} ORDER BY rid").fetchall()
            if self.n is None:
                self.n=len(rows)
            if not (1<=self.n<=16384 and len(rows)==self.n and all(r[0]==i for i,r in enumerate(rows,1))):
                raise ValueError("Invalid fixture")
            self.cols.update(zip(fields,list(zip(*rows))[1:]))
        for c,vals in self.cols.items():
            v=np.array(vals,dtype=np.float64)
            if np.isinf(v).any():
                raise ValueError("Nonfinite field")
            missing=np.isnan(v)
            idx=np.argsort(np.where(missing,-np.inf,v),kind='stable').astype(np.uint16)
            rank=np.empty_like(idx) if mode else None
            if mode:
                rank[idx]=np.arange(self.n,dtype=np.uint16)
            self.refs.append((v,idx,rank))
            self.ptr[c]=ct.pointer(Column(v.ctypes.data,idx.ctypes.data,
                                          rank.ctypes.data if mode else None,int(missing.sum())))
        self.cols["rid"]=range(1,self.n+1)
        self.out=(ct.c_uint16*self.n)()
        self.stats=(ct.c_double*11)()

    def args(self,q):
        m,names=parse(q,self.tables)
        vx,vy=self.db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
        return names,(self.ptr[m['x']],self.ptr[m['y']],self.ptr[m['z']],vx,vy,OPS[m['ap']],OPS[m['bp']],
                      self.n,min(self.n,int(m['k'])),m['direction']=='DESC')

    def read(self,q):
        names,args=self.args(q)
        count=self.lib.route(*args,self.mode,self.out,self.coef,self.stats)
        if not 0<=count<=args[8]:
            raise ValueError('Invalid count')
        ids=self.out[:count]
        return names,list(zip(*(map(self.cols[c].__getitem__,ids) for c in names)))
