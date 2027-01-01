"""A bounded prefix probe followed by a residual scan, sparse filter or shared bitmap."""
import ctypes as ct
import math
import subprocess
from pathlib import Path
from .rank_route import Policy, Column, CODE as ROUTE

# Reuse the exact baseline comparator, binary search and struct definition.
CODE = ROUTE.split('int route(')[0] + r"""
static void prefix(const Col *c, int point, int n, const uint64_t *table,
                   uint64_t *dst, int w) {
    int step=(n+63)/64, b=(point+step/2)/step;
    int index=b*step; if(index>n) index=n;
    const uint64_t *src=table+b*w;
    for(int j=0;j<w;j++) dst[j]^=src[j];
    for(int j=point<index?point:index;j<(point<index?index:point);j++){
        int i=c->idx[j];
        dst[i>>6]^=UINT64_C(1)<<(i&63);
    }
}
static void span(Col *c,int l,int h,int n,const uint64_t *table,uint64_t *dst,int w) {
    memset(dst,0,w*8);
    prefix(c,l,n,table,dst,w); prefix(c,h,n,table,dst,w);
}
void init(Col *c,int n,uint64_t *table){
    int w=(n+63)/64,step=(n+63)/64;
    memset(table,0,w*8);
    for(int b=1;b<=64;b++){
        uint64_t *ptr=table+b*w;
        memcpy(ptr,ptr-w,w*8);
        for(int j=(b-1)*step;j<b*step && j<n;j++){
            int i=c->idx[j]; ptr[i>>6]|=UINT64_C(1)<<(i&63);
        }
    }
}
static int walk(Col*x,Col*y,Col*z,double vx,double vy,int ox,int oy,int n,int k,int rev,
                uint16_t*out,int start,int end,int hits) {
    for(int t=start;t<end;t++){
        int i=z->idx[rev?n-1-t:t];
        if(passes(x->v[i],ox,vx)&passes(y->v[i],oy,vy)){
            out[hits++]=i;
            if(hits==k)break;
        }
    }
    return hits;
}
int route(Col *x,Col *y,Col *z,double vx,double vy,int ox,int oy,
    int n,int k,int rev,int mode,uint16_t*out,const double *coef,double *stats,
    uint64_t *px,uint64_t *py){
    if(n<=0||n>16384||k<1||k>n||mode<0||mode>8)return -1;
    if(mode==0)return walk(x,y,z,vx,vy,ox,oy,n,k,rev,out,0,n,0);
    int probe=(mode==2||mode==3||mode>=6)?(n<64?n:64):0;
    int hits=probe?walk(x,y,z,vx,vy,ox,oy,n,k,rev,out,0,probe,0):0;
    if(hits==k){if(mode>=6)stats[0]=-1;return hits;}
    int l=ox==0?x->start:bound(x,n,vx,0);
    int h=ox==1?n:bound(x,n,vx,1);
    int l2=oy==0?y->start:bound(y,n,vy,0);
    int h2=oy==1?n:bound(y,n,vy,1);
    if(h-l>h2-l2){
        Col *c=x; x=y; y=c;
        uint64_t *p=px; px=py; py=p;
        int v=l; l=l2; l2=v; v=h; h=h2; h2=v;
        v=ox; ox=oy; oy=v; double d=vx; vx=vy; vy=d;
    }
    int m=h-l,b=h2-l2,w=(n+63)/64;
    double prior=(double)m*b/n/n;
    double depth=mode==1?(double)k*n*n/((double)m*b+1.):
        (k-hits)*(probe+64.)/(hits+64.*prior+0.01);
    if(depth>n-probe) depth=n-probe;
    double ratio=depth/(m+n/64.+1.);
    double f[]={ratio,depth/n,(double)m/n,(double)b/n,(double)k/n,n,m,k,rev,hits,prior};
    int path=0;
    if(mode==1) path=ratio>coef[0];
    else if(mode==2){
        if(ratio>coef[0])path=1;
        if(m>coef[1]*w && depth>coef[2]*w)path=2;
    } else if(mode==3){
        int node=0;
        for(int j=0;j<=6;j++){
            int col=(int)coef[4*node];
            if(col<0){path=(int)coef[4*node+1];break;}
            node=(int)coef[4*node+(f[col]<=coef[4*node+1]?2:3)];
        }
    } else if(mode>=6){path=mode-6;memcpy(stats,f,sizeof(f));}
    else path=mode==4?2:1;
    if(!path)return walk(x,y,z,vx,vy,ox,oy,n,k,rev,out,probe,n,hits);
    if(!m)return hits;
    uint64_t bits[256];
    if(path==2){
        uint64_t other[256];
        span(x,l,h,n,px,bits,w);
        span(y,l2,h2,n,py,other,w);
        for(int i=0;i<w;i++)bits[i]&=other[i];
        for(int t=probe;t<n;t++){
            int i=z->idx[rev?n-1-t:t];
            if((bits[i>>6]>>(i&63))&1){
                out[hits++]=i;if(hits==k)break;
            }
        }
    } else {
        memset(bits,0,w*8);
        for(int j=l;j<h;j++){
            int i=x->idx[j];
            if(passes(y->v[i],oy,vy)){
                int r=z->rank[i];
                if((rev?n-1-r:r)>=probe) bits[r>>6]|=UINT64_C(1)<<(r&63);
            }
        }
        for(int t=0;t<w;t++){
            int j=rev?w-1-t:t;
            uint64_t mask=bits[j];
            while(mask){
                int bit=rev?63-__builtin_clzll(mask):__builtin_ctzll(mask);
                out[hits++]=z->idx[j*64+bit];
                if(hits==k)return hits;
                mask^=UINT64_C(1)<<bit;
            }
        }
    }
    return hits;
}
"""


def compile_bins(tmp):
    path=Path(tmp)/'bins.so'
    subprocess.run(['gcc','-std=c11','-O3','-march=native','-fPIC','-shared','-x','c','-','-o',str(path)],
                   input=CODE,text=True,check=True)
    lib=ct.CDLL(str(path))
    lib.route.argtypes=[ct.POINTER(Column)]*3+[ct.c_double]*2+[ct.c_int]*6+[ct.c_void_p]*5
    lib.route.restype=ct.c_int
    lib.init.argtypes=[ct.POINTER(Column),ct.c_int,ct.c_void_p]
    lib.init.restype=None
    return lib


def validate(values):
    if not (4<=len(values)<=508 and len(values)%4==0 and all(math.isfinite(v) for v in values)):
        raise ValueError('Invalid tree')
    def visit(node,level):
        if level>6 or node not in range(len(values)//4):
            raise ValueError('Bad node')
        col,val,left,right=values[int(node)*4:int(node)*4+4]
        if col==-1 and val in (0,1,2):
            return
        if col not in range(11):
            raise ValueError('Invalid feature')
        visit(left,level+1)
        visit(right,level+1)
    visit(0,0)


class Bins(Policy):
    def __init__(self,db,tables,lib,mode,values):
        if mode not in range(6) or (mode in (1,2) and len(values)!=(1 if mode==1 else 3)):
            raise ValueError('Mode or coefficient count')
        if mode==3:
            validate(values)
        super().__init__(db,tables,lib,int(bool(mode)),[0.])
        self.mode=mode
        self.coef=(ct.c_double*len(values))(*values)
        self.bins=dict.fromkeys(self.ptr)
        if mode in (2,3,4):
            for c,p in self.ptr.items():
                table=(ct.c_uint64*(65*((self.n+63)//64)))()
                self.bins[c]=table
                lib.init(p,self.n,table)

    def prepare(self,q):
        from .rank_controls import parse
        from .rank_walk import OPS
        m,names=parse(q,self.tables)
        vx,vy=self.db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
        x,y=m['x'],m['y']
        args=(self.ptr[x],self.ptr[y],self.ptr[m['z']],vx,vy,OPS[m['ap']],OPS[m['bp']],
              self.n,min(self.n,int(m['k'])),m['direction']=='DESC')
        return names,args,(self.out,self.coef,self.stats,self.bins[x],self.bins[y])

    def read(self,q):
        names,args,tail=self.prepare(q)
        length=self.lib.route(*args,self.mode,*tail)
        if not 0<=length<=args[8]:
            raise ValueError('Invalid count')
        ids=self.out[:length]
        return names,list(zip(*(map(self.cols[c].__getitem__,ids) for c in names)))
