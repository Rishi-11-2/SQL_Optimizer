"""Separate policies for sorted early termination and full aggregation."""
import math
from .cost_model import Access,estimates,predict


def crossover(a,b,j,d,cb,la,lb,lz,n,k,params):
    probe,cover,cluster,sort,order=params
    left=a*(probe+1+cover*(1-cluster*la))
    right=b*(probe+1+cover*(1-cb)*(1-cluster*lb))
    scan_a=1+a*probe
    scan_b=1+b*probe
    first=d*(1+cover*(1-cluster*lz)+a*probe)*order
    best_left=min(left,scan_a)
    best_right=min(right,scan_b)
    best=min(best_left,best_right)
    return [first/(best+j*sort),best_left/best_right,left/scan_a,right/scan_b,
            first/(best+j*4),a,b,j,d,cb,la,lb,lz,n,k,j*n/k,d/(b+.001),
            d/(a+.001),a/b,first/best,k/n]

def signals(x):
    # Estimate relative work instead of adding separate index prices to every row.
    a,b,j,d,ca,cb,la,lb,lz,n,k=x[:11]
    p=a*(1+.65*(1-ca)*(1-la))
    q=b*(1+.65*(1-cb)*(1-lb))
    left=min(p,a+.18)
    right=min(q,b+.18)
    z=x+[p/q,left/right,p/(a+.18),q/(b+.18)]
    if k:
        first=d*(1-.45*lz+.9*a)
        z.extend([first/(min(left,right)+2*j),first/(min(left,right)+.5*j),
                  j*n/k,d/(a+.01),d/(b+.01),k/n])
    return z


class Specialists(Access):
    def __init__(self,db,tables,weights):
        super().__init__(db,tables,weights)
        if weights["topk"].get("kind")!="early":
            raise ValueError("Expected early-exit weights")
        self.route = prepare(weights["topk"]["tree"],self.m)

    def choose(self,sql,arm="model"):
        if arm not in ("rule","model"):
            raise ValueError(arm)
        parsed=self.analyze(sql,defer_rank=True)
        if parsed is None:
            return sql,-1
        m,x=parsed
        w=self.weights["topk" if m["z"] else "aggregate"]
        if m["z"]:
            p=ordered(x,self.route if arm=="model" else 5,w["params"],self.m)
            return self.render(m,p),p
        if arm=="model":
            p=predict(w["tree"],signals(x))
        elif arm=="rule":
            costs=estimates(x,w["params"])
            p=min(range(5),key=costs.__getitem__)
        else:
            raise ValueError(arm)
        if p==4 and not m["z"]:
            p=2
        return self.render(m,p),p


def prepare(node,m):
    if isinstance(node,int):
        return node
    j,v,l,r=node
    if j==3:
        v=math.floor(v*m)
    return (j,v,prepare(l,m),prepare(r,m))


def ordered(x,node,params,m):
    a,b,j,bits,cb,la,lb,lz,n,k,desc=x
    need=math.ceil(k*m/n)
    # A rank threshold is exactly a population count over a prefix, including
    # descending scans. If the sample lacks enough hits, depth defaults to 1.
    if node!=5:
        v=(a,b,j,0,0,cb,la,lb,lz,n,k,j*n/k,a/b)
        while isinstance(node,tuple):
            f,cut,l,r=node
            if f==3:
                portion=bits>>(m-cut) if desc else bits&((1<<cut)-1)
                go_left=portion.bit_count()>=need
            else:
                go_left=v[f]<=cut
            node=l if go_left else r
        if node!=5:
            return node
    probe,cover,cluster,sort,order=params
    # Compare the ordered path to the cheapest filter-first path once.
    # The same threshold test is used by the control and the fallback.
    costs=(a*(probe+1+cover*(1-cluster*la)),b*(probe+1+cover*(1-cb)*(1-cluster*lb)),
           1+a*probe,1+b*probe)
    p=min(range(4),key=costs.__getitem__)
    price=(1+cover*(1-cluster*lz)+a*probe)*order
    threshold=costs[p]+j*sort
    if price<threshold:
        return 4
    cut=math.ceil(m*threshold/price)-1
    # Preserve the rule's strict comparison at floating-point boundaries.
    if cut/m*(1+cover*(1-cluster*lz)+a*probe)*order >= threshold:
        cut-=1
    elif (cut+1)/m*(1+cover*(1-cluster*lz)+a*probe)*order < threshold:
        cut+=1
    portion=bits>>(m-cut) if desc else bits&((1<<cut)-1)
    return 4 if portion.bit_count()>=need else p
