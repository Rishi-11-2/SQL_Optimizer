"""Native plan selection for a bounded grammar of indexed, vertically split tables.

Requires one complete one-to-one INTEGER PRIMARY KEY join, single-column ascending
indexes ix_<field>, unquoted ASCII identifiers, REAL fields and a fixed snapshot.
"""
from bisect import bisect_left,bisect_right
import math
import random
import re

NUM = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
ID = r"[a-z_][a-z_0-9]*"
FORM = re.compile(
    rf"SELECT (?P<proj>.+?) FROM (?P<a>{ID}) AS a (?:INNER )?JOIN (?P<b>{ID}) AS b ON a.rid ?= ?b.rid "
    rf"(?P<tail>WHERE a\.(?P<x>{ID}) (?P<ap><=|>=|=) (?P<va>{NUM}) AND "
    rf"b\.(?P<y>{ID}) (?P<bp><=|>=|=) (?P<vb>{NUM})"
    rf"(?: ORDER BY a\.(?P<z>{ID}) (?P<direction>ASC|DESC), a.rid (?P=direction) LIMIT (?P<k>[1-9]\d{{0,4}}))?)")
FIELD = rf"[ab]\.{ID}"
PLAIN = re.compile(rf"{FIELD}(?:, {FIELD})*")
AGG = re.compile(rf"(?:COUNT\(\*\)|(?:MIN|MAX|COUNT)\({FIELD}\))(?:, (?:COUNT\(\*\)|(?:MIN|MAX|COUNT)\({FIELD}\)))*")
COL = re.compile(rf"([ab])\.({ID})")
ACTIONS = ("left_index","right_index","left_scan","right_scan","order_index")


class Masks:
    """Store bitsets of sample ranks for every predicate in a given sort order."""
    def __init__(self,x,order):
        s = sorted((x[i],j) for j,i in enumerate(order) if x[i] is not None)
        self.values = [a for a,_ in s]
        self.bits = [0]
        for _,j in s:
            self.bits.append(self.bits[-1]|(1<<j))

    def match(self,op,v):
        if op=="<=":
            return self.bits[bisect_right(self.values,v)]
        i = bisect_left(self.values,v)
        if op==">=":
            return self.bits[-1]^self.bits[i]
        return self.bits[i]^self.bits[bisect_right(self.values,v,i)]


def locality(order):
    return sum(abs(i-j)<=8 for i,j in zip(order,order[1:]))/max(1,len(order)-1)


def rank(mask,k,reverse,n):
    """Find the physical sample rank of the kth qualifying row."""
    if reverse:
        k = mask.bit_count()-k+1
    lo,hi = 0,n
    while hi-lo>1:
        mid = (lo+hi)//2
        if (mask&((1<<mid)-1)).bit_count()>=k:
            hi = mid
        else:
            lo = mid
    return n+1-hi if reverse else hi


def features(a,b,j,d,ca,cb,la,lb,lz,n,k,eq_a,eq_b):
    small = min(a,b)
    return [a,b,j,d,ca,cb,la,lb,lz,n,k,eq_a,eq_b,
            small,max(a,b),a/(b+.001),d/(small+.001),k/(n*j+1),
            a*(1-ca),b*(1-cb),a*(1-la),b*(1-lb),d*(1-lz),
            min(a*(2-ca),b*(2-cb)),k>0,j/(a*b+.001)]


def predict(tree,x):
    while isinstance(tree,list):
        tree = tree[2 if x[tree[0]]<=tree[1] else 3]
    return tree


def estimates(x,params):
    a,b,j,d,ca,cb,la,lb,lz,n,k = x[:11]
    probe,cover,cluster,sort,order = params
    penalty = j*sort if k else 0.
    cost = [a*(probe+1+cover*(1-ca)*(1-cluster*la))+penalty,
            b*(probe+1+cover*(1-cb)*(1-cluster*lb))+penalty,
            1+a*probe+penalty,1+b*probe+penalty,
            d*(1+cover*(1-cluster*lz)+a*probe)*order if k else math.inf]
    return cost


def augment(x,cost):
    a,b,c,d,e = cost
    best = min(a,b,c,d)
    return x+[a/b,a/c,b/d,min(a,b)/min(c,d),min(100,e/best),best]


def rule(x,params):
    return min(enumerate(estimates(x,params)),key=lambda p:p[1])[0]


class Access:
    """Compile statistics once. No test decisions, trial lookups or timings are cached."""
    def __init__(self,db,tables,weights=None):
        self.tables,self.weights = tables,weights
        names = list(tables)
        assert len(names)==2
        self.n = db.execute("SELECT count(*) FROM "+names[0]).fetchone()[0]
        self.m = min(384,self.n)
        ids = sorted(random.Random(812).sample(range(1,self.n+1),self.m))
        sample = {}
        for t,fields in tables.items():
            q = "SELECT "+",".join(fields)+" FROM "+t+" WHERE rid IN ("+",".join(map(str,ids))+") ORDER BY rid"
            rows = db.execute(q).fetchall()
            assert len(rows)==self.m
            sample.update(zip(fields,zip(*rows)))
        self.compile_sample(sample)

    def compile_sample(self,sample):
        """All columns share the same row order and have disjoint feature names."""
        self.masks,self.local = {},{}
        for z in [None,*sample]:
            order = list(range(self.m))
            if z:
                values = sample[z]
                order.sort(key=lambda i:(values[i] is not None,values[i]))
            self.local[z] = locality(order)
            self.masks[z] = {c:Masks(v,order) for c,v in sample.items()}

    def analyze(self,q,*,defer_rank=False):
        if len(q)>4096 or not (m:=FORM.fullmatch(q)):
            return None
        a,b,x,y,z = m["a"],m["b"],m["x"],m["y"],m["z"]
        if (a==b or x not in self.tables.get(a,()) or y not in self.tables.get(b,())
                or (z and (z==x or z not in self.tables[a]))):
            return None
        proj = m["proj"]
        if not (PLAIN if z else AGG).fullmatch(proj):
            return None
        ca = cb = True
        for side,c in COL.findall(proj):
            if c!="rid" and c not in self.tables[a if side=="a" else b]:
                return None
            if side=="a" and c not in (x,"rid"):
                ca = False
            if side=="b" and c not in (y,"rid"):
                cb = False
        masks = self.masks[z]
        l = masks[x].match(m["ap"],float(m["va"]))
        r = masks[y].match(m["bp"],float(m["vb"]))
        joint = l&r
        h = joint.bit_count()
        u,v,w = (l.bit_count()+.25)/(self.m+.25),(r.bit_count()+.25)/(self.m+.25),h/self.m
        k = int(m["k"] or 0)
        if defer_rank and k:
            return m,(u,v,w,joint,cb,self.local[x],self.local[y],self.local[z],
                      self.n,k,m["direction"]=="DESC")
        d = 1.
        if k and h:
            need = k*self.m/self.n
            if need<=h:
                d = rank(joint,math.ceil(need),m["direction"]=="DESC",self.m)/self.m
        f = features(u,v,w,d,int(ca and not z),int(cb),self.local[x],self.local[y],
                     self.local[z],self.n,k,int(m["ap"]=="="),int(m["bp"]=="="))
        return m,f

    @staticmethod
    def render(m,p):
        if p==4 and not m["z"]:
            p=2
        rev = p in (1,3)
        a,b = (("b","a") if rev else ("a","b"))
        ix = m["z"] if p==4 else m["y" if rev else "x"]
        hint = "INDEXED BY ix_"+ix if p in (0,1,4) else "NOT INDEXED"
        return (f"SELECT {m['proj']} FROM {m[a]} AS {a} {hint} CROSS JOIN {m[b]} AS {b} "
                f"ON a.rid = b.rid {m['tail']}")

    def choose(self,sql,arm="model"):
        parsed = self.analyze(sql)
        if parsed is None:
            return sql,-1
        m,x = parsed
        costs = estimates(x,self.weights["params"])
        if arm=="model":
            p = predict(self.weights["tree"],augment(x,costs))
        elif arm=="rule":
            p = min(range(5),key=costs.__getitem__)
        else:
            raise ValueError(arm)
        if p==4 and not m["z"]:
            p=2
        return self.render(m,p),p
