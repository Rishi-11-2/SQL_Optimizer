"""Workload-level physical design on an immutable SQLite snapshot.

Contract: two dense, matched rid tables from cost_data.from_fields, disjoint
numeric columns, fixed read batches. No query measurements enter the planner.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass

from .cost_model import Access, estimates, predict
from .projection import render

# Each candidate names an index budget and an ordering of fields. Keep and
# materialization without indexes are distinct. Duplicate sets cost the same.
MENU = (("keep",0),("join",0),("gain",1),("gain",2),("gain",4),
        ("gain",8),("all",0),("sort",1),("sort",2),("filter",2))


@dataclass(frozen=True)
class Design:
    join: bool
    indexes: tuple


@dataclass
class Batch:
    parsed: list
    choices: list
    features: list
    costs: list


def plan_costs(x,w):
    # Match the existing cover control. Sorting is common to all filter paths.
    a,b,j,d=x[:4]
    scan,sort,order,bias=w
    s=j*sort if x[10] else 0
    return a+s,b*bias+s,scan+s,d*order if x[10] else float("inf")


class Advisor:
    def __init__(self,db,tables,payload):
        self.access=Access(db,tables)
        self.fields=tuple(sorted(c for cols in tables.values() for c in cols))
        self.tables=tables
        self.base=payload["base"]
        self.cover=payload["cover"]

    def summarize(self,sqls):
        if not sqls:
            raise ValueError("Empty workload")
        gain,sort,filters=Counter(),Counter(),Counter()
        parsed=[]
        native=joint=ordered=selectivity=depth=0.
        zero=eq=local=tail=0.
        for sql in sqls:
            part=self.access.analyze(sql)
            if part is None:
                raise ValueError("Unsupported query")
            m,x=part
            family="topk" if m["z"] else "aggregate"
            raw=estimates(x,self.base[family]["params"])
            p=min(range(5),key=raw.__getitem__)
            native+=raw[p]
            joint+=x[2]
            zero+=x[2]==0
            eq+=x[11]+x[12]
            local+=x[6]+x[7]
            tail+=min(x[0],x[1])<.02
            selectivity+=min(x[0],x[1])
            prices=plan_costs(x,self.cover[family]["params"])
            ix=(m["x"],m["y"],None,m["z"])
            for j in (0,1):
                filters[ix[j]]+=max(0.,prices[2]-prices[j])
            if m["z"]:
                ordered+=1
                depth+=x[3]
                sort[m["z"]]+=max(0.,prices[2]-prices[3])
            # Credit the cheapest path for its saving over the runner-up.
            winner=min(range(4),key=prices.__getitem__)
            if winner!=2:
                gain[ix[winner]]+=sorted(prices)[1]-prices[winner]
            parsed.append((m,p,prices,ix))
        fields=self.fields
        def ranked(which):
            return tuple(sorted(fields,key=lambda c:(-which[c],c)))
        priority={k:ranked(v) for k,v in (
            ("gain",{c:gain[c]+.15*(sort[c]+filters[c]) for c in fields}),
            ("sort",sort),("filter",filters))}
        choices=[]
        costs=[]
        for kind,count in MENU:
            indexes=fields if kind=="all" else tuple(sorted(priority.get(kind,())[:count]))
            design=Design(kind!="keep",indexes)
            choices.append(design)
            if not design.join:
                costs.append(native)
            else:
                costs.append(sum(min(t[2],t[0] if ix[0] in indexes else 1e9,
                                         t[1] if ix[1] in indexes else 1e9,
                                         t[3] if ix[3] in indexes else 1e9)
                                 for _,_,t,ix in parsed))
        n=len(parsed)
        width=len(fields)
        x=[n,width,self.access.n,n/width,ordered/n,selectivity/n,joint/n,
           depth/max(1,ordered),native/n,native/width,*costs,
           *(v/n for v in costs[1:]),*(costs[1]-v for v in costs[2:]),
           *(max(v.values(),default=0)/n for v in (sort,filters,gain)),
           zero/n,eq/n,local/n,tail/n]
        return Batch(parsed,choices,x,costs)

    @staticmethod
    def decide(batch,weights,arm):
        if arm=="model":
            if "forest" in weights:
                sums=[0.]*len(MENU)
                for tree in weights["forest"]:
                    while isinstance(tree,list):
                        tree=tree[2 if batch.features[tree[0]]<=tree[1] else 3]
                    for i,v in enumerate(tree["regret"]):
                        sums[i]+=v
                return min(range(len(sums)),key=sums.__getitem__)
            return predict(weights["tree"],batch.features)
        if arm!="rule":
            raise ValueError(arm)
        base,build,index,scaling,bias,log_weight=weights["rule"]
        n,width=batch.features[:2]
        scale=(width/8)**scaling
        index*=1+log_weight*(int(batch.features[2]).bit_length()-11)/11
        costs=[base*batch.costs[0]+bias*n]
        costs.extend(v+scale*(build+index*len(d.indexes))
                     for v,d in zip(batch.costs[1:],batch.choices[1:]))
        return min(range(len(costs)),key=costs.__getitem__)

    def recommend(self,sqls,weights,arm="model"):
        b=self.summarize(sqls)
        return b.choices[self.decide(b,weights,arm)]

    def statements(self,batch,design):
        indexes=set(design.indexes)
        for m,p,t,ix in batch.parsed:
            if not design.join:
                yield self.access.render(m,p)
            else:
                best=min((j for j in range(4) if j==2 or ix[j] in indexes),key=t.__getitem__)
                yield render(m,best)

    @contextmanager
    def apply(self,db,design):
        if not design.join:
            yield
            return
        a,b=self.tables
        fields=self.fields
        if not set(design.indexes)<=set(fields):
            raise ValueError("Unknown index")
        db.execute("SAVEPOINT layout_trial")
        try:
            db.execute("CREATE TEMP TABLE opt_join(rid INTEGER PRIMARY KEY,"+
                       ",".join(c+" REAL" for c in fields)+")")
            db.execute(f"INSERT INTO temp.opt_join SELECT rid,{','.join(fields)} FROM {a} JOIN {b} USING(rid)")
            for c in design.indexes:
                suffix=",".join(t for t in fields if t!=c)
                db.execute(f"CREATE INDEX temp.oj_{c} ON opt_join({c},rid,{suffix})")
            yield
            db.execute("DROP TABLE temp.opt_join")
        except BaseException:
            db.execute("ROLLBACK TO layout_trial")
            raise
        finally:
            db.execute("RELEASE layout_trial")
