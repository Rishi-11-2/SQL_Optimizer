"""Plan selection on a temporary covering projection for read-mostly snapshots.

For a complete one-to-one join only. Profiling and materialization are charged.
The owner of the connection must allow creation of temporary tables and indexes.
"""
from .cost_model import Access,predict,ID
import re

def materialize(db,tables):
    if len(tables)!=2:
        raise ValueError("Two tables required")
    a,b=tables
    fields=tables[a]+tables[b]
    names=[a,b,*fields,"rid"]
    if len(set(names))!=len(names) or not all(re.fullmatch(ID,t) for t in names):
        raise ValueError("Need disjoint simple names")
    for t in tables:
        columns={r[1]:(r[2],r[5]) for r in db.execute(f"PRAGMA table_info({t})")}
        if columns.get("rid")!=("INTEGER",1) or any(columns.get(c)!=("REAL",0) for c in tables[t]):
            raise ValueError("Unexpected column types")
    db.execute("SAVEPOINT build_projection")
    try:
        db.execute("CREATE TEMP TABLE opt_join(rid INTEGER PRIMARY KEY,"+
                   ",".join(c+" REAL" for c in fields)+")")
        db.execute("INSERT INTO opt_join SELECT rid,"+",".join(fields)+
                   f" FROM {a} JOIN {b} USING(rid)")
        n,lo,hi=db.execute("SELECT count(*),min(rid),max(rid) FROM opt_join").fetchone()
        if lo!=1 or hi!=n or any(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]!=n for t in tables):
            raise ValueError("Keys must match and be dense")
        for c in fields:
            other=",".join(t for t in fields if t!=c)
            db.execute(f"CREATE INDEX temp.oj_{c} ON opt_join({c},rid,{other})")
    except Exception:
        db.execute("ROLLBACK TO build_projection")
        raise
    finally:
        db.execute("RELEASE build_projection")


def vector(x):
    a,b,j,d=x[:4]
    small=min(a,b)
    return x[:13]+[a/b,small,j/small,d/(small+.01),d/(small+3*j+.01),x[10]/x[9]]


def price(x,params):
    a,b,j,d=x[:4]
    scan,sort,order,bias=params
    scores=(a,b*bias,scan,(d*order-j*sort) if x[10] else 1e9)
    return min(range(4),key=scores.__getitem__)


def render(m,p):
    # The parser only admits simple names and numeric literals in the tail.
    # Never strip qualifiers inside a column name ending in 'a' or 'b'.
    def strip(s):
        return s.replace("a.","").replace("b.","")
    pr=m["proj"]
    if m["z"]:
        pr=strip(pr)
    elif pr!="COUNT(*)":
        pr=", ".join(strip(t)+' AS "'+t+'"' for t in pr.split(", "))
    hint="NOT INDEXED" if p==2 else "INDEXED BY oj_"+m[("x","y",None,"z")[p]]
    return f"SELECT {pr} FROM temp.opt_join {hint} "+strip(m["tail"])


class Projection(Access):
    def choose(self,sql,arm="model"):
        parsed=self.analyze(sql)
        if parsed is None:
            return sql,-1
        m,x=parsed
        w=self.weights["topk" if m["z"] else "aggregate"]
        if arm=="model":
            p=predict(w["tree"],vector(x))
        elif arm=="rule":
            p=price(x,w["params"])
        else:
            raise ValueError(arm)
        return render(m,p),p
