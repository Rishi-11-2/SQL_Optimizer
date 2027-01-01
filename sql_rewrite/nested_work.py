"""Seeded, separate layouts for training and for the large execution stress test."""
from contextlib import closing
import random
import sqlite3


def scenarios(held,wide=False,fresh=False):
    rng = random.Random((180281 if held else 19217) if wide else (97409 if held else 11291))
    if fresh:
        assert held and wide
        rng = random.Random(866739)
    layouts = (40 if held else 48) if wide else (20 if held else 16)
    seen = set()
    for i in range(layouts):
        n = rng.choice([103,215,369,503] if held else [86,198,399,620])
        m = rng.choice([97,302,635,920] if held else [110,250,511,1081])
        if wide and i%5:
            n = rng.randrange(250,3800)
            m = rng.randrange(250,5200)
        a,b,key,value,category,link,cost = (
            ("branches","payments","ref","age","region","branch_ref","amount") if held else
            ("devices","logs","code","weight","series","device_id","reading"))
        if wide:
            a,b,key,value,category,link,cost = (
                ("clinics","visits","site","capacity","zone","clinic","fee") if held else
                ("depots","shipments","unit","height","area","depot","mass"))
        if fresh:
            a,b,key,value,category,link,cost = ("stores","orders","store_id","size","county","shop","price")
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(f"CREATE TABLE {a}({key} INTEGER,{value} INTEGER,{category} INTEGER)")
            db.execute(f"CREATE TABLE {b}({link} INTEGER,{cost} INTEGER,extra TEXT)")
            max_key = rng.choice([n//5,n,2*n])
            db.executemany(f"INSERT INTO {a} VALUES(?,?,?)",
                ((rng.randrange(max_key) if j%23 else None,rng.randrange(1000),j%13) for j in range(n)))
            def children():
                for j in range(m):
                    fk = rng.randrange(max_key+3)
                    if i%3==0 and rng.random()<.72:
                        fk = 1
                    yield fk if j%17 else None, rng.randrange(1000) if j%29 else None,"x"*(i%4*17)
            db.executemany(f"INSERT INTO {b} VALUES(?,?,?)",children())
            if i%5:
                db.execute(f"CREATE INDEX link_lookup ON {b}({link}"+(f",{cost}" if i%2 else "")+")")
            if (i//2)%2:
                db.execute(f"CREATE INDEX parent_lookup ON {a}({key})")
            if i%3==1:
                db.execute(f"CREATE INDEX age_lookup ON {a}({value})")
            db.execute("PRAGMA query_only=ON")
            if wide:
                queries = wide_queries(rng,held,a,b,key,value,category,link,cost,seen)
                if held:
                    seen.update(queries)
                yield f"{a}_{i}",db,queries
                continue
            forms = ([(f"COUNT(p.{value}),MIN(p.{key})",""),
                      (f"SUM(p.{value}),MAX(p.{category})",""),
                      (f"p.{category},COUNT(*)",f" GROUP BY p.{category}"),
                      (f"p.{category},AVG(p.{value}),COUNT(p.{key})",f" GROUP BY p.{category}")] if held
                     else [("COUNT(*)",""),(f"p.{category},SUM(p.{value})",f" GROUP BY p.{category}")])
            queries = []
            for projection,suffix in forms:
                for pct in ([.02,.17,.5,.91] if held else [.05,.4,.86]):
                    for frac in ([.01,.11,.47,.97] if held else [.03,.31,.9]):
                        for op in (["in","exists","anti","bounded"] if held else ["in","exists","anti"]):
                            for rep in range(2):
                                high = int(1000*pct)+i-10
                                low = 1000-int(1000*frac)+rng.randrange(-9,10)
                                p = f"p.{value}<{high}" if rep else f"p.{value}>={1000-high}"
                                c = f"c.{cost}>{low}" if rep else f"c.{cost}<={1000-low}"
                                if op=="bounded":
                                    p += f" AND p.{category}>={rng.randrange(1,8)}"
                                    c += f" AND c.{cost}<> {rng.randrange(2,987)}"
                                if op in ("in","bounded"):
                                    test = f"p.{key} IN (SELECT c.{link} FROM {b} c WHERE {c})"
                                else:
                                    test = ("NOT " if op=="anti" else "")+(
                                        f"EXISTS (SELECT 1 FROM {b} c WHERE c.{link}=p.{key} AND {c})")
                                queries.append(f"SELECT {projection} FROM {a} p WHERE {p} AND {test}{suffix}")
            assert len(queries)==len(set(queries))==(512 if held else 108)
            rng.shuffle(queries)
            yield f"{a}_{i}",db,queries


def wide_queries(rng,held,a,b,key,value,category,link,cost,seen):
    """Sample filter conjunctions, projections and thresholds independently per layout."""
    projections = (["COUNT(DISTINCT p.{v})","p.{g},MAX(p.{v}),MIN(p.{v})",
                    "p.{k},AVG(p.{v})","SUM(p.{g}),COUNT(p.{v})"] if held else
                   ["COUNT(*)","p.{g},COUNT(*)","p.{k},MAX(p.{v})","AVG(p.{v})"])
    queries = {}
    while len(queries)<256:
        expr = rng.choice(projections).format(v=value,g=category,k=key)
        group = " GROUP BY "+expr.split(",")[0] if expr.startswith("p.") else ""
        def condition(col):
            return col+rng.choice(["<",">="])+str(rng.randrange(1,1000))
        outer = condition(f"p.{value}")
        inner = condition(f"c.{cost}")
        if rng.random()<.35:
            outer += f" AND p.{category}<{rng.randrange(1,13)}"
        if rng.random()<.25:
            inner += f" AND c.{link}>{rng.randrange(1,200)}"
        op = rng.choice(["in","in","exists","anti"])
        if op=="in":
            pred = f"p.{key} IN (SELECT c.{link} FROM {b} c WHERE {inner})"
        else:
            eq = f"p.{key}=c.{link}" if held else f"c.{link}=p.{key}"
            pred = ("NOT " if op=="anti" else "")+(
                f"EXISTS (SELECT 1 FROM {b} c WHERE {eq} AND {inner})")
        if rng.random()<.94:
            pred = outer+" AND "+pred
        q = f"SELECT {expr} FROM {a} p WHERE {pred}{group}"
        if q not in seen:
            queries[q] = None
    return list(queries)
