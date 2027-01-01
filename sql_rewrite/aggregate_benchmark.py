"""Kaggle CPU training and out-of-schema evaluation for aggregate placement."""
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import random
import sqlite3
from statistics import median
import subprocess
import sys
import time
import zipfile

from .aggregate_model import AggregateModel
from .plan_model import quote
from .evaluator import difference, execute, has_outer_order
from .spider_benchmark import ARCHIVE, OUT, databases, elapsed, fit, measured, save, split


def scenarios(held):
    """Vary cardinality, skew, nulls and index availability independently of SQL."""
    rng = random.Random(604 if held else 322)
    for i in range(12 if held else 48):
        n = [1800,13500,38000][i%3] if held else [200,2500,9000,24000,72000][i%5]
        m = max(10, int(n*rng.choice([.008,.055,.6,1.8] if held else [.005,.03,.2,1.,2.])))
        with closing(sqlite3.connect(":memory:")) as db:
            d,f = ("regions","readings") if held else ("categories","events")
            k,g,v = ("sector","district","magnitude") if held else ("code","bucket","amount")
            db.execute(f"CREATE TABLE {d}({k} INTEGER PRIMARY KEY, {g} TEXT, flag INTEGER)")
            db.execute(f"CREATE TABLE {f}(link INTEGER, {v} INTEGER)")
            db.executemany(f"INSERT INTO {d} VALUES (?,?,?)",
                           ((j,str(j%73),j%9) for j in range(m)))
            def rows():
                for j in range(n):
                    key = rng.randrange(m+2)
                    if i%2 and rng.random()<.6:
                        key = 2
                    yield (key if j%23 else None,rng.randint(-70,160) if j%11 else None)
            db.executemany(f"INSERT INTO {f} VALUES (?,?)",rows())
            if (i//2)%2:
                db.execute(f"CREATE INDEX lookup ON {f}(link)")
            if i%5==1:
                db.execute(f"CREATE INDEX groups ON {d}({g})")
            db.execute("PRAGMA query_only=ON")
            if held:
                forms = [
                    (f"AVG(b.{v}) AS av, COUNT(b.{v}) AS seen",""),
                    (f"MIN(b.{v}), MAX(b.{v})","WHERE a.flag >= 4"),
                    (f"SUM(b.{v}), COUNT(*)",f"WHERE b.{v} > 125"),
                    ("COUNT(*) AS n","WHERE a.flag < 2 OR a.flag = 7"),
                ]
                source = f"{f} b INNER JOIN {d} a ON a.{k}=b.link"
            else:
                forms = [(f"SUM(b.{v})",""),(f"AVG(b.{v})",""),("COUNT(*)",""),
                         (f"MAX(b.{v})","WHERE a.flag = 1"),(f"MIN(b.{v})",f"WHERE b.{v} > 110"),
                         (f"COUNT(b.{v})","WHERE a.flag > 2")]
                source = f"{d} AS a JOIN {f} AS b ON b.link = a.{k}"
            yield f"case_{i}",db,[f"SELECT a.{g}, {expr} FROM {source} {cond} GROUP BY a.{g}"
                                  for expr,cond in forms]


def relational_queries(z,data):
    """Generate new groupings over the entire declared foreign key graph, no timing filters."""
    for name,db,_ in databases(z,data):
        queries = {}
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")]
        for table in tables:
            for edge in db.execute(f"PRAGMA foreign_key_list({quote(table)})"):
                _,_,dim,child,parent,*_ = edge
                if not parent:
                    continue
                groups = [r[1] for r in db.execute(f"PRAGMA table_info({quote(dim)})")
                          if r[1]!=parent and "BLOB" not in r[2].upper()]
                if not groups or parent.lower() not in {
                        r[1].lower() for r in db.execute(f"PRAGMA table_info({quote(dim)})")}:
                    continue
                left,right = quote(table),quote(dim)
                key,reference = quote(child),quote(parent)
                for group in groups[:2]:
                    attr = quote(group)
                    q = (f"SELECT COUNT(*) AS population, d.{attr} AS segment "
                         f"FROM {left} f JOIN {right} d ON f.{key}=d.{reference} "
                         f"GROUP BY d.{attr}")
                    queries[q] = None
        yield name,db,queries


def stress():
    """A new mix of many-to-one and near one-to-one joins with wider rows."""
    rng = random.Random(1981)
    for i in range(10):
        with closing(sqlite3.connect(":memory:")) as db:
            n = [51000,91000][i%2]
            m = int(n*[.003,.025,.12,.55,1.1][i//2])
            db.executescript("""
                CREATE TABLE stores(id INTEGER PRIMARY KEY, city TEXT, country TEXT);
                CREATE TABLE transactions(sid INTEGER, units INTEGER, tax INTEGER, note TEXT);
            """)
            db.executemany("INSERT INTO stores VALUES (?,?,?)",
                           ((j,f'city {j%91}',f'country {j%17}') for j in range(m)))
            db.executemany("INSERT INTO transactions VALUES (?,?,?,?)",
                           ((rng.randrange(m+10),None if j%5==0 else rng.randrange(-3,31),
                             rng.randrange(90),"details"*12) for j in range(n)))
            if i%2:
                db.execute("CREATE INDEX fk ON transactions(sid)")
            db.execute("PRAGMA query_only=ON")
            query = ("SELECT {projection} FROM stores p JOIN transactions t "
                     "ON p.id=t.sid {where} GROUP BY p.country,p.city")
            yield f"stress_{i}",db,[
                query.format(projection="p.country,p.city,COUNT(t.units),SUM(t.tax)",where=""),
                query.format(projection="MAX(t.tax),p.city,AVG(t.units)",where="WHERE t.tax>30"),
                query.format(projection="p.country,COUNT(*)",where="WHERE p.city='city 2'")]


def training(stream):
    rows = []
    errors = Counter()
    for name,db,sqls in stream:
        model = AggregateModel(db,{})
        for sql in sqls:
            try:
                p = model.propose(sql)
                if not p:
                    continue
                if difference(execute(db,sql),execute(db,p.sql),False):
                    errors["unequal"] += 1
                    continue
                a,b = [],[]
                for i in range(4):
                    seq = [(sql,a),(p.sql,b)]
                    for q,s in seq if i%2 else reversed(seq):
                        s.append(measured(db,q))
                u,v = median(a),median(b)
                rows.append((name,p.features,math.log(u/v),max(u,v)))
            except (sqlite3.Error,ValueError,OverflowError) as e:
                errors[type(e).__name__] += 1
    print("training",len(rows),dict(errors),flush=True)
    return rows


def trial(model,sql,rng):
    db = model.db
    base = execute(db,sql)
    start = time.perf_counter_ns()
    suggestion = model.suggest(sql)
    first_ms = elapsed(start)
    start = time.perf_counter_ns()
    p = model.eligible(sql)
    rule = p.sql if p else sql
    rule_ms = elapsed(start)
    result = {"available":bool(p),"changed":suggestion!=sql,"decision_ms":first_ms,
              "score":model.score(p.features) if p else None,"rejected":[]}
    if p:
        result.update(original=sql,proposal=p.sql)
        try:
            bad = difference(base,execute(db,rule),has_outer_order(sql))
        except (sqlite3.Error,ValueError,OverflowError):
            bad = True
        if bad:
            result["rejected"] = ["rule"] + (["model"] if suggestion!=sql else [])
    # Separately measure both policies with no memoization or offline correctness checks.
    # Alternate arm order. An unchanged original shares its baseline execution time.
    samples = {q:[] for q in (sql,rule)}
    if result["rejected"]:
        samples = {sql:[]}
        rule = suggestion = sql
    loops = {q:min(20,max(1,math.ceil(.20/max(.001,measured(db,q,seconds=3))))) for q in samples}
    costs = {"model":[first_ms],"rule":[rule_ms]}
    for i in range(5):
        order = list(samples)
        rng.shuffle(order)
        for seq in (order,order[::-1]):
            for q in seq:
                samples[q].append(measured(db,q,loops[q],seconds=3))
            if p:
                for arm in (("rule","model") if len(costs["model"])%2 else ("model","rule")):
                    start = time.perf_counter_ns()
                    if arm=="model":
                        model.uncached(sql)
                    else:
                        model.eligible(sql)
                    costs[arm].append(elapsed(start))
    base_samples = samples[sql]
    result["original_ms"] = median(base_samples)
    result["decision_ms"] = median(costs["model"])
    for arm,q in [("rule",rule),("model",suggestion)]:
        overhead = costs[arm][-10:]
        totals = [t+overhead[i%len(overhead)] for i,t in enumerate(samples[q])]
        result[arm+"_ms"] = median(totals)
        result[arm+"_win"] = (median(base_samples)>=1.1*median(totals)
                              and sum(x>y for x,y in zip(base_samples,totals))>=8)
        if p:
            result[arm+"_samples_ms"] = totals
            result["baseline_samples_ms"] = base_samples
    return result


def evaluate(stream,spec,label):
    results = []
    skipped = Counter()
    setup = 0
    rng = random.Random(956)
    for name,db,queries in stream:
        start = time.perf_counter_ns()
        model = AggregateModel(db,spec)
        setup += elapsed(start)
        for sql in queries:
            try:
                r = trial(model,sql,rng)
                results.append(dict(r,database=name,query_id=hashlib.sha256(sql.encode()).hexdigest()[:16]))
            except (sqlite3.Error,ValueError,OverflowError) as e:
                skipped[str(e)[:80]] += 1
        print(label,name,len(results),flush=True)
    times = sorted(r["decision_ms"]*1000 for r in results)
    active = sorted(r["decision_ms"]*1000 for r in results if r["available"])
    summary = {"tested":len(results),"skipped":dict(skipped),"setup_ms":setup,
               "available":sum(r["available"] for r in results),"selected":sum(r["changed"] for r in results),
               "eligible_decision_p50_us":median(active) if active else None,
               "decision_p50_us":median(times) if times else None,
               "decision_p95_us":times[math.ceil(.95*len(times))-1] if times else None}
    for arm in ("original","rule","model"):
        summary[arm+"_ms"] = sum(r[arm+"_ms"] for r in results)
        if arm!="original":
            summary[arm+"_wins"] = sum(r[arm+"_win"] for r in results)
            summary[arm+"_rejected"] = sum(arm in r["rejected"] for r in results)
    print(label,json.dumps(summary)[:1600],flush=True)
    save(OUT/(label+".json"),{"summary":summary,"rows":results})


def run(frozen=None):
    subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","sqlglot==26.33.0"],check=True)
    from huggingface_hub import hf_hub_download
    source = hf_hub_download("HAL-9001/spider-databases","spider_data.zip",repo_type="dataset")
    with open(source,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with zipfile.ZipFile(source) as z:
        train = split(z,"train_spider.json")
        fresh = split(z,"train_others.json")
        dev = split(z,"dev.json")
        try:
            test = split(z,"test.json")
        except KeyError:
            test = {}
        for data in (fresh,test):
            for name in set(data)&(set(train)|set(dev)):
                del data[name]
        known = {q.lower() for data in (train,dev) for queries in data.values() for q in queries}
        for data in (fresh,test):
            for name in data:
                data[name] = [q for q in data[name] if q.lower() not in known]
        if frozen is None:
            real = training(databases(z,train))
            generated = training(scenarios(False))
            assert len(generated)==288
            spec = fit(real+generated)
            print("verified",len(real),len(generated),flush=True)
            save(OUT/"training.json",{"spider_pairs":len(real),"generated_pairs":len(generated),
                                      "sqlite":sqlite3.sqlite_version,"archive":ARCHIVE})
        else:
            spec = frozen
            save(OUT/"plan_tree.json",spec)
        import sqlglot
        print("Runtime",sqlite3.sqlite_version,sqlglot.__version__,flush=True)
        evaluate(scenarios(True),spec,"simulation")
        evaluate(stress(),spec,"new_shapes")
        evaluate(relational_queries(z,{**dev,**fresh,**test}),spec,"foreign_keys")
        for label,data in [("independent",fresh),("development",dev),("additional",test)]:
            if data:
                evaluate(databases(z,data),spec,label)
