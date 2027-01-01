"""Kaggle CPU. Train only on generated tables. Charge all arms for uncached decisions."""
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import random
import sqlite3
from statistics import median
import time
import zipfile

from .access_model import AccessModel
from .evaluator import difference, execute, has_outer_order
from .spider_benchmark import ARCHIVE, OUT, databases, elapsed, fit, measured, save, split


def synthetic(held):
    rng = random.Random(8197 if held else 4101)
    for i in range(8 if held else 20):
        n = [10321,39701,21408,60241][i%4] if held else [5100,12200,25800,34000,8500][i%5]
        t,x,y,g,v = (("dispatch","priority","route","sector","fee") if held
                     else ("sensors","reading","state","site","power"))
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(f"CREATE TABLE {t}({x} INTEGER,{y} TEXT,{g} INTEGER,{v} INTEGER,memo TEXT)")
            rows = []
            for j in range(n):
                a = rng.randrange(1000)
                b = "open" if rng.random() < (.02,.24,.65,.93,.51)[(i*3)%5] else "closed"
                amount = None if j%13==0 else rng.randrange(-20,200)
                rows.append((a,b,rng.randrange(18),amount,"x"*(i%4*25)))
            if i%3==0:
                rows.sort(key=lambda r:r[0])
            elif i%3==1:
                rows.sort(key=lambda r:r[1])
            db.executemany(f"INSERT INTO {t} VALUES (?,?,?,?,?)",rows)
            for col in ([x,y] if i%2 else [y,x]):
                db.execute(f"CREATE INDEX ix_{col} ON {t}({col})")
            db.execute("PRAGMA query_only=ON")
            if held:
                forms = [
                    (f"COUNT(a.{v}), SUM(a.{v})",f"a.{x} > 948",""),
                    (f"MAX(a.{v}), MIN(a.{v})",f"a.{x} >= 214 AND a.{x} < 859",""),
                    (f"a.{g}, COUNT(a.{v}), MAX(a.{v})",f"a.{y}='closed'",f" GROUP BY a.{g}"),
                    (f"COUNT(*), AVG(a.{v})",f"a.{x}>745 AND a.{y}='closed'",""),
                    (f"SUM(a.{v})",f"a.{y} = 'open' AND a.{x} >= 441 AND a.{x} <= 465",""),
                    (f"a.{g}, SUM(a.{v})",f"a.{x} >= 69 AND a.{y} = 'open'",f" GROUP BY a.{g}"),
                    (f"AVG(a.{v}), MIN(a.{g})",f"a.{x} > 481",""),
                    (f"COUNT(a.{v})",f"a.{x} = 814","")]
                sqls = [f"SELECT {p} FROM {t} AS a WHERE {w}{s}" for p,w,s in forms]
            else:
                clauses = [f"{x} < {k}" for k in (27,110,205,365,580,835,982)]
                clauses += [f"{y} = 'open'",f"{y} = 'closed'"]
                clauses += [f"{x} < {k} AND {y}='open'" for k in (15,148,390,905)]
                sqls = []
                for j,w in enumerate(clauses):
                    p,s = [(f"SUM({v})",""),(f"MIN({v})",""),(f"COUNT({v})",""),
                           (f"{g}, AVG({v})",f" GROUP BY {g}")][(i+j)%4]
                    sqls.append(f"SELECT {p} FROM {t} WHERE {w}{s}")
            yield f"{t}_{i}",db,sqls


def train():
    pairs = []
    count = 0
    for name,db,queries in synthetic(False):
        model = AccessModel(db,{})
        for sql in queries:
            count += 1
            menu = model.options(sql)
            if not menu:
                continue
            base = execute(db,sql)
            times = {opt.query:[] for opt in menu}
            for q in times:
                assert not difference(base,execute(db,q),False)
            for i in range(4):
                for q in (times if i%2 else reversed(times)):
                    times[q].append(measured(db,q,seconds=3))
            u = median(times[sql])
            for p in menu[1:]:
                v = median(times[p.query])
                pairs.append((name,p.features,math.log(u/v),max(u,v)))
        print("train",name,len(pairs),flush=True)
    assert len(pairs)>100
    spec = fit(pairs)
    save(OUT/"training.json",{"pairs":len(pairs),"queries":count,"databases":20,
                              "sqlite":sqlite3.sqlite_version})
    return spec


def beats(a,b):
    return median(a)*1.1<=median(b) and sum(x<y for x,y in zip(a,b))>=8


def trial(db,sql,policies,rng):
    # Direct end-to-end timings. Each arm runs its own selection AND executes the SQL.
    expected = execute(db,sql,seconds=4)
    chosen = {k:f(sql) for k,f in policies.items()}
    for q in set(chosen.values())-{sql}:
        mismatch = difference(expected,execute(db,q,seconds=4),has_outer_order(sql))
        if mismatch:
            raise AssertionError((sql,q,mismatch))
    order = list(policies)
    samples = {k:[] for k in order}
    costs = {k:[] for k in order}
    for _ in range(5):
        rng.shuffle(order)
        for seq in (order,reversed(order)):
            for arm in seq:
                start = time.perf_counter_ns()
                query = policies[arm](sql)
                planned = time.perf_counter_ns()
                execute(db,query,seconds=4)
                samples[arm].append(elapsed(start))
                costs[arm].append((planned-start)/1e3)
                assert query==chosen[arm]
    result = {"id":hashlib.sha256(sql.encode()).hexdigest()[:16],"ms":samples,
              "decision_us":{k:median(v) for k,v in costs.items()},
              "changed":[k for k,v in chosen.items() if v!=sql]}
    if result["changed"]:
        result["choices"] = chosen
    return result


def summarize(rows,setup):
    report = {"queries":len(rows),"setup_ms":setup}
    for k in rows[0]["ms"]:
        values = [r["ms"][k] for r in rows]
        latency = sorted(r["decision_us"][k] for r in rows)
        report[k] = {"ms":sum(map(median,values)),
                     "changes":sum(k in r["changed"] for r in rows),
                     "wins":sum(beats(a,r["ms"]["sqlite"]) for a,r in zip(values,rows)),
                     "losses":sum(beats(r["ms"]["sqlite"],a) for a,r in zip(values,rows)),
                     "p50_us":median(latency),"p95_us":latency[math.ceil(.95*len(rows))-1],
                     "worst_changed_ratio":max((median(a)/median(r["ms"]["sqlite"])
                         for a,r in zip(values,rows) if k in r["changed"]),default=None)}
    report["model_over_rule"] = {k:sum(beats(r["ms"][a],r["ms"][b]) for r in rows)
        for k,a,b in (("wins","model","rule"),("losses","rule","model"))}
    return report


def evaluate(stream,spec,label):
    rows = []
    setup = 0.
    rng = random.Random(88)
    for name,db,sqls in stream:
        start = time.perf_counter_ns()
        model = AccessModel(db,spec)
        setup += elapsed(start)
        policies = {"sqlite":lambda q:q,"rule":model.heuristic,"model":model.uncached}
        for sql in sqls:
            r = trial(db,sql,policies,rng)
            r.update(database=name,available=bool(model.options(sql)))
            rows.append(r)
        if sqls:
            print(label,name,len(rows),flush=True)
    summary = summarize(rows,setup)
    summary["eligible"] = sum(r["available"] for r in rows)
    print(label,json.dumps(summary),flush=True)
    save(OUT/(label+".json"),{"summary":summary,"rows":rows})


def run():
    spec = train()
    evaluate(synthetic(True),spec,"fresh")
    from huggingface_hub import hf_hub_download
    source = hf_hub_download("HAL-9001/spider-databases","spider_data.zip",repo_type="dataset")
    with open(source,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with zipfile.ZipFile(source) as z:
        records = {**split(z,"train_others.json"),**split(z,"test.json")}
        evaluate(databases(z,records),spec,"natural")
