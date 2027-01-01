"""Train a single cost-sensitive CPU tree and measure the same policy on two engines."""
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import median
import time
import zipfile

from .access_benchmark import synthetic, summarize, trial
from .access_model import parse_read
from .evaluator import difference, execute
from .index_transfer import sources
from .snapshot_access import SnapshotAccess
from .spider_benchmark import ARCHIVE, OUT, elapsed, measured, save, split


def training_menu():
    for name,db,queries in synthetic(False):
        for lower,width in [(14,35),(291,160),(460,460),(80,895)]:
            queries.append(f"SELECT count(power),min(power) FROM sensors WHERE "
                           f"reading>={lower} AND reading<{lower+width}")
            queries.append(f"SELECT max(power) FROM sensors WHERE state='closed' AND reading>{lower}")
        yield name,db,queries


def fit_tree():
    from sklearn.tree import DecisionTreeRegressor
    vectors,labels,weights = [],[],[]
    total = 0
    for name,db,queries in training_menu():
        model = SnapshotAccess(db,{},tables=["sensors"])
        for sql in queries:
            total += 1
            options = model.options(sql)
            if not options:
                continue
            base = execute(db,sql)
            times = {opt.query:[] for opt in options}
            for query in times:
                assert difference(base,execute(db,query),False) is None
            for i in range(4):
                for q in (times if i%2 else reversed(times)):
                    times[q].append(measured(db,q,seconds=3))
            a = median(times[sql])
            for opt in options[1:]:
                b = median(times[opt.query])
                vectors.append(opt.features)
                labels.append(max(-3.,min(3.,math.log(a/b))))
                weights.append(min(8.,max(.2,math.sqrt(max(a,b)))))
        print(name,len(vectors),flush=True)
    tree = DecisionTreeRegressor(max_depth=6,min_samples_leaf=6,random_state=327)
    tree.fit(vectors,labels,sample_weight=weights)
    nodes = tree.tree_
    def export(i):
        if nodes.children_left[i]<0:
            return {"leaf":float(nodes.value[i,0,0])}
        # Convert sklearn <= into the strict comparison used by PlanModel.
        return {"feature":int(nodes.feature[i]),
                "threshold":math.nextafter(float(nodes.threshold[i]),math.inf),
                "yes":export(nodes.children_left[i]),"no":export(nodes.children_right[i])}
    spec = {"trees":[export(0)],"bias":0.,"threshold":math.log(1.16)}
    with closing(sqlite3.connect(":memory:")) as db:
        check = SnapshotAccess(db,spec)
        assert all(check.score(x)==pred for x,pred in zip(vectors,tree.predict(vectors)))
    save(OUT/"compact.json",spec)
    save(OUT/"training.json",{"queries":total,"pairs":len(labels),"nodes":int(nodes.node_count)})
    return spec


def holdout():
    """Unseen tables with correlated measurements, different row widths and clustered keys."""
    rng = random.Random(13081)
    for i in range(6):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE parcels(batch INTEGER, grade INTEGER, mass INTEGER, hub INTEGER, comment TEXT)")
            rows = []
            for j in range((7203,12561,18937)[i//2]):
                batch = rng.randrange(30,801)
                grade = (batch//40 if i%2==0 else rng.randrange(21))
                if j%7==0:
                    grade = 8
                rows.append((batch,grade,rng.randrange(-16,200) if j%11 else None,j%31,"label"*(2+i)))
            if i%3:
                rows.sort(key=lambda r:r[i%3-1])
            db.executemany("INSERT INTO parcels VALUES (?,?,?,?,?)",rows)
            for k in (("batch","grade") if i%2 else ("grade","batch")):
                db.execute(f"CREATE INDEX by_{k} ON parcels({k})")
            db.execute("PRAGMA query_only=ON")
            tests = [("COUNT(*), SUM(mass)","grade>2 AND batch<527"),
                     ("COUNT(mass), MAX(hub)","batch>=38 AND grade=8"),
                     ("MAX(mass), MIN(mass)","grade>13 AND grade<=19"),
                     ("hub, SUM(mass)","grade>=9 AND batch>=290"),
                     ("AVG(mass), MIN(mass)","batch<156 AND grade<19"),
                     ("COUNT(mass)","grade=18 AND batch>511"),
                     ("SUM(mass), MIN(hub)","batch>=399 AND batch<800 AND grade<=19"),
                     ("hub, MAX(mass)","grade>0 AND grade<17"),
                     ("MIN(mass), MAX(hub)","batch<790 AND grade=4"),
                     ("COUNT(hub), SUM(mass)","grade>=4 AND grade<20 AND batch<=771")]
            yield f"parcels_{i}",db,["SELECT "+p+" FROM parcels WHERE "+cond+
                  (" GROUP BY hub" if p.startswith("hub,") else "") for p,cond in tests]


def evaluate(stream,tree,previous,path,local=False):
    rows = []
    setup = 0.
    rng = random.Random(2027)
    for name,db,queries in stream:
        # Each stream entry is explicitly a one-table workload. Charge the same
        # scoped initialization to both learned policies and the hand-written rule.
        reads = [parse_read(sql) for sql in queries]
        tables = {r.table for r in reads if r}
        start = time.perf_counter_ns()
        current = SnapshotAccess(db,tree,tables=tables)
        setup += elapsed(start)
        old = SnapshotAccess(db,previous,tables=tables)
        arms = {"sqlite":lambda sql:sql,"rule":current.heuristic,"xgb":old.uncached,"model":current.uncached}
        for sql in queries:
            row = trial(db,sql,arms,rng)
            row.update(database=name,sql=sql,eligible=bool(current.options(sql)))
            rows.append(row)
            if local:
                time.sleep(.07)
        print(name,len(rows),flush=True)
    if not rows:
        return
    report = summarize(rows,setup)
    report["eligible"] = sum(r["eligible"] for r in rows)
    report["sqlite_version"] = sqlite3.sqlite_version
    report["tree_sha256"] = hashlib.sha256(json.dumps(tree,sort_keys=True).encode()).hexdigest()
    for k in arms:
        report[k]["total_ms"] = report[k]["ms"] + (0 if k=="sqlite" else setup)
    print(json.dumps(report),flush=True)
    save(path,{"summary":report,"rows":rows})


def run(weights):
    from huggingface_hub import hf_hub_download
    tree = fit_tree()
    evaluate(holdout(),tree,weights,OUT/"holdout.json")
    path = hf_hub_download("HAL-9001/spider-databases","spider_data.zip",repo_type="dataset")
    with open(path,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with zipfile.ZipFile(path) as z:
        records = {name:[] for subset in ("train_spider.json","dev.json","test.json","train_others.json")
                   for name in split(z,subset)}
        for label,added in [("existing",False),("new_index",True)]:
            manifest = {}
            evaluate(sources(z,records,added,manifest),tree,weights,OUT/(label+".json"))
            save(OUT/(label+"_tables.json"),manifest)


if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]/"results"/"sql_selector"
    folder = root/"compact"
    evaluate(holdout(),json.loads((folder/"compact.json").read_text()),
             json.loads((root/"access_v1"/"plan_tree.json").read_text()),folder/"local.json",True)
