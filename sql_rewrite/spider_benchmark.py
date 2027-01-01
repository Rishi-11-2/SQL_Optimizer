"""Kaggle CPU benchmark on Spider's unmodified SQL (Yu et al., EMNLP 2018, CC BY-SA 4.0)."""
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import median
import tempfile
import time
import zipfile

from .evaluator import difference, execute, has_outer_order
from .plan_model import PlanModel, candidates, catalog, f32
from .run import save

OUT = Path("/kaggle/working")
ARCHIVE = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
ARM_NAMES = ("original","fixed","model")


def elapsed(start):
    return (time.perf_counter_ns()-start)/1e6


def split(archive, name):
    filename = next(p for p in archive.namelist() if p.split("/")[-1] == name)
    data = defaultdict(dict)
    for row in json.loads(archive.read(filename)):
        sql = row["query"].strip()
        data[row["db_id"]][sql] = None
    return data


def databases(archive, records):
    files = {p.split("/")[-1]:p for p in archive.namelist() if p.endswith(".sqlite")
             and p.split("/")[-2:-1]==[Path(p).stem] and "__MACOSX" not in p}
    missing = sorted(set(records)-{Path(k).stem for k in files})
    if missing:
        raise ValueError(("Missing databases",missing, list(files)[:4]))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"source.db"
        for name, queries in sorted(records.items()):
            path.write_bytes(archive.read(files[name+".sqlite"]))
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                db.text_factory = lambda raw: raw.decode("utf-8", "surrogateescape")
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                yield name, db, queries


def measured(db, sql, loops=1, seconds=.75):
    start = time.perf_counter_ns()
    for _ in range(loops):
        execute(db,sql,seconds=seconds)
    return elapsed(start)/loops


def train_rows(archive, data):
    rows = []
    errors = Counter()
    for n,(name,db,queries) in enumerate(databases(archive,data)):
        sizes = catalog(db)
        for sql in queries:
            try:
                options = candidates(db,sql,sizes)
                if not options:
                    continue
                expected = execute(db,sql,seconds=.75)
                for option in options:
                    actual = execute(db,option.sql,seconds=.75)
                    if difference(expected,actual,has_outer_order(sql)):
                        errors["unequal"] += 1
                        continue
                    before,after = [],[]
                    for i in range(4):
                        for query,times in ([(sql,before),(option.sql,after)] if i%2==0 else
                                            [(option.sql,after),(sql,before)]):
                            times.append(measured(db,query))
                    a,b = median(before),median(after)
                    rows.append((name,option.vector,math.log(max(.0001,a)/max(.0001,b)),max(a,b)))
            except (sqlite3.Error,ValueError,OverflowError) as exc:
                errors[type(exc).__name__] += 1
        if n%10==0:
            print("Training databases",n+1,"candidate pairs",len(rows),flush=True)
    return rows,dict(errors)


def compact(tree):
    if "leaf" in tree:
        return {"leaf":tree["leaf"]}
    children = {node["nodeid"]:compact(node) for node in tree["children"]}
    return {"feature":int(tree["split"][1:]),"threshold":f32(tree["split_condition"]),
            "yes":children[tree["yes"]],"no":children[tree["no"]]}


def fit(rows):
    import numpy as np
    from xgboost import XGBRegressor
    x = np.array([r[1] for r in rows],dtype=np.float32)
    y = np.clip([r[2] for r in rows],-5,5)
    weights = np.clip([r[3]**.5 for r in rows],.1,4.)
    regressor = XGBRegressor(n_estimators=40,max_depth=4,learning_rate=.10,base_score=0.0,
                             n_jobs=4,objective="reg:squarederror",random_state=27)
    regressor.fit(x,y,sample_weight=weights)
    raw = regressor.get_booster().get_dump(dump_format="json")
    spec = {"bias":0.0,"threshold":math.log(1.25),"trees":[compact(json.loads(t)) for t in raw]}
    # Verify the compact CPU predictor against native XGBoost before seeing test outcomes.
    with closing(sqlite3.connect(":memory:")) as db:
        model = PlanModel(db,spec)
        np.testing.assert_allclose([model.score(r[1]) for r in rows],regressor.predict(x),atol=1e-4)
    save(OUT/"plan_tree.json",spec)
    return spec


def run_query(db, policy, sql, rng):
    start = time.perf_counter_ns()
    choice = policy.suggest(sql)
    latency = elapsed(start)
    start = time.perf_counter_ns()
    assert policy.suggest(sql)==choice
    hit = elapsed(start)
    start = time.perf_counter_ns()
    menu = candidates(db,sql,policy.sizes)
    first = menu[0].sql if menu else sql
    fixed_ms = elapsed(start)
    selected = {"original":sql,"model":choice,"fixed":first}
    result = {"changed":choice!=sql,"available":len(menu),"fixed_ms":fixed_ms,"choice":next(
        (o.action for o in menu if o.sql==choice),"KEEP"),"decision_ms":latency,"hit_ms":hit}
    expected = execute(db,sql,seconds=.75)
    timed = {sql:[]}
    rejected = []
    for arm in ("model","fixed"):
        query = selected[arm]
        if query==sql:
            continue
        try:
            actual = execute(db,query,seconds=.75)
            if difference(expected,actual,has_outer_order(sql)):
                raise ValueError("result mismatch")
            timed[query] = []
        except (sqlite3.Error,ValueError,OverflowError):
            rejected.append(arm)
            selected[arm] = sql
    result["rejected"] = rejected
    # Measure equal SQL once per round. Keep every unchanged input in workload totals.
    loops = {q:min(25,max(1,math.ceil(.35/max(.001,measured(db,q))))) for q in timed}
    for _ in range(5):
        order = list(timed)
        rng.shuffle(order)
        for seq in (order,order[::-1]):
            for q in seq:
                timed[q].append(measured(db,q,loops[q]))
    result["ms"] = {arm:median(timed[selected[arm]]) for arm in ARM_NAMES}
    result["accepted"] = {}
    result["net_accepted"] = {}
    for arm in ("fixed","model"):
        a,b = timed[sql],timed[selected[arm]]
        result["accepted"][arm] = median(a)>=1.1*median(b) and sum(u>v for u,v in zip(a,b))>=8
        cost = latency if arm=="model" else fixed_ms
        result["net_accepted"][arm] = median(a)>=1.1*(median(b)+cost) and sum(u>v+cost for u,v in zip(a,b))>=8
    return result


def run():
    from huggingface_hub import hf_hub_download
    source = hf_hub_download("HAL-9001/spider-databases","spider_data.zip",repo_type="dataset")
    with open(source,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with zipfile.ZipFile(source) as archive:
        train = split(archive,"train_spider.json")
        test = split(archive,"dev.json")
        assert not set(train).intersection(test)
        held_sql = {sql.lower() for queries in test.values() for sql in queries}
        train = {name:[s for s in queries if s.lower() not in held_sql] for name,queries in train.items()}
        rows, faults = train_rows(archive,train)
        spec = fit(rows)
        print("Model trained",len(rows),"pairs",flush=True)
        rng = random.Random(42)
        tests = []
        skipped = Counter()
        setup = 0
        for name,db,queries in databases(archive,test):
            start = time.perf_counter_ns()
            policy = PlanModel(db,spec)
            setup += elapsed(start)
            for sql in queries:
                try:
                    r = run_query(db,policy,sql,rng)
                    tests.append(dict(r,database=name,query_id=hashlib.sha256(sql.encode()).hexdigest()[:16]))
                except (sqlite3.Error,ValueError,OverflowError) as exc:
                    skipped[type(exc).__name__] += 1
            print("Evaluated",name,len(tests),flush=True)
        decisions = sorted(r["decision_ms"] for r in tests)
        stats = {"sqlite":sqlite3.sqlite_version,"train_databases":len(train),"databases_with_training_pairs":len({r[0] for r in rows}),
                 "training_pairs":len(rows),"training_faults":faults,"held_out_databases":len(test),
                 "unique_test_sql":sum(map(len,test.values())),"tested":len(tests),"skipped":dict(skipped),
                 "queries_with_alternatives":sum(bool(r["available"]) for r in tests),
                 "model_rewrites":sum(r["changed"] for r in tests),"catalog_setup_ms":setup,
                 "decision_p50_us":1000*median(decisions),"decision_p95_us":1000*decisions[math.ceil(.95*len(tests))-1],
                 "cached_decision_p50_us":1000*median(r["hit_ms"] for r in tests)}
        for arm in ARM_NAMES:
            stats[arm] = {"sql_ms":sum(r["ms"][arm] for r in tests),
                          "net_accepted":sum(r["net_accepted"].get(arm,False) for r in tests),
                          "rejected":sum(arm in r["rejected"] for r in tests),
                          "accepted":sum(r["accepted"].get(arm,False) for r in tests)}
        stats["inference_plus_sql_ms"] = sum(decisions)+stats["model"]["sql_ms"]
        stats["fixed_plus_sql_ms"] = sum(r["fixed_ms"] for r in tests)+stats["fixed"]["sql_ms"]
        stats["cached_plus_sql_ms"] = sum(r["hit_ms"] for r in tests)+stats["model"]["sql_ms"]
        stats["including_setup_ms"] = setup+stats["inference_plus_sql_ms"]
        print(json.dumps(stats),flush=True)
        save(OUT/"spider_results.json",{"summary":stats,"measurements":tests,"sha256":ARCHIVE})
