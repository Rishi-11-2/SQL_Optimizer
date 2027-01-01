"""Full external corpus replay. The learned policy and rule stay frozen."""
from collections import Counter,defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import random
import re
import sqlite3
import time

from .scale_data import queries,file,SREV,QREV,OUT
from .evaluator import execute
from .plan_model import TOKEN
from .transfer import Transfer
from .transfer_data import groups,REV
from .transfer_eval import benchmark,ARMS

FROZEN = "d221392aa860b26faa4de75b7598f7901e5e2e022f5d6e9f2b19d52f8f446dfb"
RESERVED = set("""SELECT DISTINCT ALL WITH RECURSIVE AS FROM JOIN ON USING INNER LEFT OUTER RIGHT FULL CROSS
    NATURAL AND OR NOT WHERE IS TRUE FALSE NULL IN LIKE GLOB BETWEEN COLLATE CASE WHEN THEN ELSE END
    GROUP BY ORDER ASC DESC HAVING LIMIT OFFSET UNION EXCEPT INTERSECT EXISTS OVER PARTITION ROWS
    COUNT SUM MAX MIN AVG TOTAL ROUND CAST STRFTIME DATE DATETIME LENGTH IFNULL COALESCE SUBSTR
    LOWER UPPER ABS RANK ROW_NUMBER GROUP_CONCAT""".split())


def shape(sql):
    # Coarse token skeleton, intentionally collapsing identifiers and literals.
    def tag(t):
        if t.upper() in RESERVED:
            return t.upper()
        if t[0].isdigit() or t[0]=="'":
            return "?"
        if t[0].isalpha() or t[0] in ('_', '"', chr(96), '['):
            return "id"
        return t
    s = " ".join(tag(t) for t in TOKEN.findall(sql) if not t.startswith(("--","/*")))
    return hashlib.sha256(s.encode()).hexdigest()[:24]


def loader():
    from importlib.metadata import version
    import sys,subprocess
    subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","sqale==0.2.0"],check=True)
    assert version("sqale")=="0.2.0"
    from sqale import build_database
    return build_database


def populate(record):
    from sqale import build_database
    db = build_database(record)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db


def fetch(db,q,seconds):
    return execute(db,q,seconds=min(2.,seconds))


def stage(part,split,schema,items,weights,writer,stats):
    sid = schema["schema_id"]
    rng = random.Random(757+int(sid.split("_")[-1]))
    rng.shuffle(items)
    with closing(populate(schema)) as db:
        policies = {arm:Transfer(db,weights) for arm in ARMS}
        for qid,q,h,d in items:
            row = dict(id=qid,hash=h)
            try:
                row = benchmark(policies,qid,q,rng,fetch=fetch)
                assert row["hash"]==h
            except (sqlite3.Error,ValueError,OverflowError,KeyError,IndexError,TypeError) as e:
                row["error"] = "selector: "+str(e)[:100]
            join = bool(re.search(r"\bJOIN\b",q,re.I))
            row.update(db=sid,difficulty=d,join=join,shape=shape(q),split=split)
            if "error" not in row:
                try:
                    row["eligible"] = bool(policies["model"].alternatives(q))
                except (sqlite3.Error,ValueError,KeyError,IndexError,OverflowError,TypeError):
                    row["eligible"] = None
                stats["eligible"]+=bool(row["eligible"])
            stats["total"]+=1
            stats["join"]+=int(join)
            if "error" not in row:
                stats["scored"]+=1
                stats["different"]+=int(row["different"])
                stats["model_changes"]+=int("model" in row["changed"])
                stats["rule_changes"]+=int("rule" in row["changed"])
                stats["rejected"]+=bool(row["rejected"])
            writer.write(json.dumps(row,separators=(",",":"))+"\n")


def run(weights,index,count):
    digest = hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    assert digest==FROZEN and weights["revision"]==REV
    print("worker",index,"of",count,"weights",digest,flush=True)
    loader()
    blocked = {h for db in groups().values() for h in db}
    data = defaultdict(list)
    for sid,qid,q,h,d in queries():
        if h not in blocked:
            data[sid].append((qid,q,h,d))
    print("pool",len(data),sum(map(len,data.values())),flush=True)
    report = dict(loader="sqale-0.2.0",weights=digest,sqlite=sqlite3.sqlite_version,worker=index,count=count,
                  queries=QREV,schemas=SREV,parts={})
    for part in range(index,17,count):
        split,j = ("train",part) if part<16 else ("test",0)
        print("fetching part",part,flush=True)
        for attempt in range(3):
            try:
                parquet = file("Schemas",split,j)
                break
            except Exception:
                if attempt==2:
                    raise
                time.sleep(10*(attempt+1))
        stats = Counter()
        with gzip.open(OUT/f"rows-{part:02d}.jsonl.gz","wt",compresslevel=2) as writer:
            for batch in parquet.iter_batches(8):
                for schema in batch.to_pylist():
                    sid = schema["schema_id"]
                    items = data.get(sid)
                    if not items:
                        continue
                    stats["databases"]+=1
                    stage(part,split,schema,items,weights,writer,stats)
                    if stats["databases"]%150==0:
                        print(part,stats["databases"],stats["total"],stats["scored"],stats["eligible"],flush=True)
        print("complete",part,dict(stats),flush=True)
        report["parts"][part]=dict(stats)
        (OUT/"manifest.json").write_text(json.dumps(report,indent=2))
