"""Supplementary full fetch on every input missing from a primary replication."""
import hashlib
import json
import random
import sqlite3
import time
from .transfer_eval import benchmark,summary,OUT,PRIMARY,ARMS
from .transfer import Transfer
from .transfer_data import REV,corpus,signature


def extended(db,sql,seconds):
    if not sql.lstrip().upper().startswith(("SELECT","WITH")):
        raise ValueError("not read-only SQL")
    deadline = time.monotonic()+6*seconds
    db.set_progress_handler(lambda: time.monotonic()>=deadline,2000)
    try:
        cur = db.execute(sql)
        columns = tuple(c[0] for c in cur.description)
        rows = cur.fetchmany(2_000_001)
        if len(rows)>2_000_000:
            raise ValueError("above extended limit")
        return columns,rows
    finally:
        db.set_progress_handler(None,0)


def run(weights,seed,missing):
    rng = random.Random(seed+9000)
    assert weights["revision"]==REV and set(missing)<=set(PRIMARY)
    data = dict(seed=seed,revision=REV,sqlite=sqlite3.sqlite_version,databases={},
                weights=hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest())
    for name,db,queries in corpus(PRIMARY):
        if name not in missing:
            continue
        rng.shuffle(queries)
        group = data["databases"][name] = []
        policies = {k:Transfer(db,weights) for k in ARMS}
        for idx,sql in queries:
            if signature(sql) in missing[name]:
                row = benchmark(policies,idx,sql,rng,fetch=extended)
                group.append(row)
                print(name,idx,row.get("n"),row.get("error"),summary([row]),flush=True)
        assert sorted(r["hash"] for r in group)==sorted(missing[name])
        if len(data["databases"])==len(missing):
            break
    assert set(data["databases"])==set(missing)
    (OUT/"retry.json").write_text(json.dumps(data))
