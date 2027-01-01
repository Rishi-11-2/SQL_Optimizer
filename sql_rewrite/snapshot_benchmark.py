"""Same CPU-only workload for lightweight local runs and Kaggle. No external libraries."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from statistics import median
import time

from .access_benchmark import summarize, trial
from .access_model import AccessModel
from .snapshot_access import SnapshotAccess
from .spider_benchmark import OUT, elapsed, save


def holdout():
    """Six new snapshots. Vary index creation and data order independently."""
    rng = random.Random(817423)
    for i in range(6):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE visits(
                    unit TEXT, duration INTEGER, department INTEGER,
                    charge INTEGER, detail TEXT
                );
            """)
            rows = []
            for j in range((6203,14317,23009)[i//2]):
                duration = None if j%23==0 else rng.randrange(1,501)
                unit = rng.choices(["lake","west","hill",None],weights=(
                    [5,15,75,5] if i%2 else [63,29,3,5]))[0]
                rows.append((unit,duration,rng.randrange(21),None if j%7==0 else rng.randrange(-8,500),
                             "item"*int(i+3)))
            if i%3==1:
                rows.sort(key=lambda x:x[1] or 0)
            if i%3==2:
                rows.sort(key=lambda x:x[0] or "")
            db.executemany("INSERT INTO visits VALUES(?,?,?,?,?)",rows)
            for col in (["unit","duration"] if i%2 else ["duration","unit"]):
                db.execute(f"CREATE INDEX key_{col} ON visits({col})")
            db.execute("PRAGMA query_only=ON")
            filters = [
                ("MAX(charge),COUNT(charge)","duration<=404"),
                ("MIN(charge),COUNT(*)","duration>=162 AND duration<276"),
                ("department,MAX(charge),AVG(charge)","unit='hill'"),
                ("department,MIN(charge)","duration>=65 AND unit='lake'"),
                ("AVG(charge),SUM(charge)","unit='west' AND duration>381"),
                ("MIN(charge),SUM(charge)","duration>490 AND unit='hill'"),
                ("COUNT(charge),MAX(department)","duration<312 AND duration>=11"),
                ("COUNT(*),MAX(charge)","duration=2"),
                ("SUM(charge),MAX(charge)","unit='lake'"),
                ("department,COUNT(charge)","duration<497 AND unit='west'")]
            sqls = [f"SELECT {p} FROM visits WHERE {w}"+
                    (" GROUP BY department" if p.startswith("department,") else "") for p,w in filters]
            yield f"visits_{i}",db,sqls


def compare(stream,weights,output,local=False):
    rows = []
    times = {"old":0.,"snapshot":0.}
    rng = random.Random(22)
    for name,db,queries in stream:
        start = time.perf_counter_ns()
        old = AccessModel(db,weights)
        times["old"] += elapsed(start)
        start = time.perf_counter_ns()
        new = SnapshotAccess(db,weights)
        times["snapshot"] += elapsed(start)
        policies = {"sqlite":lambda q:q,"old":old.uncached,"rule":new.heuristic,"model":new.uncached}
        for q in queries:
            before,after = old.options(q),new.options(q)
            assert before==after, (name,q,"sample discrepancy")
            r = trial(db,q,policies,rng)
            assert ("model" in r["changed"])==("old" in r["changed"])
            r.update(database=name,sql=q,eligible=bool(after))
            rows.append(r)
            if local:
                time.sleep(.06)
        print(name,len(rows),flush=True)
    summary = summarize(rows,times["snapshot"])
    active = [r for r in rows if r["eligible"]]
    summary.update(old_setup_ms=times["old"],eligible=len(active),
                   sqlite_version=sqlite3.sqlite_version,
                   weight_hash=hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest())
    for k in ("old","model","rule"):
        v = summary[k]
        v["total_ms"] = v["ms"]+times["old" if k=="old" else "snapshot"]
        v["active_us"] = median(r["decision_us"][k] for r in active) if active else None
    saved = summary["old"]["ms"]-summary["model"]["ms"]
    summary["amortization_queries_per_db"] = (max(0.,times["snapshot"]-times["old"])*len(rows)
        /len({r["database"] for r in rows})/saved if saved>0 else None)
    print(json.dumps(summary),flush=True)
    save(output,{"summary":summary,"rows":rows})


def run(weights):
    compare(holdout(),weights,OUT/"snapshot.json")


if __name__=="__main__":
    folder = Path(__file__).resolve().parents[1]/"results"/"sql_selector"
    w = json.loads((folder/"access_v1"/"plan_tree.json").read_text())
    (folder/"snapshot_local").mkdir(exist_ok=True)
    compare(holdout(),w,folder/"snapshot_local"/"snapshot.json",local=True)
