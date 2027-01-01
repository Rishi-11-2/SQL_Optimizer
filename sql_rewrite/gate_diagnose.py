"""Known failures only. No data from this job enters held-out comparisons."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from time import perf_counter_ns
from statistics import median

from .gate_eval import OUT, checksum
from .gate_fixtures import generate
from .gate_sources import fetch
from .evaluator import difference, execute, has_outer_order
from .plan_model import plan
from .router import Router
from .transfer_data import signature


def run(payload,pin=False):
    meta = payload["sources"]["sakila"]
    data = fetch(meta["url"])
    assert hashlib.sha256(data).hexdigest()==meta["sha"]
    w = payload["model"]
    out = dict(weights=checksum(w),sqlite=sqlite3.sqlite_version,pin=pin,rows=[])
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"input.db"
        p.write_bytes(data)
        with closing(sqlite3.connect(p.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            policy = Router(db,w)
            policy.pin = pin
            for i,q in generate(db,meta,"sakila"):
                if i not in (4897,7238,23066):
                    continue
                query,action = policy.choose(q,"model")
                assert query==policy.choose(q,"matched_rule")[0]
                r = dict(id=i,hash=signature(q),original=q,proposal=query,action=action,
                         before=plan(db,q),after=plan(db,query))
                print(i,action,r["after"],flush=True)
                if q!=query:
                    try:
                        t = perf_counter_ns()
                        ref = execute(db,q,120)
                        r["original_ns"] = perf_counter_ns()-t
                        elapsed = []
                        for step in range(10):
                            t = perf_counter_ns()
                            candidate,_ = policy.choose(q,"model")
                            got = execute(db,candidate,120)
                            elapsed.append(perf_counter_ns()-t)
                            assert candidate==query and not difference(ref,got,has_outer_order(q))
                        r["proposal_ns"] = median(elapsed)
                    except sqlite3.Error as exc:
                        r["error"]=str(exc)
                out["rows"].append(r)
                print(i,r.get("original_ns"),r.get("proposal_ns"),flush=True)
                (OUT/"diagnostic.json").write_text(json.dumps(out,indent=2))
