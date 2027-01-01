"""Re-measure only the interrupted inputs with a longer timeout for every arm."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tempfile

from .gate_eval import ARMS, OUT, checksum, trial
from .gate_fixtures import generate
from .gate_sources import fetch
from .plan_model import plan
from .two_stage import TwoStage


def run(payload,target):
    meta = payload["sources"]["sakila"]
    data = fetch(meta["url"])
    assert hashlib.sha256(data).hexdigest()==meta["sha"]
    w = payload["model"]
    out = dict(weights=checksum(w),sqlite=sqlite3.sqlite_version,seconds=120,rows=[])
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"input.db"
        p.write_bytes(data)
        with closing(sqlite3.connect(p.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            policy = TwoStage
            if "router" in w:
                from .router import Router
                policy = Router
            policies = {k:policy(db,w) for k in ARMS if k!="sqlite"}
            for i,q in generate(db,meta,"sakila",target):
                if i!=target:
                    continue
                print(i,q,plan(db,q),flush=True)
                r = trial(policies,random.Random(805+i),q,120,120,True)
                r.update(id=i,db="sakila",query=q,extended=True)
                print(i,r["actions"],r["decision"],flush=True)
                out["rows"].append(r)
                (OUT/"retry.json").write_text(json.dumps(out,indent=2))
