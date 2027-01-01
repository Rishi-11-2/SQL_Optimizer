"""Stream the frozen CPU measurements. No SQL replay, network or training."""
from array import array
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time

from .scale_eval import FROZEN,SREV,QREV
from .transfer_eval import ARMS
from .transfer_report import read,ROOT as TRANSFER

ROOT = TRANSFER.parent/"scale100"


def timing(row):
    result = {}
    diff = row["different"]
    assert diff==(row["plans"]["model"]!=row["plans"]["rule"])
    for k in ARMS:
        t,d = row["total_ms"][k],row["decision_ms"][k]
        assert len(t)==len(d)==(10 if diff else 4)
        assert all(a>=b>=0 for a,b in zip(t,d))
        assert (k in row["changed"])==(row["plans"][k]!=row["hash"])
        assert not(k in row["rejected"] and k in row["changed"])
        cost = median(d)
        other = row["total_ms"]["rule" if k=="model" else "model"]
        ms = median(t)
        result[k] = (ms,cost,ms+row["first_ms"][k]-cost,
                     diff and ms*1.1<=median(other) and sum(a<b for a,b in zip(t,other))>=8)
    same = 0. if diff else median(t-d for k in ARMS for t,d in
                                 zip(row["total_ms"][k],row["decision_ms"][k]))
    return result,same


class Stats:
    def __init__(self):
        self.db = defaultdict(lambda:[0.,0.,0])
        self.values = {k:Counter() for k in ARMS}
        self.decision = {k:array("d") for k in ARMS}
        self.count = Counter()
        self.shapes = set()

    def add(self,r,measured):
        metrics,shared = measured
        diff = r["different"]
        self.count["scored"]+=1
        self.count["different"]+=diff
        self.count["join"]+=r["join"]
        self.count["empty"]+=r["n"]==0
        if r.get("eligible") is not None:
            self.count["eligible"]+=r["eligible"]
        if "shape" in r:
            self.shapes.add(r["shape"])
        m = self.db[r["db"]]
        m[2]+=1
        for i,k in enumerate(ARMS):
            v = self.values[k]
            t,d,first,win = metrics[k]
            m[i]+=t
            v["ms"]+=t
            v["planning_ms"]+=d
            v["first_ms"]+=first
            v["tie_adjusted_ms"]+=t if diff else shared+d
            v["disagreement_ms"]+=t if diff else 0.
            v["wins"]+=win
            v["changed"]+=k in r["changed"]
            v["rejected"]+=k in r["rejected"]
            self.decision[k].append(d*1000)

    def final(self):
        if not self.db:
            return {"scored":0}
        v = {**self.count,**self.values,"databases":len(self.db),
             "ahead":sum(m<r for r,m,n in self.db.values())}
        if self.shapes:
            v["skeletons"] = len(self.shapes)
        for k in ARMS:
            d = sorted(self.decision[k])
            v[k]["median_us"] = median(d)
            v[k]["p95_us"] = d[int(.95*len(d))]
        for col in ("ms","first_ms","tie_adjusted_ms"):
            v[col+"_saved_pct"] = 100*(1-v["model"][col]/v["rule"][col])
        dbs = sorted(self.db.items(),key=lambda p:p[1][0]-p[1][1],reverse=True)
        v["largest_gains_ms"] = {n:r-m for n,(r,m,_) in dbs[:3]}
        v["largest_losses_ms"] = {n:r-m for n,(r,m,_) in dbs[-3:]}
        for size in (1,2):
            if len(dbs)>size:
                v[f"without_best_{size}_pct"] = 100*(1-sum(m for _,(_,m,_) in dbs[size:])/
                                                     sum(r for _,(r,_,_) in dbs[size:]))
        return v


def manifest_paths(kind):
    stress = kind=="stress"
    entries = {}
    for i,key in enumerate(("s1","s2") if stress else ("a","b","c")):
        path = ROOT/key
        d = read(path/("stress.json" if stress else "manifest.json"))
        assert d["weights"]==FROZEN
        if not stress:
            assert d["queries"]==QREV and d["schemas"]==SREV and d["loader"]=="sqale-0.2.0"
        for index,meta in d["parts"].items():
            j = int(index)
            assert j not in entries and j%(2 if stress else 3)==i
            f = path/(f"stress-{j:03d}.jsonl.gz" if stress else f"rows-{j:02d}.jsonl.gz")
            assert f.is_file()
            entries[j] = (f,meta)
    assert sorted(entries)==list(range(100 if stress else 17))
    return entries


def stream(kind):
    if kind=="bird":
        b = read(ROOT/"bird/bird.json")
        assert b["weights"]==FROZEN
        assert not set(b["databases"])&set(read(TRANSFER/"fit/model.json")["train"])
        for name,group in b["databases"].items():
            for r in group:
                yield dict(r,db=name,join=True)
        return
    for f,meta in manifest_paths(kind).values():
        n = scored = diff = 0
        with gzip.open(f,"rt") as fd:
            for row in map(json.loads,fd):
                n+=1
                if n%500==0:
                    # Yield periodically on the laptop during the streaming audit.
                    time.sleep(.02)
                if "error" not in row:
                    scored+=1
                    diff+=row["different"]
                yield row
        assert (n,scored,diff)==(meta["total"],meta["scored"],meta.get("different",0))


def run(kind):
    weights = read(TRANSFER/"fit/model.json")
    assert hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()==FROZEN
    train = {r["hash"] for r in read(TRANSFER/"train/pairs.json")["rows"]}
    previous = {r["hash"] for rows in read(TRANSFER/"a/bench.json")["databases"].values() for r in rows}
    seen = set()
    errors = Counter()
    scopes = defaultdict(Stats)
    rejected = Counter()
    limit = None
    if kind=="sqale":
        hashes = sorted(r["hash"] for r in stream(kind) if "error" not in r)
        limit = hashes[99999]
        del hashes
    for r in stream(kind):
        h = r["hash"]
        assert h not in seen and h not in train and h not in previous
        seen.add(h)
        if "error" in r:
            errors[r["error"].split(":")[0]]+=1
            continue
        m = timing(r)
        scopes["all"].add(r,m)
        rejected.update(k+" "+v for k,v in r["rejected"].items())
        if kind=="sqale":
            if h<=limit:
                scopes["100k"].add(r,m)
            if r["join"]:
                scopes["joins"].add(r,m)
            if r.get("eligible"):
                scopes["eligible"].add(r,m)
            if r["split"]=="test":
                scopes["official_test_split"].add(r,m)
        if kind=="stress":
            assert r["eligible"]
            scopes["layout_"+str(1+int(r["db"].split("_")[-1])%3)].add(r,m)
    assert len(seen)=={"sqale":176944,"bird":2460,"stress":100000}[kind]
    if limit:
        assert scopes["100k"].count["scored"]==100000
    report = dict(weights=FROZEN,attempted=len(seen),errors=errors,rejections=rejected,
                  threshold=limit,scopes={k:v.final() for k,v in scopes.items()})
    for name,v in report["scopes"].items():
        print(kind,name,v["scored"],v["different"],v["databases"],v["ahead"],
              round(v["rule"]["ms"],2),round(v["model"]["ms"],2),round(v["ms_saved_pct"],3))
    (ROOT/(kind+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    for kind in sys.argv[1:] or ["bird","sqale","stress"]:
        run(kind)
