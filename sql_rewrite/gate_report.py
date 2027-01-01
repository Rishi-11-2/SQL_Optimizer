"""Audit saved Kaggle CPU measurements using only the standard library."""
from array import array
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys
import time

from .gate_eval import ARMS,checksum
from .gate_fixtures import NAMES
from .transfer_data import signature

ROOT = Path(__file__).resolve().parents[1]/"results/sql_selector/gate"
DIGEST = "e1d6e6cc2393c3cab9022a426047d9ba133c68640e9e5fc99661ce14fa621e12"
ROUTER = "14c70cbd886a73602f6344a5aae9f0f8c9c401ca53339926b22d77eb7793a0ac"
HASH = re.compile(rb'"hash"\s*:\s*"([a-f0-9]{64})"')


def read(p):
    return json.loads(p.read_text())


def history():
    prev = ROOT.parent/"scale100"
    train = ROOT.parent/"transfer"
    files = [prev/"bird/bird.json",train/"train/pairs.json",train/"a/bench.json",ROOT/"pilot/labels.json"]
    seen = {bytes.fromhex(h.decode()) for p in files for h in HASH.findall(p.read_bytes())}
    n = 0
    for folder in ("a","b","c","s1","s2"):
        for p in (prev/folder).glob("*.jsonl.gz"):
            with gzip.open(p) as f:
                for row in f:
                    seen.add(bytes.fromhex(HASH.search(row)[1].decode()))
                    n+=1
                    if n%1000==0:
                        time.sleep(.01)
    assert n==276944
    return seen


def records(path,metadata):
    stats = Counter()
    with gzip.open(path) as f:
        for i,r in enumerate(map(json.loads,f)):
            if i%500==0:
                time.sleep(.012)
            stats["total"]+=1
            if "error" in r:
                stats["errors"]+=1
            else:
                stats["changed"]+=bool(r["choice"]["model"])
                stats["rejected"]+="model" in r["rejected"]
                stats["routed"]+=r["actions"]["model"]!="skip"
            yield r
    assert stats==Counter(metadata), (path,stats,metadata)


def fixtures(kind):
    offset,digest = (25000,ROUTER) if kind=="next" else (0,DIGEST)
    for i in range(4):
        d = ROOT/f"{kind}{i}"
        m = read(d/"manifest.json")
        assert (m["worker"],m["count"],m["weights"])==(i,4,digest)
        for name in NAMES:
            for j in range(2):
                seq = 3309+2*i+j
                for k,r in enumerate(records(d/f"rows-{name}-{seq}.jsonl.gz",m["parts"][name][j])):
                    assert r["db"]==name and r["id"]==offset+8*k+4*j+i+1
                    yield r


def timing(r):
    a = r["choice"]
    assert set(a)==set(ARMS) and a["sqlite"]==0
    if "path" in r:
        assert r["path"] in {"rule","model","skip","rescue"}
        assert (r["path"]=="skip")==(r["actions"]["model"]=="skip")
    else:
        assert (r["actions"]["model"]=="skip")==(r["actions"]["matched_rule"]=="skip")
    trials = 2 if r.get("extended") else (10 if any(a.values()) else 4)
    total = {}
    costs = r["decision"]
    shared = defaultdict(list)
    for k in ARMS:
        ns = r["ns"][k]
        assert len(ns)==trials and min(ns)>0
        assert bool(a[k])==(r["actions"][k] in ("filter","flip","rescue") and k not in r["rejected"])
        total[k] = median(ns)
        assert total[k]>=costs[k]>=0
        shared[a[k]].append(total[k]-costs[k])
    shared = {x:median(v) for x,v in shared.items()}
    def wins(x,y):
        return (a[x]!=a[y] and total[x]*1.10<=total[y] and
                sum(p<q for p,q in zip(r["ns"][x],r["ns"][y]))>=8)
    return {k:dict(ns=total[k],decision=costs[k],first=total[k]-costs[k]+r["first"][k],
                   equalized=shared[a[k]]+costs[k],changed=int(bool(a[k])),
                   rejected=int(k in r["rejected"]),different=int(a[k]!=a["model"]),
                   model_wins=int(wins("model",k)),model_losses=int(wins(k,"model")),
                   skipped=int(r["actions"][k]=="skip")) for k in ARMS}


class Stats:
    def __init__(self):
        self.values = {k:Counter() for k in ARMS}
        self.latencies = {k:array("d") for k in ARMS}
        self.count = 0
        self.empty = 0
        self.by_db = defaultdict(lambda:Counter())

    def add(self,r,t):
        self.count+=1
        self.empty+=r["n"]==0
        by_db = self.by_db[r["db"]]
        for k,m in t.items():
            self.values[k].update(m)
            self.latencies[k].append(m["decision"]/1000)
            by_db[k]+=m["ns"]

    def result(self):
        out = dict(n=self.count,empty=self.empty,databases=len(self.by_db))
        for k,v in self.values.items():
            d = sorted(self.latencies[k])
            out[k] = dict(v,median_us=median(d),p95_us=d[int(.95*len(d))],
                          db_wins=sum(m["model"]<m[k] for m in self.by_db.values()))
            for name in ("ns","first","equalized"):
                out[k][name+"_saved_pct"]=100*(1-self.values["model"][name]/v[name])
        return out


def run(kind,prior):
    scopes = defaultdict(Stats)
    seen = set()
    failures = {}
    retries = {}
    overlap = 0
    cutoff = None
    if kind in ("demo","next"):
        source = fixtures(kind)
        for retry in sorted(ROOT.glob("tail*/retry.json")):
            data = read(retry)
            if data["weights"]!=(DIGEST if kind=="demo" else ROUTER):
                continue
            assert data["seconds"]==120
            for r in data["rows"]:
                assert signature(r["query"])==r["hash"]
                retries[r["hash"]]=r
    elif kind=="syn":
        d = ROOT/"syn"
        m = read(d/"manifest.json")
        assert m["weights"]==DIGEST
        path = d/"rows-syn.jsonl.gz"
        with gzip.open(path) as f:
            valid = sorted(bytes.fromhex(HASH.search(row)[1].decode()) for row in f if b'"error":' not in row)
        cutoff = [h for h in valid if h not in prior][99999]
        del valid
        source = records(path,m["parts"])
    else:
        raise ValueError(kind)
    for r in source:
        h = bytes.fromhex(r["hash"])
        assert h not in seen
        seen.add(h)
        if h in prior:
            overlap+=1
            assert kind=="syn"
            continue
        if "error" in r:
            failures[r["hash"]]=[r["db"],r["id"],r["error"]]
            if r["hash"] not in retries:
                continue
            old = r
            r = retries.pop(r["hash"])
            assert (r["db"],r["id"])==(old["db"],old["id"])
            t = timing(r)
            scopes["retry"].add(r,t)
        else:
            t = timing(r)
            if kind!="syn":
                scopes["capped"].add(r,t)
            elif cutoff and h>cutoff:
                continue
        scopes["sample"].add(r,t)
        if kind!="syn":
            scopes[r["db"]].add(r,t)
        if kind=="next":
            scopes["path_"+r["path"]].add(r,t)
        if r["actions"]["model"]!="skip":
            scopes["routed"].add(r,t)
        if r["choice"]["model"]:
            scopes["rewrites"].add(r,t)
    assert not retries
    assert len(seen)==(110000 if kind=="syn" else 100000)
    if kind=="syn":
        assert scopes["sample"].count==100000
    report = dict(weights=ROUTER if kind=="next" else DIGEST,attempted=len(seen),overlap=overlap,prior=len(prior),
                  failures=failures,cutoff=cutoff.hex() if cutoff else None,
                  scopes={k:v.result() for k,v in scopes.items()})
    for k,v in report["scopes"].items():
        print(kind,k,v["n"],v["databases"],*[round(v[a]["ns"]/1e9,5) for a in ARMS],
              "changes",*[v[a]["changed"] for a in ARMS],flush=True)
    (ROOT/f"{kind}.json").write_text(json.dumps(report,indent=2)+"\n")
    prior.update(seen)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    assert checksum(read(ROOT/"fit/model.json"))==read(ROOT/"fit/fit.json")["weights"]==DIGEST
    prior = history()
    print("Prior signatures",len(prior),flush=True)
    run("demo",prior)
    if "--demo-only" not in sys.argv:
        run("syn",prior)
        assert checksum(read(ROOT/"router/model.json"))==read(ROOT/"router/fit.json")["weights"]==ROUTER
        run("next",prior)
