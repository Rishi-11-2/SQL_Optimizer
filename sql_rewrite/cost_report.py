"""Stream timing logs and audit database separation, replication and net savings."""
from array import array
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import time

from .cost_data import DEV,TEST
from .cost_eval import ARMS,digest
from .cost_model import ACTIONS
from .gate_report import history,HASH

ROOT = Path(__file__).resolve().parents[1]/"results/sql_selector/cost"
FROZEN = "a1a29ceeb30d74fc64ce52c52f32515721a46419fe633ed23de31b901e125925"


def read(path):
    return json.loads(path.read_text())


def prior():
    known = history()
    n = 0
    for p in sorted((ROOT.parent/"gate").glob("*/rows-*.jsonl.gz")):
        with gzip.open(p) as fp:
            for line in fp:
                known.add(bytes.fromhex(HASH.search(line)[1].decode()))
                n+=1
                if n%1000==0:
                    time.sleep(.01)
    assert n==310000
    return known


def measured(r):
    t = r["times"]
    d = r["decision"]
    a,b,native = r["choice"]
    assert native==-1 and d[2]==0
    assert 0<=a<4+int(r["ordered"]) and 0<=b<4+int(r["ordered"])
    count = 10 if a!=b else 4
    assert len(d)==len(t)==3 and all(len(v)==count and min(v)>0 for v in t)
    elapsed = list(map(median,t))
    assert all(u>=v>=0 for u,v in zip(elapsed,d))
    shared = (elapsed[0]+elapsed[1]-d[0]-d[1])/2
    def wins(x,y):
        return int(a!=b and elapsed[x]*1.10<=elapsed[y] and sum(
            u<v for u,v in zip(t[x],t[y]))>=8)
    result = Counter(n=1,empty=int(r["n"]==0),different=int(a!=b),
                     model_wins=wins(1,0),rule_wins=wins(0,1))
    for j,k in enumerate(ARMS):
        result[k] = elapsed[j]
        result[k+"_decision"] = d[j]
        result[k+"_equal"] = shared+d[j] if a==b and j<2 else elapsed[j]
        result[k+"_different"] = elapsed[j] if a!=b else 0.
    return result


def pct(r,m):
    return 100*(1-m/r)


def stats(c):
    out = {k:v for k,v in c.items() if k in ("n","empty","different","model_wins","rule_wins")}
    for k in ARMS:
        out[k] = {x:(c[k+x]/1e9) for x in ("_decision","_setup","_equal","_different")}
        out[k]["s"] = (c[k]+c[k+"_setup"])/1e9
        out[k]["_equal"]+=out[k]["_setup"]
    for comparison in ("rule","sqlite"):
        out["vs_"+comparison] = pct(out[comparison]["s"],out["model"]["s"])
    out["equalized"] = pct(out["rule"]["_equal"],out["model"]["_equal"])
    return out


def interval(dbs):
    pairs = [(v["rule"]["s"],v["model"]["s"]) for v in dbs.values()]
    rng = random.Random(615)
    def draw():
        sample = rng.choices(pairs,k=len(pairs))
        return pct(sum(r for r,m in sample),sum(m for r,m in sample))
    vals=sorted(draw() for _ in range(10000))
    return [vals[249],vals[9749]]


def audit(tag,known,training,catalog):
    seed = {"a":703,"b":992}[tag]
    names = [n for n in TEST if len(catalog[n]["cols"])>=4]
    assert len(names)==30
    seen = set()
    shapes = set()
    dbs = {}
    overall = Counter()
    kinds = defaultdict(Counter)
    actions = defaultdict(Counter)
    decisions = [array("d"),array("d")]
    fingerprint = hashlib.sha256()
    for shard in range(3):
        folder = ROOT/f"{tag}{shard}"
        m = read(folder/"manifest.json")
        assert (m["shard"],m["seed"],m["weights"])==(shard,seed,FROZEN)
        assert set(map(int,m["parts"]))==set(range(shard,30,3))
        for i in range(shard,30,3):
            part = m["parts"][str(i)]
            name = names[i]
            assert name==part["name"] and part["sha"]==catalog[name]["sha"]
            assert set(part["setup"])=={"rule","model"} and min(part["setup"].values())>0
            c = Counter({k+"_setup":v for k,v in part["setup"].items()})
            ids = {}
            with gzip.open(folder/f"q{i:02}.jsonl.gz") as fp:
                for row in map(json.loads,fp):
                    h = bytes.fromhex(row["hash"])
                    assert h not in seen and h not in known and h not in training
                    assert row["id"] not in ids
                    seen.add(h)
                    shapes.add(bytes.fromhex(row["shape"]))
                    ids[row["id"]] = h+bytes(row["choice"][:2])+row["n"].to_bytes(4,"big")
                    values = measured(row)
                    c.update(values)
                    kinds["topk" if row["ordered"] else "aggregate"].update(values)
                    for j in range(2):
                        decisions[j].append(row["decision"][j]/1000)
                        actions[ARMS[j]][ACTIONS[row["choice"][j]]]+=1
                    if len(seen)%500==0:
                        time.sleep(.015)
            assert len(ids)==part["count"]==3333+(i<10)
            assert c["different"]==part["different"]
            for j in range(1,len(ids)+1):
                fingerprint.update(ids[j])
            dbs[name]=stats(c)
            overall.update(c)
    assert len(dbs)==30 and len(seen)==overall["n"]==100000
    s = stats(overall)
    for i,key in enumerate(("rule","model")):
        values = sorted(decisions[i])
        s[key]["median_us"] = median(values)
        s[key]["p95_us"] = values[int(.95*len(values))]
    best = max(dbs,key=lambda k:dbs[k]["rule"]["s"]-dbs[k]["model"]["s"])
    without = pct(s["rule"]["s"]-dbs[best]["rule"]["s"],s["model"]["s"]-dbs[best]["model"]["s"])
    return dict(summary=s,seed=seed,db_wins=sum(v["vs_rule"]>0 for v in dbs.values()),
                bootstrap95=interval(dbs),best=best,without_best=without,actions=actions,
                patterns=len(shapes),fingerprint=fingerprint.hexdigest(),databases=dbs,
                excluding_setup_by_kind={k:stats(c) for k,c in kinds.items()})


def run():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    weights = read(ROOT/"wide/weights.json")
    assert digest(weights)==read(ROOT/"wide/fit.json")["weights"]==FROZEN
    catalog = read(ROOT/"catalog/catalog.json")
    groups = [[k for k in group if len(catalog[k]["cols"])>=4] for group in (DEV,TEST)]
    assert sorted(groups[0])==weights["train"]
    assert len({catalog[n]["sha"] for n in groups[0]+groups[1]})==50
    assert not {k.split("/")[0] for k in groups[0]}&{k.split("/")[0] for k in groups[1]}
    training = read(ROOT/"train/train.json")
    assert {r[0] for r in training}==set(groups[0])
    train = {bytes.fromhex(r[1]) for r in training}
    assert len(train)==len(training)==12000
    del training
    known = prior()
    print("Previous signatures",len(known),flush=True)
    results = {}
    for tag in ("a","b"):
        r = audit(tag,known,train,catalog)
        print(tag,r["summary"],r["bootstrap95"],r["db_wins"],r["without_best"],flush=True)
        results[tag]=r
    assert results["a"]["fingerprint"]==results["b"]["fingerprint"]
    success = all(min(r["summary"]["vs_rule"],r["summary"]["equalized"])>0 for r in results.values())
    robust = success and all(min(r["bootstrap95"][0],r["without_best"])>0 for r in results.values())
    output = dict(model=FROZEN,prior=len(known),training=len(train),replicated=success,
                  robust=robust,results=results)
    (ROOT/"summary.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    run()
