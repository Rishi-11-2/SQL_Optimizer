"""Reproduce paired group and joint metrics from private CPU outputs."""
from array import array
from collections import Counter
import gzip,hashlib,json,time
from pathlib import Path
from statistics import median

from .cost_report import ARMS,read,prior,measured,stats,interval,pct,digest,HASH
from .open_data import split,TRAIN,TEST
ROOT=Path(__file__).resolve().parents[1]/"results/sql_selector/open"
FROZEN="3ed9a98d1eee7faa26cda8731445c1e4252ce73e1160c8b742edc1d824ee1cc3"
GROUPS=("aggregate","topk","all")


def prior_signatures():
    known=prior()
    old=ROOT.parent/"cost"
    known.update(bytes.fromhex(r[1]) for r in read(old/"train/train.json"))
    n=0
    for p in sorted(old.glob("a*/q*.jsonl.gz")):
        with gzip.open(p) as f:
            for line in f:
                known.add(bytes.fromhex(HASH.search(line)[1].decode()))
                n+=1
                if n%1000==0:
                    time.sleep(.015)
    assert n==100000
    return known


def summarize(dbs,total,decisions):
    s=stats(total)
    for k,d in decisions.items():
        z=sorted(d)
        s[k]["median_us"]=median(z)
        s[k]["p95_us"]=z[int(.95*len(z))]
    best=max(dbs,key=lambda n:dbs[n]["rule"]["s"]-dbs[n]["model"]["s"])
    without=pct(s["rule"]["s"]-dbs[best]["rule"]["s"],s["model"]["s"]-dbs[best]["model"]["s"])
    return dict(summary=s,databases=dbs,db_wins=sum(v["vs_rule"]>0 for v in dbs.values()),
                bootstrap95=interval(dbs),best=best,without_best=without)


def audit(tag,c,known):
    names=split(c,TEST)
    seed={"a":1717,"b":2718}[tag]
    seen=set()
    fingerprint=hashlib.sha256()
    dbs={k:{} for k in GROUPS}
    totals={k:Counter() for k in GROUPS}
    costs={k:{arm:array("d") for arm in ARMS[:2]} for k in GROUPS}
    for shard in range(3):
        folder=ROOT/f"{tag}{shard}"
        meta=read(folder/"manifest.json")
        assert (meta["shard"],meta["seed"],meta["weights"])==(shard,seed,FROZEN)
        assert set(map(int,meta["parts"]))==set(range(shard,15,3))
        for i in range(shard,15,3):
            n=names[i]
            info=meta["parts"][str(i)]
            assert info["name"]==n and info["sha"]==c[n]["sha"]
            assert set(info["setup"])=={"model","rule"} and min(info["setup"].values())>0
            local={k:Counter({a+"_setup":v/2 for a,v in info["setup"].items()}) for k in GROUPS[:2]}
            ids={}
            with gzip.open(folder/f"q{i:02}.jsonl.gz") as f:
                for r in map(json.loads,f):
                    h=bytes.fromhex(r["hash"])
                    assert h not in seen and h not in known and r["id"] not in ids
                    seen.add(h)
                    assert r["ordered"]==bool(r["id"]%2)
                    ids[r["id"]]=h+bytes(r["choice"][:2])+r["n"].to_bytes(4,"big")
                    group=GROUPS[int(r["ordered"])]
                    local[group].update(measured(r))
                    for k in (group,"all"):
                        for a,v in zip(ARMS[:2],r["decision"]):
                            costs[k][a].append(v/1000)
                    if len(seen)%500==0:
                        time.sleep(.012)
            assert len(ids)==info["count"]==6666+2*int(i<5)
            for j in range(1,len(ids)+1):
                fingerprint.update(ids[j])
            local["all"]=local["topk"].copy()
            local["all"].update(local["aggregate"])
            assert local["all"]["different"]==info["different"]
            for k in GROUPS:
                dbs[k][n]=stats(local[k])
                totals[k].update(local[k])
    assert len(seen)==100000 and all(totals[k]["n"]==50000 for k in GROUPS[:2])
    out=dict(seed=seed,fingerprint=fingerprint.hexdigest(),sqlite=meta["sqlite"])
    for k in GROUPS:
        out[k]=summarize(dbs[k],totals[k],costs[k])
        e=out[k]
        print(tag,k,*(round(e["summary"][a]["s"],4) for a in ARMS),round(e["summary"]["vs_rule"],3),
              e["bootstrap95"],e["db_wins"],round(e["without_best"],3),flush=True)
    return out


def run():
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    c=read(ROOT/"catalog/catalog.json")
    weights=read(ROOT/"early/weights.json")
    assert digest(weights)==read(ROOT/"early/fit.json")["weights"]==FROZEN
    assert len(split(c,TRAIN))==20 and len(split(c,TEST))==15
    used=split(c,TRAIN)+split(c,TEST)
    assert len({c[n]["sha"] for n in used})==35
    assert all(c[n]["license"]=="https://creativecommons.org/licenses/by/4.0/" for n in used)
    known=prior_signatures()
    train=read(ROOT/"train/train.json")
    assert set(weights["train"])=={r[0] for r in train}==set(split(c,TRAIN))
    assert len({r[1] for r in train})==len(train)==24000
    known.update(bytes.fromhex(r[1]) for r in train)
    del train
    print("prior and training signatures",len(known),flush=True)
    a,b=(audit(tag,c,known) for tag in "ab")
    assert a["fingerprint"]==b["fingerprint"]
    out=dict(a=a,b=b,weights=FROZEN,signatures=len(known),passed=all(
        v[k]["summary"]["vs_rule"]>0 for v in [a,b] for k in GROUPS[:2]))
    (ROOT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    run()
