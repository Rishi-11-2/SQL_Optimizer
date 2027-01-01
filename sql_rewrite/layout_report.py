"""Audit the reported latency and physical designs using only saved Kaggle logs."""
from collections import Counter
import gzip,hashlib,json,random,time
from pathlib import Path
from statistics import median

from .layout import MENU
from .layout_eval import ARMS,FROZEN,digest
from .open_report import ROOT as OPEN, read, split, TRAIN, TEST, HASH,pct
from .projection_report import previous

ROOT=OPEN.parent/"layout"
PARTS=("total","summary","inference","build","execute","cleanup")


def exclusion():
    seen=previous()
    for path in sorted(OPEN.glob("c[012]/q*.jsonl.gz")):
        with gzip.open(path) as f:
            for line in f:
                seen.add(bytes.fromhex(HASH.search(line)[1].decode()))
                if len(seen)%1000==0:
                    time.sleep(.01)
    assert len(seen)==219500
    return seen


def bootstrap(pairs):
    rng=random.Random(20261219)
    draws=[]
    for _ in range(10000):
        control,model=zip(*rng.choices(pairs,k=len(pairs)))
        draws.append(pct(sum(control),sum(model)))
    draws.sort()
    return [draws[249],draws[9749]]


def audit(tag,catalog,seen,fit,collection):
    seed={"a":7381,"b":9143}[tag]
    dbs={}
    totals={k:Counter() for k in ARMS}
    sizes={k:Counter() for k in ("1-32","33-128","129+")}
    choices={arm:Counter() for arm in ARMS}
    times={arm:[] for arm in ARMS}
    fingerprint=hashlib.sha256()
    hashes=set()
    differences=0
    ordered=0
    for i,name in enumerate(split(catalog,TEST)):
        folder=ROOT/f"{tag}{i%3}"
        m=read(folder/"manifest.json")
        assert (m["seed"],m["weights"],m["shard"])==(seed,FROZEN,i%3)
        assert set(map(int,m["parts"]))==set(range(i%3,15,3))
        part=m["parts"][str(i)]
        assert (part["name"],part["sha"])==(name,catalog[name]["sha"])
        fields=set(sum(part["tables"].values(),[]))
        with gzip.open(folder/f"db{i:02d}.json.gz") as f:
            db=json.load(f)
        assert len(db["batches"])==part["groups"]
        assert set(db["setup"])==set(ARMS) and min(db["setup"].values())>0
        local={arm:Counter(total=t/1e9,setup=t/1e9) for arm,t in db["setup"].items()}
        for b in db["batches"]:
            n=len(b["hashes"])
            assert len(b["counts"])==n and n>0 and all(v>=0 for v in b["counts"])
            for key in b["hashes"]:
                h=bytes.fromhex(key)
                assert h not in seen and h not in hashes
                hashes.add(h)
            fingerprint.update(json.dumps([b["hashes"],b["counts"],b["choices"]],sort_keys=True).encode())
            ordered+=b["ordered"]
            changed=b["choices"]["rule"][1:]!=b["choices"]["model"][1:]
            differences+=changed
            group=sizes["1-32" if n<=32 else "33-128" if n<=128 else "129+"]
            group.update(batches=1,queries=n,different=int(changed))
            for arm in ARMS:
                v=local[arm]
                pick,join,indexes=b["choices"][arm]
                assert 0<=pick<len(MENU) and join==(pick!=0)
                kind,k=MENU[pick]
                assert len(indexes)==len(set(indexes)) and set(indexes)<=fields
                assert len(indexes)==(len(fields) if kind=="all" else min(k,len(fields)))
                choices[arm][kind+str(k)]+=1
                runs=b["timings"][arm]
                assert len(runs)==4 and all(len(row)==6 and min(row)>0 and row[0]>=sum(row[1:]) for row in runs)
                # Average the two central runs ranked by *total* to keep components additive.
                middle=sorted(runs,key=lambda row:row[0])[1:3]
                row={k:(a+b_)/2e9 for k,a,b_ in zip(PARTS,*middle)}
                v.update(row)
                v.update(batches=1,queries=n,joins=int(join),indexed=int(bool(indexes)),indexes=len(indexes),
                         partial=int(0<len(indexes)<len(fields)),covered_queries=n*int(join))
                times[arm].append(row["inference"]*1e6)
                group[arm]+=row["total"]
                group[arm+"_joins"]+=int(join)
                if changed:
                    v["different_s"]+=row["total"]
        assert local["rule"]["queries"]==part["queries"]==6666+2*int(i<5)
        for arm in ARMS:
            totals[arm].update(local[arm])
        dbs[name]=dict(rule=local["rule"]["total"],model=local["model"]["total"],queries=part["queries"])
    assert len(hashes)==100000 and ordered==50000 and len(dbs)==15
    pairs=[(d["rule"],d["model"]) for d in dbs.values()]
    for arm,v in totals.items():
        v["median_decision_us"]=median(times[arm])
        v["unattributed"]=v["total"]-v["setup"]-sum(v[k] for k in PARTS[1:])
        v["including_fit"]=v["total"]+fit[arm+"_fit_s"]
        v["including_collection"]=v["including_fit"]+collection
    def savings(k):
        return pct(totals["rule"][k],totals["model"][k])
    return dict(seed=seed,sqlite=m["sqlite"],digest=fingerprint.hexdigest(),totals=totals,
                differences=differences,breakdown=sizes,choices=choices,databases=dbs,
                saved_pct=savings("total"),fit_saved_pct=savings("including_fit"),
                all_saved_pct=savings("including_collection"),ci=bootstrap(pairs),
                db_wins=sum(a>b for a,b in pairs),equal_db_pct=sum(pct(a,b) for a,b in pairs)/len(pairs))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    c=read(OPEN/"catalog/catalog.json")
    fit=read(ROOT/"f0/fit.json")
    w=read(ROOT/"f0/weights.json")
    assert digest(w)==fit["weights"]==FROZEN
    assert set(w["train"])==set(split(c,TRAIN)) and not set(w["train"])&set(split(c,TEST))
    assert len({c[n]["sha"] for n in w["train"]+split(c,TEST)})==35
    assert all(c[n]["license"]=="https://creativecommons.org/licenses/by/4.0/" for n in w["train"]+split(c,TEST))
    durations=[max(r["time"] for r in read(ROOT/f"t{i}/sql-layout-t{i}.log") if r["stream_name"]=="stdout") for i in range(4)]
    seen=exclusion()
    data={tag:audit(tag,c,seen,fit,sum(durations)) for tag in "ab"}
    assert data["a"]["digest"]==data["b"]["digest"]
    data.update(training=fit,shared_label_job_seconds=durations,exclusions=len(seen),
                passed=all(d["saved_pct"]>=10 and d["all_saved_pct"]>=10 for d in (data["a"],data["b"])))
    for t in "ab":
        print(t,data[t]["saved_pct"],data[t]["ci"],data[t]["differences"],data[t]["db_wins"],data[t]["totals"])
    (ROOT/"summary.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
