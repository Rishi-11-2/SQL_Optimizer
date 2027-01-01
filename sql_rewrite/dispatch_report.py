"""Recompute the paired experiment from downloaded Kaggle CPU output."""
from collections import Counter
import gzip,hashlib,json
from statistics import median
from .dispatch_eval import ARMS,FROZEN,digest
from .dispatch_package import RESULT,OUTPUT,OPEN,read
from .layout_report import bootstrap,exclusion,split,TRAIN,TEST,pct,MENU

PHASES=("total","routing","planning","build","execution","cleanup")


def previous():
    seen=exclusion()
    for p in OUTPUT.glob("a[012]/db*.json.gz"):
        with gzip.open(p) as f:
            for b in json.load(f)["batches"]:
                seen.update(bytes.fromhex(h) for h in b["hashes"])
    assert len(seen)==319500
    return seen


def audit(tag,catalog,excluded,charges):
    seed={"a":4721,"b":6817}[tag]
    fingerprint=hashlib.sha256()
    hashes=set()
    counts=Counter()
    dbs={}
    totals={a:Counter() for a in ARMS}
    wall={a:[] for a in ARMS}
    for i,name in enumerate(split(catalog,TEST)):
        folder=RESULT/f"{tag}{i%3}"
        m=read(folder/"manifest.json")
        assert (m["seed"],m["weights"],m["shard"])==(seed,FROZEN,i%3)
        assert set(map(int,m["parts"]))==set(range(i%3,15,3))
        part=m["parts"][str(i)]
        assert (part["name"],part["sha"])==(name,catalog[name]["sha"])
        fields=set(sum(part["tables"].values(),[]))
        with gzip.open(folder/f"db{i:02d}.json.gz") as f:
            data=json.load(f)
        assert len(data["batches"])==part["groups"]
        assert set(data["setup"])==set(ARMS) and min(data["setup"].values())>0
        local={a:Counter(total=t/1e9,setup=t/1e9) for a,t in data["setup"].items()}
        for b in data["batches"]:
            n=len(b["hashes"])
            assert n>0 and len(b["counts"])==n and min(b["counts"])>=0
            for key in b["hashes"]:
                h=bytes.fromhex(key)
                assert h not in hashes and h not in excluded
                hashes.add(h)
            choices=b["choices"]
            assert choices["skip"][0] and not choices["full"][0]
            assert choices["model"][:4]==choices["gate"][:4]
            counts.update(batches=1,ordered=b["ordered"],gate_changes=int(choices["model"][0]!=choices["rule"][0]))
            fingerprint.update(json.dumps([b["hashes"],b["counts"],choices],sort_keys=True).encode())
            for arm in ARMS:
                fast,pick,join,indexes,actions=choices[arm]
                assert 0<=pick<len(MENU) and join==(pick!=0)
                kind,k=MENU[pick]
                assert len(indexes)==len(set(indexes)) and set(indexes)<=fields
                assert len(indexes)==(len(fields) if kind=="all" else min(k,len(fields)))
                if fast:
                    assert not join and len(actions)==n and set(actions)<=set(range(5))
                    if arm=="model":
                        counts["access_changes"]+=sum(a!=b for a,b in zip(actions,choices["skip"][4]))
                    else:
                        assert actions==choices["skip"][4]
                else:
                    assert choices[arm]==choices["full"]
                runs=b["timings"][arm]
                assert len(runs)==4
                assert all(len(t)==6 and t[0]>=sum(t[1:]) and min(t)>=0 and t[4]>0 for t in runs)
                middle=sorted(runs,key=lambda t:t[0])[1:3]
                row={k:(a+v)/2e9 for k,a,v in zip(PHASES,*middle)}
                wall[arm].append(row["total"]*1e6/n)
                local[arm].update(row)
                local[arm].update(queries=n,skips=int(fast),fast_queries=n*int(fast),
                                  joins=int(join),indexes=len(indexes))
        assert local["rule"]["queries"]==part["queries"]==6666+2*int(i<5)
        for arm in ARMS:
            totals[arm].update(local[arm])
        dbs[name]={a:local[a]["total"] for a in ARMS}
    assert len(hashes)==100000 and counts["ordered"]==50000 and len(dbs)==15
    for a,v in totals.items():
        v["mean_us"]=v["total"]*1e6/v["queries"]
        v["p95_batch_us_per_query"]=sorted(wall[a])[int(.95*len(wall[a]))]
        v["median_batch_us_per_query"]=median(wall[a])
        if a in ("rule","model"):
            v["with_fit"]=v["total"]+charges[a]
            v["with_labels"]=v["with_fit"]+charges["label_s"]
    def compare(a,b):
        pairs=[(v[a],v[b]) for v in dbs.values()]
        return dict(saved_pct=pct(totals[a]["total"],totals[b]["total"]),ci=bootstrap(pairs),
                    wins=sum(x>y for x,y in pairs))
    pairs={a+"_to_"+b:compare(a,b) for a,b in (("rule","model"),("rule","gate"),("gate","model"),
                                               ("full","model"),("skip","model"))}
    offline={k:pct(totals["rule"][k],totals["model"][k]) for k in ["with_fit","with_labels"]}
    saved=totals["rule"]["total"]-totals["model"]["total"]
    offline["vs_installed_rules_pct"]=pct(totals["rule"]["total"],totals["model"]["with_labels"])
    offline["break_even_queries"]=(charges["model"]+charges["label_s"])*len(hashes)/saved if saved>0 else None
    best_fixed=sum(min(v["full"],v["skip"]) for v in dbs.values())
    return dict(seed=seed,digest=fingerprint.hexdigest(),sqlite=m["sqlite"],totals=totals,
                counts=counts,databases=dbs,comparisons=pairs,offline=offline,
                vs_best_fixed_per_db_pct=pct(best_fixed,totals["model"]["total"]))


def main():
    if not __debug__:
        raise RuntimeError("Audit requires enabled assertions")
    c=read(OPEN/"catalog/catalog.json")
    w=read(RESULT/"fit/weights.json")
    fit=read(RESULT/"fit/fit.json")
    assert digest(w)==fit["weights"]
    assert digest([w,read(OPEN/"early/weights.json"),read(OPEN/"cover/weights.json")])==FROZEN
    assert set(w["train"])==set(split(c,TRAIN)) and not set(w["train"])&set(split(c,TEST))
    names=w["train"]+split(c,TEST)
    assert len({c[n]["sha"] for n in names})==35
    assert all(c[n]["license"]=="https://creativecommons.org/licenses/by/4.0/" for n in names)
    old=read(OUTPUT/"summary.json")
    charges={a:fit[a+"_s"]+old["training"]["rule_fit_s"] for a in ("rule","model")}
    charges["label_s"]=sum(old["shared_label_job_seconds"])
    seen=previous()
    r={t:audit(t,c,seen,charges) for t in "ab"}
    assert r["a"]["digest"]==r["b"]["digest"]
    r["passed"]=all(v["comparisons"]["rule_to_model"]["saved_pct"]>=10 and
                    v["offline"]["with_labels"]>=10 for v in r.values())
    r.update(weights=FROZEN,charges=charges,excluded=len(seen))
    (RESULT/"summary.json").write_text(json.dumps(r,indent=2)+"\n")
    for t in "ab":
        print(t,r[t]["counts"],r[t]["comparisons"],r[t]["offline"])


if __name__=="__main__":
    main()
