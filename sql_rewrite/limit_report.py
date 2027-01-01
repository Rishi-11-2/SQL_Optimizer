"""Audit the secondary ordered-only test and keep development and serving costs separate."""
import gzip,json,time
from .blind_report import BLIND,compare,read,exclusion,panel,digest,SEEDS,CATALOG,pct

WEIGHTS="ae31145e9f2e52e22c29ec633d56378ca6fc03ab280b8fcece0f5513f73d52a3"


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    c=read(BLIND/"catalog.json")
    names=panel(c,SEEDS[0])+panel(c,SEEDS[1])
    w=read(BLIND/"limit/limit.json")
    assert digest(w)==WEIGHTS and not set(w["train"])&set(names)
    seen=exclusion()
    for p in BLIND.glob("[ab][012]/db*.json.gz"):
        with gzip.open(p) as f:
            for b in json.load(f)["batches"]:
                seen.update(bytes.fromhex(h) for h in b["hashes"])
    assert len(seen)==619500
    dbs={}
    decisions=[0,0]
    setup=[0,0]
    n=changes=0
    for i,name in enumerate(names):
        path=BLIND/f"order{i%3}"
        m=read(path/"manifest.json")
        assert (m["weights"],m["shard"],m["catalog"])==(WEIGHTS,i%3,CATALOG)
        v=m["parts"][str(i)]
        assert v["name"]==name and v["sha"]==c[name]["sha"]
        total=v["setup"].copy()
        assert min(total)>0
        setup=[a+b for a,b in zip(setup,total)]
        count=0
        with gzip.open(path/f"limit{i:02}.jsonl.gz") as f:
            for line in f:
                h,plans,r,t=json.loads(line)
                key=bytes.fromhex(h)
                assert key not in seen and len(plans)==2 and set(plans)<=set(range(5))
                seen.add(key)
                assert plans[0]==plans[1] or 4 in plans
                changes+=plans[0]!=plans[1]
                for a,(elapsed,decision) in enumerate([r,t]):
                    assert elapsed>=decision>0
                    total[a]+=elapsed
                    decisions[a]+=decision
                n+=1
                count+=1
                if n%2500==0:
                    time.sleep(.01)
        assert count==v["count"]==3333+int(i<10)
        dbs[name]=dict(rule=total[0]/1e9,model=total[1]/1e9)
    assert n==100000 and len(seen)==719500
    totals=[sum(v[k] for v in dbs.values()) for k in ("rule","model")]
    stats=compare(dbs,"rule","model")
    dev=compare(w["by_source"],"rule_ms","model_ms")
    out=dict(queries=n,changed=changes,results=stats,total_s=totals,setup_s=[v/1e9 for v in setup],
             decisions_s=[v/1e9 for v in decisions],development=dev,fit_s=w["fit_s"],
             adding_new_fit_pct=pct(totals[0],totals[1]+w["fit_s"]),databases=dbs,
             passed=stats["saved_pct"]>0 and stats["ci"][0]>0)
    (BLIND/"limit/summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:v for k,v in out.items() if k!="databases"})


if __name__=="__main__":
    main()
