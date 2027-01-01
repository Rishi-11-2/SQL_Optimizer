"""Check both batches of exploratory mixed SQL and report timing in milliseconds."""
from collections import Counter
from statistics import median
import json
from .open_report import ROOT, read, digest, split, TEST, TRAIN, pct

def run():
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    catalog = read(ROOT/"catalog/catalog.json")
    w = read(ROOT/"general/weights.json")
    assert w["train"]==split(catalog, TRAIN)
    taken = set()
    results = {}
    for label,count in [("general",300),("lazy",1000)]:
        data = read(ROOT/label/"general.json")
        assert data["weights"]==digest(w)
        assert set(data["results"])==set(split(catalog, TEST))
        rows,setup = [],0
        for name,part in data["results"].items():
            assert len(part["rows"])==count and part["setup"]>0
            setup += part["setup"]/1e6
            for row in part["rows"]:
                assert row[1] not in taken and min(row[3:])>0
                taken.add(row[1])
                rows.append(row)
        def stats(sample,init):
            native,model,decision = [sum(r[i] for r in sample)/1e6 for i in (3,4,5)]
            return dict(n=len(sample),sqlite_ms=native,policy_ms=model+init,setup_ms=init,
                        decision_ms=decision,decision_p50_us=median(r[5] for r in sample)/1000,
                        saved_pct=pct(native,model+init),actions=Counter(r[2] for r in sample))
        families = {k:stats([r for r in rows if r[0]==k],setup/10) for k in sorted({r[0] for r in rows})}
        assert len(families)==10 and all(v["n"]==count*15//10 for v in families.values())
        results[label] = dict(total=stats(rows,setup),families=families)
        print(label,results[label]["total"],families["disjunction"])
    (ROOT/"mixed.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    run()
