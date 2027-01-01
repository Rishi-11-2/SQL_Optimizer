"""Recompute the two independent workload totals without rerunning the benchmark."""
import hashlib
import json
from pathlib import Path
from statistics import median

from .transfer_eval import PRIMARY, ARMS, summary
from .transfer_data import REV, NEW

ROOT = Path(__file__).resolve().parents[1]/"results/sql_selector/transfer"


def read(path):
    return json.loads(path.read_text())


def aggregate(rows):
    stats = summary(rows)
    valid = [r for r in rows if "error" not in r]
    for arm in ARMS:
        o = stats[arm]
        o["wins"] = 0
        o["first_ms"] = 0.
        o["shared_ms"] = 0.
        o["decision_us"] = median(median(r["decision_ms"][arm])*1000 for r in valid) if valid else None
        for r in valid:
            other = "model" if arm=="rule" else "rule"
            a = r["total_ms"][arm]
            b = r["total_ms"][other]
            cost = median(r["decision_ms"][arm])
            o["first_ms"] += median(a)+r["first_ms"][arm]-cost
            if r["different"]:
                o["wins"] += median(a)*1.1<=median(b) and sum(x<y for x,y in zip(a,b))>=8
                o["shared_ms"] += median(a)
            else:
                # Secondary check for noise on ties. Equalize only SQL execution.
                shared = median(t-c for k in ARMS for t,c in zip(r["total_ms"][k],r["decision_ms"][k]))
                o["shared_ms"] += cost+shared
    if valid:
        for field in ("first_ms","shared_ms"):
            stats[field+"_saved_pct"] = 100*(1-stats["model"][field]/stats["rule"][field])
    return stats


def audit(folder,weights,pairs,names=PRIMARY,extended=False):
    report = read(folder/"bench.json")
    assert report["revision"]==REV==weights["revision"]==pairs["revision"]
    assert report["weights"]==hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()
    assert set(weights["train"])==set(pairs["stats"])
    assert not set(weights["train"]).intersection(NEW)
    assert set(report["databases"])==set(names)
    if extended:
        retries = read(folder/"retry.json")
        assert all(retries[k]==report[k] for k in ("weights","seed","sqlite","revision"))
        missing = {name:{r["hash"] for r in group if "error" in r}
                   for name,group in report["databases"].items()}
        assert set(retries["databases"])=={k for k,v in missing.items() if v}
        for name,group in retries["databases"].items():
            updates = {r["hash"]:r for r in group}
            assert len(updates)==len(group) and set(updates)==missing[name]
            for i,row in enumerate(report["databases"][name]):
                if row["hash"] in updates:
                    new = updates[row["hash"]]
                    assert new["id"]==row["id"] and new["actions"]==row["actions"]
                    report["databases"][name][i] = new
    train_hashes = {r["hash"] for r in pairs["rows"]}
    all_rows = []
    scopes = {}
    decisions = {}
    for name,rows in report["databases"].items():
        for r in rows:
            assert r["hash"] not in train_hashes and r["hash"] not in decisions
            decisions[r["hash"]] = r.get("plans")
            if "error" in r:
                continue
            assert r["different"]==(r["plans"]["rule"]!=r["plans"]["model"])
            for k in ARMS:
                a = r["total_ms"][k]
                d = r["decision_ms"][k]
                assert len(a)==len(d)==(10 if r["different"] else 4)
                assert all(t>=c>=0 for t,c in zip(a,d))
                assert (k in r["changed"])==(r["plans"][k]!=r["hash"])
                assert not(k in r["changed"] and k in r["rejected"])
        all_rows.extend(rows)
        scopes[name] = aggregate(rows)
    if not extended:
        assert summary(all_rows)==report["summary"]
    scopes["all"] = aggregate(all_rows)
    savings_without = {}
    for excluded in report["databases"]:
        rest = [r for name,g in report["databases"].items() if name!=excluded for r in g]
        savings_without[excluded] = aggregate(rest).get("saved_pct")
    return dict(seed=report["seed"],sqlite=report["sqlite"],scopes=scopes,
                savings_without_pct=savings_without),decisions


def run(extended=False):
    weights = read(ROOT/"fit/model.json")
    pairs = read(ROOT/"train/pairs.json")
    outs = []
    decisions = []
    for name in ("a","b"):
        out,d = audit(ROOT/name,weights,pairs,extended=extended)
        outs.append(out)
        decisions.append(d)
        for k,v in out["scopes"].items():
            print(name,k,v["scored"],v["different"],round(v["rule"]["ms"],2),
                  round(v["model"]["ms"],2),round(v.get("saved_pct",0),2),
                  round(v.get("shared_ms_saved_pct",0),2))
    assert outs[0]["seed"]!=outs[1]["seed"] and decisions[0].keys()==decisions[1].keys()
    disagreements = sum(decisions[0][q]!=decisions[1][q] for q in decisions[0])
    def complete_and_faster(scope):
        return not disagreements and all(
            s["scored"]==s["total"] and s["different"] and s["saved_pct"]>0 and s["shared_ms_saved_pct"]>0
            and not s["model"]["rejected"] for s in (v["scopes"][scope] for v in outs))
    result = dict(results=outs,changed_across_workers=disagreements,replicated_win=complete_and_faster("all"),
                  complete_databases_faster_both_runs=[k for k in PRIMARY if complete_and_faster(k)])
    (ROOT/("extended.json" if extended else "summary.json")).write_text(json.dumps(result,indent=2))
    print("replicated win",result["replicated_win"])


if __name__=="__main__":
    run()
    if all((ROOT/name/"retry.json").exists() for name in ("a","b")):
        print("Supplementary timings under extended limits")
        run(extended=True)
