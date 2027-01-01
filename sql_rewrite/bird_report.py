"""Recompute paired totals and sensitivity from small Kaggle timing files, without SQL."""
import hashlib
import json
from pathlib import Path
import random
from statistics import median

from .bird_data import SHA,TRAIN
from .bird_test import samples,summary
from .spider_benchmark import save

ROOT = Path(__file__).resolve().parents[1]/"results"/"sql_selector"/"bird"


def beats(r,a,b):
    x,y = samples(r,a),samples(r,b)
    return len(x)==len(y)==10 and median(x)*1.1<=median(y) and sum(u<v for u,v in zip(x,y))>=8


def details(rows):
    stats = summary(rows)
    valid = [r for r in rows if "sql_ms" in r]
    for arm in ("model","rule"):
        costs = sorted(median(r["decision_ms"][arm])*1000 for r in valid)
        active = [median(r["decision_ms"][arm])*1000 for r in valid if r["available"]]
        stats[arm+"_median_us"] = median(costs)
        stats[arm+"_p95_us"] = costs[int(.95*len(costs))]
        stats[arm+"_eligible_us"] = median(active) if active else None
        stats[arm+"_first_ms"] = sum(r["decision_ms"][arm][0]+median(r["sql_ms"][arm]) for r in valid)
        stats[arm+"_wins_sqlite"] = sum(arm in r["changed"] and beats(r,arm,"sqlite") for r in valid)
        stats[arm+"_wins_other"] = sum(r["differ"] and beats(r,arm,"model" if arm=="rule" else "rule")
                                       for r in valid)
    stats["reduction_percent"] = (1-stats["model"]/stats["rule"])*100
    return stats


def extra_checks(folder,rows):
    by_id = {r["id"]:r for r in rows}
    result = {}
    if (folder/"direct.json").exists():
        direct = json.loads((folder/"direct.json").read_text())
        assert set(map(int,direct))=={r["id"] for r in rows if r.get("differ")}
        for idx,r in direct.items():
            assert r["hash"]==by_id[int(idx)]["hash"]
            assert len(r["samples"]["rule"])==len(r["samples"]["model"])==10
        result["direct"] = {arm:sum(median(r["samples"][arm]) for r in direct.values())
                            for arm in ("rule","model")}
        result["direct"]["count"] = len(direct)
        result["direct"]["reduction_percent"] = 100*(1-result["direct"]["model"]/result["direct"]["rule"])
    if (folder/"retry.json").exists():
        retry = json.loads((folder/"retry.json").read_text())
        assert set(map(int,retry))=={r["id"] for r in rows if "error" in r or r["rejected"]}
        for idx,r in retry.items():
            old = by_id[int(idx)]
            assert r["hash"]==old["hash"] and all(r[k]==old[k] for k in ("model","rule"))
        # Replace each entire exceptional row. Do not count both the fallback and retry.
        combined = {}
        for arm in ("sqlite","rule","model"):
            combined[arm] = sum(median(samples(r,arm)) for r in rows if str(r["id"]) not in retry)
            combined[arm] += sum(r["ms"][arm] for r in retry.values() if "ms" in r)
        combined["unresolved"] = [i for i,r in retry.items() if "ms" not in r]
        combined["reduction_percent"] = 100*(1-combined["model"]/combined["rule"])
        result["extended"] = combined
        if (folder/"guarded.json").exists():
            result["guarded"] = guarded_replay(folder,by_id,retry)
    return result


def guarded_replay(folder,by_id,retry):
    guarded = json.loads((folder/"guarded.json").read_text())
    common = json.loads((folder/"common.json").read_text()) if (folder/"common.json").exists() else {}
    assert set(map(int,guarded))==set(by_id)
    replay = []
    excluded = []
    for key,record in guarded.items():
        old = by_id[int(key)]
        assert record["hash"]==old["hash"]
        for k in ("model","rule"):
            assert record[k+"_previous"]==old[k]
            assert record[k] in (old[k],"scan_guard","group_guard")
        if key in retry:
            new = retry[key]
            if "times" in new:
                times = new["times"]
            elif "original_ms" in new:
                times = {"sqlite":[new["original_ms"]]}
            elif common.get("id")==old["id"] and common["hash"]==old["hash"]:
                times = {"sqlite":[common["ms"]]}
            else:
                excluded.append(key)
                continue
        else:
            times = old["sql_ms"]
        row = {"id":old["id"],"sql_ms":{"sqlite":times["sqlite"]},"decision_ms":{},
               "rejected":{},"available":old["available"],"changed":[],"db":record["db"]}
        decisions = []
        for arm in ("rule","model"):
            kind = record[arm]
            row["decision_ms"][arm] = record[arm+"_ms"]
            if kind in ("filter","flip"):
                assert arm in times and (arm in old.get("changed",[]) or key in retry)
                row["changed"].append(arm)
                row["sql_ms"][arm] = times[arm]
                decisions.append(kind)
            else:
                decisions.append("keep")
                row["sql_ms"][arm] = times["sqlite"]
        row["differ"] = decisions[0]!=decisions[1] or (all(k!="keep" for k in decisions)
            and (old.get("differ",False) or (key in retry and times["rule"]!=times["model"])))
        replay.append(row)
    result = {"all":details(replay),"unresolved":excluded,
            "original_scope":details([r for r in replay if "sql_ms" in by_id[r["id"]]]),
            "databases":{db:details([r for r in replay if r["db"]==db])
                         for db in sorted({r["db"] for r in replay})}}
    if (folder/"direct_guarded.json").exists():
        raw = json.loads((folder/"direct_guarded.json").read_text())
        assert set(map(int,raw))=={r["id"] for r in replay if r["differ"]}
        for idx,v in raw.items():
            assert v["hash"]==by_id[int(idx)]["hash"]
            assert len(v["samples"]["rule"])==len(v["samples"]["model"])==10
        direct = {k:sum(median(v["samples"][k]) for v in raw.values()) for k in ("rule","model")}
        direct["count"] = len(raw)
        direct["reduction_percent"] = 100*(1-direct["model"]/direct["rule"])
        result["direct"] = direct
    return result


def analyze(folder=ROOT):
    params = json.loads((folder/"train"/"join_tree.json").read_text())
    digest = hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    all_db = {}
    workers = {}
    for k in (0,1):
        report = json.loads((folder/f"held_{k}.json").read_text())
        assert report["archive"]==SHA and report["weights"]==digest and report["shard"]==k
        data = report["databases"]
        assert not set(data).intersection(all_db) and not set(data).intersection(TRAIN)
        rows = [r for group in data.values() for r in group]
        assert report["summary"]==summary(rows)
        workers[k] = details(rows)
        all_db.update(data)
    assert len(all_db)==7
    rows = [r for group in all_db.values() for r in group]
    assert len({r["id"] for r in rows})==len(rows)
    for r in rows:
        for arm in ("model","rule"):
            assert len(r["decision_ms"][arm])==10
            if "sql_ms" in r:
                assert len(r["sql_ms"][arm])==(10 if r["changed"] else 1)
    dbs = {db:details(rs) for db,rs in all_db.items()}
    totals = details(rows)
    eligible = details([r for r in rows if r["available"]])
    def gain(stats):
        return 100*(1-sum(s["model"] for s in stats)/sum(s["rule"] for s in stats))
    rng = random.Random(992)
    draws = sorted(gain(rng.choices(list(dbs.values()),k=len(dbs))) for _ in range(4000))
    leave_out = {db:gain([s for k,s in dbs.items() if k!=db]) for db in dbs}
    winners = sorted(((median(samples(r,"rule"))-median(samples(r,"model")),r["id"],db)
                      for db,group in all_db.items() for r in group if "sql_ms" in r),reverse=True)
    result = {"weights":digest,"all":totals,"eligible":eligible,"databases":dbs,"workers":workers,
              "database_resample_interval_pct":[draws[100],draws[-101]],"leave_out_pct":leave_out,
              "top_gains_ms":winners[:5],"top_losses_ms":winners[-5:]}
    result.update(extra_checks(folder,rows))
    save(folder/"summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("databases","workers","guarded")},indent=2))
    if "guarded" in result:
        print("Adjusted estimate",result["guarded"]["all"])
    for db,s in dbs.items():
        print(db,*(round(s[key],3) for key in ("all","executed","eligible","rule_changed","model_changed",
                                              "sqlite","rule","model","reduction_percent")))


if __name__=="__main__":
    analyze()
