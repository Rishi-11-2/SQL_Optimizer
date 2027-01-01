"""Cost-sensitive size splits, fitted to observed net benefit instead of squared error."""
import hashlib,json,math
from pathlib import Path
from itertools import product
from .two_stage import FEATURES,size_rule,score


def run(payload):
    w,rows = payload["model"],payload["labels"]
    assert set(r["db"] for r in rows)<=set(w["train"])
    sizes = [0,128,512,1024,2048,4096,8192,16384,32768,65536,131072,262144]
    candidates = [math.log1p(x) for x in sizes]
    report = dict(n=len(rows))
    gate = dict(features=FEATURES)
    for arm in ("model","rule"):
        def objective(pair):
            return sum(r[arm] for r in rows if size_rule(r["x"],pair))
        cut = max(product(candidates,repeat=2),key=objective)
        report[arm] = dict(minimum_rows=[sizes[candidates.index(x)] for x in cut],
                           routes=sum(size_rule(r["x"],cut) for r in rows),
                           gain_ms=objective(cut),always_ms=objective((0,0)))
        if arm=="rule":
            gate["cutoffs"]=cut
            continue
        def branch(feature,threshold):
            return dict(key=feature,cut=math.nextafter(threshold,-math.inf),
                        left=dict(leaf=-1),right=dict(leaf=1))
        gate["tree"]=dict(key=4,cut=.5,left=branch(0,cut[1]),right=branch(1,cut[0]))
        assert all(size_rule(r["x"],cut)==(score(gate["tree"],r["x"])>0) for r in rows)
    w["gate"]=gate
    report["weights"]=hashlib.sha256(json.dumps(w,sort_keys=True).encode()).hexdigest()
    print(report,flush=True)
    (Path("/kaggle/working")/"model.json").write_text(json.dumps(w,separators=(",",":")))
    (Path("/kaggle/working")/"fit.json").write_text(json.dumps(report,indent=2))
