"""Direct policy learning on training-only cross-fitted time savings."""
import json
import random
from .gate_eval import OUT, checksum
from .two_stage import FEATURES, score

ACTIONS = ("skip","rule","model")


def fit(rows,depth,minimum=40):
    def node(indices,levels):
        sums = [0.,sum(rows[i]["rule"] for i in indices),sum(rows[i]["model"] for i in indices)]
        best = max(sums)
        leaf = {"leaf":ACTIONS[sums.index(best)]}
        if not levels or len(indices)<2*minimum:
            return leaf
        choice = None
        # Optimize sum of saved milliseconds directly, not label accuracy.
        for j in range(len(FEATURES)):
            order = sorted(indices,key=lambda i:rows[i]["x"][j])
            left = [0.,0.,0.]
            for p,i in enumerate(order[:-minimum],1):
                left[1]+=rows[i]["rule"]
                left[2]+=rows[i]["model"]
                if p<minimum:
                    continue
                lo,hi = rows[i]["x"][j],rows[order[p]]["x"][j]
                if lo==hi:
                    continue
                value = max(left)+max(0.,sums[1]-left[1],sums[2]-left[2])
                if value>best+1e-6:
                    best,choice = value,(j,(lo+hi)/2,order,p)
        if not choice:
            return leaf
        j,cut,order,p = choice
        return dict(key=j,cut=cut,left=node(order[:p],levels-1),right=node(order[p:],levels-1))
    return node(list(range(len(rows))),depth)


def run(payload):
    w,rows = payload["model"],payload["labels"]
    names = sorted(w["train"])
    assert all(r["db"] in names for r in rows)
    random.Random(861).shuffle(names)
    validation = {}
    for depth in range(1,6):
        total = 0.
        for fold in range(5):
            test = set(names[fold::5])
            tree = fit([r for r in rows if r["db"] not in test],depth)
            total+=sum(r.get(score(tree,r["x"]),0.) for r in rows if r["db"] in test)
        validation[depth]=total
    depth = max(validation,key=validation.get)
    w["router"] = fit(rows,depth)
    report = dict(weights=checksum(w),depth=depth,cv_ms=validation,tree=w["router"],n=len(rows))
    print(report,flush=True)
    (OUT/"model.json").write_text(json.dumps(w,separators=(",",":")))
    (OUT/"fit.json").write_text(json.dumps(report,indent=2))
