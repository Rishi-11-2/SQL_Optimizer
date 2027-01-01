"""Kaggle CPU training. Never enumerate held-out SQL to pick model parameters."""
from collections import Counter
import hashlib
import math
from statistics import median
import sqlite3

from .nested import NestedSelector
from .nested_work import scenarios
from .nested_corpus import corpus,DEV,REV
from .evaluator import difference,execute,has_outer_order
from .spider_benchmark import OUT,save,measured


def collect(stream,rows,stats):
    for name,db,queries in stream:
        counts = Counter(queries=len(queries))
        p = NestedSelector(db)
        for sql in queries:
            opt = p.candidate(sql)
            if not opt or opt[2] is None:
                continue
            kind,variant,x = opt
            try:
                if difference(execute(db,sql),execute(db,variant),has_outer_order(sql)):
                    counts["mismatch"]+=1
                    continue
                a,b = [],[]
                for i in range(4):
                    for s,vals in ([(sql,a),(variant,b)] if i%2 else [(variant,b),(sql,a)]):
                        vals.append(measured(db,s,seconds=3))
            except (sqlite3.Error,ValueError,OverflowError):
                counts["errors"]+=1
                continue
            rows.append((name,x,median(a),median(b)))
            counts[kind]+=1
        stats[name] = dict(counts)
        print(name,dict(counts),flush=True)


def train(rows,compact=False):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.tree import DecisionTreeRegressor
    def score(ratio):
        return sum(b if NestedSelector.rule(x,ratio) else a for _,x,a,b in rows)
    ratio = min((.015,.04,.08,.16,.25,.5,1,2,4,8,16),key=score)
    x = [r[1] for r in rows]
    y = [max(-6.,min(6.,math.log(a/b))) for _,_,a,b in rows]
    if compact:
        # Learn a cost-sensitive change/keep decision. A mistake on a slow
        # statement matters more than a large relative gain of a few us.
        y = [1. if a>b else -1. for _,_,a,b in rows]
        model = DecisionTreeRegressor(max_depth=9,min_samples_leaf=16,random_state=251)
        model.fit(x,y,sample_weight=[max(.001,min(5.,abs(a-b))) for _,_,a,b in rows])
    else:
        model = ExtraTreesRegressor(n_estimators=16,max_depth=7,min_samples_leaf=4,random_state=251,n_jobs=1)
        model.fit(x,y,sample_weight=[min(5.,max(.15,math.sqrt(max(a,b)))) for _,_,a,b in rows])
    def export(t,i=0):
        if t.children_left[i]<0:
            return {"v":float(t.value[i,0,0])}
        return {"k":int(t.feature[i]),"cut":float(t.threshold[i]),
                "l":export(t,t.children_left[i]),"r":export(t,t.children_right[i])}
    trees = [export(model.tree_)] if compact else [export(est.tree_) for est in model.estimators_]
    for sample,value in zip(x,model.predict(x)):
        total = 0.
        for node in trees:
            while "v" not in node:
                node = node["l" if sample[node["k"]]<=node["cut"] else "r"]
            total += node["v"]
        assert abs(total/len(trees)-value)<1e-6
    if compact:
        return {"trees":trees,"threshold":0.,"ratio":ratio,"compact":True}
    return {"trees":trees,"threshold":math.log(1.08),"ratio":ratio}


def run(compact=False):
    rows,stats = [],{}
    collect(scenarios(False,compact),rows,stats)
    collect(corpus(False),rows,stats)
    spec = train(rows,compact)
    save(OUT/"nested_tree.json",spec)
    save(OUT/"training.json",dict(stats=stats,train=sorted(DEV),revision=REV,pairs=len(rows)))
    print("Frozen",len(rows),spec["ratio"],flush=True)
