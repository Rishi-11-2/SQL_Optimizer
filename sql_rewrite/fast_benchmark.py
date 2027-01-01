"""Kaggle CPU training and paired, inference-inclusive timing for the SQLite decision tree."""
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import median
import time

from .checks import controls
from .compound_selector import expanded, fixed
from .evaluator import difference, execute, measure, has_outer_order
from .fast_selector import FastSelector
from .ranking_holdout import cases as prior_cases
from .run import save
from .selector_pilot import ACTIONS, DEV, Schema, databases
from .workload import Case

TEST = Schema("parcels", "shipped_at", "shopper", "price")
OUT = Path("/kaggle/working")
ARMS = ("expanded", "fast_rules", "tree")


def queries(schema, hot, held):
    d, k, v = schema.date, schema.customer, schema.value
    output = []
    for i in range(4 if held else 16):
        key = hot if i % 2 == 0 else (1180 + i if held else 62 + i)
        year = 2020 + (3*i + int(held)) % 7
        month = 10+i%3 if held else i%9+1
        m = f"substr({d},1,7) = '{year}-{month:02d}'"
        c = f"{k} + 0 = {key}"
        if held:
            forms = [
                (f"count({v}) AS priced, max(id) AS z", f"{c} AND {m} AND {v} >= -4"),
                (f"status, min(id) AS z", f"{m} AND {c} GROUP BY status ORDER BY status"),
                (f"count(DISTINCT {d}) AS days", f"({c} OR {m}) AND {v} IS NOT NULL"),
                (f"id, {v}", f"{m} AND {c} ORDER BY {d} DESC, id LIMIT 12"),
                (f"id, status", f"({m} OR {c}) AND status <> 'new' ORDER BY id LIMIT 7"),
                (f"max({v}) AS peak", f"{c} AND NOT ({m}) AND status IS NOT NULL"),
                (f"count(*) AS n", f"({c} OR {m}) AND (status = 'paid' OR {v} < 0)"),
                (f"sum({v}) AS total", f"{c} AND status IN ('paid','returned') AND {m}"),
                ("count(*) AS n", f"({m} AND {c}) OR id IN (1,2,5,6,712)"),
                (f"min(id) AS z, count(*) AS n", f"{m} AND ({c} OR {v} IS NULL)"),
                (f"{d}, count(*) AS n", f"{c} AND {m} AND status IS NOT NULL GROUP BY {d} ORDER BY {d}"),
                (f"total({v}) AS total", f"{c} OR {m} OR {v} = 237"),
            ]
        else:
            forms = [
                ("count(*) AS n", f"{m} AND {c}"),
                (f"sum({v}) AS s", f"{c} AND {m} AND status = 'paid'"),
                (f"min({d}) AS d", f"{c} AND {m} AND {v} IS NOT NULL"),
                ("id", f"{c} AND {m} ORDER BY {d}, id LIMIT 4"),
                (f"{d}, count(*) AS n", f"{m} AND {c} GROUP BY {d} ORDER BY {d}"),
                ("count(*) AS n", f"{c} OR {m}"),
                ("id", f"{c} OR {m} ORDER BY id LIMIT 5"),
                ("count(*) AS n", f"({c} OR {m}) AND status = 'returned'"),
                ("count(*) AS n", f"{c} AND ({m} OR status IS NULL)"),
                ("count(*) AS n", f"{m} AND ({c} OR status IS NULL)"),
                ("count(*) AS n", f"{c} AND NOT ({m})"),
                ("count(*) AS n", f"({c} AND {m}) OR id = 9"),
                (f"max({v}) AS n", f"{m} AND {c} AND id BETWEEN 1 AND 75"),
                ("count(*) AS n", f"{c} OR {m} OR {v} > 9"),
            ]
        for j, (projection, tail) in enumerate(forms):
            sql = f"SELECT {projection} FROM {schema.table} WHERE {tail}"
            output.append(Case(f"pattern_{j}_variant_{i}",sql," ORDER BY " in sql))
    assert len({case.sql for case in output}) == len(output)
    return output


def check(case, options, dbs):
    if set(options) != set(ACTIONS):
        raise ValueError((case.name,"unexpected menu",options))
    for db in dbs.values():
        expected = execute(db,case.sql)
        for action, sql in options.items():
            if case.ordered and not has_outer_order(sql):
                raise ValueError("Lost ordering")
            error = difference(expected,execute(db,sql),case.ordered)
            if error:
                raise ValueError((case.name,action,error))


def fit(dbs, seed):
    from sklearn.tree import DecisionTreeClassifier

    parser = FastSelector(DEV)
    db = dbs["scale"]
    inputs, labels, weights = [], [], []
    rng = random.Random(seed)
    for case in queries(DEV,1,False):
        options, key = parser.menu(case.sql)
        check(case,options,dbs)
        inputs.append(parser.features(db,options,key))
        timings = {a:[] for a in ACTIONS}
        order = list(ACTIONS)
        for _ in range(3):
            rng.shuffle(order)
            for a in order:
                timings[a].append(measure(db,options[a],1))
        times = {a:median(t) for a,t in timings.items()}
        best = min(times,key=times.get)
        gain = times["BOTH"] - times[best]
        # Prefer both transformations for near-ties. A noisy microsecond win is not worth a switch.
        switch = gain > max(.05, .10*times["BOTH"])
        labels.append(best if switch else "BOTH")
        weights.append(min(10,gain+1) if switch else 1)
    model = DecisionTreeClassifier(max_depth=5,min_samples_leaf=5,random_state=seed)
    model.fit(inputs,labels,sample_weight=weights)
    tree = model.tree_
    nodes = []
    for idx in range(tree.node_count):
        if tree.children_left[idx] == -1:
            nodes.append({"action":str(model.classes_[tree.value[idx,0].argmax()])})
        else:
            nodes.append({"feature":int(tree.feature[idx]),"threshold":float(tree.threshold[idx]),
                          "left":int(tree.children_left[idx]),"right":int(tree.children_right[idx])})
    save(OUT/"selector.json",{"nodes":nodes,"training_labels":dict(Counter(labels)),"seed":seed})
    loaded = FastSelector.load(DEV,OUT/"selector.json")
    actual = [loaded.choose(db,c.sql)[0] for c in queries(DEV,1,False)]
    assert actual == list(model.predict(inputs))
    print("Fitted and verified exported tree",len(inputs),len(nodes),Counter(labels),flush=True)
    return nodes


def paired(case, selector, dbs, rng):
    db = dbs["scale"]
    slow = expanded(case,selector.schema)
    fast, _ = selector.menu(case.sql)
    check(case,slow,dbs)
    check(case,fast,dbs)
    def run_arm(arm):
        if arm == "expanded":
            options = expanded(case,selector.schema)
            action = fixed(options)
            return action,options[action]
        return selector.choose(db,case.sql,use_tree=arm=="tree")
    decisions = {a:[] for a in ARMS}
    totals = {a:[] for a in ARMS}
    sql_only = {a:[] for a in ARMS}
    actions = {}
    for _ in range(5):
        order = list(ARMS)
        rng.shuffle(order)
        for seq in (order,order[::-1]):
            for arm in seq:
                start = time.perf_counter_ns()
                action, sql = run_arm(arm)
                decision = time.perf_counter_ns()
                execute(db,sql)
                end = time.perf_counter_ns()
                assert sql == (slow if arm=="expanded" else fast)[action]
                assert actions.setdefault(arm,action) == action
                decisions[arm].append((decision-start)/1e6)
                totals[arm].append((end-start)/1e6)
                sql_only[arm].append((end-decision)/1e6)
    return {"name":case.name,"query":case.sql,"actions":actions,"tree_sql":fast[actions["tree"]],
            "decision_ms":decisions,"total_ms":totals,"sql_ms":sql_only}


def summarize(rows):
    summary = {}
    for arm in ARMS:
        decisions = sorted(t for r in rows for t in r["decision_ms"][arm])
        summary[arm] = {
            "p50_decision_us":median(decisions)*1000,
            "p95_decision_us":decisions[math.ceil(.95*len(decisions))-1]*1000,
            "workload_ms":sum(median(r["total_ms"][arm]) for r in rows),
            "sql_ms":sum(median(r["sql_ms"][arm]) for r in rows),
            "actions":dict(Counter(r["actions"][arm] for r in rows))}
    def beats(a,b):
        return median(b)>=1.10*median(a) and sum(x<y for x,y in zip(a,b))>=8
    for arm in ("expanded","fast_rules"):
        pairs = [(r["total_ms"]["tree"],r["total_ms"][arm]) for r in rows]
        summary["against_"+arm] = {
            "wins":sum(beats(a,b) for a,b in pairs),"losses":sum(beats(b,a) for a,b in pairs),
            "speedup":summary[arm]["workload_ms"]/summary["tree"]["workload_ms"]}
    return summary


def run(seed):
    rng = random.Random(seed)
    with ExitStack() as stack:
        dev = databases(stack,DEV,12000+seed*10)
        controls(dev)
        tree = fit(dev,seed)
        report = {"seed":seed,"sqlite":sqlite3.sqlite_version,"completed":False}
        for label, schema, hot in [("fresh",TEST,701+seed),("prior",Schema("invoices","issued_on","client_key","amount"),1)]:
            dbs = databases(stack,schema,16000+seed*10,hot_key=hot)
            selector = FastSelector(schema,tree)
            cases = queries(schema,hot,True) if label=="fresh" else prior_cases(schema)
            rows = [paired(case,selector,dbs,rng) for case in cases]
            report[label] = {"summary":summarize(rows),"cases":rows}
            print(label,json.dumps(report[label]["summary"]),flush=True)
        report["completed"] = True
        save(OUT/"fast_results.json",report)
