"""Train a cost-sensitive ranker for competing SQLite rewrites and time its full decision path."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import time

from .compound_selector import expanded, fixed, MODEL, REVISION
from .checks import controls
from .evaluator import difference, execute, has_outer_order, measure
from .run import save
from .selector_pilot import ACTIONS, DEV, Schema, databases
from .workload import Case

FRESH = Schema("invoices", "issued_on", "client_key", "amount")


def development():
    rows = []
    for i, customer in enumerate([1,38,1,209,1,1560,1,73]):
        m = f"substr(ordered_on,1,7) = '202{1+i%5}-{i+2:02d}'"
        c = f"customer_id + 0 = {customer}"
        clauses = [f"{m} AND {c}",f"{m} OR {c}",f"{c} AND ({m} OR status IS NULL)",
                   f"({m} AND {c}) OR id = {i+4}",f"{m} AND ({c} OR status = 'new')",
                   f"({m} OR {c}) AND id BETWEEN {i+1} AND {100+i}",
                   f"{c} AND {m} AND cents IS NOT NULL",f"({m} OR {c}) AND status = 'paid'"]
        for j, predicate in enumerate(clauses):
            target = ["count(*) AS n","total(cents) AS cost","min(ordered_on) AS earliest"][(i+j)%3]
            rows.append(Case(f"development_{i}_{j}",f"SELECT {target} FROM orders WHERE {predicate}"))
    return rows


def time_menu(case, options, dbs, seed):
    for db in dbs.values():
        expected = execute(db,case.sql)
        for action, sql in options.items():
            if case.ordered and not has_outer_order(sql):
                raise ValueError((case.name,action,"missing ORDER BY"))
            mismatch = difference(expected,execute(db,sql),case.ordered)
            if mismatch:
                raise ValueError((case.name,action,mismatch))
    db = dbs["scale"]
    loops = {a:min(200,max(1,math.ceil(10/max(measure(db,q,1),.001)))) for a,q in options.items()}
    samples = {a:[] for a in options}
    rng = random.Random(seed)
    for _ in range(5):
        order = list(options)
        rng.shuffle(order)
        for seq in (order,order[::-1]):
            for a in seq:
                samples[a].append(measure(db,options[a],loops[a]))
    return samples


def run(seed=42):
    import torch
    from torch import nn
    from torch.nn.functional import smooth_l1_loss, softplus
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from .ranking_holdout import cases

    torch.manual_seed(seed)
    dev_seed = 4610 + 100 * (seed - 42)
    test_seed = 9750 + 100 * (seed - 42)
    torch.set_num_threads(4)
    folder = Path("/kaggle/working")
    held = cases(FRESH)
    assert len(held)==24 and len({c.sql for c in held})==len(held) and len({c.name for c in held})==len(held)
    with ExitStack() as checks:
        check_dbs = databases(checks,DEV,dev_seed)
        preflight = controls(check_dbs)
        fresh_edge = databases(checks,FRESH,test_seed)["edge"]
        for case in held:
            options = expanded(case,FRESH)
            if set(options)!=set(ACTIONS):
                raise ValueError((case.name,"incomplete rewrite menu",list(options)))
            for candidate in options.values():
                mismatch = difference(execute(fresh_edge,case.sql),execute(fresh_edge,candidate),case.ordered)
                if mismatch:
                    raise ValueError((case.name,"edge preflight",mismatch))
    print("Evaluator controls and 24 holdout menu checks passed",flush=True)
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.float32).eval()
    model.requires_grad_(False)
    load_s = time.perf_counter()-start

    @torch.no_grad()
    def features(case,schema,options,db):
        plans = {action:[r[-1] for r in execute(db,options[action],explain=True)[1]] for action in ACTIONS}
        prompt = (schema.describe()+"\nSQL: "+case.sql+"\nSQLite candidate plans: "+json.dumps(plans)+
                  "\nEstimate which rewrite runs fastest: KEEP, MONTH range, INTEGER removing +0, or BOTH.")
        text = tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
        ids = tok(text,add_special_tokens=False,return_tensors="pt").input_ids
        output = model(ids, output_hidden_states=True, use_cache=False)
        return output.hidden_states[-1][0, -1].float().clone()

    report = {"complete":False,"revision":REVISION,"preflight":preflight,"model_load_seconds":load_s,
              "seed":seed,"development_seed":dev_seed,"test_seed":test_seed,
              "holdout_sha256":hashlib.sha256(Path(__file__).with_name("ranking_holdout.py").read_bytes()).hexdigest(),
              "training":[],"rows":[]}
    with ExitStack() as stack:
        dev = databases(stack,DEV,dev_seed)
        x, y = [], []
        for i,case in enumerate(development()):
            options = expanded(case,DEV)
            assert set(options)==set(ACTIONS)
            samples = time_menu(case,options,dev,100+i)
            cost = [median(samples[a]) for a in ACTIONS]
            x.append(features(case,DEV,options,dev["scale"]))
            y.append([math.log(c/min(cost)) for c in cost])
            report["training"].append({"case":case.name,"sql":case.sql,"cost_ms":dict(zip(ACTIONS,cost))})
            if (i + 1) % 8 == 0:
                print("Training queries measured", i + 1, flush=True)
        x,y = torch.stack(x),torch.tensor(y)
        center = x.mean(0)
        scale = (x-center).square().mean().sqrt().clamp_min(1e-6)
        x = (x-center)/scale
        head = nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),nn.Linear(12,len(ACTIONS)))
        optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.02)
        left,right = torch.triu_indices(len(ACTIONS),len(ACTIONS),offset=1)
        gaps = y[:,left]-y[:,right]
        weights = gaps.abs().clamp(max=4)
        for _ in range(160):
            pred = head(x)
            pair = (pred[:,left]-pred[:,right])*gaps.sign()
            loss = smooth_l1_loss(pred,y)+(weights*softplus(-pair)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            fitted = head(x)
            if not torch.isfinite(fitted).all():
                raise ValueError("Non-finite training scores")
            report["training_fastest"] = int((fitted.argmin(1) == y.argmin(1)).sum())
        print("Ranker fit complete", report["training_fastest"], "of", len(x), flush=True)
        torch.save({"revision":REVISION,"actions":ACTIONS,"center":center,"scale":scale,
                    "head":head.state_dict()},folder/"rank_head.pt")

        dbs = databases(stack,FRESH,test_seed)
        for i,case in enumerate(held):
            arms = {}
            for arm in (["rules","ranker"] if i%2==0 else ["ranker","rules"]):
                start = time.perf_counter()
                options = expanded(case,FRESH)
                if arm=="rules":
                    choice = fixed(options)
                else:
                    with torch.no_grad():
                        feat = features(case,FRESH,options,dbs["scale"])
                        predicted = head((feat-center)/scale)
                        if not torch.isfinite(predicted).all():
                            raise ValueError((case.name, "non-finite ranking scores"))
                        choice = ACTIONS[int(predicted.argmin())]
                decision_ms = (time.perf_counter()-start)*1000
                execute(dbs["scale"],options[choice])
                arms[arm] = {"action":choice,"decision_ms":decision_ms,"one_shot_ms":(time.perf_counter()-start)*1000}
            assert set(options)==set(ACTIONS)
            samples = time_menu(case,options,dbs,700+i)
            costs = {a:median(s) for a,s in samples.items()}
            report["rows"].append({"case":case.name,"sql":case.sql,"arms":arms,"cost_ms":costs,
                                   "options":options,"predicted_log_costs":dict(zip(ACTIONS,predicted.tolist())),
                                   "samples_ms":samples,"oracle":min(costs,key=costs.get)})
            save(folder/"ranking_results.json",report)
            print(case.name,arms,flush=True)
    rows = report["rows"]
    summary = {}
    for arm in ("rules","ranker"):
        selected = [r["arms"][arm]["action"] for r in rows]
        summary[arm] = {
            "fastest":sum(a==r["oracle"] for a,r in zip(selected,rows)),
            "within_10pct_of_fastest":sum(r["cost_ms"][a]<=1.10*min(r["cost_ms"].values()) for a,r in zip(selected,rows)),
            "sql_ms":sum(r["cost_ms"][a] for a,r in zip(selected,rows)),
            "decision_ms":sum(r["arms"][arm]["decision_ms"] for r in rows),
            "one_shot_ms":sum(r["arms"][arm]["one_shot_ms"] for r in rows)}
    diff = summary["rules"]["sql_ms"]-summary["ranker"]["sql_ms"]
    overhead = summary["ranker"]["decision_ms"]-summary["rules"]["decision_ms"]
    wins, losses = [], []
    for row in rows:
        learned = row["samples_ms"][row["arms"]["ranker"]["action"]]
        rules = row["samples_ms"][row["arms"]["rules"]["action"]]
        if median(rules) >= 1.10 * median(learned) and sum(r>l for r,l in zip(rules,learned))>=8:
            wins.append(row["case"])
        if median(learned) >= 1.10 * median(rules) and sum(l>r for r,l in zip(rules,learned))>=8:
            losses.append(row["case"])
    summary["reliable_sql_wins"],summary["reliable_sql_losses"] = wins,losses
    summary["one_shot_ranker_wins"] = sum(
        r["arms"]["ranker"]["one_shot_ms"] < r["arms"]["rules"]["one_shot_ms"] for r in rows)
    summary["inference_included_ratio"] = summary["ranker"]["one_shot_ms"] / summary["rules"]["one_shot_ms"]
    summary["sql_only_ratio"] = summary["ranker"]["sql_ms"] / summary["rules"]["sql_ms"]
    summary["best_possible_sql_ms"] = sum(min(r["cost_ms"].values()) for r in rows)
    summary["training_count"] = len(report["training"])
    summary["test_count"] = len(rows)
    summary["seed"] = seed
    summary["holdout_sha256"] = report["holdout_sha256"]
    for row in rows:
        scores = row["predicted_log_costs"]
        assert min(scores,key=scores.get) == row["arms"]["ranker"]["action"]
        assert row["arms"]["rules"]["action"] == "BOTH"
        assert all(len(s)==10 for s in row["samples_ms"].values())
        assert all(v["one_shot_ms"]>=v["decision_ms"]>0 for v in row["arms"].values())
    summary["training_fastest"] = report["training_fastest"]
    summary["load_seconds"] = load_s
    summary["break_even_repetitions_per_query"] = max(1,math.floor(overhead/diff)+1) if diff>0 else None
    summary["projected_total_ms"] = {str(n):{a:summary[a]["decision_ms"]+n*summary[a]["sql_ms"]
                                             for a in ("rules","ranker")} for n in (1,100,1000,10000)}
    report.update(complete=True,summary=summary)
    save(folder/"ranking_results.json",report)
    print(json.dumps(summary),flush=True)
