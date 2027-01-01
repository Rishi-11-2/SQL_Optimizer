"""Paired frozen-menu experiment for LFM3 rule selection on compound SQLite predicates."""
import calendar
from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import re
import time

from .evaluator import execute
from .run import save
from .selector_pilot import ACTIONS, DEV, LABELS, Schema, candidates, cases, databases, verdict
from .workload import Case

REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
MODEL = "LiquidAI/LFM3-1.7B"
FRESH = Schema("consignments", "booked_day", "buyer_key", "net_cost")


def expanded(case, schema):
    """Rewrite equality nodes in the WHERE of a single-table SELECT under the fixture contract."""
    import sqlglot
    from sqlglot import exp
    tree = sqlglot.parse_one(case.sql, read="sqlite")
    tables = list(tree.find_all(exp.Table))
    options = {"KEEP":case.sql}
    if (not isinstance(tree, exp.Select) or len(tables) != 1 or tables[0].name != schema.table
            or len(list(tree.find_all(exp.Select))) != 1 or not tree.args.get("where")):
        return options

    def literal(node, value):
        return isinstance(node, exp.Literal) and not node.is_string and node.this == value

    def match(node):
        if not isinstance(node, exp.EQ) or not isinstance(node.expression, exp.Literal):
            return None
        lhs, rhs = node.this, node.expression
        if (isinstance(lhs, exp.Add) and isinstance(lhs.this, exp.Column)
                and lhs.this.name == schema.customer and literal(lhs.expression,"0")
                and not rhs.is_string and re.fullmatch(r"[0-9]+",rhs.this)):
            return "INTEGER", exp.EQ(this=lhs.this.copy(), expression=rhs.copy())
        if (isinstance(lhs,exp.Substring) and isinstance(lhs.this,exp.Column)
                and lhs.this.name == schema.date and literal(lhs.args.get("start"),"1")
                and literal(lhs.args.get("length"),"7") and rhs.is_string
                and re.fullmatch(r"20[0-9]{2}-(0[1-9]|1[0-2])",rhs.this)):
            year, month = map(int,rhs.this.split("-"))
            if year <= 2030:
                end = calendar.monthrange(year,month)[1]
                return "MONTH", exp.Between(this=lhs.this.copy(), low=exp.Literal.string(rhs.this+"-01"),
                                            high=exp.Literal.string(f"{rhs.this}-{end:02d}"))
        return None

    available = {m[0] for node in tree.args["where"].walk() if (m := match(node))}
    for action, edits in (("MONTH",{"MONTH"}),("INTEGER",{"INTEGER"}),("BOTH",{"MONTH","INTEGER"})):
        if edits <= available:
            def replace(node):
                hit = match(node)
                return hit[1] if hit and hit[0] in edits else node
            rewritten = tree.copy()
            rewritten.set("where", rewritten.args["where"].transform(replace))
            options[action] = rewritten.sql(dialect="sqlite")
    return options


def training_cases():
    s = DEV
    output = []
    for i, projection in enumerate(["count(*) AS n", f"sum({s.value}) AS total", f"max({s.value}) AS largest",
                                    f"count({s.customer}) AS populated"]):
        account = (1, 27, 115, 9)[i]
        date = ("2023-03","2024-09","2021-07","2025-01")[i]
        month = f"substr({s.date},1,7) = '{date}'"
        integer = f"{s.customer} + 0 = {account}"
        predicates = [
            f"{month} AND status IS NULL", f"status IS NULL AND {integer}",
            f"({month} OR {integer}) AND {s.value} IS NOT NULL",
            f"{month} AND ({integer} OR status = 'paid')",
            f"({month} AND {integer}) OR id = {account}",
            f"{integer} AND status IN ('paid','returned')", f"{month} AND {s.value} > 0",
            f"{integer} AND id = {account}", f"id = {account} AND {month}",
            f"status IS NULL OR {s.value} IS NULL", f"id = {account} AND status = 'paid'",
            f"{integer} OR status IS NULL", f"({integer} OR {month}) AND id = {account}",
            f"{month} AND status != 'paid'", f"{integer} AND ({s.value} < 3 OR status IS NULL)",
        ]
        for j, predicate in enumerate(predicates):
            output.append(Case(f"compound_train_{i}_{j}",f"SELECT {projection} FROM {s.table} WHERE {predicate}"))
    return output


def fixed(options):
    return next(action for action in ("BOTH","MONTH","INTEGER","KEEP") if action in options)


def time_options(case, options, dbs):
    timings = {act:verdict(case,sql,dbs) for act,sql in options.items() if act!="KEEP"}
    accepted = [(v["timing"]["candidate_ms"],act) for act,v in timings.items() if v["status"]=="accepted"]
    return timings, min(accepted)[1] if accepted else "KEEP"


def run():
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .compound_audit import plan_choice
    from .compound_holdout import cases as fresh_cases
    torch.manual_seed(42)
    torch.set_num_threads(4)
    out = Path("/kaggle/working")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.float32).eval()
    model.requires_grad_(False)
    token_ids = [tok.encode(letter, add_special_tokens=False) for letter in LABELS]
    assert all(len(row)==1 for row in token_ids)
    ids = [row[0] for row in token_ids]

    @torch.no_grad()
    def features(case, schema, dbs):
        plan = execute(dbs["scale"],case.sql,explain=True)[1]
        prompt = (f"SQLite schema: {schema.describe()}\nOriginal SQL: {case.sql}\nQuery plan: {plan}\n"
                  "Select one action. A=KEEP B=MONTH range C=remove INTEGER +0 D=both. Reply with one letter.")
        text = tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
        tokens = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
        result = model(tokens,output_hidden_states=True,use_cache=False)
        return result.hidden_states[-1][0,-1].clone(), result.logits[0,-1,ids].clone()

    def fit(samples):
        torch.manual_seed(42)
        x, raw, y = zip(*samples)
        x, raw, y = torch.stack(x), torch.stack(raw), torch.tensor(y)
        a = nn.Linear(x.shape[1],4,bias=False)
        b = nn.Linear(4,4,bias=False)
        nn.init.zeros_(b.weight)
        optimizer = torch.optim.AdamW([*a.parameters(),*b.parameters()],lr=.003)
        for _ in range(180):
            loss = nn.functional.cross_entropy(raw+b(a(x)),y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return (b.weight @ a.weight).detach()

    report = {"completed":False,"revision":REVISION,"train":[],"rows":[],
              "schema":FRESH.describe(),"holdout_sha256":hashlib.sha256(
                  Path(__file__).with_name("compound_holdout.py").read_bytes()).hexdigest()}
    with ExitStack() as stack:
        held = fresh_cases(FRESH)
        assert len(held) == len({c.sql for c in held}) == len({c.name for c in held}) and len(held)>=18
        assert all(set(candidates(c,FRESH))=={"KEEP"} for c in held), "Legacy-covered query in coverage-gap split"
        test = databases(stack,FRESH,2910)
        train = databases(stack,DEV,1300)
        probe = Case("menu_check", "SELECT count(*) AS n FROM orders WHERE "
                     "substr(ordered_on,1,7) = '2024-02' OR customer_id + 0 = 2")
        probe_menu = expanded(probe,DEV)
        assert set(probe_menu) == set(ACTIONS), probe_menu
        expected = execute(train["edge"],probe.sql)
        assert all(execute(train["edge"],sql)==expected for sql in probe_menu.values())
        samples = []
        base = cases(DEV,False)
        for case in [*base,*training_cases()]:
            options = expanded(case,DEV)
            timings, oracle = time_options(case,options,train)
            feat,raw = features(case,DEV,train)
            samples.append((feat,raw,ACTIONS.index(oracle)))
            report["train"].append({"sql":case.sql,"label":oracle, "outcomes":{k:r["status"] for k,r in timings.items()}})
        edits = {"original_training":fit(samples[:len(base)]),"compound_selector":fit(samples)}
        torch.save({"updates":edits,"action_rows":ids,"revision":REVISION},out/"compound_heads.pt")
        for case in held:
            options = expanded(case,FRESH)
            decisions = {"legacy_rules":fixed(candidates(case,FRESH)), "expanded_rules":fixed(options),
                         "planner_rules":plan_choice(options,test["scale"])}
            start = time.monotonic()
            feat,raw = features(case,FRESH,test)
            feature_s = time.monotonic()-start
            for arm, logits in [("stock_selector",raw), *((k,raw + v @ feat) for k,v in edits.items())]:
                decisions[arm] = max(options,key=lambda act:float(logits[ACTIONS.index(act)]))
            timings,oracle = time_options(case,options,test)
            arms = {arm:{"action":act,"status":timings[act]["status"] if act!="KEEP" else "kept"}
                    for arm,act in decisions.items()}
            report["rows"].append({"case":case.name,"sql":case.sql,"oracle":oracle,"options":options,
                                   "timings":timings,"feature_s":feature_s,"arms":arms})
            save(out/"compound_results.json",report)
            print(case.name,decisions,flush=True)
        report["completed"] = True
        report["counts"] = {arm:dict(Counter(row["arms"][arm]["status"] for row in report["rows"])) for arm in decisions}
        save(out/"compound_results.json",report)
        print(report["counts"],flush=True)
