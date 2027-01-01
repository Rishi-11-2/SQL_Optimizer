"""CPU pilot comparing frozen LFM3, fixed rules and two fitted output heads."""
import calendar
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import time

from .evaluator import authorize, evaluate, execute, guard
from .run import save
from .workload import Case, fixture

ACTIONS = ("KEEP", "MONTH", "INTEGER", "BOTH")
LABELS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class Schema:
    table: str
    date: str
    customer: str
    value: str

    def describe(self):
        return (f"{self.table}(id INTEGER PRIMARY KEY, {self.date} TEXT, {self.customer} INTEGER, "
                f"{self.value} INTEGER, status TEXT); indexes on {self.date}, {self.customer}, status. "
                f"{self.date} is NULL or a canonical ISO date between 2000 and 2030. "
                f"{self.customer} contains only integers or NULL.")


DEV = Schema("orders", "ordered_on", "customer_id", "cents")
TEST = Schema("shipments", "sent_on", "recipient_id", "fee")


def databases(stack, schema, seed, *, hot_key=1):
    dbs = {}
    for name, kind, offset in [("empty","empty",0), ("edge","edge",0), ("random","random",1), ("scale","scale",2)]:
        db = stack.enter_context(closing(fixture(kind, seed + offset)))
        if kind == "scale" and hot_key != 1:
            # Swap two existing foreign keys before installing read-only guards.
            db.execute("PRAGMA query_only=OFF")
            db.execute("UPDATE orders SET customer_id=CASE WHEN customer_id=1 THEN ? ELSE 1 END "
                       "WHERE customer_id IN (1,?)", (hot_key, hot_key))
            db.commit()
            db.execute("ANALYZE")
            db.execute("PRAGMA query_only=ON")
        if schema != DEV:
            db.execute("PRAGMA query_only=OFF")
            db.execute(f"ALTER TABLE orders RENAME TO {schema.table}")
            for old, new in [(DEV.date,schema.date), (DEV.customer,schema.customer), (DEV.value,schema.value)]:
                db.execute(f"ALTER TABLE {schema.table} RENAME COLUMN {old} TO {new}")
            db.execute("ANALYZE")
            db.execute("PRAGMA query_only=ON")

        def auth(op, a, b, database, source):
            if op == sqlite3.SQLITE_READ and a == schema.table and database in ("main", None):
                return sqlite3.SQLITE_OK
            return authorize(op, a, b, database, source)
        guard(db)
        db.set_authorizer(auth)
        dbs[name] = db
    return dbs


def cases(schema, held_out):
    s = schema
    projections = [f"sum({s.value}) AS total", "count(*) AS n", f"max({s.value}) AS largest"]
    if held_out:
        projections = [f"count({s.value}) AS priced, min(id) AS first_id", f"min({s.value}) AS cheapest"]
    output = []
    for i, projection in enumerate(projections):
        month = ("2025-12", "2022-03")[i % 2] if held_out else ("2024-02", "2021-05", "2020-09")[i]
        customer = 17 + i if held_out else 7 + i
        month_expr = f"substr({s.date},1,7) = '{month}'"
        int_expr = f"{s.customer} + 0 = {customer}"
        for index, where in enumerate([month_expr, int_expr, month_expr+" AND "+int_expr,
                                      f"{s.customer} = {customer}", "status IS NULL",
                                      int_expr+f" AND id = {customer}", month_expr+f" AND id = {customer}"]):
            if held_out and index in (5, 6):
                where = (int_expr if index == 5 else month_expr) + " AND status IS NULL"
            output.append(Case(f"projection_{i}_predicate_{index}", f"SELECT {projection} FROM {s.table} WHERE {where}"))
    return output


def candidates(case, schema):
    # Only parse the generator's closed SQL grammar. Unrecognized queries abstain.
    identifier = r"[a-z_]+"
    aggregate = rf"(?:count|sum|min|max)\((?:\*|{identifier})\) AS {identifier}"
    match = re.fullmatch(rf"SELECT ({aggregate}(?:, {aggregate})*) FROM {schema.table} WHERE (.+)", case.sql)
    options = {"KEEP": case.sql}
    if not match:
        return options
    clauses = match[2].split(" AND ")
    changes = {}
    for i, clause in enumerate(clauses):
        m = re.fullmatch(rf"substr\({schema.date},1,7\) = '(\d{{4}})-(\d{{2}})'", clause)
        if m:
            year, month = map(int, m.groups())
            if not (2000 <= year <= 2030 and 1 <= month <= 12):
                return options
            prefix = f"{year:04d}-{month:02d}"
            end = calendar.monthrange(year, month)[1]
            changes["MONTH"] = (i, f"{schema.date} BETWEEN '{prefix}-01' AND '{prefix}-{end}'")
        elif m := re.fullmatch(rf"{schema.customer} \+ 0 = (\d+)", clause):
            changes["INTEGER"] = (i, f"{schema.customer} = {m[1]}")
        elif not re.fullmatch(rf"(?:{schema.customer}|id) = \d+|status IS NULL", clause):
            return options
    for action, keys in [("MONTH", ["MONTH"]), ("INTEGER", ["INTEGER"]), ("BOTH", ["MONTH","INTEGER"])]:
        if all(key in changes for key in keys):
            new = clauses.copy()
            for key in keys:
                index, replacement = changes[key]
                new[index] = replacement
            options[action] = case.sql[:match.start(2)] + " AND ".join(new)
    return options


def verdict(case, sql, dbs):
    try:
        return evaluate(case, sql, dbs)
    except (sqlite3.Error, ValueError) as err:
        return {"status":"timing_error","error":str(err)}


def run():
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = Path("/kaggle/working")
    model_id = "LiquidAI/LFM3-1.7B"
    revision = model_info(model_id).sha
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32).eval()
    model.requires_grad_(False)
    head = model.get_output_embeddings()
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LABELS]
    assert all(len(row)==1 for row in ids)
    ids = [row[0] for row in ids]

    def encode(prompt):
        text = tokenizer.apply_chat_template([{"role":"user","content":prompt}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    @torch.no_grad()
    def features(context):
        prompt = context + "\nSelect one action. A=KEEP B=MONTH range C=remove INTEGER +0 D=both. Reply with one letter."
        result = model(encode(prompt), output_hidden_states=True, use_cache=False)
        return result.hidden_states[-1][0,-1].float().clone(), result.logits[0,-1,ids].float().clone()

    def context_for(case, schema, dbs):
        plan = execute(dbs["scale"], case.sql, explain=True)[1]
        return f"SQLite schema: {schema.describe()}\nOriginal SQL: {case.sql}\nQuery plan: {plan}"

    @torch.no_grad()
    def freeform(context):
        tokens = encode(context+"\nReturn one equivalent faster SQLite SELECT query in a sql code fence, or KEEP.")
        seq = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=240, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(seq[0,tokens.shape[1]:],skip_special_tokens=True).split("</think>")[-1].strip()
        if answer.upper().rstrip(".") == "KEEP":
            return None, "kept"
        if seq[0,-1].item() != tokenizer.eos_token_id and seq.shape[1]-tokens.shape[1] == 240:
            return answer, "truncated"
        fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)\s*```", answer,re.I|re.S)
        candidate = fenced[1] if fenced else answer
        if not re.match(r"^(SELECT|WITH)\b", candidate, re.I):
            return candidate, "invalid_format"
        return candidate, "proposed"

    with ExitStack() as stack:
        dev = databases(stack, DEV, 370)
        xs, logits, labels = [], [], []
        for c in cases(DEV, False):
            scored = []
            for action, sql in candidates(c,DEV).items():
                if action != "KEEP":
                    row = verdict(c,sql,dev)
                    if row["status"]=="accepted":
                        scored.append((row["timing"]["candidate_ms"], action))
            label = min(scored)[1] if scored else "KEEP"
            x, logit = features(context_for(c,DEV,dev))
            xs.append(x)
            logits.append(logit)
            labels.append(ACTIONS.index(label))
        x, base, y = torch.stack(xs), torch.stack(logits), torch.tensor(labels)
        # Fit an additive rank-four LoRA on the four action-token output rows.
        from torch import nn
        a = nn.Linear(x.shape[1],4,bias=False)
        b = nn.Linear(4,4,bias=False)
        nn.init.zeros_(b.weight)
        optimizer = torch.optim.AdamW([*a.parameters(), *b.parameters()],lr=0.003)
        for _ in range(180):
            loss = nn.functional.cross_entropy(base + b(a(x)), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Fit a rank-one KEEP-vs-rewrite direction, orthogonal to the class midpoint.
        has_contrast = bool((y==0).any() and (y!=0).any())
        pos = x[y==0].mean(0) if has_contrast else torch.zeros_like(x[0])
        neg = x[y!=0].mean(0) if has_contrast else torch.zeros_like(x[0])
        mid = (pos+neg)/2
        direction = pos-neg
        direction -= mid * (direction @ mid) / mid.square().sum().clamp_min(1e-12)
        direction /= direction.norm().clamp_min(1e-9)
        scale = (x @ direction).abs().mean().clamp_min(1e-5)
        delta = torch.zeros_like(head.weight[ids])
        delta[0] = 4 * direction / scale
        assert torch.isfinite(delta).all()
        gen = torch.Generator().manual_seed(42)
        noise = torch.randn(direction.shape,generator=gen)
        placebo = torch.zeros_like(delta)
        placebo[0] = noise / noise.norm() * delta.norm()
        updates = {"selector": (b.weight @ a.weight).detach(), "targeted":delta, "random_edit":placebo}
        if not has_contrast:
            del updates["targeted"], updates["random_edit"]
        torch.save({"model":model_id, "revision":revision, "rows":ids, "deltas":updates},
                   out/"action_head_updates.pt")
        report = {"revision":revision,"development_labels":dict(Counter(ACTIONS[i] for i in labels)),
                  "targeted_fit": "ready" if has_contrast else "missing development label class",
                  "dev_selector_accuracy":float(((base+b(a(x))).argmax(1)==y).float().mean()),
                  "tied_head":head.weight.data_ptr()==model.get_input_embeddings().weight.data_ptr(),
                  "holdout_schema":TEST.describe(),"rows":[]}
        test = databases(stack, TEST, 810)
        # Cache identical candidate timings across arms, avoiding contradictory timing labels.
        for c in cases(TEST, True):
            ctx = context_for(c,TEST,test)
            options = candidates(c,TEST)
            feat, stock_logits = features(ctx)
            rows = {}
            cache = {sql:verdict(c,sql,test) for act,sql in options.items() if act!="KEEP"}
            accepted = [(cache[sql]["timing"]["candidate_ms"],act) for act,sql in options.items()
                        if act!="KEEP" and cache[sql]["status"]=="accepted"]
            oracle = min(accepted)[1] if accepted else "KEEP"
            rule = next(act for act in ("BOTH","MONTH","INTEGER","KEEP") if act in options)
            choices = {"rules": (options[rule],rule)}
            orig = head.weight[ids].detach().clone()
            with torch.no_grad():
                for arm, update in {"stock_selector":torch.zeros_like(delta), **updates}.items():
                    # Apply the edit directly to model output weights for the decision, then restore.
                    try:
                        head.weight[ids] = orig + update
                        scores = features(ctx)[1] if arm != "stock_selector" else stock_logits
                        act = max(options, key=lambda k:float(scores[ACTIONS.index(k)]))
                        choices[arm] = (options[act], act)
                    finally:
                        head.weight[ids] = orig
            start = time.monotonic()
            sql, status = freeform(ctx)
            seconds = time.monotonic()-start
            choices["stock"] = (sql,status)
            for arm,(candidate,action) in choices.items():
                if candidate is None or candidate.strip().rstrip(";")==c.sql or action in ("truncated", "invalid_format"):
                    row = {"status":action if action in ("truncated", "invalid_format") else "kept"}
                else:
                    if candidate not in cache:
                        cache[candidate] = verdict(c,candidate,test)
                    row = cache[candidate]
                rows[arm] = {**row,"action":action,"candidate":candidate}
            rows["stock"]["generation_seconds"] = seconds
            report["rows"].append({"query":c.sql,"case":c.name,"oracle":oracle,"rule_verdicts":{k:cache[v] for k,v in options.items() if k!="KEEP"},"arms":rows})
            save(out/"selector_results.json",report)
            print(c.name,{arm:r["status"] for arm,r in rows.items()},flush=True)
        report["counts"]={arm:dict(Counter(row["arms"][arm]["status"] for row in report["rows"])) for arm in choices}
        save(out/"selector_results.json",report)


if __name__=="__main__":
    run()
