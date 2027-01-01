"""Planner-only baseline and paired audit for the compound SQL selector.

Standard library only. Two parts:

1. ``plan_choice(options, db)`` is a deterministic non-model baseline. It picks one of KEEP,
   MONTH, INTEGER and BOTH from ``EXPLAIN QUERY PLAN`` output alone. It never runs or times a
   candidate, and it never reads labels or oracles. ``explain_choice`` returns the same decision
   with the plans and the reason.
2. A CLI that audits one complete selector report:

       python3 -m sql_rewrite.compound_audit REPORT.json [--json]

   It prints per-arm accepted counts, the paired discordances of ``compound_selector`` against
   ``legacy_rules``, ``expanded_rules`` and ``planner_rules``, and every loss with caveats.

Planner rule
------------
In this grammar the rewrites only make predicates sargable: ``substr(d,1,7) = 'YYYY-MM'`` becomes
``BETWEEN``, and ``c + 0 = n`` becomes ``c = n``. They never remove an access path that the
original query had. So the option with the most edits offers the planner every access path of the
options below it. SQLite, with ``sqlite_stat1`` from ANALYZE, then picks among those paths with
its own cost model.

  1. Plan every option with EXPLAIN QUERY PLAN. Drop any option that fails to prepare.
  2. The target is the maximal option under edit inclusion (BOTH when present). If several
     options are maximal but not nested (MONTH and INTEGER without BOTH), rank their plans by
     the ordinal cost below. Equal cost goes to the fixed order MONTH before INTEGER.
  3. Choose the option with the fewest edits whose plan is identical to the target's plan. An
     edit that leaves the plan unchanged gives the planner nothing new, so it is dropped.
  4. Safety rule: never return a plan with more full table or index scans than KEEP's plan.

The hard cases:
  * OR. SQLite indexes an OR only when every branch is indexable (MULTI-INDEX OR). Rewriting
    one branch leaves a full scan, the plan equals KEEP's, and step 3 returns KEEP. Rewriting
    every branch produces MULTI-INDEX OR, and the target wins. The ordinal cost sums the probes
    of the OR branches.
  * Multiple indexes. Only the access path that the planner chose is scored. When a rewrite
    makes a second index usable and SQLite switches to it, the old path was still available,
    so the switch is the planner's statistics-based preference and is kept. When SQLite does
    not switch (for example, a rowid lookup stays), the rewrite is dropped.
  * Ties. Identical plans go to the fewest edits: KEEP, then a single rewrite, then BOTH.
    Equal ordinal cost between options that are not nested goes to the fixed order KEEP,
    MONTH, INTEGER, BOTH.

Limitations. EXPLAIN QUERY PLAN reports no row or cost estimates. Two index probes of the same
shape therefore can't be told apart, except through the planner's own choice inside one query.
The plan depends on the statistics and SQLite version of ``db``, so plan on the scale fixture.
Residual filters don't appear in the plan, so an edit that only changes a residual predicate
counts as no change. The planner can also be wrong: ``sqlite_stat1`` stores averages, so it
can't see a skewed value such as one customer who owns a quarter of the orders.
"""
import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

ACTIONS = ("KEEP", "MONTH", "INTEGER", "BOTH")
# The edits each action applies. More edits means a superset of access paths.
EDITS = {"KEEP": frozenset(), "MONTH": frozenset({"MONTH"}), "INTEGER": frozenset({"INTEGER"}),
         "BOTH": frozenset({"MONTH", "INTEGER"})}
SELECTOR = "compound_selector"
BASELINES = ("legacy_rules", "expanded_rules", "planner_rules")
VERDICTS = ("accepted", "no_reliable_gain", "kept", "rejected")

# Ordinal access classes, cheapest first. They rank only plans that the planner never compared
# itself (options that are not nested), and they back the KEEP safety rule.
PK_EQ, INDEX_EQ, RANGE, AUTO_INDEX, INDEX_SCAN, TABLE_SCAN = range(6)
COST_FIELDS = ("table_scans", "index_scans", "automatic_indexes", "correlated_subqueries",
               "worst_access", "access_sum", "temp_btrees")

# Accept both spellings: "SCAN orders" (SQLite >= 3.36) and "SCAN TABLE orders" (older).
_ACCESS = re.compile(r"(SCAN|SEARCH)\s+(?:TABLE\s+)?(\S+)(?:\s+AS\s+\S+)?(?:\s+USING\s+(.*))?", re.S)
_TERMS = re.compile(r"\(([^()]*)\)\s*$")
_EQUALITY = re.compile(r"[^\s=<>!]+=\?")


# --------------------------------------------------------------------------- planner baseline

@dataclass(frozen=True)
class Plan:
    lines: tuple  # (depth, detail) in EXPLAIN order. Two plans are the same when these match.
    cost: tuple   # ordinal cost, in COST_FIELDS order. Lower is cheaper.

    @property
    def details(self):
        return [("  " * depth) + detail for depth, detail in self.lines]


def _access_class(detail):
    match = _ACCESS.match(detail)
    if not match:
        return None  # MULTI-INDEX OR, INDEX n, USE TEMP B-TREE, SCALAR SUBQUERY, ...
    op, source, using = match.group(1), match.group(2), (match.group(3) or "").upper()
    if source in ("CONSTANT", "SUBQUERY") or source[0] in "(0123456789":
        return None  # constant rows and subquery results, not stored tables
    if "AUTOMATIC" in using:
        return AUTO_INDEX
    if op == "SCAN":
        return INDEX_SCAN if "INDEX" in using else TABLE_SCAN
    terms = _TERMS.search(using)
    parts = [part.strip() for part in terms.group(1).split(" AND ")] if terms else []
    if parts and all(_EQUALITY.fullmatch(part) for part in parts):
        return PK_EQ if "PRIMARY KEY" in using else INDEX_EQ
    return RANGE  # range, skip-scan, or a search with no listed constraint


def read_plan(rows):
    """Turn EXPLAIN QUERY PLAN rows (id, parent, notused, detail) into a Plan."""
    depth, lines, classes = {}, [], []
    temp = correlated = 0
    for row in rows:
        node, parent, detail = row[0], row[1], " ".join(str(row[-1]).split())
        depth[node] = depth.get(parent, -1) + 1
        lines.append((depth[node], detail))
        temp += detail.startswith("USE TEMP B-TREE")
        correlated += detail.startswith("CORRELATED")
        kind = _access_class(detail)
        if kind is not None:
            classes.append(kind)  # each OR branch is its own SEARCH row, so branches add up
    cost = (classes.count(TABLE_SCAN), classes.count(INDEX_SCAN), classes.count(AUTO_INDEX),
            correlated, max(classes, default=PK_EQ), sum(classes), temp)
    return Plan(tuple(lines), cost)


def _check_options(options):
    if not isinstance(options, Mapping) or "KEEP" not in options:
        raise ValueError("options must map actions to SQL and include KEEP")
    unknown = [action for action in options if action not in ACTIONS]
    if unknown:
        raise ValueError(f"unknown actions {unknown}; expected a subset of {ACTIONS}")
    for action, sql in options.items():
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError(f"options[{action!r}] must be a non-empty SQL string")


def _planning_db(db):
    if isinstance(db, Mapping):  # accept the fixture dict used by selector_pilot.databases()
        if "scale" not in db:
            raise ValueError("pass a connection, or a fixture mapping with a 'scale' database")
        return db["scale"]
    return db


def _plan_rows(db, sql):
    try:
        from .evaluator import execute  # same SELECT/WITH guard and deadline as the evaluator
    except ImportError:
        execute = None
    if execute is not None:
        return execute(db, sql, explain=True)[1]
    if not re.match(r"\s*(SELECT|WITH)\b", sql, re.I):
        raise ValueError("expected a single SELECT or WITH query")
    return db.execute("EXPLAIN QUERY PLAN " + sql).fetchall()


def explain_choice(options, db):
    """Return the planner-only decision, the plans it read, and the reason for the choice."""
    _check_options(options)
    db = _planning_db(db)
    plans, errors = {}, {}
    for action in ACTIONS:
        if action in options:
            try:
                plans[action] = read_plan(_plan_rows(db, options[action]))
            except (sqlite3.Error, ValueError) as exc:
                errors[action] = f"{type(exc).__name__}: {exc}"
    result = {"sqlite_version": sqlite3.sqlite_version, "errors": errors,
              "plans": {action: plan.details for action, plan in plans.items()},
              "costs": {action: dict(zip(COST_FIELDS, plan.cost)) for action, plan in plans.items()}}
    if "KEEP" not in plans:
        return dict(result, action="KEEP", target=None, maximal=[],
                    reason="the original query could not be planned, so abstain")
    available = list(plans)  # ACTIONS order
    if available == ["KEEP"]:
        return dict(result, action="KEEP", target="KEEP", maximal=["KEEP"],
                    reason="no rewrite could be planned")
    maximal = [a for a in available if not any(EDITS[a] < EDITS[b] for b in available)]
    target = min(maximal, key=lambda a: (plans[a].cost, ACTIONS.index(a)))
    same = [a for a in available
            if EDITS[a] <= EDITS[target] and plans[a].lines == plans[target].lines]
    action = min(same, key=lambda a: (len(EDITS[a]), ACTIONS.index(a)))
    if len(maximal) > 1:
        reason = f"options {maximal} are not nested; the ordinal plan cost ranks {target} first"
    else:
        reason = f"{target} exposes every access path of the options below it"
    if action == target:
        reason += f"; no option with fewer edits reaches its plan, so {action}"
    else:
        reason += f"; {action} reaches the same plan with fewer edits"
    if plans[action].cost[:2] > plans["KEEP"].cost[:2]:
        action = "KEEP"
        reason += "; that plan scans more than KEEP's plan, so KEEP (safety rule)"
    return dict(result, action=action, target=target, maximal=maximal, reason=reason)


def plan_choice(options, db):
    """Choose KEEP, MONTH, INTEGER or BOTH from EXPLAIN QUERY PLAN only.

    ``options`` maps each valid action to its SQL and must include KEEP. ``db`` is a SQLite
    connection with representative statistics (the scale fixture), or the fixture mapping
    whose ``"scale"`` entry is used. No candidate is executed or timed. See the module
    docstring for the rule and its limitations.
    """
    return explain_choice(options, db)["action"]


# --------------------------------------------------------------------------- report audit

class ReportError(ValueError):
    """The report cannot support a paired audit."""


def template_of(case):
    """Heuristic grouping: drop the projection index so both projections of a template match."""
    name = re.sub(r"(?:^|_)projection_\d+", "", case).strip("_")
    return name or case


def sign_test(wins, losses):
    """Exact two-sided sign test (McNemar's exact test) on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(pvalues):
    adjusted, running = {}, 0.0
    ordered = sorted(pvalues, key=lambda name: pvalues[name])
    for i, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def validate(report, selector=SELECTOR, baselines=BASELINES):
    if not isinstance(report, dict):
        raise ReportError("the top level must be a JSON object")
    if report.get("completed") is not True:
        raise ReportError("report.completed is not true; refusing a partial report")
    rows = report.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ReportError("report.rows must be a non-empty list")
    seen, arm_names = set(), None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ReportError(f"rows[{i}] must be an object")
        case = row.get("case")
        if not isinstance(case, str) or not case:
            raise ReportError(f"rows[{i}].case must be a non-empty string")
        if case in seen:
            raise ReportError(f"duplicate case {case!r}")
        seen.add(case)
        if row.get("oracle") not in ACTIONS:
            raise ReportError(f"{case}: oracle must be one of {ACTIONS}, got {row.get('oracle')!r}")
        arms = row.get("arms")
        if not isinstance(arms, dict) or not arms:
            raise ReportError(f"{case}: arms must be a non-empty object")
        for arm, entry in arms.items():
            if not isinstance(entry, dict) or "action" not in entry or not isinstance(entry.get("status"), str):
                raise ReportError(f"{case}: arms[{arm!r}] needs an action and a string status")
        if arm_names is None:
            arm_names = list(arms)
        elif set(arms) != set(arm_names):
            missing = sorted(set(arm_names) - set(arms))
            extra = sorted(set(arms) - set(arm_names))
            raise ReportError(f"{case}: arm set differs from the first row (missing {missing}, extra {extra}); "
                              "a paired comparison needs every arm on every row")
    if selector not in arm_names:
        raise ReportError(f"selector arm {selector!r} is not in the report (arms: {arm_names})")
    for arm in [selector] + [b for b in baselines if b in arm_names and b != selector]:
        for row in rows:
            action = row["arms"][arm]["action"]
            if action not in ACTIONS:
                raise ReportError(f"{row['case']}: {arm} action {action!r} is not one of {ACTIONS}")
    return rows, arm_names


def arm_summary(rows, arm):
    entries = [row["arms"][arm] for row in rows]
    statuses = Counter(entry["status"] for entry in entries)
    summary = {"n": len(rows), "accepted": statuses.get("accepted", 0),
               "statuses": dict(sorted(statuses.items()))}
    if all(entry["action"] in ACTIONS for entry in entries):  # menu arms only; free-form arms skip this
        pairs = [(entry["action"], row["oracle"]) for entry, row in zip(entries, rows)]
        actions = Counter(action for action, _ in pairs)
        summary["actions"] = {a: actions[a] for a in ACTIONS if actions[a]}
        summary["matches_oracle"] = sum(a == o for a, o in pairs)
        summary["missed_rewrites"] = sum(a == "KEEP" and o != "KEEP" for a, o in pairs)
        summary["rewrites_where_oracle_keep"] = sum(a != "KEEP" and o == "KEEP" for a, o in pairs)
        summary["other_rewrite"] = sum(a not in ("KEEP", o) and o != "KEEP" for a, o in pairs)
    return summary


def paired(rows, selector, baseline):
    wins, losses, same_action, mismatched = [], [], 0, []
    both = neither = 0
    for row in rows:
        s, b = row["arms"][selector], row["arms"][baseline]
        s_ok, b_ok = s["status"] == "accepted", b["status"] == "accepted"
        if s_ok and not b_ok:
            wins.append(row["case"])
        elif b_ok and not s_ok:
            losses.append(row["case"])
        elif s_ok:
            both += 1
        else:
            neither += 1
        if s["action"] == b["action"]:
            same_action += 1
            if s["status"] != b["status"]:
                mismatched.append(row["case"])
    n = len(wins) + len(losses)
    return {"wins": len(wins), "losses": len(losses), "both_accepted": both, "neither_accepted": neither,
            "net": len(wins) - len(losses), "discordant": n, "same_action_rows": same_action,
            "p_sign_test": sign_test(len(wins), len(losses)),
            "min_achievable_p": min(1.0, 2.0 ** (1 - n)) if n else 1.0,
            "win_cases": wins, "loss_cases": losses,
            "win_templates": sorted({template_of(c) for c in wins}),
            "loss_templates": sorted({template_of(c) for c in losses}),
            "same_action_different_status": mismatched}


def _speedup(entry):
    timing = entry.get("timing")
    value = timing.get("speedup") if isinstance(timing, dict) else entry.get("speedup")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def loss_flags(row, selector, baseline, win_templates):
    s, b, oracle = row["arms"][selector], row["arms"][baseline], row["oracle"]
    flags = []
    if s["action"] == b["action"]:
        flags.append("same action as the baseline but a different verdict: the same SQL was timed twice or "
                     "not cached, so this is measurement noise, not a selection error")
    if s["action"] == oracle != "KEEP":
        flags.append("the selector chose the oracle action but was not accepted: the oracle and this verdict "
                     "come from different timings")
    if s["action"] == "KEEP" and oracle != "KEEP":
        flags.append("missed rewrite: the selector kept although an accepted rewrite existed")
    elif s["action"] != "KEEP" and oracle != "KEEP" and s["action"] != oracle:
        flags.append(f"picked {s['action']} where the fastest accepted option was {oracle}")
    elif s["action"] != "KEEP" and oracle == "KEEP":
        flags.append(f"rewrote with {s['action']} where the oracle is KEEP")
    if oracle == "KEEP":
        flags.append("the oracle is KEEP yet the baseline was accepted: the oracle disagrees with the "
                     "baseline's own verdict")
    if s["status"] == "rejected":
        flags.append("the selector's rewrite failed a fixture: a menu rewrite was not equivalent, which points "
                     "at the menu or the data contract rather than the choice")
    elif s["status"] not in VERDICTS:
        flags.append(f"selector status {s['status']!r} is a run failure, not a choice")
    if any(x is not None and 0.9 <= x < 1.3 for x in (_speedup(s), _speedup(b))):
        flags.append("a speedup lies near the 1.10x threshold, so the verdict may flip on re-measurement")
    if template_of(row["case"]) in win_templates:
        flags.append("the same template also has a selector win: mixed evidence within one template")
    return flags


def caveats(rows, arm_names, selector, comparisons, absent):
    n, templates = len(rows), {template_of(row["case"]) for row in rows}
    notes = []
    if len(templates) < n:
        notes.append(f"{n} rows fall into {len(templates)} templates once the projection index is dropped "
                     f"(heuristic). Rows in one template share a predicate shape, so the effective sample is "
                     f"nearer {len(templates)} than {n}.")
    for base, comp in comparisons.items():
        if comp["discordant"] <= 5:
            notes.append(f"vs {base}: only {comp['discordant']} discordant rows. The smallest achievable two-sided "
                         f"p is {comp['min_achievable_p']:.3g}, so this comparison can't reach 0.05 whatever "
                         f"the split.")
        if comp["same_action_different_status"]:
            notes.append(f"vs {base}: {len(comp['same_action_different_status'])} rows have the same action but "
                         f"different verdicts ({', '.join(comp['same_action_different_status'])}). Identical SQL "
                         f"should share one cached verdict, so these discordances are measurement artifacts.")
    if comparisons:
        notes.append(f"{len(comparisons)} baselines are tested on the same rows; read the Holm-adjusted p.")
    if absent:
        notes.append(f"Baselines absent from this report: {absent}.")
    notes.append("Each verdict is one paired benchmark against a fixed rule (1.10x median and 8 of 10 paired "
                 "wins). That is an operational threshold, not a confidence interval, and rows near it can flip.")
    notes.append("The oracle is the fastest accepted option from the same timings, so oracle agreement and "
                 "accepted counts are not independent evidence. The oracle also assumes the menu is complete.")
    notes.append("Accepted counts ignore effect size. Two arms with the same count can differ in speedup.")
    notes.append("Model specificity: a win over legacy_rules can come from menu coverage (OR, multiple "
                 "indexes) as well as from the policy. expanded_rules and planner_rules are non-model policies. "
                 "Even a win over both shows that the selector beats these rules, not that LFM3 in particular is "
                 "responsible. That needs a same-menu control, such as a placebo edit, another base model, or a "
                 "non-LLM classifier fitted on the same labels. If the selector was fitted on timing labels and "
                 "the rule arms were not, a win can reflect the labels rather than the model.")
    notes.append("planner_rules in the report is whatever planner arm the run used. It is not necessarily "
                 "plan_choice() in this file.")
    extra = [arm for arm in arm_names if arm != selector and arm not in BASELINES]
    if extra:
        notes.append(f"Arms present but not compared here: {extra}.")
    return notes


def audit(report, selector=SELECTOR, baselines=BASELINES):
    rows, arm_names = validate(report, selector, baselines)
    present = [b for b in baselines if b in arm_names and b != selector]
    absent = [b for b in baselines if b not in arm_names]
    comparisons = {b: paired(rows, selector, b) for b in present}
    for base, p in holm({b: c["p_sign_test"] for b, c in comparisons.items()}).items():
        comparisons[base]["p_holm"] = p
    losses = {}
    for base, comp in comparisons.items():
        lost, won = set(comp["loss_cases"]), set(comp["win_templates"])
        losses[base] = [{"case": row["case"], "template": template_of(row["case"]), "oracle": row["oracle"],
                         "selector": {k: row["arms"][selector][k] for k in ("action", "status")},
                         "baseline": {k: row["arms"][base][k] for k in ("action", "status")},
                         "flags": loss_flags(row, selector, base, won)}
                        for row in rows if row["case"] in lost]
    shortfall = [{"case": row["case"], "oracle": row["oracle"],
                  "action": row["arms"][selector]["action"], "status": row["arms"][selector]["status"]}
                 for row in rows if row["oracle"] != "KEEP" and row["arms"][selector]["status"] != "accepted"]
    oracle = Counter(row["oracle"] for row in rows)
    return {"rows": len(rows), "templates": sorted({template_of(row["case"]) for row in rows}),
            "arms_in_report": arm_names, "selector": selector,
            "baselines_compared": present, "baselines_absent": absent,
            "oracle": {a: oracle[a] for a in ACTIONS if oracle[a]},
            "oracle_rewrite_rows": len(rows) - oracle["KEEP"],
            "per_arm": {arm: arm_summary(rows, arm) for arm in arm_names},
            "paired": comparisons, "losses": losses, "selector_shortfall": shortfall,
            "caveats": caveats(rows, arm_names, selector, comparisons, absent)}


def _counts(mapping):
    return ", ".join(f"{key} {value}" for key, value in mapping.items()) or "-"


def render(summary, source):
    n, sel = summary["rows"], summary["selector"]
    out = [f"{source}: {n} rows, {len(summary['templates'])} templates, arms: {', '.join(summary['arms_in_report'])}",
           f"oracle: {_counts(summary['oracle'])} (an accepted rewrite exists on "
           f"{summary['oracle_rewrite_rows']}/{n} rows)", "", "accepted per arm"]
    width = max(len(arm) for arm in summary["per_arm"])
    for arm, s in summary["per_arm"].items():
        line = f"  {arm:<{width}}  {s['accepted']:>3}/{n}  [{_counts(s['statuses'])}]"
        if "matches_oracle" in s:
            line += (f"  oracle match {s['matches_oracle']}/{n}, missed rewrites {s['missed_rewrites']}, "
                     f"rewrites where oracle KEEP {s['rewrites_where_oracle_keep']}, "
                     f"other rewrite {s['other_rewrite']}")
        out.append(line)
    out += ["", f"paired: {sel} vs each baseline (success = accepted)"]
    for base, c in summary["paired"].items():
        out.append(f"  vs {base}: {c['wins']} wins, {c['losses']} losses, {c['both_accepted']} both, "
                   f"{c['neither_accepted']} neither; net {c['net']:+d}; same action on {c['same_action_rows']}/{n}")
        out.append(f"    exact sign test p={c['p_sign_test']:.3g} (Holm {c['p_holm']:.3g}); smallest achievable "
                   f"p with {c['discordant']} discordant rows: {c['min_achievable_p']:.3g}")
        out.append(f"    wins:   {', '.join(c['win_cases']) or '-'}")
        out.append(f"    losses: {', '.join(c['loss_cases']) or '-'}")
        out.append(f"    templates: {len(c['win_templates'])} with wins, {len(c['loss_templates'])} with losses")
    for base in summary["baselines_absent"]:
        out.append(f"  vs {base}: absent from the report")
    out += ["", "losses (baseline accepted, selector not)"]
    any_loss = False
    for base, entries in summary["losses"].items():
        for e in entries:
            any_loss = True
            out.append(f"  vs {base}: {e['case']}: selector {e['selector']['action']}/{e['selector']['status']}, "
                       f"{base} {e['baseline']['action']}/{e['baseline']['status']}, oracle {e['oracle']}")
            out += [f"    - {flag}" for flag in e["flags"]]
    if not any_loss:
        out.append("  none")
    out += ["", f"{sel} shortfall against the oracle (an accepted rewrite existed, selector not accepted)"]
    out += [f"  {e['case']}: chose {e['action']}/{e['status']}, oracle {e['oracle']}"
            for e in summary["selector_shortfall"]] or ["  none"]
    out += ["", "caveats"] + [f"  - {note}" for note in summary["caveats"]]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired audit of one complete compound selector report.")
    parser.add_argument("report", help="one complete JSON report (report.completed must be true)")
    parser.add_argument("--selector", default=SELECTOR)
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES))
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)
    try:
        summary = audit(json.loads(Path(args.report).read_text()), args.selector, tuple(args.baselines))
    except (OSError, ValueError) as exc:  # ValueError covers JSONDecodeError and ReportError
        print(f"compound_audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2) if args.json else render(summary, args.report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
