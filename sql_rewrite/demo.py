"""Try the frozen join-order selectors on a small in-memory dataset."""
from contextlib import closing
import json
from pathlib import Path

from .final_selector import compile_strong_rule_policy, compile_tree_policy
from .sibling import Snapshot
from .sibling_lite import LiteStats


def main():
    path = Path(__file__).resolve().parents[1] / "results/sql_selector/final/summary.json"
    params = json.loads(path.read_text())["params"]
    # Each question has three answers. IDs are interleaved, as in a Posts table.
    rows = [(i, i - (i - 1) % 4 if (i - 1) % 4 else None,
             i % 11, 2 if (i - 1) % 4 else 1) for i in range(1, 4001)]
    snap = Snapshot(rows)
    with closing(snap.db):
        stats = LiteStats(snap.questions, snap.answers)
        rule = params["strong_rule"]
        choose, _ = compile_strong_rule_policy(stats, rule["weights"], rule["threshold"])
        predict, _ = compile_tree_policy(stats, params["cost_tree"]["tree"])
        for label, query in [
            ("Narrow question range", (1, 80, 2, 1, 4000, 1, 0)),
            ("Narrow answer range", (1, 4000, 2, 1, 80, 1, 0)),
        ]:
            counts = {plan: snap.run(plan, query) for plan in ("native", "P", "A")}
            if len(set(counts.values())) != 1:
                raise ValueError(f"Plan mismatch: {counts}")
            print(f"{label:22} rule={choose(query)}  tree={predict(query)}  count={counts['native']}")


if __name__ == "__main__":
    main()
