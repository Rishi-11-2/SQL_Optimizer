"""Summarize paired held-out outcomes from a completed Kaggle pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(path):
    report = json.loads(Path(path).read_text())
    if "counts" not in report:
        raise ValueError("Kaggle report is incomplete")
    rows = report["rows"]
    if len(rows) != 14 or len({row["query"] for row in rows}) != len(rows):
        raise ValueError("Expected all 14 distinct held-out queries")
    for arm in report["counts"]:
        counts = Counter(row["arms"][arm]["status"] for row in rows)
        print(arm, dict(counts))
        if arm != "stock":
            hits = sum(row["arms"][arm]["action"] == row["oracle"] for row in rows)
            missed = sum(row["arms"][arm]["action"] == "KEEP" and row["oracle"] != "KEEP" for row in rows)
            print(f"  fastest available rule or correct KEEP: {hits}/{len(rows)}; missed by KEEP: {missed}")
        for baseline in ("stock", "rules"):
            if baseline == arm:
                continue
            wins = losses = 0
            for row in rows:
                arms = row["arms"]
                gain = arms[arm]["status"] == "accepted"
                base_gain = arms[baseline]["status"] == "accepted"
                wins += gain and not base_gain
                losses += base_gain and not gain
            print(f"  vs {baseline}: {wins} unique wins, {losses} unique losses, "
                  f"{len(rows)-wins-losses} ties")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    summarize(parser.parse_args().report)
