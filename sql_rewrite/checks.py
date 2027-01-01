"""Evaluator controls, run before model initialization on every Kaggle run."""
import sqlite3

from .evaluator import difference, evaluate, execute
from .workload import CASES

REFERENCE = """SELECT count(*) AS n, sum(cents) AS total FROM orders
WHERE ordered_on >= '2024-02-01' AND ordered_on < '2024-03-01'"""

def controls(fixtures):
    db = fixtures["edge"]
    cases = [
        ("null_count", "SELECT count(*) AS n FROM orders", "SELECT count(cents) AS n FROM orders",False),
        ("duplicates", "SELECT cents FROM orders", "SELECT DISTINCT cents FROM orders",False),
        ("row_order", "SELECT id FROM customers ORDER BY id ASC","SELECT id FROM customers ORDER BY id DESC",True),
        ("missing_join", "SELECT c.id FROM customers c LEFT JOIN orders o ON c.id=o.customer_id",
         "SELECT c.id FROM customers c JOIN orders o ON c.id=o.customer_id",False),
    ]
    for name,sql,bad,ordered in cases:
        if not difference(execute(db,sql),execute(db,bad),ordered):
            raise AssertionError(f"missed control: {name}")
    for bad in ["DELETE FROM orders", "SELECT 1; DELETE FROM orders", "SELECT * FROM sqlite_master"]:
        try:
            execute(db,bad)
        except (ValueError, sqlite3.Error):
            continue
        raise AssertionError("accepted a non-workload statement")
    unordered = evaluate(CASES[1], "SELECT id FROM (SELECT id FROM customers ORDER BY id)", fixtures)
    if unordered.get("error") != "required outer ORDER BY is missing":
        raise AssertionError("accepted incidental row order from a subquery")
    positive = evaluate(CASES[0],REFERENCE,fixtures)
    if positive["status"] not in ("accepted","no_reliable_gain"):
        raise AssertionError("range rewrite failed correctness checks")
    return {"rejected_controls":[c[0] for c in cases] + ["missing_outer_order"], "statement_controls":3,
            "handwritten_date_range":positive}
