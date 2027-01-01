# SQLite Query Optimizer

A Python toolkit for choosing SQLite query plans, checking exact result equality, and measuring whether faster execution pays for the cost of planning and training.

On 100,000 unique queries across 10 held-out Stack Exchange databases, **simple tuned rules beat a decision tree on end-to-end cost**—cutting serving time by **48.0%** and all-in time (including training) by **36.0%** versus native SQLite.

[Quick start](#quick-start) · [Results](#benchmark-results) · [Python API](#python-api) · [Full report](results/sql_selector/final/README.md)

## Quick start

Requires Python 3.11+ with standard-library `sqlite3`. Run from the repository root:

```bash
git clone https://github.com/Rishi-11-2/SQL_Optimizer.git
cd SQL_Optimizer
python3 -m sql_rewrite.demo
```

```text
Narrow question range  rule=P  tree=P  count=86
Narrow answer range    rule=A  tree=A  count=86
```

The [demo](sql_rewrite/demo.py) loads the frozen selectors on a small in-memory dataset and verifies every count against native SQLite. It picks **`P`** (start from questions) when few questions match, and **`A`** (start from answers) when few answers match.

## How it works

```mermaid
flowchart LR
    A["Snapshot"] --> B["LiteStats O(1) summary"]
    B --> C["Rule, table, or tree"]
    C --> D["Run plan P or A"]
    D --> E["Verify vs. native"]
```

The [benchmark query](sql_rewrite/sibling.py) counts ordered pairs of distinct answers to the same question:

```sql
SELECT count(*) FROM <TABLES>
 WHERE a.parent = p.id AND b.parent = p.id AND a.id <> b.id
   AND p.id BETWEEN ? AND ? AND p.score >= ?
   AND a.id BETWEEN ? AND ? AND a.score >= ? AND b.score >= ?
```

For each snapshot, the optimizer:

1. Builds small [`LiteStats`](sql_rewrite/sibling_lite.py) summaries (table densities and 34-bin score survival tables).
2. Chooses whether to start from questions (**`P`**) or answers (**`A`**) using a compiled pure-Python rule, lookup table, or [cost-sensitive decision tree](sql_rewrite/final_selector.py).
3. Runs the chosen SQL with bound parameters. During evaluation, every count is checked against native SQLite and aborts on any mismatch.

## Benchmark results

Measured on Kaggle CPU (SQLite `3.45.1`, warm in-memory databases) across 10 held-out Stack Exchange databases (10,000 unique queries each; 359,972 posts total), trained on 4,096 queries from 8 separate sites. All **1.4 million executions** matched native SQLite exactly.

| Strategy | Size | Serving | All-in | vs. Native (serving) |
| --- | ---: | ---: | ---: | ---: |
| Native SQLite | — | 43.255 s | 43.255 s | — |
| Fixed `A` (answer-first) | — | 42.991 s | 42.991 s | -0.6% |
| Fixed `P` (question-first) | — | 37.752 s | 37.752 s | -12.7% |
| Simple ratio rule | 32 B | 22.679 s | **27.672 s** | -47.6% |
| Tuned cost rule | 64 B | **22.484 s** | 27.978 s | **-48.0%** |
| Lookup table (`8×4×4`) | 513 B | 22.769 s | 28.048 s | -47.4% |
| Decision tree (depth 4) | 674 B | 22.526 s | 31.277 s | -47.9% |

*Serving* includes DB build, statistics setup, inference, and SQL execution for all 100,000 queries. *All-in* adds one-time offline label collection and fitting.

**Why simple rules won:** Compared to the tuned cost rule, the decision tree shaved 31.9 ms off SQL execution, spent 74.0 ms more on inference, and took 3.25 s longer to fit—making the simple ratio rule faster overall. Even an omniscient zero-cost oracle picking the faster plan per query (`20.928 s` SQL) would only gain ~3% over the tuned cost rule's query loop (`21.564 s`).

> **Scope.** Real Stack Exchange data with synthetic parameter draws from one join template, run warm and single-threaded in memory. Per-site breakdowns, confidence intervals, and split disclosures are in the [full report](results/sql_selector/final/README.md), [protocol](results/sql_selector/final/PROTOCOL.md), and [wall-time audit](results/sql_selector/final/costs/README.md).

## Python API

[`sql_rewrite/optimizer.py`](sql_rewrite/optimizer.py) provides a read-only `Optimizer` for supported indexed joins, aggregates, and ordered limits on trusted SQLite snapshots (separate from the join-order benchmark above; unsupported SQL passes through unchanged):

```python
import sqlite3
from sql_rewrite.optimizer import Optimizer

db = sqlite3.connect(":memory:")
db.executescript("""
    CREATE TABLE items(id INTEGER PRIMARY KEY, price REAL);
    CREATE TABLE meta(id INTEGER PRIMARY KEY, rating REAL);
    CREATE INDEX items_price ON items(price);
    CREATE INDEX meta_rating ON meta(rating);
""")
db.executemany("INSERT INTO items VALUES (?, ?)", [(i, i * 1.5) for i in range(1, 501)])
db.executemany("INSERT INTO meta VALUES (?, ?)", [(i, (i % 50) + 0.5) for i in range(1, 501)])

opt = Optimizer(db)
sql = (
    "SELECT count(*), min(a.price) FROM items a JOIN meta b ON a.id = b.id "
    "WHERE a.price <= ? AND b.rating >= ?"
)
decision = opt.verified(sql, (120.0, 45.0))
print(decision.action, decision.verified)  # left_index True
print(decision.sql)
```

Uses the fitted models under [`results/sql_selector/open/`](results/sql_selector/open/).

## Verify and reproduce

Run the test suite (115 tests; 4 skipped without SQLGlot) and verify the saved benchmark traces offline:

```bash
python3 -B -m unittest discover -s tests
python3 -B -c "from sql_rewrite.final_selector import audit_final; print(audit_final('results/sql_selector/final')['verified'])"
```

The audit prints `True` after refitting policies and checking query uniqueness, digests, timings, and confidence intervals from [`results/sql_selector/final/`](results/sql_selector/final/). To include the 4 SQLGlot tests: `uv run --with sqlglot==26.33.0 python -B -m unittest discover -s tests`.

<details>
<summary>Rerun the benchmark on Kaggle CPU</summary>

Configure the Kaggle CLI, set `KAGGLE_OWNER` to your username, and wait for each kernel to finish before pushing the next:

```bash
export KAGGLE_OWNER=your_username
python3 -m sql_rewrite.arrival_package data
kaggle kernels push -p kaggle/out/sql-arrival-data
kaggle kernels status "$KAGGLE_OWNER/sql-arrival-data"

python3 -m sql_rewrite.final_selector_package
kaggle kernels push -p kaggle/out/sql-final-selector
kaggle kernels status "$KAGGLE_OWNER/sql-final-selector"

kaggle kernels output "$KAGGLE_OWNER/sql-final-selector" -p runs/final
```

Input hashes are pinned in [`results/sql_selector/arrival/data/sources.json`](results/sql_selector/arrival/data/sources.json). Hardware and SQLite versions can change timings and fitted parameters.

</details>

## More in this repo

- **Reports:** [Full benchmark report](results/sql_selector/final/README.md) · [Fresh-snapshot cost audit](results/sql_selector/final/costs/README.md) · [LFM3-1.7B rewrite evaluator](sql_rewrite/README.md)
- **Interactive HTML reports** (open locally): [Nested subqueries](results/sql_selector/nested/demo.html) · [Two-stage routing](results/sql_selector/gate/demo.html) · [Materialization & indexes](results/sql_selector/layout/demo.html) · [Projection breakdown](results/sql_selector/open/projection.html)

## Data attribution

Numeric post projections were derived from the [April 2024 SEqlite archives](https://seqlite.puny.engineering/2024-04-01/), remixed by Jason Punyon from Stack Exchange contributor data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Raw database snapshots are excluded.
