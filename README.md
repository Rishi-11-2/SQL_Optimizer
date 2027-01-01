# SQLite Query Optimizer

A Python toolkit for choosing SQLite query plans, verifying exact result equality, and measuring whether faster SQL execution actually pays for the cost of planning and training.

**Tuned heuristic rules beat the learned decision tree on end-to-end cost.** On 100,000 globally unique queries across ten held-out Stack Exchange databases, a 6-parameter tuned cost rule (`strong_rule`) cut serving time by **48.02%**, and a 1-parameter ratio rule (`cheap_ratio`) cut all-in time (including training and tuning) by **36.03%** versus native SQLite.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Benchmark results](#benchmark-results) · [Python API](#python-optimizer-interface) · [Verify](#verify-the-measurements) · [Full report](results/sql_selector/final/README.md) · [Protocol](results/sql_selector/final/PROTOCOL.md) · [Cost audit](results/sql_selector/final/costs/README.md)

## Key takeaways

- **Simple rules beat the tree end-to-end.** A 674-byte cost-sensitive decision tree (`cost_tree`, depth 4, 8 leaves) saved **31.9 ms** of SQL execution over `strong_rule`, but spent **+74.0 ms** more on inference and **+3.25 s** more on fitting/CV—making it **13.03% slower** all-in than `cheap_ratio` (95% paired site CI `[-17.53%, -9.50%]`, `0/10` site wins).
- **Little headroom left on the table.** Even an omniscient, zero-cost oracle picking the faster of the two plans per query (`20.928 s` SQL) sits only **2.95%** below `strong_rule`'s online loop (`21.564 s`) and **3.81%** below `cheap_ratio`'s (`21.759 s`). The pre-declared 10% improvement target was unreachable here.
- **Confirmed by an independent wall-time audit.** A separate fresh-snapshot run ([`sql-final-cost`](results/sql_selector/final/costs/README.md)) re-timed all 100,000 queries including `.posts` loading, policy compilation, and SQLite teardown, confirming `cost_tree` is **12.64%–12.81% slower** all-in than `cheap_ratio` (`0/10` site wins across every all-in boundary).
- **Exactness enforced.** All **1,400,000** timed SQL executions (100,000 queries × 2 counterbalanced passes × 7 arms) matched native SQLite counts identically with zero mismatches.

## Quick start

Python 3.11+ with standard-library `sqlite3` is enough for the demo, benchmark audit, and core tests. Run from the repository root:

```bash
git clone https://github.com/Rishi-11-2/SQL_Optimizer.git
cd SQL_Optimizer
python3 -m sql_rewrite.demo
```

```text
Narrow question range  rule=P  tree=P  count=86
Narrow answer range    rule=A  tree=A  count=86
```

The [demo](sql_rewrite/demo.py) builds an in-memory database (4,000 interleaved question/answer rows), loads the frozen selectors from [`results/sql_selector/final/summary.json`](results/sql_selector/final/summary.json), and checks each plan's count against native SQLite:

- **`P`** starts the join from `questions` (`p`) when few questions qualify.
- **`A`** starts the join from `answers` (`a`) when few answers qualify.

The example illustrates plan selection only and makes no timing claim.

## How it works

```mermaid
flowchart LR
    A["Snapshot (questions, answers)"] --> B["LiteStats O(1) summaries"]
    B --> C["Estimate work from ID ranges & scores"]
    C --> D["Compiled pure-Python selector (rule / table / tree)"]
    D --> E["Execute chosen plan (P or A) with bound params"]
    E --> F["Verify count == native SQLite (eval only)"]
```

The [benchmark query](sql_rewrite/sibling.py) counts ordered pairs of distinct answers to the same question, parameterized by seven bound values (question ID range, question min score, answer ID range, and min scores for both answers):

```sql
SELECT count(*) FROM <TABLES>
 WHERE a.parent = p.id AND b.parent = p.id AND a.id <> b.id
   AND p.id BETWEEN ? AND ? AND p.score >= ?
   AND a.id BETWEEN ? AND ? AND a.score >= ? AND b.score >= ?
```

The optimizer chooses between two forced join orders and compares them against SQLite's default planner:

| Plan | Join order & index hints |
| --- | --- |
| **`P`** | `questions p` → `answers a INDEXED BY by_parent` → `answers b INDEXED BY by_score` |
| **`A`** | `answers a NOT INDEXED` → `questions p` → `answers b INDEXED BY by_score` |
| **`native`** | Ordinary SQLite planner (`questions p JOIN answers a JOIN answers b`) |

For each snapshot, the pipeline:

1. Builds lightweight O(1)-query-time [`LiteStats`](sql_rewrite/sibling_lite.py) summaries (global densities and 34-bin clamped score survival tables—no per-query bisects or 2D edge grids).
2. Estimates candidate work from ID window widths and score distributions.
3. Picks `P` or `A` using a compiled, division-free pure-Python policy: a 1-threshold ratio rule, a 5-weight tuned cost rule, a 3D `8×4×4` lookup table, or a [cost-sensitive decision tree](sql_rewrite/final_selector.py) trained with latency-weighted mistakes.
4. Executes the chosen SQL with bound parameters; during evaluation, verifies exact count equality against `native` and aborts on any mismatch.

## Benchmark results

**Environment & split:** Kaggle CPU, SQLite `3.45.1`, warm in-memory databases. Selectors trained on **4,096** unique queries across **8 `TRAIN` sites** (`3dprinting`, `astronomy`, `devops`, `anime`, `bioinformatics`, `engineering`, `economics`, `chinese`). Two `PILOT` sites (`ham`, `cogsci`) were used only to reproduce and exclude prior panel hashes. Each of **10 held-out `TEST` sites** (`boardgames`, `chess`, `gardening`, `linguistics`, `earthscience`, `emacs`, `aviation`, `pets`, `outdoors`, `fitness`; 359,972 posts; 223,798 pairs) contributed **10,000** globally unique test queries (**100,000** total). All seven arms ran in two counterbalanced, reversed passes.

Times below are totals for the full 100,000-query workload, averaged over both passes:

| Strategy | Params / Size | SQL (s) | Infer (ms) | Serving (s) | vs. `native` (srv) | All-in (s) | vs. `native` (all-in) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` (SQLite default) | 0 / 0 B | 42.436 | 0.0 | 43.255 | — | 43.255 | — |
| `A` (fixed answer-first) | 0 / 0 B | 42.172 | 0.0 | 42.991 | -0.61% | 42.991 | -0.61% |
| `P` (fixed question-first) | 0 / 0 B | 36.933 | 0.0 | 37.752 | -12.72% | 37.752 | -12.72% |
| `cheap_ratio` (ratio rule) | 1 / 32 B | 21.529 | 229.7 | 22.679 | -47.57% | **27.672** | **-36.03%** |
| `strong_rule` (cost rule) | 6 / 64 B | 21.322 | 241.3 | **22.484** | **-48.02%** | 27.978 | -35.32% |
| `prev_table` (`8×4×4` table) | 128 / 513 B | 21.534 | 314.3 | 22.769 | -47.36% | 28.048 | -35.16% |
| `cost_tree` (decision tree) | 29 / 674 B | **21.290** | 315.3 | 22.526 | -47.92% | 31.277 | -27.69% |

**Accounting:**
- **Serving** = `TEST` DB build (`818.6 ms`) + `LiteStats` setup (`101.9 ms`, tuned arms only) + inference + SQL execution.
- **All-in** = Serving + one-time offline cost (`TRAIN` DB build, stats, features, 4,096 × 2-rep label collection `4.398 s`, and policy fitting/CV).

**Why `cost_tree` fell short:** On serving-only time, `strong_rule` beat `cost_tree` by `0.19%` (`0/10` site wins in the primary run; in the separate fresh-snapshot [cost audit](results/sql_selector/final/costs/README.md), `cost_tree` edged `strong_rule` by `+0.40%` mean with a 95% CI `[-0.39%, +1.10%]` that straddles zero). Once offline fitting (`3.752 s` vs. `5.2 ms` for `cheap_ratio` and `503.1 ms` for `strong_rule`) is charged, `cost_tree` loses decisively across every boundary (`0/10` site wins).

> **Scope & limitations.** The databases are real Stack Exchange numeric projections, while the queries are synthetic parameter draws from one join template. The 10 `TEST` sites were held out from `sibling`, `sibling_lite`, and `final_selector`, but were reused in unrelated earlier SQL studies (e.g., `sql-arrival-test`). These warm, single-threaded, in-memory SQLite numbers do not predict performance on arbitrary SQL, disk-bound workloads, or concurrent writes. See the [full report](results/sql_selector/final/README.md) and [frozen protocol](results/sql_selector/final/PROTOCOL.md) for per-site breakdowns and bootstrap intervals.

## Python optimizer interface

Separately from the sibling join-order benchmark, [`sql_rewrite/optimizer.py`](sql_rewrite/optimizer.py) exposes a read-only `Optimizer` interface with `suggest()` and `verified()` for supported indexed joins, aggregates, and ordered limits over trusted SQLite snapshots. Unsupported SQL passes through unchanged.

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
# SELECT count(*), min(a.price) FROM items a INDEXED BY "items_price" CROSS JOIN meta b ...
```

This interface uses its own fitted models stored under [`results/sql_selector/open/`](results/sql_selector/open/).

## Verify the measurements

Run the unit test suite (115 tests; 4 optional aggregate tests require SQLGlot) and the offline benchmark audit:

```bash
python3 -B -m unittest discover -s tests
python3 -B -c "from sql_rewrite.final_selector import audit_final; print(audit_final('results/sql_selector/final')['verified'])"
```

The audit command should print `True`. Using the compact 2.4 MB trace bundle in [`results/sql_selector/final/`](results/sql_selector/final/) (without rerunning SQLite), it checks phase ordering, prior+train digest exclusions, global uniqueness of all 100,000 queries, exact policy refitting, decision digests, timing totals, and paired bootstrap confidence intervals.

To run all 115 tests including the 4 SQLGlot aggregate tests with [uv](https://docs.astral.sh/uv/):

```bash
uv run --with sqlglot==26.33.0 python -B -m unittest discover -s tests
```

## Rerun on Kaggle CPU

Configure the Kaggle CLI and set `KAGGLE_OWNER` to your username. Wait for each stage to finish before starting the next. The first stage downloads the public SEqlite archives; the second runs offline with those outputs mounted.

```bash
export KAGGLE_OWNER=your_username
python3 -m sql_rewrite.arrival_package data
kaggle kernels push -p kaggle/out/sql-arrival-data
kaggle kernels status "$KAGGLE_OWNER/sql-arrival-data"
```

```bash
python3 -m sql_rewrite.final_selector_package
kaggle kernels push -p kaggle/out/sql-final-selector
kaggle kernels status "$KAGGLE_OWNER/sql-final-selector"
```

Download the fresh outputs into a separate directory so original traces stay intact:

```bash
kaggle kernels output "$KAGGLE_OWNER/sql-final-selector" -p runs/final
```

The [source manifest](results/sql_selector/arrival/data/sources.json) pins input hashes. Different hardware or SQLite versions can change timings and fitted parameters.

## Repository structure

```text
SQL_Optimizer/
├── sql_rewrite/                  # Optimizer, plan selectors, evaluator, Kaggle packagers, demo
│   ├── demo.py                   # Minimal in-memory P vs. A selector demo
│   ├── final_selector.py         # Frozen 100k-query benchmark & offline audit_final()
│   ├── final_cost.py             # Supplementary full wall-time audit
│   ├── optimizer.py              # Read-only Optimizer (suggest / verified) API
│   ├── sibling.py                # Benchmark SQL query, Snapshot builder, tune()
│   ├── sibling_lite.py           # O(1) LiteStats estimator & 3D lookup table
│   └── README.md                 # Separate LFM3-1.7B SQL rewrite benchmark
├── tests/                        # 23 unittest modules (115 tests; 4 need SQLGlot)
└── results/
    ├── sql_selector/
    │   ├── final/                # Primary benchmark report, PROTOCOL.md & 2.4 MB trace bundle
    │   │   └── costs/            # Supplementary all-cost wall-time audit (sql-final-cost)
    │   ├── arrival/data/         # Pinned SEqlite source manifest (sources.json)
    │   ├── nested/demo.html      # Standalone report: nested subqueries
    │   ├── gate/demo.html        # Standalone report: two-stage rewrite routing
    │   ├── layout/demo.html      # Standalone report: materialization & indexes
    │   └── open/projection.html  # Standalone report: projection speedup breakdown
    └── sql_rewrite_cpu/          # Baseline LFM3-1.7B rewrite benchmark report
```

## Other experiments

- **[LFM3-1.7B rewrite evaluator](sql_rewrite/README.md):** Tests LLM-generated SQLite rewrites against edge-case fixtures (duplicates, NULLs, leap days, ordering constraints). Separate from the join-order selector results.
- **Standalone HTML reports** (open locally after cloning): [Nested subqueries](results/sql_selector/nested/demo.html) · [Two-stage routing](results/sql_selector/gate/demo.html) · [Materialization and indexes](results/sql_selector/layout/demo.html) · [Projection breakdown](results/sql_selector/open/projection.html).

Earlier experiments in `sql_rewrite/` may require their own datasets, optional ML dependencies, and Kaggle outputs.

## Data attribution

Numeric post projections (`Id`, `ParentId`, `Score`, `PostTypeId`) were derived from the [April 2024 SEqlite archives](https://seqlite.puny.engineering/2024-04-01/), remixed by Jason Punyon from Stack Exchange contributor data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Raw database snapshots are excluded from this repository.
