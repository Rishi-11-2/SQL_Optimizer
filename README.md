# SQLite Query Optimizer

A Python toolkit for choosing SQLite query plans, checking result equality and measuring whether faster execution pays for the cost of planning.

**The best tuned rule cut serving time by 48.02%** on 100,000 generated queries against ten held-out Stack Exchange databases. A 674-byte decision tree saved slightly more SQL execution time, but the extra work to choose a plan erased that advantage.

[Try the demo](#quick-start) · [Full results](results/sql_selector/final/README.md) · [Experiment protocol](results/sql_selector/final/PROTOCOL.md) · [Cost audit](results/sql_selector/final/costs/README.md)

## Quick start

Python 3.11+ with SQLite is enough for the demo, the benchmark audit and the core tests. Run from the repository root.

```bash
git clone https://github.com/Rishi-11-2/SQL_Optimizer.git
cd SQL_Optimizer
python3 -m sql_rewrite.demo
```

```text
Narrow question range  rule=P  tree=P  count=86
Narrow answer range    rule=A  tree=A  count=86
```

The [demo](sql_rewrite/demo.py) builds an in-memory database, loads the fitted selectors and checks each plan against native SQLite. When few questions qualify, it starts with questions (`P`). When few answers qualify, it starts with answers (`A`). The example illustrates the choice without making a timing claim.

## What the optimizer does

The [benchmark query](sql_rewrite/sibling.py) counts ordered pairs of distinct answers to the same question. Seven parameters set ID ranges and score thresholds. SQLite can start from either side of the join.

1. Build small [statistics tables](sql_rewrite/sibling_lite.py) for the snapshot.
2. Estimate work for each join order from the ranges and score distributions.
3. Choose a plan using a calibrated rule, a lookup table or a [cost-sensitive decision tree](sql_rewrite/final_selector.py). The tree gives expensive mistakes more weight.
4. Run the chosen SQL with bound parameters. During evaluation, compare each count with SQLite's native plan and abort on any mismatch.

## Benchmark results

Kaggle CPU, SQLite 3.45.1, warm in-memory databases. The selectors trained on 4,096 examples from eight sites. Two pilot sites were excluded. Each of ten held-out sites contributed 10,000 test cases. Seven strategies ran in two counterbalanced passes. **All 1.4 million executions agreed on the counts.**

| Strategy | Serving time | Including training and tuning |
| --- | ---: | ---: |
| Native SQLite | 43.255 s | 43.255 s |
| Simple ratio rule | 22.679 s | **27.672 s** |
| Tuned cost rule | **22.484 s** | 27.978 s |
| Lookup table | 22.769 s | 28.048 s |
| Decision tree | 22.526 s | 31.277 s |

Serving includes snapshot construction, statistics, inference and SQL execution. The last column also charges for collecting labels and fitting each policy once. Times are for the full 100,000-query workload, averaged over the two passes.

The tree saved 31.9 ms of SQL execution versus the tuned cost rule and spent 74.0 ms more on inference. Including offline work, it took **13.03% longer** than the simple ratio rule. Even a free selector that always picked the faster measured plan could save only 2.95% of the tuned cost rule's online loop. The experiment missed its 10% improvement target.

**Scope.** The data are real. The queries are unique parameter combinations from one join template. The test sites were held out from this selector and appeared in earlier, unrelated experiments. These numbers do not predict performance on arbitrary SQL, disk-bound workloads or concurrent writes.

## Verify the measurements

```bash
python3 -B -m unittest discover -s tests
python3 -B -c "from sql_rewrite.final_selector import audit_final; print(audit_final('results/sql_selector/final')['verified'])"
```

The audit should print `True`. It checks the saved query sets, refits policies, verifies decision digests and recomputes timing totals and confidence intervals. It uses the [compact traces](results/sql_selector/final/) without rerunning SQL. Four optional aggregate tests require SQLGlot. To run all tests with [uv](https://docs.astral.sh/uv/), use `uv run --with sqlglot==26.33.0 python -B -m unittest discover -s tests`.

## Rerun on Kaggle CPU

Configure the Kaggle CLI and set `KAGGLE_OWNER` to your username. Run each stage only after the previous kernel finishes successfully. The first stage downloads public data. The second runs offline with those outputs mounted.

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

After completion, download the fresh run with `kaggle kernels output "$KAGGLE_OWNER/sql-final-selector" -p runs/final`. Keep the original traces intact. The [source manifest](results/sql_selector/arrival/data/sources.json) pins input hashes. Hardware and SQLite versions can change timings and fitted parameters.

## Other experiments

- [Python optimizer interface](sql_rewrite/optimizer.py) offers `suggest()` and `verified()` for supported indexed joins, aggregates and ordered limits on trusted snapshots. Unsupported inputs pass through unchanged. This separate interface uses its own fitted models.
- [Rewrite evaluator](sql_rewrite/README.md) tests generated SQL against fixtures with duplicates, NULLs and ordering constraints. The original LFM3 benchmark is separate from the join-order results.
- [Nested queries](results/sql_selector/nested/demo.html), [two-stage routing](results/sql_selector/gate/demo.html) and [materialization and indexes](results/sql_selector/layout/demo.html) have standalone HTML reports. Open them locally after cloning.

The repository includes the SQL research code and selected artifacts. Earlier experiments can require their own datasets, optional ML libraries and Kaggle outputs.

## Data attribution

Numeric post fields were derived from the [April 2024 SEqlite archives](https://seqlite.puny.engineering/2024-04-01/), remixed by Jason Punyon from Stack Exchange contributor data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Raw database snapshots are excluded.
