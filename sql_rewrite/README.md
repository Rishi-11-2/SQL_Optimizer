# Evaluating SQL rewrites with LFM3

[Back to the optimizer](../README.md)

This benchmark asks stock LFM3-1.7B for one SQLite rewrite or `KEEP` per query. It uses Liquid AI’s Q4_K_M GGUF weights with llama.cpp on CPU. The six cases cover a date filter, repeated aggregates, an anti-join, duplicate membership, a ranked limit, and an already indexed lookup. All tables and queries are synthetic.

## Evaluator

1. Run the original and candidate against an empty database, a hand-built edge fixture, two seeded random databases, and the performance database. The edge fixture includes NULLs, duplicate values, unmatched customers, and leap-day and month boundaries. Compare column names and typed values. Unordered cases compare row multiplicities. Ordered cases require an explicit outer `ORDER BY` and compare the observed sequences.
2. Stop on the first mismatch or execution error and record the fixture and a counterexample when available. Connections are query-only. The evaluator accepts single SELECT/WITH queries over the two tables with a restricted set of SQLite functions, a result-size cap, and an execution deadline.
3. Time passing candidates on the warm-cache in-memory database with 1,800 customers and 60,000 orders. Include fetching every row. Use ten alternating original/candidate pairs with calibrated repetitions. An accepted speedup requires at least 1.10× by median runtime and a win in at least eight pairs. This is an operational noise threshold, not a statistical confidence interval.
4. Record model inference time separately. For accepted rewrites, report how many executions would amortize inference alone. Model setup and evaluation time are excluded from that estimate.

The evaluator runs before model initialization. It checks known bad rewrites and a hand-written equivalent date-range rewrite. The latter is a positive control and is reported separately from the model’s six cases.

Passing these finite fixtures is empirical evidence of equivalence for the declared schema and data contract. A different engine, SQLite version, cache state, data distribution, or storage medium can change runtime or results. This small, visible workload is for validating the prototype, not for estimating performance on unseen production queries.

## Run

The original Kaggle package is private and CPU-only. Set `KAGGLE_OWNER` to your own username before packaging. It needs internet access to download the model and pinned llama.cpp release. The kernel records the resolved model revision and SQLite version in `sql_rewrite_report.json`.

```sh
python3 -m sql_rewrite.package
kaggle kernels push -p kaggle/out/lfm3-sql-rewrite-cpu
kaggle kernels status $KAGGLE_OWNER/lfm3-sql-rewrite-cpu
kaggle kernels output $KAGGLE_OWNER/lfm3-sql-rewrite-cpu -p results/sql_rewrite_cpu
```

For an evaluator-only check, run `python3 -m sql_rewrite.run --evaluator-only --output /tmp/sql-check` on a CPU host. It uses the Python standard library. The model run also needs huggingface_hub and either the official llama.cpp Linux binary or the CMake/C++ toolchain.

To try another query over the sample tables, append a `Case(name, sql, ordered)` in `workload.py` and rebuild the package. Set `ordered=True` for a query whose result sequence matters and include a deterministic tie-breaker for any ranked limit. For another schema, update the fixture generator, the schema and data contract supplied to LFM3, and the evaluator’s table/function allowlist together.

## Read the report

Each case includes the original query and plan, the model outcome, generation time, and token usage when provided by the server. Evaluated candidates also include their SQL. Passing candidates include both plans and all paired timings. `accepted` means the candidate passed the fixtures and speed threshold. `no_reliable_gain` means it passed the fixtures but missed the threshold. `kept` means the model declined to change the query or returned it unchanged. Rejections and generation failures remain in the denominator. The report is checkpointed after the controls and after each model case.

## First Kaggle CPU baseline

Version 1 used four inference threads and one proposal per case. Two rewrites passed equivalence checks and neither met the speed threshold. The hand-written date control improved from 8.61 ms to 0.34 ms (25.04×). All runtimes below are warm-cache medians on that worker. [Raw measurements and SQL](../results/sql_rewrite_cpu/v1/sql_rewrite_report.json)

| Query | Model outcome | Measurement or counterexample |
| --- | --- | --- |
| Date filter | Rejected | SQLite syntax error |
| Repeated aggregates | Rejected | Expected a count of 2, got 18 |
| Missing paid orders | Rejected | Returned an extra column |
| Duplicate membership | Passed fixtures | 42.93 ms original, 63.71 ms candidate |
| Top customers | Generation truncated | No complete candidate to evaluate |
| Indexed lookup | Passed fixtures | 0.0058 ms original, 0.0059 ms candidate |
