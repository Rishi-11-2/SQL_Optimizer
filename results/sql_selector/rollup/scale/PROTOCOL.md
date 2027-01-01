# Pre-Registered Protocol: SQLite Grouped Rollup 100k-Request Scale Confirmation

Status: **FROZEN BEFORE KAGGLE PUSH** (its SHA-256 is embedded into `kaggle/out/sql-rollup-scale/main.py` and recorded in `rollup_scale.json`).

## Objective

Independent replication and scale confirmation of `sql_rewrite/rollup_pilot.py` on Kaggle CPU (not an ML test; zero training, zero test tuning).

## Primary Hypothesis & Pass Criterion

- **Primary comparison:** `grouped` (`grp_ks(kind, score, cnt) WITHOUT ROWID`) vs `covering` (`CREATE INDEX cov_kind_score ON posts(kind, score)`).
- **Primary metric:** End-to-end total elapsed time per site summed across all 10 `TEST` sites, mean of two balanced reversed passes:
  `total_ns = base_build_ns + setup_build_ns + loop_wall_ns`
  covering table creation and bulk insert, commit, derived index/table build, commit, close/reopen read-only, SQL preparation, lookups, fetch/materialization, and full loop control.
- **Pass threshold:** `1.0 - sum(grouped.total_ns) / sum(covering.total_ns) >= 0.10` (**at least 10% lower total time for `grouped`**).
- **Secondary reporting (no threshold tuning):**
  - Paired site-level bootstrap 95% percentile CI (`BOOTSTRAP_SEED=970700`, `10,000` resamples over the 10 sites).
  - Per-site `total_ns`, `post_base_total_ns`, `loop_wall_ns`, `query_ns`, extra DB pages/bytes, distinct `(kind, score)` cardinality `n_groups`, and pass-0/pass-1 consistency.
  - Strong alternative: `prefix` (`pfx_ks(kind, score, pref_cnt, pref_sum) WITHOUT ROWID`) vs `covering` and `grouped` vs `prefix`.
  - **Separate memoization sensitivity:** identical exact Python `dict` memoization over bound tuple `(shape, lo, hi, kind)` applied to BOTH `covering` (`covering_memo`) and `grouped` (`grouped_memo`), fully priced (dict initialization in `setup_build_ns`, lookup/insert/hit-miss counting in `loop_wall_ns` and `query_ns`, shallow Python memory estimate reported). Compare `grouped_memo` vs `covering_memo`, `covering_memo` vs `covering`, `grouped_memo` vs `grouped`, and unmemoized `grouped`/`prefix` vs `covering_memo`.
- **Correctness rule:** Any single mismatch or non-`int` output against independent exact integer oracles (`fetch_pilot.TruthIndex`, cross-checked against `rollup_scale.CounterOracle`) is **fatal**. Any memo hit/miss count mismatch (`misses != n_distinct` or `hits != n_repeats`) is **fatal**.

## Data & Prior-Use Disclosure

- **Input:** Private Kaggle kernel output `rishichowdhury11/sql-arrival-data` (SHA-256 verified numeric projections `(id, parent, score, kind)` only; Stack Exchange contributors under CC BY-SA 4.0 via SEqlite `2024-04-01`).
- **Sites (10 `TEST` sites only; `PILOT` and `TRAIN` not embedded or accessed):**
  `boardgames`, `chess`, `gardening`, `linguistics`, `earthscience`, `emacs`, `aviation`, `pets`, `outdoors`, `fitness`.
- **Disclosure:** These 10 `TEST` sites were **disjoint from `fetch_pilot` and `rollup_pilot`** (completely unused by rollup thus far), and **were previously used in an earlier unrelated ordered-join arrival experiment** (`rishichowdhury11/sql-arrival-test` v1).

## Workload Specification (No Range Inflation)

- **Generator:** Reuses `sql_rewrite.fetch_pilot.generate_queries(per_regime, seed)` unchanged, sampling strictly from the pilot score distributions (`selective_tail`, `broad_mass`, `mid_transition`, `mixed_drift`).
- **Mix:** `N_CYCLES = 25` independent seeded chronological cycles per site, `CYCLE_PER_REGIME = 100` distinct draws per regime per cycle (`400` requests/cycle; `10,000` requests/site; `2,500` requests/regime/site; **`100,000` total requests across 10 sites**).
- **Explicit repeat accounting:** Because `fetch_pilot._sample_regime` has finite integer support and is repeated across 25 cycles (deduplicated within each cycle only), cross-cycle repeats occur naturally. The 100,000 requests are **not** called unique; exact distinct bound request counts `n_distinct`, repeat counts `n_repeats = n_requests - n_distinct`, repeat fractions, multiplicities, per-regime breakdowns, and 5-cycle block breakdowns are reported explicitly.
- **Seeds (disjoint from `fetch_pilot` `910100`/`920200` and `rollup_pilot` `930300`/`940400`):**
  - Queries: `cycle_seed = 950500 + site_idx * 1000 + cycle_idx` (`site_idx` in `0..9`, `cycle_idx` in `0..24`).
  - Pass order: `order_seed = 960600 + site_idx`; pass 0 shuffles all 5 arms, pass 1 executes the exact reverse order.
  - Bootstrap: `BOOTSTRAP_SEED = 970700`, `10,000` resamples.

## Execution & Isolation Controls

- Private, no-internet, CPU-only Kaggle script (`rishichowdhury11/sql-rollup-scale`).
- One fresh isolated file-backed SQLite snapshot per `(site, pass, arm)` (100 total snapshots).
- `page_size=4096`, `cache_size=-64` KiB (16 pages), `mmap_size=0`, `temp_store=MEMORY`, `synchronous=NORMAL`, `query_only=ON` for reads (`cached_statements=64`), synthetic 256-byte `body` padding matching `fetch_pilot.py` and `rollup_pilot.py`.
- Symmetric signed 64-bit score bounds and per-kind/global `sum(|score|) <= INT64_MAX` overflow rejection enforced via `rollup_pilot.validate_rows` and `validate_query`.
- `EXPLAIN QUERY PLAN` verified post-loop on every snapshot; compact summaries only (no giant per-query dumps).
- Exact integer equality oracle verification executes strictly **after** `loop_wall_ns` completes so verification overhead never enters arm timers.

## Known Limitations (Predeclared)

- Immutable snapshots only (no `INSERT`/`UPDATE`/`DELETE` maintenance or concurrent writers).
- Narrow query family: exact integer `count(*)` and `coalesce(sum(score), 0)` filtered by `kind=?` and `score>=?` or `score BETWEEN ? AND ?`.
- OS page cache cannot be dropped without root on Kaggle CPU workers; `temp_store=MEMORY` keeps temp B-trees in RAM (timed); shared CPU noise can affect individual snapshots.
- Synthetic 256-byte `body` padding; real `Posts.Body` HTML sizes and distributions are not measured.
- Repeated chronological cycle workload is synthetic over real `(id, parent, score, kind)` projections; production query logs are not available.
- Shallow `sys.getsizeof` memo byte estimate omits allocator fragmentation and interned small-object sharing.
