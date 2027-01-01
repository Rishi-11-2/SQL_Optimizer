# Supplementary SQL All-Cost Wall-Time Audit (`sql-final-cost`)

**The second timing run confirmed the all-in result.** Re-timing the exact frozen 100,000 unique `TEST` queries and prefit decision parameters from [../README.md](../README.md) on separate fresh SQLite snapshots (including `.posts` read/parse, compilation, SQLite close/teardown, and previously excluded offline steps) leaves `cost_tree` **12.64%–12.81% slower** than `cheap_ratio` all-in (`0/10` site wins across every all-in boundary) and **11.03%–11.17% slower** than `strong_rule` (`0/10` site wins).

This is a **supplementary audit only** (`kind: "supplementary_all_cost_audit"`). It performs **zero refitting, tuning, or decision changes** and does **not** replace the primary experiment (`rishichowdhury11/sql-final-selector` v1) or its verdict.

## Run, Integrity & Exactness

- **Job:** Private offline Kaggle CPU script [`rishichowdhury11/sql-final-cost`](https://www.kaggle.com/code/rishichowdhury11/sql-final-cost) v1 (`enable_gpu: false`, `enable_internet: false`, SQLite `3.45.1` matching primary `3.45.1`), packaged from [final_cost_package.py](../../../../sql_rewrite/final_cost_package.py) and [final_cost.py](../../../../sql_rewrite/final_cost.py).
- **Inputs:** `rishichowdhury11/sql-arrival-data` and `rishichowdhury11/sql-final-selector` (`KernelWorkerStatus.COMPLETE`, `COST_AUDIT_DONE` at `280.23 s`, notebook finish `287.24 s`).
- **Artifacts downloaded:** [cost_summary.json](cost_summary.json) (94,523 bytes) and [sql-final-cost.log](sql-final-cost.log) (3,500 bytes). The identical snapshot is stored once in the parent directory.
- **Attribution & prior-use disclosure:** Numeric `Posts` projections (`Id, ParentId, Score, PostTypeId`) come from public [SEqlite 2024-04-01 archives](https://seqlite.puny.engineering/2024-04-01/), remixed by Jason Punyon from Stack Exchange contributor data under **CC BY-SA 4.0**. The 10 `TEST` sites (`boardgames`, `chess`, `gardening`, `linguistics`, `earthscience`, `emacs`, `aviation`, `pets`, `outdoors`, `fitness`; 359,972 posts) were never seen by `sibling`, `sibling_lite`, or `final_selector`, but were reused by unrelated prior SQL studies (e.g., `sql-arrival-test`).
- **Offline verification (all passed):**
  - All 5 primary artifact SHA-256 checksums in [cost_summary.json](cost_summary.json) match `results/sql_selector/final/` ([summary.json](../summary.json), [train_records.json](../train_records.json), [test_queries.json.gz](../test_queries.json.gz), [excluded_queries.json.gz](../excluded_queries.json.gz), [choices.json.gz](../choices.json.gz)).
  - `params_sha` (`20231419...`), all 4 `per_policy_param_sha` values, and all 10 `TEST` site `seed`, `n` (`10,000`), and `result_digest` values match [summary.json](../summary.json).
  - Pass-0/pass-1 arm orders are circularly balanced (each arm occupies every position `0..4` exactly twice across 10 sites) and pass 1 exactly reverses pass 0; every per-pass component sum equals `total_wall_ns`.
  - All offline supplementary sums, averages, `stage0` identities (`reads = 10` = 8 `TRAIN` + 2 `PILOT`, `12,096` prior unique tuples), accounting totals, and both bootstrap CI tables (seeds `20261222` and `20261223`, `10,000` resamples) reproduced bit-for-bit using [final_cost.py](../../../../sql_rewrite/final_cost.py).
  - All 10 `COST_TEST` lines and 5 policy summary lines in [sql-final-cost.log](sql-final-cost.log) match [cost_summary.json](cost_summary.json).
- **Exactness (checked strictly outside all timers):**
  - **800,000 / 800,000** equivalence checks vs `native` (4 tuned arms × 100,000 queries × 2 passes; plus **200,000** `native` executions = **1,000,000** total timed SQL executions), zero mismatches.
  - **400,000 / 400,000** choice-equality checks vs saved [choices.json.gz](../choices.json.gz) (4 tuned arms × 100,000 queries), zero mismatches.

## What Is Included vs the Primary Run

| Boundary / Item | Primary ([summary.json](../summary.json)) | This Audit ([cost_summary.json](cost_summary.json)) |
|---|---|---|
| Arms timed | `P`, `A`, `native`, `cheap_ratio`, `strong_rule`, `prev_table`, `cost_tree` | `cost_tree`, `strong_rule`, `cheap_ratio`, `prev_table`, `native` (`P` and `A` **not** re-timed) |
| `TEST` snapshot isolation | Shared single `Snapshot` per site; 7 arms interleaved per query | Separate fresh `Snapshot` per `(site, pass, arm)`; 2 reversed balanced passes |
| `TEST` `.posts` read + `json.loads` | Excluded | Included (`load_ns`: `235.98–246.21 ms`) |
| `TEST` DB build + `LiteStats` setup | Included (`818.58 ms` + `101.87 ms`) | Re-timed fresh (`659.21–678.67 ms` + `80.30–81.71 ms`) |
| Policy compile (`_compile_policy`) | Excluded | Included (`compile_ns`: `4.70–7.11 ms`; `0` for `native`) |
| Query loop (`choose` + SQL + fetch) | Included (`infer_ns + sql_ns`) | Re-timed including result list materialization (`loop_wall_ns`) |
| `TEST` SQLite `close` + teardown | Excluded | Included (`close_ns`: `37.20–39.08 ms`) |
| `TEST` `.posts` SHA-256 (`sha_ns`) | Excluded | Timed outside serving (`18.77–19.45 ms`); added **only** in `strict` and `strict_plus_stage0` |
| `orig_offline_fixed_ns` (`TRAIN` DB build, stats, features, label SQL, `fit_ns`) | Timed in primary (`4.993–8.751 s` tuned, `0` `native`) | Reused unchanged from primary (not re-timed) |
| `all_in_core` offline additions | Excluded | Adds `TRAIN` `.posts` load, `TRAIN` close, fixed-label Python loop overhead, and deduplicated `fit_all_from_records` unpacking (`+306.57–307.52 ms` tuned) |
| `all_in_recomp` offline additions | Excluded | Same as `core`, except uses unaltered `fit_prep_unaltered_ns` (`+6.77 ms` on `cost_tree` only, double-charging `tree_features_from_base`) |
| `all_in_strict` additions | Excluded | Adds `TRAIN` panel gen (`21.93 ms`), `TRAIN` SHA (`11.40 ms`), post-fit diagnostics (`0.49–8.05 ms`), and `TEST` SHA (`18.77–19.45 ms`, incl. `native`) |
| `all_in_strict_plus_stage0` additions | Excluded | Adds Stage 0 exclusion-prep hygiene (`318.28 ms`, `10` reads = `8 TRAIN + 2 PILOT`) |
| Outside all script timers | Python/container startup, artifact write/upload | Python/container startup, artifact write/upload |

## Measured Serving Wall Time (100,000 Unique TEST Queries, Mean of 2 Passes)

| Policy | Load (ms) | DB Build (ms) | Stats (ms) | Compile (ms) | Loop (s) | Close (ms) | Wall Serving (s) | Primary Serving (s) | Diff vs Primary (ms) | `TEST` SHA (ms, strict only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cost_tree` | 236.30 | 663.93 | 80.42 | 7.11 | 21.484 | 39.08 | **22.511** | 22.526 | −15.08 | 19.45 |
| `strong_rule` | 239.36 | 659.21 | 81.71 | 4.97 | 21.580 | 37.20 | 22.602 | **22.484** | +118.44 | 18.78 |
| `cheap_ratio` | 240.77 | 663.23 | 81.37 | 4.70 | 21.663 | 37.75 | 22.691 | 22.679 | +11.73 | 19.01 |
| `prev_table` | 246.21 | 659.37 | 80.30 | 5.67 | 21.845 | 37.46 | 22.874 | 22.769 | +104.91 | 18.91 |
| `native` | 235.98 | 678.67 | 0.00 | 0.00 | 41.672 | 37.60 | 42.624 | 43.255 | −630.53 | 18.77 |

**Pass-level aggregate wall serving (s):**
- Pass 0: `cost_tree` `22.515`, `strong_rule` `22.666`, `cheap_ratio` `22.720`, `prev_table` `22.933`, `native` `42.645` (`load_ns` `269.8–295.8 ms`).
- Pass 1: `cost_tree` `22.507`, `strong_rule` `22.538`, `cheap_ratio` `22.661`, `prev_table` `22.814`, `native` `42.603` (`load_ns` `196.6–210.5 ms`).

**Why `native` dropped `630.53 ms` vs primary:** Between separate Kaggle CPU jobs, `native` `db_build_ns` was `139.91 ms` faster and `loop_wall_ns` was `764.19 ms` faster than the interleaved primary `loop_ns` (`41.672 s` vs `42.436 s`), outweighing added `load + close` (`+273.58 ms`). Tuned loop diffs vs primary were smaller (`cost_tree` `−121.46 ms`, `cheap_ratio` `−95.64 ms`, `strong_rule` `+16.44 ms`, `prev_table` `−3.66 ms`).

## Offline Supplementary Components (ms, Mean of 2 Passes)

Shared across all 4 tuned arms (`0` for `native`):
- `train_load_ns`: **270.97 ms** (pass 0 cold `412.32 ms`, pass 1 warm `129.62 ms`)
- `train_close_ns`: **21.88 ms** (p0 `22.21 ms`, p1 `21.54 ms`)
- `train_label_loop_overhead_ns`: **11.55 ms** (p0 `11.29 ms`, p1 `11.80 ms`)
- `train_panel_gen_ns` (`strict` only): **21.93 ms** (p0 `21.31 ms`, p1 `22.55 ms`)
- `train_sha_ns` (`strict` only): **11.40 ms** (p0 `11.39 ms`, p1 `11.41 ms`)
- `stage0` exclusion prep (`strict_plus_stage0` only): **318.28 ms** (`read_parse_ns` `212.47 ms`, `sha_ns` `12.94 ms`, `excl_sha_ns` `305.33 ms`, `10` reads, `12,096` prior unique tuples)

Per-policy offline additions (ms): `fit_prep_dedup_ns` / `fit_prep_unaltered_ns` / `post_fit_diag_ns`:
- `cost_tree`: `2.39` / `9.16` / `0.81`
- `strong_rule`: `2.27` / `2.27` / `0.49`
- `cheap_ratio`: `3.13` / `3.13` / `0.96`
- `prev_table`: `2.18` / `2.18` / `8.05`

## Layered All-In Totals (s)

| Policy | Primary Offline | Supp Core (ms) | Supp Strict (ms) | Primary All-in | `all_in_core` | `all_in_recomp` | `all_in_strict` | `all_in_strict_plus_stage0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_ratio` | 4.993 | 307.52 | 341.81 | **27.672** | **27.991** | **27.991** | **28.044** | **28.362** |
| `strong_rule` | 5.494 | 306.66 | 340.48 | 27.978 | 28.403 | 28.403 | 28.455 | 28.774 |
| `prev_table` | 5.280 | 306.57 | 347.95 | 28.048 | 28.460 | 28.460 | 28.520 | 28.838 |
| `cost_tree` | 8.751 | 306.78 | 347.69 | 31.277 | 31.569 | 31.575 | 31.629 | 31.947 |
| `native` | 0.000 | 0.00 | 0.00 | 43.255 | 42.624 | 42.624 | 42.643 | 42.643 |

`cheap_ratio` remains the cheapest tuned rule (`best_tuned_rule`) under every all-in boundary (`27.991 s` vs `28.403 s` for `strong_rule` in `all_in_core`). All four calibrated selectors still beat `native` substantially:
- `cheap_ratio` vs `native`: **+46.77%** serving, **+34.33%** `all_in_core`, **+34.23%** `all_in_strict`, **+33.49%** `strict_plus_stage0`
- `strong_rule` vs `native`: **+46.97%** serving, **+33.36%** `all_in_core`, **+33.27%** `all_in_strict`, **+32.52%** `strict_plus_stage0`
- `prev_table` vs `native`: **+46.34%** serving, **+33.23%** `all_in_core`, **+33.12%** `all_in_strict`, **+32.37%** `strict_plus_stage0`
- `cost_tree` vs `native`: **+47.19%** serving, **+25.94%** `all_in_core`, **+25.83%** `all_in_strict`, **+25.08%** `strict_plus_stage0`

## Paired Bootstrap Comparisons for `cost_tree` (10,000 Site Resamples, Positive = `cost_tree` Faster)

Primary seed `20261222`:

| Boundary | Reference | Saving | 95% CI | LOSO Range | Wins (all-in / srv) | Pass 0 / Pass 1 |
|---|---|---:|---:|---:|---:|---:|
| `serving_wall` | `cheap_ratio` | +0.79% | [+0.10%, +1.74%] | [+0.60%, +1.18%] | 7/10 / 7/10 | +0.90% / +0.68% |
| `serving_wall` | `strong_rule` | +0.40% | [−0.39%, +1.10%] | [+0.24%, +0.71%] | 7/10 / 7/10 | +0.67% / +0.14% |
| `serving_wall` | `prev_table` | +1.59% | [+0.76%, +2.70%] | [+1.28%, +1.79%] | 8/10 / 8/10 | +1.82% / +1.35% |
| `serving_wall` | `native` | +47.19% | [+41.50%, +53.69%] | [+43.63%, +48.00%] | 10/10 / 10/10 | +47.20% / +47.17% |
| `all_in_core` | `cheap_ratio` | **−12.78%** | [−16.95%, −9.67%] | [−16.15%, −13.20%] | 0/10 / 7/10 | −12.68% / −12.89% |
| `all_in_core` | `strong_rule` | **−11.15%** | [−14.81%, −8.24%] | [−14.22%, −11.48%] | 0/10 / 7/10 | −10.91% / −11.38% |
| `all_in_core` | `prev_table` | −10.92% | [−14.85%, −7.91%] | [−14.13%, −11.30%] | 0/10 / 8/10 | −10.70% / −11.14% |
| `all_in_core` | `native` | +25.94% | [+9.89%, +35.67%] | [+18.00%, +26.19%] | 9/10 / 10/10 | +25.96% / +25.91% |
| `all_in_recomp` | `cheap_ratio` | −12.81% | [−16.99%, −9.68%] | [−16.18%, −13.22%] | 0/10 / 7/10 | −12.70% / −12.91% |
| `all_in_recomp` | `strong_rule` | −11.17% | [−14.84%, −8.26%] | [−14.25%, −11.51%] | 0/10 / 7/10 | −10.93% / −11.41% |
| `all_in_recomp` | `prev_table` | −10.95% | [−14.89%, −7.92%] | [−14.16%, −11.32%] | 0/10 / 8/10 | −10.73% / −11.17% |
| `all_in_recomp` | `native` | +25.92% | [+9.87%, +35.66%] | [+17.98%, +26.17%] | 9/10 / 10/10 | +25.95% / +25.89% |
| `all_in_strict` | `cheap_ratio` | −12.78% | [−16.94%, −9.67%] | [−16.15%, −13.20%] | 0/10 / 7/10 | — |
| `all_in_strict` | `strong_rule` | −11.15% | [−14.81%, −8.24%] | [−14.22%, −11.49%] | 0/10 / 7/10 | — |
| `all_in_strict` | `prev_table` | −10.90% | [−14.81%, −7.89%] | [−14.10%, −11.27%] | 0/10 / 8/10 | — |
| `all_in_strict` | `native` | +25.83% | [+9.74%, +35.58%] | [+17.87%, +26.07%] | 9/10 / 10/10 | — |
| `all_in_strict_plus_stage0` | `cheap_ratio` | −12.64% | [−16.70%, −9.59%] | [−15.92%, −13.04%] | 0/10 / 7/10 | — |
| `all_in_strict_plus_stage0` | `strong_rule` | −11.03% | [−14.60%, −8.18%] | [−14.02%, −11.36%] | 0/10 / 7/10 | — |
| `all_in_strict_plus_stage0` | `prev_table` | −10.78% | [−14.60%, −7.83%] | [−13.90%, −11.14%] | 0/10 / 8/10 | — |
| `all_in_strict_plus_stage0` | `native` | +25.08% | [+8.62%, +35.01%] | [+16.97%, +25.31%] | 8/10 / 10/10 | — |

Independent audit seed `20261223` matched closely across every boundary (e.g., `serving_wall` vs `strong_rule` `[−0.38%, +1.09%]`, vs `cheap_ratio` `[+0.11%, +1.72%]`; `all_in_core` vs `cheap_ratio` `[−16.88%, −9.79%]`, vs `strong_rule` `[−14.82%, −8.28%]`, vs `native` `[+9.99%, +35.76%]`).

**Per-site losses vs `native` (with offline amortized evenly across 10 sites, matching `paired_bootstrap`):**
- `all_in_core` and `all_in_strict`: `cost_tree` lost on `earthscience` (`+721.73 ms` / `+725.81 ms`).
- `all_in_strict_plus_stage0`: `cost_tree` lost on `earthscience` (`+757.64 ms`) and `pets` (`+6.19 ms`).

**Serving-only nuance (`cost_tree` vs `strong_rule`):** In the primary run, `strong_rule` beat `cost_tree` serving-only by `0.19%` (`22.484 s` vs `22.526 s`, `0/10` wins). In this fresh-snapshot audit, `cost_tree` had a slightly lower mean (`22.511 s` vs `22.602 s`, **+0.40%**), winning `7/10` site means (`6/10` pass 0, `5/10` pass 1; lost on `boardgames` `+51.95 ms`, `earthscience` `+9.79 ms`, `pets` `+6.79 ms`), **but** the 95% CI `[−0.39%, +1.10%]` straddles zero and the pass-1 edge shrinks to `+0.14%`. That flip is indistinguishable from shared-CPU variance between runs, and under every all-in boundary `cost_tree` loses decisively (`0/10` site wins).

## Per-Site Serving Wall Time (ms, 10,000 Unique Queries/Site)

| Site | `cost_tree` mean (p0 / p1) | `strong_rule` mean (p0 / p1) | `cheap_ratio` | `prev_table` | `native` |
|---|---:|---:|---:|---:|---:|
| `boardgames` | 2,516.95 (2,523.90 / 2,510.00) | 2,465.01 (2,470.98 / 2,459.04) | 2,519.35 | 2,514.59 | 4,276.64 |
| `chess` | 2,072.37 (2,073.93 / 2,070.80) | 2,113.88 (2,131.34 / 2,096.42) | 2,107.56 | 2,127.83 | 3,683.04 |
| `gardening` | 2,234.25 (2,232.36 / 2,236.14) | 2,249.99 (2,216.22 / 2,283.75) | 2,292.15 | 2,314.21 | 4,366.67 |
| `linguistics` | 1,459.95 (1,460.72 / 1,459.17) | 1,489.40 (1,509.79 / 1,469.00) | 1,483.15 | 1,549.80 | 2,643.88 |
| `earthscience` | 922.18 (914.14 / 930.21) | 912.39 (914.48 / 910.29) | 917.30 | 923.68 | 1,106.20 |
| `emacs` | 2,587.68 (2,610.71 / 2,564.66) | 2,612.55 (2,574.43 / 2,650.67) | 2,643.73 | 2,642.61 | 7,282.51 |
| `aviation` | 5,969.36 (5,977.83 / 5,960.89) | 5,989.60 (6,016.58 / 5,962.62) | 5,951.12 | 6,030.71 | 10,834.89 |
| `pets` | 1,133.22 (1,135.44 / 1,131.01) | 1,126.43 (1,125.17 / 1,127.69) | 1,167.15 | 1,145.44 | 2,068.67 |
| `outdoors` | 1,946.63 (1,947.12 / 1,946.15) | 1,974.08 (2,010.33 / 1,937.84) | 1,947.57 | 1,961.79 | 3,249.20 |
| `fitness` | 1,668.36 (1,638.38 / 1,698.33) | 1,669.06 (1,697.10 / 1,641.02) | 1,661.57 | 1,663.00 | 3,112.28 |

## Verification Commands Used

```bash
kaggle kernels status rishichowdhury11/sql-final-cost
kaggle kernels output rishichowdhury11/sql-final-cost -p results/sql_selector/final/costs
python3 -B -c "from sql_rewrite.final_cost import compute_cost_accounting, evaluate_cost_comparisons; ..."  # verified SHAs, timing sums, Stage 0, exactness counts, log lines, and both bootstrap seeds bit-for-bit
```
