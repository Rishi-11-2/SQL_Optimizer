# Final SQL Learned Join-Order Selector Experiment

**The tuned rules won.** On 100,000 globally unique queries across 10 held-out Stack Exchange databases, the learned cost-sensitive decision tree (`cost_tree`) did not beat equally optimized rules by the pre-declared 10% target ([PROTOCOL.md](PROTOCOL.md)).

- **All-in (including offline training and tuning):** `cost_tree` took **31.277 s**, versus **27.672 s** for `cheap_ratio` (**13.03% slower**, 95% paired site CI `[-17.53%, -9.50%]`, `0/10` site wins), **27.978 s** for `strong_rule` (**11.79% slower**, CI `[-15.48%, -8.81%]`, `0/10` site wins), and **28.048 s** for `prev_table` (**11.51% slower**, CI `[-15.54%, -8.26%]`, `0/10` site wins).
- **Serving only (excluding offline training and tuning):** `strong_rule` was fastest at **22.484 s**. `cost_tree` took **22.526 s** (**0.19% slower** than `strong_rule`, CI `[-0.33%, -0.09%]`, `0/10` site wins; **+0.67%** faster than `cheap_ratio`, `8/10` wins; **+1.07%** faster than `prev_table`, `10/10` wins).
- **Vs native SQLite and fixed plans:** All four calibrated selectors cut time sharply versus `native` (`43.255 s` total), `A` (`42.991 s`), and `P` (`37.752 s`). `cheap_ratio` was **36.03%** faster than `native` all-in; `strong_rule` was **48.02%** faster than `native` serving-only; `cost_tree` was **27.69%** faster all-in (`9/10` sites) and **47.92%** faster serving-only (`10/10` sites).
- **Why the 10% goal is unreachable here:** Even an omniscient zero-cost oracle picking the faster of `P` and `A` per query (`20.928 s` SQL) is only **2.95%** below `strong_rule`'s online loop (`21.564 s`) and **3.81%** below `cheap_ratio`'s loop (`21.759 s`).

The [separate wall-time audit](costs/README.md) confirmed the all-in ranking.

## Setup and hygiene

- **Run:** Private offline Kaggle CPU script `rishichowdhury11/sql-final-selector` v1 (`enable_gpu: false`, `enable_internet: false`, SQLite `3.45.1`, wall time `439.4 s`), packaged from [final_selector_package.py](../../../sql_rewrite/final_selector_package.py) using [final_selector.py](../../../sql_rewrite/final_selector.py) and input `rishichowdhury11/sql-arrival-data`.
- **Attribution:** Numeric `Posts` projections (`Id, ParentId, Score, PostTypeId`) come from public [SEqlite 2024-04-01 archives](https://seqlite.puny.engineering/2024-04-01/), remixed by Jason Punyon from Stack Exchange contributor data under **CC BY-SA 4.0**.
- **Splits & disclosure:** 8 `TRAIN` sites (`3dprinting`, `astronomy`, `devops`, `anime`, `bioinformatics`, `engineering`, `economics`, `chinese`), 2 `PILOT` sites excluded (`ham`, `cogsci`, read only in Stage 0 to verify prior panel digests and discard), and 10 held-out `TEST` sites (`boardgames`, `chess`, `gardening`, `linguistics`, `earthscience`, `emacs`, `aviation`, `pets`, `outdoors`, `fitness`; 359,972 posts; 223,798 answer-question pairs). These 10 `TEST` sites were never seen by `sibling`, `sibling_lite`, or this selector, **but were reused by unrelated prior SQL studies** (e.g., `sql-arrival-test`).
- **Strict order & uniqueness:** `read_log` confirms `prep` (`TRAIN`+`PILOT`), then `train` (`TRAIN` only, zero `TEST` files opened), then `test` (`TEST` only, zero fitting). All 20 prior `sibling`/`sibling_lite` panel SHA-256 digests matched and formed `12,096` excluded tuples; adding `4,096` new `TRAIN` queries yielded `16,192` excluded unique tuples. All `100,000` `TEST` queries (`10,000`/site, `57,482` nonempty, `0` rejects) are globally unique raw 7-tuples with zero cosmetic IDs and zero overlap with any excluded panel.
- **Exactness:** Two full counterbalanced reversed passes executed all 7 arms (`1,400,000` SQL calls). Every count matched `native` identically, every compiled policy matched its reference expression (`0` floating-point differences on `TRAIN` and `TEST`), and choices were deterministic across passes.

## Full results (100,000 unique TEST queries, mean of 2 passes)

Shared offline costs for all four tuned selectors: `TRAIN` DB build `523.3 ms`, `LiteStats` setup `62.2 ms`, base features `4.3 ms`, and identical 2-rep counterbalanced `P`/`A` label collection (`4,096` queries) `4,397.7 ms`. Shared `TEST` DB build: `818.6 ms` (plus `101.9 ms` `LiteStats` setup for tuned arms).

| Policy | Offline (s) | Fit (ms) | Infer (ms) | SQL (s) | Loop (s) | Serving (s) | All-in (s) | Model bytes | Src bytes | Params | Choices P / A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P` | 0.000 | 0.0 | 0.0 | 36.934 | 36.934 | 37.752 | 37.752 | 0 | 0 | 0 | fixed P |
| `A` | 0.000 | 0.0 | 0.0 | 42.172 | 42.172 | 42.991 | 42.991 | 0 | 0 | 0 | fixed A |
| `native` | 0.000 | 0.0 | 0.0 | 42.436 | 42.436 | 43.255 | 43.255 | 0 | 0 | 0 | native |
| `cheap_ratio` | 4.993 | 5.2 | 229.7 | 21.529 | 21.759 | 22.679 | **27.672** | 32 | 735 | 1 | 51,503 / 48,497 |
| `strong_rule` | 5.494 | 503.1 | 241.3 | 21.322 | **21.564** | **22.484** | 27.978 | 64 | 770 | 6 | 55,522 / 44,478 |
| `prev_table` | 5.280 | 292.1 | 314.3 | 21.534 | 21.848 | 22.769 | 28.048 | 513 | 1000 | 128 | 53,420 / 46,580 |
| `cost_tree` | 8.751 | 3751.9 | 315.3 | **21.290** | 21.606 | 22.526 | 31.277 | 674 | 1592 | 29 | 54,891 / 45,109 |

### Fitted models (TRAIN only)

- `cheap_ratio`: `threshold = 1.8357` (compiled division-free pure Python).
- `strong_rule`: `weights = [1.0, 8.0, 4.0, 2.0, 0.0]` (`w_ov = 0.0`), `threshold = 0.8039` (62 evals).
- `prev_table`: `sibling_lite` 3D `8x4x4` table with `min_count = 12` (93 level-3 cells, 35 level-2 cells, 128/128 populated).
- `cost_tree`: selected `weighted_gini`, depth `4`, `min_leaf = 24`, `8` leaves / `15` nodes, using 4 features (`log_p_over_a`, `na_est`, `qp`, `ov_frac_a`). The whole 24-config LOSO CV grid spanned only `552.66 ms` to `554.01 ms`. Compared to `strong_rule`, `cost_tree` saved `31.9 ms` of SQL (`21.290 s` vs `21.322 s`), spent `+74.0 ms` extra on inference (computing overlap that `strong_rule` skipped), and spent `+3,248.9 ms` extra on CV fitting.

### Paired comparisons for `cost_tree` (10,000 site bootstrap resamples, positive = `cost_tree` faster)

| Reference | All-in saving [95% CI] | LOSO range | Wins (all-in) | Serving saving [95% CI] | Wins (srv) | Pass 0 / Pass 1 srv |
|---|---:|---:|---:|---:|---:|---:|
| `cheap_ratio` | -13.03% [-17.53%, -9.50%] | [-16.80%, -13.48%] | 0/10 | +0.67% [+0.34%, +1.00%] | 8/10 | +0.72% / +0.62% |
| `strong_rule` | -11.79% [-15.48%, -8.81%] | [-14.96%, -12.18%] | 0/10 | -0.19% [-0.33%, -0.09%] | 0/10 | -0.18% / -0.20% |
| `prev_table` | -11.51% [-15.54%, -8.26%] | [-14.97%, -11.94%] | 0/10 | +1.07% [+0.83%, +1.24%] | 10/10 | +1.19% / +0.94% |
| `native` | +27.69% [+11.79%, +37.36%] | [+19.96%, +28.03%] | 9/10 | +47.92% [+42.02%, +54.40%] | 10/10 | +47.95% / +47.90% |
| `P` | +17.15% [+5.46%, +24.41%] | [+10.63%, +16.37%] | 7/10 | +40.33% [+36.02%, +45.29%] | 10/10 | +40.32% / +40.34% |
| `A` | +27.25% [+19.03%, +32.00%] | [+21.84%, +26.64%] | 9/10 | +47.60% [+45.26%, +50.20%] | 10/10 | +47.62% / +47.58% |

Independent second-seed bootstrap check (`20261223`) matched closely (`-13.03% [-17.50%, -9.59%]` vs `cheap_ratio`, `-11.79% [-15.46%, -8.87%]` vs `strong_rule`).

### Per-site serving time (s, 10,000 queries/site)

| Site | Nonempty | `cost_tree` | `strong_rule` | `cheap_ratio` | `prev_table` | `native` | Oracle SQL (s) | P/A agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boardgames` | 6,088 | 2.498 | 2.491 | 2.496 | 2.525 | 4.287 | 2.288 | 9,649 |
| `chess` | 6,046 | 2.082 | 2.082 | 2.101 | 2.100 | 3.723 | 1.954 | 9,644 |
| `gardening` | 5,183 | 2.234 | 2.232 | 2.265 | 2.264 | 4.401 | 2.063 | 9,657 |
| `linguistics` | 5,555 | 1.481 | 1.477 | 1.493 | 1.506 | 2.705 | 1.366 | 9,612 |
| `earthscience` | 5,486 | 0.952 | 0.946 | 0.949 | 0.959 | 1.120 | 0.864 | 9,574 |
| `emacs` | 5,861 | 2.564 | 2.550 | 2.602 | 2.596 | 7.381 | 2.369 | 9,719 |
| `aviation` | 6,762 | 5.949 | 5.946 | 5.988 | 6.019 | 11.042 | 5.618 | 9,721 |
| `pets` | 5,011 | 1.162 | 1.159 | 1.169 | 1.180 | 2.108 | 1.045 | 9,614 |
| `outdoors` | 6,204 | 1.958 | 1.957 | 1.961 | 1.963 | 3.303 | 1.844 | 9,577 |
| `fitness` | 5,286 | 1.645 | 1.644 | 1.656 | 1.659 | 3.185 | 1.516 | 9,647 |

Diagnostic totals (not contenders): `min_sql = 20.928 s`, `replay_sql = 21.084 s`, `pa_agreements = 96,414 / 100,000`. Tree disagreed with `strong_rule` on `3,003` queries, `cheap_ratio` on `7,192`, and `prev_table` on `5,657`. Peak single-query SQL times were `14.5–15.8 ms` on `aviation` for most arms and `22.0 ms` on `boardgames` for `prev_table` (minor impact over 100,000 queries).

## Verification and limitations

- `audit_final('results/sql_selector/final')` returned `verified: true` from the compact `2.4 MB` trace bundle ([summary.json](summary.json), [train_records.json](train_records.json), [test_queries.json.gz](test_queries.json.gz), [excluded_queries.json.gz](excluded_queries.json.gz), [choices.json.gz](choices.json.gz), [audit.json](audit.json)), confirming phase ordering, exact prior+train digest matching, global uniqueness of `100,000` queries, exact refitting of all four policies, choice digests, timing sums, and bootstrap CIs.
- **Limitations:** Synthetic parameter draws within one schema family (Stack Exchange `Posts`); warm in-memory SQLite `3.45.1` (single-threaded, no disk cold starts or concurrent writes); only 10 held-out databases reused from unrelated studies; only two fixed join plans (`P`/`A`) plus `native`; no production query logs. Offline audit cannot re-execute SQLite without the raw `.posts` inputs, so count equality was enforced inside the Kaggle run (aborting on any mismatch).

## Original Kaggle commands

For a new account, follow the [setup instructions](../../../README.md#rerun-on-kaggle-cpu) and substitute your own username.

```bash
python3 -B -m unittest tests.test_final_selector -v
python3 -B -m sql_rewrite.final_selector_package
kaggle kernels push -p kaggle/out/sql-final-selector
kaggle kernels status rishichowdhury11/sql-final-selector
kaggle kernels output rishichowdhury11/sql-final-selector -p results/sql_selector/final
python3 -B -c "from sql_rewrite.final_selector import audit_final; print(audit_final('results/sql_selector/final')['verified'])"
```
