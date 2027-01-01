# Final SQL Learned Join-Order Selector Protocol (Frozen)

**Status:** Frozen before implementation push. No edits to methodology, arms, seeds, splits, or verdict rules are permitted after pushing to Kaggle. Only technical failure retries with the unchanged protocol are allowed. Regardless of outcome, this closes the SQL learned-selector experiment line.

## 1. Objective & Pre-Declared Decision Rule

Evaluate whether a compact, pure-Python compiled cost-sensitive decision tree (`cost_tree`) achieves a genuine **>= 10.0%** end-to-end all-in wall-time reduction compared to equally optimized analytic rules on **100,000 globally unique queries** over 10 held-out Stack Exchange databases.

Let `total_ns[k]` be the complete all-in single-deployment cost for arm `k`:

```text
total_ns[k] = offline_fixed_ns[k] + sum_{s in TEST} (db_build_ns[s] + stats_setup_ns[k, s] + loop_ns[k, s])
```

where `loop_ns[k, s]` averages two counterbalanced full passes of actual `choose(q)` inference plus SQL prepare/execute/fetch/return across the 10,000 queries on site `s`.

Primary confirmatory criteria (all required for `verdict = "PASS"`):
1. **Exactness:** All 1,400,000 timed executions (100,000 queries × 2 passes × 7 arms) match `native` SQLite output counts identically; all compiled fast policy choices match reference expressions identically.
2. **Primary effect vs cheapest tuned rule:** Let `best_tuned_rule = argmin(total_ns[k] for k in ('cheap_ratio', 'strong_rule'))`. Require `1 - total_ns['cost_tree'] / total_ns[best_tuned_rule] >= 0.10` AND the lower bound of the 95% paired site bootstrap CI (10,000 resamples of the 10 sites, fixed offline costs) is `> 0.0`.
3. **Overall fastest baseline check:** Also compare `cost_tree` against `fastest_baseline = argmin(total_ns[k] for k in ('P', 'A', 'native', 'cheap_ratio', 'strong_rule'))` (including `native` and fixed plans), and report direct comparisons against `cheap_ratio`, `strong_rule`, `native`, and `prev_table` (both all-in and serving-only), site wins (out of 10), pass-0/pass-1 splits, leave-one-site-out range, and model size.

If any criterion fails, report an honest negative outcome and close SQL.

## 2. Data, Attribution & Strict Split Hygiene

- **Source data:** Existing private Kaggle CPU snapshot `rishichowdhury11/sql-arrival-data` containing numeric projections (`Id, ParentId, Score, PostTypeId`) of public [SEqlite archives](https://seqlite.puny.engineering/2024-04-01/) (2024-04-01). Attribution: Stack Exchange contributors and Jason Punyon, under **CC BY-SA 4.0**.
- **TRAIN (8 sites):** `3dprinting`, `astronomy`, `devops`, `anime`, `bioinformatics`, `engineering`, `economics`, `chinese`.
- **PILOT (2 sites, excluded):** `ham`, `cogsci`. Used only in Stage 0 to regenerate the two prior sibling pilot parameter lists and verify their SHA-256 digests so all prior parameters are excluded from the new panels. Immediately discarded; never used in training, tuning, or evaluation.
- **TEST (10 sites, held out):** `boardgames`, `chess`, `gardening`, `linguistics`, `earthscience`, `emacs`, `aviation`, `pets`, `outdoors`, `fitness` (359,972 posts; 223,798 answer-question pairs). These 10 sites were **never seen by `sibling`, `sibling_lite`, or this selector**. Disclosure: these same 10 SEqlite snapshots were reused by unrelated prior SQL studies (e.g., `sql-arrival-test`).
- **Execution guard:** Single private offline Kaggle CPU script (`enable_gpu: false`, `enable_internet: false`). A guarded reader enforces strict phase order:
  - Stage 0 (exclusion prep): reads `TRAIN` + `PILOT` only to reproduce prior panel digests and populate `excluded`.
  - Stage 1 (training): reads `TRAIN` only; zero `TEST` files opened. All 4 tuned policies are fit and frozen before Stage 2 begins.
  - Stage 2 (evaluation): reads `TEST` only; zero fitting, tuning, or threshold adjustment.

## 3. Workload & Global Uniqueness

Exact same three-way sibling `COUNT(*)` query and SQLite schema/indexes (`by_parent(parent, id, score)`, `by_score(parent, score, id)`, `ANALYZE`, `PRAGMA query_only=ON`) as `sql_rewrite/sibling.py`:

```sql
SELECT count(*) FROM <TABLES>
 WHERE a.parent=p.id AND b.parent=p.id AND a.id<>b.id
 AND p.id BETWEEN ? AND ? AND p.score>=?
 AND a.id BETWEEN ? AND ? AND a.score>=? AND b.score>=?
```

Parameters use the exact same generator distribution as `sibling.queries` (`width = max(1, round(top * 10**uniform(-2.6, -0.5)))`, half shared anchor cursor, scores in `(-1, 0, 1, 2, 5, 10)`), including empty results:
- Prior excluded panels: `sibling` v1 (`TRAIN` 256/site seeds `774100..774107`, `PILOT` 2000/site seeds `804201..804202`) and `sibling_lite` (`TRAIN` 256/site seeds `910100..910107`, `PILOT` 2000/site seeds `920201..920202`). Exact SHA-256 digest match asserted for all 20 prior panels.
- New `TRAIN`: **512 unique queries/site** (4,096 total), seeds `980100..980107`, rejecting duplicates against prior panels and across all `TRAIN` sites.
- New `TEST`: **10,000 unique queries/site** (**100,000 total**), seeds `990100..990109`, rejecting duplicates against prior panels, new `TRAIN`, and all earlier `TEST` sites.
- Uniqueness is verified globally on the raw 7-tuple of SQL binds `(p_lo, p_hi, p_score, a_lo, a_hi, a_score, b_score)` with no cosmetic IDs. All 7 arms run the exact same 100,000-query panel.

## 4. Contenders & Fair Cost Accounting

All 4 tuned selectors share the identical `LiteStats` O(1) estimator (clamped ID widths, global densities `dp`/`da`, 34-bin clamped score survival, `pseek`/`aseek`; zero bisects, zero 2D edge grids), the identical `P`/`A` SQL plans, the identical 4,096-query × 2-rep counterbalanced `TRAIN` timing labels (`p_ns = (p0+p1)/2`, `a_ns = (a0+a1)/2`), and equally optimized division-free compiled pure-Python `choose(q)` inference:

1. `P`: Fixed plan starting at `questions p` + `by_parent` + `by_score`.
2. `A`: Fixed plan starting at `answers a NOT INDEXED` + `questions p` + `by_score`.
3. `native`: Ordinary SQLite planner (`questions p JOIN answers a JOIN answers b`).
4. `cheap_ratio`: Simple 1-threshold analytic ratio (`sibling_lite`'s `lite_rule`) tuned via exact `sibling.tune()`.
5. `strong_rule`: Tuned 5-weight rule on the same `LiteStats` + cheap overlap feature (`w_pq, w_pl, w_aq, w_al` over `(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)` and `w_ov` over `(0.0, 0.5, 1.0)` blending uniform `links` with overlap-scaled `links_ov = na_est * ov * inv_top`; reduces to `sibling_lite` `strong_rule` when `w_ov = 0`), fit via 2-pass coordinate descent + exact `sibling.tune()`.
6. `prev_table`: Exact `sibling_lite` 3D `8×4×4` regret-weighted lookup table with `2D -> 1D -> global` fallback and `min_count` in `(4, 8, 12, 16, 24, 32)` selected by 8-fold leave-one-site-out (LOSO) CV on `TRAIN`.
7. `cost_tree`: New compact pure-Python compiled cost-sensitive decision tree trained on 16 cheap O(1) features (9 log ratios + 7 raw size/selectivity/overlap/order features) using measured per-query latency regret reduction `min(P_S, A_S) - (min(P_L, A_L) + min(P_R, A_R)) = (|D_L| + |D_R| - |D_S|)/2` (vs weighted Gini impurity on signed latency difference as a CV option). Hyperparameters `criterion in ('regret', 'weighted_gini')`, `max_depth in (2, 3, 4, 5)`, `min_leaf in (24, 48, 96)`, and `24` fold-internal quantile bins selected strictly by 8-fold LOSO CV on `TRAIN` minimizing held-out-site total latency (ties broken toward shallower tree / larger `min_leaf` / `regret`). Compiled into pure-Python nested `if/else` bytecode with dead-feature elimination and `log`-free / division-free algebraic thresholds (`lhs <= exp(thr) * rhs`).

Cost attribution:
- `P`, `A`, `native`: `db_build_ns + sql_fetch_ns` only (zero stats, zero offline, zero inference).
- All 4 tuned selectors: `train_db_build_ns + train_stats_setup_ns + train_base_feature_ns + train_label_ns + policy_extra_feature_ns + policy_fit_ns + test_db_build_ns + test_stats_setup_ns + infer_ns + sql_fetch_ns`.

## 5. Measurement Design & Compact Verification

- On each `TEST` site, run **two full counterbalanced passes**:
  - Pass 0: iterate all 10,000 queries in a seeded shuffled order; for each query run all 7 arms in a seeded shuffled arm order.
  - Pass 1: iterate all 10,000 queries in the exact **reversed** query order; for each query run all 7 arms in the exact **reversed** arm order.
- Abort on any count mismatch across arms or passes, or any choice nondeterminism across passes.
- Save compact artifacts (<5 MB total) in `/kaggle/working`: `summary.json`, `train_records.json`, `test_queries.json.gz`, `excluded_queries.json.gz`, `choices.json.gz`.
- Offline verifier `audit_final()` independently checks global uniqueness, prior+train disjointness, exact refitting of all 4 policies from `train_records.json`, choice counts/digests, exact timing sums, paired site bootstrap CIs (seed `20261222`, 10,000 resamples, plus independent check seed), LOSO range, and verdict.
- Offline diagnostics (`replay_sql_ns`, `min_sql_ns`, `pa_agreements`, top-5 stalls/arm/site, `p50`/`p99`) are reported for diagnosis only and are not contenders.
