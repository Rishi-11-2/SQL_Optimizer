"""Supplementary all-cost wall-time audit for sql-final-selector.

Reuses the exact frozen 100k TEST tuples, prefit decision parameters, saved
TRAIN records/timings, policy compiler functions, and SQL queries from
sql_rewrite.final_selector without any refitting, tuning, or decision changes.

Measures full single-invocation wall time per (site, pass, arm) on separate
fresh SQLite snapshots:
  posts read_bytes + json.loads -> Snapshot -> LiteStats -> policy compile ->
  full query loop (choose + SQL prepare/execute/fetch + materialize list) ->
  SQLite close + snapshot teardown.

Equivalence vs native (and vs original result_digest) and choice equality vs
original choices.json.gz are verified outside all timers. Offline training
costs are taken once per policy from the original saved summary and
supplemented (without double-charging) with previously excluded offline steps:
TRAIN .posts loading, TRAIN DB close, fixed-label loop overhead, per-arm
fit_all_from_records preprocessing, and separately disclosed panel-gen,
SHA-256 checks, post-fit diagnostics, and Stage 0 exclusion prep.
"""
import gc
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from time import perf_counter_ns as clock

from .arrival import OUT, digest
from .arrival_sources import PILOT, TRAIN, TEST
from .final_selector import (
    BOOTSTRAP_AUDIT_SEED,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    PREV_P1_DIGESTS,
    PREV_P2_PILOT_DIGESTS,
    PREV_P2_TRAIN_DIGESTS,
    build_excluded_prior,
    compile_cheap_ratio_policy,
    compile_strong_rule_policy,
    compile_table_policy,
    compile_tree_policy,
    generate_unique_panel,
    paired_bootstrap,
    tree_features_from_base,
    unpack_choices,
    window_geom,
    _read_json_gz,
)
from .sibling import SQL, Snapshot
from .sibling_lite import LiteStats, lite_ratio_from_features, table_bins

COST_POLICIES = ('cost_tree', 'strong_rule', 'cheap_ratio', 'prev_table', 'native')
COST_TUNED = ('cost_tree', 'strong_rule', 'cheap_ratio', 'prev_table')
COST_REPS = 2
ORIG_ARTIFACTS = (
    'summary.json',
    'train_records.json',
    'test_queries.json.gz',
    'excluded_queries.json.gz',
    'choices.json.gz',
)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(Path(path).read_bytes())


def _canonical_json_sha(obj):
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def _find_unique_file(root, filename, required_substr=None):
    matches = sorted(Path(root).rglob(filename))
    if required_substr:
        narrowed = [p for p in matches if required_substr in str(p)]
        if narrowed:
            matches = narrowed
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected 1 match for {filename} under {root}, got {matches}')
    return matches[0]


def _compile_policy(policy_name, lite, params):
    if policy_name == 'cost_tree':
        fn, _ = compile_tree_policy(lite, params['cost_tree']['tree'])
    elif policy_name == 'strong_rule':
        fn, _ = compile_strong_rule_policy(
            lite, params['strong_rule']['weights'], params['strong_rule']['threshold']
        )
    elif policy_name == 'cheap_ratio':
        fn, _ = compile_cheap_ratio_policy(lite, params['cheap_ratio']['threshold'])
    elif policy_name == 'prev_table':
        fn, _ = compile_table_policy(lite, params['prev_table']['table'])
    else:
        raise ValueError(f'Unknown tuned policy: {policy_name}')
    return fn


def _load_and_verify_primary(
    input_root,
    expected_artifact_shas=None,
    check_prior_digests=True,
    expected_train=TRAIN,
    expected_pilot=PILOT,
    expected_test=TEST,
):
    """Locate, checksum, and verify saved primary artifacts without reading .posts."""
    art_paths = {
        name: _find_unique_file(input_root, name) for name in ORIG_ARTIFACTS
    }
    art_shas = {}
    for name, path in art_paths.items():
        sha = _sha256_file(path)
        art_shas[name] = sha
        if expected_artifact_shas and name in expected_artifact_shas:
            assert sha == expected_artifact_shas[name], (
                f'Primary artifact SHA mismatch for {name}: {sha} != {expected_artifact_shas[name]}'
            )

    summary = json.loads(art_paths['summary.json'].read_text())
    train_records = json.loads(art_paths['train_records.json'].read_text())
    test_panels = _read_json_gz(art_paths['test_queries.json.gz'])
    excluded_all = _read_json_gz(art_paths['excluded_queries.json.gz'])
    choices_b64 = _read_json_gz(art_paths['choices.json.gz'])

    train_sites = list(summary['splits']['train'])
    pilot_sites = list(summary['splits']['pilot_excluded'])
    test_sites = list(summary['splits']['test'])
    assert train_sites == list(expected_train), f'TRAIN mismatch: {train_sites}'
    assert pilot_sites == list(expected_pilot), f'PILOT mismatch: {pilot_sites}'
    assert test_sites == list(expected_test), f'TEST mismatch: {test_sites}'

    train_n = summary['seeds']['train_n']
    test_n = summary['seeds']['test_n']
    assert len(train_records) == len(train_sites) * train_n

    excluded_prior = set()
    excluded_all_set = set()
    for bucket in ('p1_train', 'p1_pilot', 'p2_train', 'p2_pilot', 'new_train'):
        for site, qs in excluded_all[bucket].items():
            if check_prior_digests:
                if bucket in ('p1_train', 'p1_pilot'):
                    assert digest(qs) == PREV_P1_DIGESTS[site], f'{bucket}:{site}'
                elif bucket == 'p2_train':
                    assert digest(qs) == PREV_P2_TRAIN_DIGESTS[site], f'{bucket}:{site}'
                elif bucket == 'p2_pilot':
                    assert digest(qs) == PREV_P2_PILOT_DIGESTS[site], f'{bucket}:{site}'
                elif bucket == 'new_train':
                    assert digest(qs) == summary['train_meta'][site]['queries'], f'{bucket}:{site}'
                    assert len(qs) == train_n
            for q in qs:
                qt = tuple(q)
                assert len(qt) == 7 and all(type(v) is int for v in qt)
                excluded_all_set.add(qt)
                if bucket != 'new_train':
                    excluded_prior.add(qt)

    seen_test = set()
    for site in test_sites:
        qs = test_panels[site]
        assert len(qs) == test_n
        assert digest(qs) == summary['sites'][site]['queries_digest'], f'TEST digest mismatch: {site}'
        for q in qs:
            qt = tuple(q)
            assert len(qt) == 7 and all(type(v) is int for v in qt)
            assert qt not in excluded_all_set, f'Overlap with excluded: {site} {qt}'
            assert qt not in seen_test, f'Global TEST dup: {site} {qt}'
            seen_test.add(qt)
    assert len(seen_test) == len(test_sites) * test_n

    params = summary['params']
    for k in COST_TUNED:
        assert k in params, f'Missing frozen param for {k}'

    meta = dict(
        artifact_paths={k: str(v) for k, v in art_paths.items()},
        artifact_shas=art_shas,
        params_sha=_canonical_json_sha(params),
        per_policy_param_sha={k: _canonical_json_sha(params[k]) for k in COST_TUNED},
        orig_verdict=summary['comparisons']['verdict'],
        orig_sqlite=summary['sqlite'],
        prior_excluded_unique=len(excluded_prior),
        all_excluded_unique=len(excluded_all_set),
        global_unique_test=len(seen_test),
    )
    return summary, train_records, test_panels, excluded_all, excluded_prior, choices_b64, meta


def _run_timed_arm(post_path, expected_sha, ordered_panel, policy_name, params):
    """Run one isolated full-lifecycle timing pass on a fresh Snapshot."""
    gc.collect()
    is_tuned = policy_name != 'native'
    sql_map = SQL
    sql_native = sql_map['native']

    t0 = clock()
    raw = post_path.read_bytes()
    rows = json.loads(raw)
    t1 = clock()
    snap = Snapshot(rows)
    t2 = clock()
    if is_tuned:
        lite = LiteStats(snap.questions, snap.answers)
        t3 = clock()
        choose_fn = _compile_policy(policy_name, lite, params)
        t4 = clock()
        db_exec = snap.db.execute
        results = []
        append_res = results.append
        for q in ordered_panel:
            ch = choose_fn(q)
            append_res(db_exec(sql_map[ch], q).fetchone()[0])
        t5 = clock()
    else:
        t3 = t2
        t4 = t2
        db_exec = snap.db.execute
        results = []
        append_res = results.append
        for q in ordered_panel:
            append_res(db_exec(sql_native, q).fetchone()[0])
        t5 = clock()
    snap.db.close()
    del snap, rows
    if is_tuned:
        del lite, choose_fn
    t6 = clock()

    # Checksums outside the serving wall timer, on the exact bytes read inside it.
    ts0 = clock()
    sha = _sha256_bytes(raw)
    sha_ns = clock() - ts0
    del raw
    assert sha == expected_sha, f'SHA mismatch for {post_path.name}: {sha} != {expected_sha}'

    timing = dict(
        load_ns=t1 - t0,
        db_build_ns=t2 - t1,
        stats_ns=t3 - t2,
        compile_ns=t4 - t3,
        loop_wall_ns=t5 - t4,
        close_ns=t6 - t5,
        total_wall_ns=t6 - t0,
        sha_ns=sha_ns,
    )
    assert (
        timing['load_ns']
        + timing['db_build_ns']
        + timing['stats_ns']
        + timing['compile_ns']
        + timing['loop_wall_ns']
        + timing['close_ns']
        == timing['total_wall_ns']
    )
    return results, timing


def _restore_order(values, q_order):
    out = [None] * len(values)
    for pos, qi in enumerate(q_order):
        out[qi] = values[pos]
    return out


def _verify_site_choices(post_path, expected_sha, panel, params, site_choices_b64):
    """Outside all timers, assert compiled policy choices match choices.json.gz 100%."""
    raw = post_path.read_bytes()
    assert _sha256_bytes(raw) == expected_sha
    rows = json.loads(raw)
    del raw
    snap = Snapshot(rows)
    try:
        lite = LiteStats(snap.questions, snap.answers)
        for k in COST_TUNED:
            fn = _compile_policy(k, lite, params)
            expected_bits = unpack_choices(site_choices_b64[k], len(panel))
            for qi, q in enumerate(panel):
                got_bit = 0 if fn(q) == 'P' else 1
                if got_bit != expected_bits[qi]:
                    raise ValueError(('choice_mismatch', post_path.name, k, qi, got_bit, expected_bits[qi]))
    finally:
        snap.db.close()


def _balanced_arm_order(site_idx, policies=COST_POLICIES):
    shift = site_idx % len(policies)
    return policies[shift:] + policies[:shift]


def measure_test_wall(
    post_paths,
    sources,
    test_panels,
    orig_summary,
    params,
    choices_b64,
    test_sites,
    policies=COST_POLICIES,
):
    """Measure two counterbalanced passes on separate fresh snapshots per TEST site."""
    site_results = {}
    equiv_checks = 0
    choice_checks = 0

    for site_idx, site in enumerate(test_sites):
        panel = [tuple(q) for q in test_panels[site]]
        n = len(panel)
        seed = orig_summary['sites'][site]['seed']
        rng = random.Random(seed + 1000)
        q_order_p0 = list(range(n))
        rng.shuffle(q_order_p0)
        q_order_p1 = list(reversed(q_order_p0))

        arm_order_p0 = _balanced_arm_order(site_idx, policies)
        arm_order_p1 = tuple(reversed(arm_order_p0))
        expected_result_digest = orig_summary['sites'][site]['result_digest']
        expected_sha = sources[site]['numeric_sha']

        pass_orders = (
            (0, q_order_p0, arm_order_p0),
            (1, q_order_p1, arm_order_p1),
        )
        passes = []
        ref_p0 = None

        for pass_idx, q_order, arm_order in pass_orders:
            ordered_panel = [panel[qi] for qi in q_order]
            pass_timings = {}
            canonical_outputs = {}
            for pos, k in enumerate(arm_order):
                out_ord, timing = _run_timed_arm(
                    post_paths[site], expected_sha, ordered_panel, k, params
                )
                timing['position_in_pass'] = pos
                pass_timings[k] = timing
                canonical_outputs[k] = _restore_order(out_ord, q_order)

            ref_native = canonical_outputs['native']
            got_digest = _sha256_bytes(json.dumps(ref_native, separators=(',', ':')).encode('utf-8'))
            assert got_digest == expected_result_digest, (
                f'native result_digest mismatch on {site} pass {pass_idx}'
            )
            if pass_idx == 0:
                ref_p0 = ref_native
            else:
                assert ref_native == ref_p0, f'native pass0 != pass1 on {site}'

            for k in policies:
                if k == 'native':
                    continue
                if canonical_outputs[k] != ref_native:
                    for qi, (gv, ev) in enumerate(zip(canonical_outputs[k], ref_native)):
                        if gv != ev:
                            raise ValueError(('equivalence_mismatch', site, pass_idx, k, qi, gv, ev))
                equiv_checks += n

            passes.append(dict(arm_order=list(arm_order), timings=pass_timings))

        # Verify exact choice equality vs original saved choices.json.gz outside all timers.
        _verify_site_choices(post_paths[site], expected_sha, panel, params, choices_b64[site])
        choice_checks += n * len(COST_TUNED)

        mean_timings = {}
        fields = ('load_ns', 'db_build_ns', 'stats_ns', 'compile_ns', 'loop_wall_ns', 'close_ns', 'total_wall_ns', 'sha_ns')
        for k in policies:
            mean_timings[k] = {
                m: 0.5 * (passes[0]['timings'][k][m] + passes[1]['timings'][k][m])
                for m in fields
            }

        site_results[site] = dict(
            seed=seed,
            n=n,
            result_digest=expected_result_digest,
            passes=passes,
            mean_timings=mean_timings,
        )
        print(
            f'COST_TEST {site} ({site_idx + 1}/{len(test_sites)}):',
            'tree_ms', round(mean_timings['cost_tree']['total_wall_ns'] / 1e6, 2),
            'strong_ms', round(mean_timings['strong_rule']['total_wall_ns'] / 1e6, 2),
            'cheap_ms', round(mean_timings['cheap_ratio']['total_wall_ns'] / 1e6, 2),
            'table_ms', round(mean_timings['prev_table']['total_wall_ns'] / 1e6, 2),
            'native_ms', round(mean_timings['native']['total_wall_ns'] / 1e6, 2),
            flush=True,
        )

    return site_results, dict(
        equivalence_vs_native_checks=equiv_checks,
        native_executions=sum(site_results[s]['n'] for s in test_sites) * COST_REPS,
        total_timed_executions=sum(site_results[s]['n'] for s in test_sites) * COST_REPS * len(policies),
        choice_equality_checks=choice_checks,
    )


def _measure_fit_prep_single(policy_name, saved_records, inv_tops, include_tree_recompute=True):
    """Measure one policy's unaltered fit_all_from_records record-unpacking loop."""
    gc.collect()
    t0 = clock()
    if policy_name == 'cheap_ratio':
        out = []
        for r in saved_records:
            site_idx, lf_list, wp, wa, ov, af, p0, a0, p1, a1 = r
            lf = tuple(lf_list)
            p_ns = 0.5 * (p0 + p1)
            a_ns = 0.5 * (a0 + a1)
            out.append((lite_ratio_from_features(lf), p_ns, a_ns))
    elif policy_name == 'strong_rule':
        out = []
        for r in saved_records:
            site_idx, lf_list, wp, wa, ov, af, p0, a0, p1, a1 = r
            lf = tuple(lf_list)
            p_ns = 0.5 * (p0 + p1)
            a_ns = 0.5 * (a0 + a1)
            out.append((lf, ov, inv_tops[site_idx], p_ns, a_ns))
    elif policy_name == 'prev_table':
        out = []
        for r in saved_records:
            site_idx, lf_list, wp, wa, ov, af, p0, a0, p1, a1 = r
            lf = tuple(lf_list)
            p_ns = 0.5 * (p0 + p1)
            a_ns = 0.5 * (a0 + a1)
            out.append((site_idx, lf, p_ns, a_ns))
    elif policy_name == 'cost_tree':
        out = []
        for r in saved_records:
            site_idx, lf_list, wp, wa, ov, af, p0, a0, p1, a1 = r
            lf = tuple(lf_list)
            p_ns = 0.5 * (p0 + p1)
            a_ns = 0.5 * (a0 + a1)
            if include_tree_recompute:
                vec = tree_features_from_base(lf, wp, wa, ov, af)
                out.append((site_idx, vec, lf, wp, wa, ov, p_ns, a_ns, af))
            else:
                out.append((site_idx, None, lf, wp, wa, ov, p_ns, a_ns, af))
    else:
        raise ValueError(f'Unknown policy: {policy_name}')
    dt = clock() - t0
    return dt, out


def _measure_post_fit_diag(policy_name, prep_out, params):
    """Measure post-fit loss/compile/size diagnostics outside fit_ns in final_selector."""
    class _DummyLite:
        top = 1000
        inv_top = 0.001
        dp = 0.5
        da = 0.5
        pseek = 1.0
        aseek = 1.0
        psurv = (0.5,) * 34
        asurv = (0.5,) * 34

    gc.collect()
    dummy = _DummyLite()
    t0 = clock()
    if policy_name == 'cheap_ratio':
        thr = params['cheap_ratio']['threshold']
        _ = sum(p if r <= thr else a for r, p, a in prep_out)
        _, src = compile_cheap_ratio_policy(dummy, thr)
        _ = len(json.dumps(dict(threshold=thr), separators=(',', ':')).encode())
        _ = len(src.encode())
    elif policy_name == 'strong_rule':
        w = params['strong_rule']['weights']
        thr = params['strong_rule']['threshold']
        _, src = compile_strong_rule_policy(dummy, w, thr)
        _ = len(json.dumps(dict(weights=w, threshold=thr), separators=(',', ':')).encode())
        _ = len(src.encode())
    elif policy_name == 'prev_table':
        tbl = params['prev_table']['table']
        _ = sum(
            p if tbl[(table_bins(f)[0] << 4) | (table_bins(f)[1] << 2) | table_bins(f)[2]] == 'P' else a
            for _, f, p, a in prep_out
        )
        _, src = compile_table_policy(dummy, tbl)
        _ = len(json.dumps(list(tbl), separators=(',', ':')).encode())
        _ = len(src.encode())
    elif policy_name == 'cost_tree':
        tree = params['cost_tree']['tree']
        _, src = compile_tree_policy(dummy, tree)
        _ = len(json.dumps(tree, separators=(',', ':')).encode())
        _ = len(src.encode())
    else:
        raise ValueError(f'Unknown policy: {policy_name}')
    return clock() - t0


class _TimedPathReader:
    """Reader for Stage 0 exclusion prep timing, recording read+parse and SHA separately."""

    def __init__(self, post_paths, sources, allowed_train, allowed_pilot):
        self.post_paths = post_paths
        self.sources = sources
        self.allowed = set(allowed_train) | set(allowed_pilot)
        self.read_parse_ns = 0
        self.sha_ns = 0
        self.reads = 0

    def read_site(self, name):
        assert name in self.allowed, f'Forbidden prep read: {name}'
        t0 = clock()
        data = self.post_paths[name].read_bytes()
        rows = json.loads(data)
        t1 = clock()
        sha = _sha256_bytes(data)
        t2 = clock()
        assert sha == self.sources[name]['numeric_sha'], f'Stage0 SHA mismatch: {name}'
        self.read_parse_ns += t1 - t0
        self.sha_ns += t2 - t1
        self.reads += 1
        return rows


def measure_offline_supplementary(
    post_paths,
    sources,
    orig_summary,
    saved_train,
    excluded_all,
    excluded_prior,
    train_sites,
    pilot_sites,
    params,
    p1_digests=PREV_P1_DIGESTS,
    p2_tr_digests=PREV_P2_TRAIN_DIGESTS,
    p2_pi_digests=PREV_P2_PILOT_DIGESTS,
    p1_train_n=256,
    p1_pilot_n=2000,
    p2_train_n=256,
    p2_pilot_n=2000,
):
    """Measure previously excluded offline paths with fixed saved labels and zero refitting."""
    train_n = orig_summary['seeds']['train_n']
    train_reps = orig_summary['seeds']['train_reps']
    train_meta = orig_summary['train_meta']
    inv_tops = [train_meta[s]['inv_top'] for s in train_sites]

    # Slice saved_train by site index for exact loop replay verification.
    records_by_site = {i: [] for i in range(len(train_sites))}
    for rec in saved_train:
        records_by_site[rec[0]].append(rec)
    for i in range(len(train_sites)):
        assert len(records_by_site[i]) == train_n

    # Two passes (Pass 0 starts cold on TRAIN .posts; Pass 1 warm + reversed arm order).
    passes = []
    for pass_idx in range(COST_REPS):
        train_load_ns = 0
        train_sha_ns = 0
        train_panel_gen_ns = 0
        train_label_loop_ns = 0
        train_close_ns = 0
        per_site = {}
        excluded_copy = set(excluded_prior)
        site_order = list(range(len(train_sites))) if pass_idx == 0 else list(reversed(range(len(train_sites))))

        for i in site_order:
            site = train_sites[i]
            expected_sha = sources[site]['numeric_sha']
            seed = train_meta[site]['seed']

            gc.collect()
            t0 = clock()
            raw = post_paths[site].read_bytes()
            rows = json.loads(raw)
            t1 = clock()
            load_ns = t1 - t0

            ts0 = clock()
            sha = _sha256_bytes(raw)
            sha_ns = clock() - ts0
            del raw
            assert sha == expected_sha, f'TRAIN SHA mismatch: {site}'

            # Panel generation timing against preloaded prior excluded set.
            if pass_idx == 0:
                ex_local = excluded_copy
            else:
                # In reversed pass order, recreate site-exact exclusion order via saved earlier TRAIN panels.
                ex_local = set(excluded_prior)
                for earlier in range(i):
                    for eq in excluded_all['new_train'][train_sites[earlier]]:
                        ex_local.add(tuple(eq))
            tp0 = clock()
            panel, rejects = generate_unique_panel(rows, train_n, seed, ex_local)
            panel_gen_ns = clock() - tp0
            assert [list(q) for q in panel] == excluded_all['new_train'][site], f'TRAIN panel mismatch: {site}'
            assert rejects == train_meta[site]['rejects'], f'TRAIN rejects mismatch: {site}'

            # Build Snapshot, LiteStats, base_feats, geoms untimed (already in orig offline_fixed_ns).
            snap = Snapshot(rows)
            lite = LiteStats(snap.questions, snap.answers)
            base_feats = [lite.features(q) for q in panel]
            geoms = [window_geom(lite.top, q) for q in panel]

            # Exact label-collection Python loop structure with fixed saved labels (no SQL, no inner clock double-charge).
            site_recs = records_by_site[i]
            fixed_pairs = [
                ({'P': r[6], 'A': r[7]}, {'P': r[8], 'A': r[9]})
                for r in site_recs
            ]
            rng = random.Random(seed + 100)
            sql_p, sql_a = SQL['P'], SQL['A']
            saved_out = []
            tl0 = clock()
            label_ns_acc = 0
            for qi, (q, lf, (wp, wa, ov, af)) in enumerate(zip(panel, base_feats, geoms)):
                order = ['P', 'A']
                rng.shuffle(order)
                counts = set()
                pair_list = []
                rec_pairs = fixed_pairs[qi]
                for rep_idx in range(train_reps):
                    cur = {}
                    rp = rec_pairs[rep_idx]
                    for k in order:
                        sql_stmt = sql_p if k == 'P' else sql_a
                        _ = sql_stmt
                        val = 0
                        dt = rp[k]
                        label_ns_acc += dt
                        cur[k] = dt
                        counts.add(val)
                    pair_list.append(cur)
                    order.reverse()
                if len(counts) != 1:
                    raise ValueError((site, q, counts))
                p0, a0 = pair_list[0]['P'], pair_list[0]['A']
                p1, a1 = pair_list[1]['P'], pair_list[1]['A']
                saved_out.append([i, list(lf), wp, wa, ov, af, p0, a0, p1, a1])
            label_loop_ns = clock() - tl0
            assert saved_out == site_recs, f'Fixed-label loop record mismatch: {site}'
            assert label_ns_acc == train_meta[site]['label_ns'], f'Label sum mismatch: {site}'

            tc0 = clock()
            snap.db.close()
            del snap, rows, lite
            close_ns = clock() - tc0

            train_load_ns += load_ns
            train_sha_ns += sha_ns
            train_panel_gen_ns += panel_gen_ns
            train_label_loop_ns += label_loop_ns
            train_close_ns += close_ns
            per_site[site] = dict(
                load_ns=load_ns,
                sha_ns=sha_ns,
                panel_gen_ns=panel_gen_ns,
                label_loop_ns=label_loop_ns,
                close_ns=close_ns,
            )

        # Counterbalanced per-policy fit_all_from_records preprocessing & post-fit diagnostics.
        arm_order = COST_TUNED if pass_idx == 0 else tuple(reversed(COST_TUNED))
        fit_prep_unaltered = {}
        fit_prep_dedup = {}
        post_fit_diag = {}
        for k in arm_order:
            dt_unalt, prep_out = _measure_fit_prep_single(k, saved_train, inv_tops, include_tree_recompute=True)
            fit_prep_unaltered[k] = dt_unalt
            if k == 'cost_tree':
                dt_dedup, _ = _measure_fit_prep_single(k, saved_train, inv_tops, include_tree_recompute=False)
                fit_prep_dedup[k] = dt_dedup
            else:
                fit_prep_dedup[k] = dt_unalt
            post_fit_diag[k] = _measure_post_fit_diag(k, prep_out, params)

        passes.append(dict(
            train_load_ns=train_load_ns,
            train_sha_ns=train_sha_ns,
            train_panel_gen_ns=train_panel_gen_ns,
            train_label_loop_overhead_ns=train_label_loop_ns,
            train_close_ns=train_close_ns,
            fit_prep_unaltered_ns=fit_prep_unaltered,
            fit_prep_dedup_ns=fit_prep_dedup,
            post_fit_diag_ns=post_fit_diag,
            per_site=per_site,
        ))

    mean = dict(
        train_load_ns=0.5 * (passes[0]['train_load_ns'] + passes[1]['train_load_ns']),
        train_sha_ns=0.5 * (passes[0]['train_sha_ns'] + passes[1]['train_sha_ns']),
        train_panel_gen_ns=0.5 * (passes[0]['train_panel_gen_ns'] + passes[1]['train_panel_gen_ns']),
        train_label_loop_overhead_ns=0.5 * (
            passes[0]['train_label_loop_overhead_ns'] + passes[1]['train_label_loop_overhead_ns']
        ),
        train_close_ns=0.5 * (passes[0]['train_close_ns'] + passes[1]['train_close_ns']),
        fit_prep_unaltered_ns={
            k: 0.5 * (passes[0]['fit_prep_unaltered_ns'][k] + passes[1]['fit_prep_unaltered_ns'][k])
            for k in COST_TUNED
        },
        fit_prep_dedup_ns={
            k: 0.5 * (passes[0]['fit_prep_dedup_ns'][k] + passes[1]['fit_prep_dedup_ns'][k])
            for k in COST_TUNED
        },
        post_fit_diag_ns={
            k: 0.5 * (passes[0]['post_fit_diag_ns'][k] + passes[1]['post_fit_diag_ns'][k])
            for k in COST_TUNED
        },
    )

    # Stage 0 exclusion prep (protocol hygiene only; measured after Stage 1 so Pass 0 TRAIN stays cold).
    s0_reader = _TimedPathReader(post_paths, sources, train_sites, pilot_sites)
    t0 = clock()
    regen_excl, regen_saved = build_excluded_prior(
        s0_reader, train_sites, pilot_sites,
        p1_digests, p2_tr_digests, p2_pi_digests,
        p1_train_n, p1_pilot_n, p2_train_n, p2_pilot_n,
    )
    s0_wall = clock() - t0
    assert regen_excl == excluded_prior, 'Regenerated Stage 0 excluded set mismatch'
    for bucket in ('p1_train', 'p1_pilot', 'p2_train', 'p2_pilot'):
        assert regen_saved[bucket] == excluded_all[bucket], f'Stage 0 saved bucket mismatch: {bucket}'

    stage0 = dict(
        total_with_sha_ns=s0_wall,
        read_parse_ns=s0_reader.read_parse_ns,
        sha_ns=s0_reader.sha_ns,
        excl_sha_ns=s0_wall - s0_reader.sha_ns,
        reads=s0_reader.reads,
        prior_unique=len(regen_excl),
    )
    return dict(passes=passes, mean=mean, stage0=stage0)


def compute_cost_accounting(site_results, offline_supp, orig_summary, test_sites, policies=COST_POLICIES):
    """Build non-double-charged layered accounting across serving and all-in boundaries."""
    off_mean = offline_supp['mean']
    s0_excl_sha = offline_supp['stage0']['excl_sha_ns']
    s0_with_sha = offline_supp['stage0']['total_with_sha_ns']
    per_policy = {}
    per_site_wall = {k: [] for k in policies}
    per_site_pass_wall = {0: {k: [] for k in policies}, 1: {k: [] for k in policies}}
    per_site_sha = {k: [] for k in policies}

    for k in policies:
        is_tuned = k in COST_TUNED
        sums = {
            m: sum(site_results[s]['mean_timings'][k][m] for s in test_sites)
            for m in ('load_ns', 'db_build_ns', 'stats_ns', 'compile_ns', 'loop_wall_ns', 'close_ns', 'total_wall_ns', 'sha_ns')
        }
        for s in test_sites:
            per_site_wall[k].append(site_results[s]['mean_timings'][k]['total_wall_ns'])
            per_site_sha[k].append(site_results[s]['mean_timings'][k]['sha_ns'])
            per_site_pass_wall[0][k].append(site_results[s]['passes'][0]['timings'][k]['total_wall_ns'])
            per_site_pass_wall[1][k].append(site_results[s]['passes'][1]['timings'][k]['total_wall_ns'])

        orig_pol = orig_summary['policies'][k]
        orig_srv = orig_pol['serving_total_ns']
        orig_off = orig_pol['offline_fixed_ns']
        orig_all_in = orig_pol['total_ns']

        if is_tuned:
            tr_load = off_mean['train_load_ns']
            tr_sha = off_mean['train_sha_ns']
            tr_close = off_mean['train_close_ns']
            tr_loop_ov = off_mean['train_label_loop_overhead_ns']
            tr_panel = off_mean['train_panel_gen_ns']
            fp_dedup = off_mean['fit_prep_dedup_ns'][k]
            fp_unalt = off_mean['fit_prep_unaltered_ns'][k]
            pf_diag = off_mean['post_fit_diag_ns'][k]
            s0_c = s0_excl_sha
            s0_s = s0_with_sha
        else:
            tr_load = tr_sha = tr_close = tr_loop_ov = tr_panel = fp_dedup = fp_unalt = pf_diag = s0_c = s0_s = 0.0

        supp_off_core = tr_load + tr_close + tr_loop_ov + fp_dedup
        supp_off_recomp = tr_load + tr_close + tr_loop_ov + fp_unalt
        supp_off_strict = supp_off_recomp + tr_panel + tr_sha + pf_diag

        off_core = orig_off + supp_off_core
        off_recomp = orig_off + supp_off_recomp
        off_strict = orig_off + supp_off_strict
        off_strict_s0 = off_strict + s0_s

        per_policy[k] = dict(
            orig_serving_ns=orig_srv,
            orig_offline_fixed_ns=orig_off,
            orig_all_in_ns=orig_all_in,
            wall_test_load_ns=sums['load_ns'],
            wall_test_db_build_ns=sums['db_build_ns'],
            wall_test_stats_ns=sums['stats_ns'],
            wall_test_compile_ns=sums['compile_ns'],
            wall_test_loop_ns=sums['loop_wall_ns'],
            wall_test_close_ns=sums['close_ns'],
            wall_serving_ns=sums['total_wall_ns'],
            wall_minus_orig_serving_ns=sums['total_wall_ns'] - orig_srv,
            test_sha_ns=sums['sha_ns'],
            supp_train_load_ns=tr_load,
            supp_train_sha_ns=tr_sha,
            supp_train_close_ns=tr_close,
            supp_train_label_loop_ns=tr_loop_ov,
            supp_train_panel_gen_ns=tr_panel,
            supp_fit_prep_dedup_ns=fp_dedup,
            supp_fit_prep_unaltered_ns=fp_unalt,
            supp_post_fit_diag_ns=pf_diag,
            supp_stage0_excl_sha_ns=s0_c,
            supp_stage0_with_sha_ns=s0_s,
            supp_offline_core_ns=supp_off_core,
            supp_offline_recomp_ns=supp_off_recomp,
            supp_offline_strict_ns=supp_off_strict,
            offline_core_ns=off_core,
            offline_recomp_ns=off_recomp,
            offline_strict_ns=off_strict,
            offline_strict_plus_stage0_ns=off_strict_s0,
            total_all_in_core_ns=off_core + sums['total_wall_ns'],
            total_all_in_recomp_ns=off_recomp + sums['total_wall_ns'],
            total_all_in_strict_ns=off_strict + sums['total_wall_ns'] + sums['sha_ns'],
            total_all_in_strict_plus_stage0_ns=off_strict_s0 + sums['total_wall_ns'] + sums['sha_ns'],
        )
    return per_policy, per_site_wall, per_site_pass_wall, per_site_sha


def evaluate_cost_comparisons(
    per_policy,
    per_site_wall,
    per_site_pass_wall,
    per_site_sha,
    policies=COST_POLICIES,
    seed=BOOTSTRAP_SEED,
    reps=BOOTSTRAP_REPS,
):
    """Compare cost_tree against every other measured arm across all cost boundaries."""
    refs = [k for k in policies if k != 'cost_tree']
    modes = (
        ('serving_wall', lambda k: per_site_wall[k], lambda k: 0.0),
        ('all_in_core', lambda k: per_site_wall[k], lambda k: per_policy[k]['offline_core_ns']),
        ('all_in_recomp', lambda k: per_site_wall[k], lambda k: per_policy[k]['offline_recomp_ns']),
        (
            'all_in_strict',
            lambda k: [w + s for w, s in zip(per_site_wall[k], per_site_sha[k])],
            lambda k: per_policy[k]['offline_strict_ns'],
        ),
        (
            'all_in_strict_plus_stage0',
            lambda k: [w + s for w, s in zip(per_site_wall[k], per_site_sha[k])],
            lambda k: per_policy[k]['offline_strict_plus_stage0_ns'],
        ),
    )
    out = {}
    for mode, site_fn, off_fn in modes:
        cand_sites = site_fn('cost_tree')
        cand_off = off_fn('cost_tree')
        vs = {}
        for ref in refs:
            ref_sites = site_fn(ref)
            ref_off = off_fn(ref)
            boot = paired_bootstrap(cand_sites, ref_sites, cand_off, ref_off, reps=reps, seed=seed)
            if mode in ('serving_wall', 'all_in_core', 'all_in_recomp'):
                p0 = 1.0 - (cand_off + sum(per_site_pass_wall[0]['cost_tree'])) / (
                    ref_off + sum(per_site_pass_wall[0][ref])
                )
                p1 = 1.0 - (cand_off + sum(per_site_pass_wall[1]['cost_tree'])) / (
                    ref_off + sum(per_site_pass_wall[1][ref])
                )
                boot['pass0_saving'] = p0
                boot['pass1_saving'] = p1
            vs[ref] = boot
        out[mode] = vs
    return out


def run_cost_audit(
    sources,
    input_root='/kaggle/input',
    out_dir=OUT,
    policies=COST_POLICIES,
    expected_artifact_shas=None,
    check_prior_digests=True,
    expected_train=TRAIN,
    expected_pilot=PILOT,
    expected_test=TEST,
    p1_digests=PREV_P1_DIGESTS,
    p2_tr_digests=PREV_P2_TRAIN_DIGESTS,
    p2_pi_digests=PREV_P2_PILOT_DIGESTS,
    p1_train_n=256,
    p1_pilot_n=2000,
    p2_train_n=256,
    p2_pilot_n=2000,
    bootstrap_reps=BOOTSTRAP_REPS,
):
    """Execute the supplementary all-cost audit end to end and write cost_summary.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_root = Path(input_root)

    # 1. Load & verify frozen primary artifacts (zero .posts files opened yet).
    (
        orig_summary,
        saved_train,
        test_panels,
        excluded_all,
        excluded_prior,
        choices_b64,
        primary_meta,
    ) = _load_and_verify_primary(
        input_root,
        expected_artifact_shas=expected_artifact_shas,
        check_prior_digests=check_prior_digests,
        expected_train=expected_train,
        expected_pilot=expected_pilot,
        expected_test=expected_test,
    )
    train_sites = orig_summary['splits']['train']
    pilot_sites = orig_summary['splits']['pilot_excluded']
    test_sites = orig_summary['splits']['test']
    params = orig_summary['params']

    # 2. Resolve unique paths for all 20 .posts files (metadata only, no bytes read).
    needed_sites = list(train_sites) + list(pilot_sites) + list(test_sites)
    post_paths = {s: _find_unique_file(input_root, s + '.posts') for s in needed_sites}
    print('STAGE0_CHECK primary artifacts verified; global_unique_test:', primary_meta['global_unique_test'], flush=True)

    # 3. Measure TEST serving wall times (Pass 0 + Pass 1, balanced, separate snapshots).
    site_results, verification = measure_test_wall(
        post_paths, sources, test_panels, orig_summary, params, choices_b64, test_sites, policies=policies
    )

    # 4. Measure previously excluded offline paths with fixed saved labels (no refit/tuning).
    offline_supp = measure_offline_supplementary(
        post_paths, sources, orig_summary, saved_train, excluded_all, excluded_prior,
        train_sites, pilot_sites, params,
        p1_digests=p1_digests, p2_tr_digests=p2_tr_digests, p2_pi_digests=p2_pi_digests,
        p1_train_n=p1_train_n, p1_pilot_n=p1_pilot_n, p2_train_n=p2_train_n, p2_pilot_n=p2_pilot_n,
    )

    # 5. Non-double-charged accounting and paired bootstrap CIs (secondary check only).
    per_policy, per_site_wall, per_site_pass_wall, per_site_sha = compute_cost_accounting(
        site_results, offline_supp, orig_summary, test_sites, policies=policies
    )
    comparisons = evaluate_cost_comparisons(
        per_policy, per_site_wall, per_site_pass_wall, per_site_sha,
        policies=policies, seed=BOOTSTRAP_SEED, reps=bootstrap_reps,
    )
    comparisons_audit_seed = evaluate_cost_comparisons(
        per_policy, per_site_wall, per_site_pass_wall, per_site_sha,
        policies=policies, seed=BOOTSTRAP_AUDIT_SEED, reps=bootstrap_reps,
    )

    result = dict(
        kind='supplementary_all_cost_audit',
        note=(
            'Supplementary all-cost timing audit using exact frozen 100k TEST tuples and '
            'prefit params from rishichowdhury11/sql-final-selector. Does NOT replace the '
            'original experiment or its verdict. Zero refitting, tuning, or decision changes.'
        ),
        sqlite=sqlite3.sqlite_version,
        orig_sqlite=orig_summary['sqlite'],
        policies_measured=list(policies),
        primary_meta=primary_meta,
        verification=verification,
        sites=site_results,
        offline_supplementary=offline_supp,
        accounting=per_policy,
        per_site_wall_ns=per_site_wall,
        per_site_sha_ns=per_site_sha,
        comparisons=comparisons,
        comparisons_audit_seed=comparisons_audit_seed,
    )
    (out_dir / 'cost_summary.json').write_text(json.dumps(result, indent=2) + '\n')

    print('COST_AUDIT_DONE equiv_checks:', verification['equivalence_vs_native_checks'],
          'choice_checks:', verification['choice_equality_checks'], flush=True)
    for k in policies:
        p = per_policy[k]
        print(
            k,
            'wall_srv_s', round(p['wall_serving_ns'] / 1e9, 4),
            'orig_srv_s', round(p['orig_serving_ns'] / 1e9, 4),
            'core_all_in_s', round(p['total_all_in_core_ns'] / 1e9, 4),
            'strict_all_in_s', round(p['total_all_in_strict_ns'] / 1e9, 4),
            flush=True,
        )
    return result
