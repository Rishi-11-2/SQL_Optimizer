"""Cheap-inference follow-up on the three-way sibling join pilot.

Tests whether eliminating per-query bisects and 2D edge-grid lookups improves
end-to-end decision + SQL execution time on a fresh development panel (new
TRAIN and PILOT seeds; no TEST data). Leverages sql_rewrite.sibling directly
without modifying the first pilot.
"""
from collections import Counter
import json
from math import log2
from pathlib import Path
import random
import sqlite3
from time import perf_counter_ns as clock

from .arrival import OUT, digest, read
from .arrival_sources import PILOT, TRAIN
from .sibling import SQL, Snapshot, queries, tune
from .sibling_stats import Stats

SCORE_LO = -8
SCORE_HI = 23
SCORE_BINS = SCORE_HI - SCORE_LO + 3  # 0: < -8, 1..32: -8..23, 33: > 23
SCORE_OFFSET = 1 - SCORE_LO  # maps SCORE_LO -> 1, SCORE_HI -> 32
SCORE_MAX_IDX = SCORE_BINS - 1

TRAIN_N = 256
PILOT_N = 2000
TRAIN_SEED_BASE = 910100
PILOT_SEED_BASE = 920201
MIN_COUNTS = (4, 8, 12, 16, 24, 32)
STRONG_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
POLICIES = ('P', 'A', 'native', 'orig_rule', 'lite_rule', 'lite_table', 'strong_rule')
SELECTORS = ('orig_rule', 'lite_rule', 'lite_table', 'strong_rule')
LITE_SELECTORS = ('lite_rule', 'lite_table', 'strong_rule')


def _build_survival(scores):
    """Build a tiny 34-bin global survival lookup table with O(N) counting."""
    n = len(scores)
    if not n:
        return (0.0,) * SCORE_BINS
    hist = [0] * SCORE_BINS
    lo = SCORE_LO
    hi = SCORE_HI
    off = SCORE_OFFSET
    last = SCORE_MAX_IDX
    for s in scores:
        if s < lo:
            hist[0] += 1
        elif s > hi:
            hist[last] += 1
        else:
            hist[s + off] += 1
    out = [0.0] * SCORE_BINS
    running = 0
    inv_n = 1.0 / n
    for i in range(last, -1, -1):
        running += hist[i]
        out[i] = running * inv_n
    return tuple(out)


class LiteStats:
    """O(1)-query-time estimator: ID widths, table densities, global survival.

    Avoids per-query bisects, score sorting, and 2D edge-grid lookups.
    """

    def __init__(self, questions, answers):
        nq = len(questions)
        na = len(answers)
        qmax = max((p for p, _ in questions), default=1)
        amax = max((a for a, _, _ in answers), default=1)
        top = qmax if qmax >= amax else amax
        if top < 1:
            top = 1
        self.top = top
        self.inv_top = 1.0 / top
        self.dp = nq * self.inv_top
        self.da = na * self.inv_top
        self.pseek = 0.25 * log2(2 + nq)
        self.aseek = 0.25 * log2(2 + na)
        self.psurv = _build_survival([s for _, s in questions])
        self.asurv = _build_survival([s for _, _, s in answers])

    def features(self, q):
        """Return (np, na, qp, qa, links, pseek, aseek) using O(1) ops."""
        lo, hi, ps, start, end, sa, _ = q
        top = self.top
        l0 = 1 if lo < 1 else lo
        h0 = top if hi > top else hi
        wp = h0 - l0 + 1
        if wp < 0:
            wp = 0
        s0 = 1 if start < 1 else start
        e0 = top if end > top else end
        wa = e0 - s0 + 1
        if wa < 0:
            wa = 0
        inv_top = self.inv_top
        np_est = wp * self.dp
        na_est = wa * self.da
        ip = ps + SCORE_OFFSET
        if ip < 0:
            ip = 0
        elif ip > SCORE_MAX_IDX:
            ip = SCORE_MAX_IDX
        ia = sa + SCORE_OFFSET
        if ia < 0:
            ia = 0
        elif ia > SCORE_MAX_IDX:
            ia = SCORE_MAX_IDX
        qp = self.psurv[ip]
        qa = self.asurv[ia]
        links = na_est * wp * inv_top
        return (np_est, na_est, qp, qa, links, self.pseek, self.aseek)

    def costs(self, q):
        np_est, na_est, qp, qa, links, pseek, aseek = self.features(q)
        return (
            pseek + np_est + qp * (np_est * aseek + links),
            aseek + na_est + qa * links * pseek,
        )

    def ratio(self, q):
        p_cost, a_cost = self.costs(q)
        return p_cost / (a_cost if a_cost > 1e-9 else 1e-9)


def lite_ratio_from_features(feats):
    np_est, na_est, qp, qa, links, pseek, aseek = feats
    p_cost = pseek + np_est + qp * (np_est * aseek + links)
    a_cost = aseek + na_est + qa * links * pseek
    return p_cost / (a_cost if a_cost > 1e-9 else 1e-9)


def strong_ratio_from_features(feats, weights):
    np_est, na_est, qp, qa, links, pseek, aseek = feats
    w_pq, w_pl, w_aq, w_al = weights
    p_cost = pseek + np_est + qp * (w_pq * np_est * aseek + w_pl * links)
    a_cost = aseek + na_est + qa * (w_aq * na_est + w_al * links * pseek)
    return p_cost / (a_cost if a_cost > 1e-9 else 1e-9)


def _ratio_bin(ep, ea):
    """8-bin bucket for ep / ea using comparisons only (no division or log2)."""
    if ep <= ea:
        if ep <= 0.25 * ea:
            return 0 if ep <= 0.125 * ea else 1
        return 2 if ep <= 0.5 * ea else 3
    if ep <= 4.0 * ea:
        return 4 if ep <= 2.0 * ea else 5
    return 6 if ep <= 8.0 * ea else 7


def _surv_bin(prob):
    b = int(prob * 4.0)
    if b < 0:
        return 0
    return 3 if b > 3 else b


def _qdiff_bin(b_qp, b_qa):
    if b_qp < b_qa:
        return 0
    return 1 if b_qp == b_qa else 2


def table_bins(feats):
    np_est, na_est, qp, qa, _, pseek, aseek = feats
    return (_ratio_bin(pseek + np_est, aseek + na_est), _surv_bin(qp), _surv_bin(qa))


def _compile_regret_table(examples, min_count):
    """Build 3D (8x4x4) regret-weighted table with 2D -> 1D -> global fallback."""
    c3 = [0] * 128
    s3 = [0.0] * 128
    c2 = [0] * 24  # 8 * 3 using (b_r, sign(b_qp - b_qa))
    s2 = [0.0] * 24
    c1 = [0] * 8
    s1 = [0.0] * 8
    c0 = 0
    s0 = 0.0
    for feats, p_ns, a_ns in examples:
        br, bqp, bqa = table_bins(feats)
        diff = p_ns - a_ns
        idx3 = (br << 4) | (bqp << 2) | bqa
        c3[idx3] += 1
        s3[idx3] += diff
        idx2 = br * 3 + _qdiff_bin(bqp, bqa)
        c2[idx2] += 1
        s2[idx2] += diff
        c1[br] += 1
        s1[br] += diff
        c0 += 1
        s0 += diff
    default = 'P' if s0 <= 0.0 else 'A'
    table = [''] * 128
    levels = [0] * 128
    for br in range(8):
        for bqp in range(4):
            for bqa in range(4):
                idx3 = (br << 4) | (bqp << 2) | bqa
                qd = _qdiff_bin(bqp, bqa)
                idx2 = br * 3 + qd
                if c3[idx3] >= min_count:
                    table[idx3] = 'P' if s3[idx3] <= 0.0 else 'A'
                    levels[idx3] = 3
                elif c2[idx2] >= min_count:
                    table[idx3] = 'P' if s2[idx2] <= 0.0 else 'A'
                    levels[idx3] = 2
                elif c1[br] >= min_count:
                    table[idx3] = 'P' if s1[br] <= 0.0 else 'A'
                    levels[idx3] = 1
                else:
                    table[idx3] = default
                    levels[idx3] = 0
    return dict(
        min_count=min_count,
        table=tuple(table),
        levels=tuple(levels),
        level_cells=dict(Counter(levels)),
        populated_3d=sum(1 for c in c3 if c > 0),
        default=default,
    )


def table_predict_explicit(examples, min_count, feats):
    """Uncompiled hierarchical fallback for exact equality verification."""
    br, bqp, bqa = table_bins(feats)
    qd = _qdiff_bin(bqp, bqa)
    c3 = c2 = c1 = c0 = 0
    s3 = s2 = s1 = s0 = 0.0
    for f, p_ns, a_ns in examples:
        ebr, ebqp, ebqa = table_bins(f)
        diff = p_ns - a_ns
        c0 += 1
        s0 += diff
        if ebr == br:
            c1 += 1
            s1 += diff
            if _qdiff_bin(ebqp, ebqa) == qd:
                c2 += 1
                s2 += diff
                if ebqp == bqp and ebqa == bqa:
                    c3 += 1
                    s3 += diff
    if c3 >= min_count:
        return 'P' if s3 <= 0.0 else 'A'
    if c2 >= min_count:
        return 'P' if s2 <= 0.0 else 'A'
    if c1 >= min_count:
        return 'P' if s1 <= 0.0 else 'A'
    return 'P' if s0 <= 0.0 else 'A'


def fit_table(site_examples, min_counts=MIN_COUNTS):
    """Select min_count via leave-one-site-out CV on TRAIN only, then refit."""
    sites = sorted({site_idx for site_idx, *_ in site_examples})
    cv_ns = {}
    if len(sites) >= 2:
        for m in min_counts:
            loss = 0.0
            for hold in sites:
                tr = [(f, p, a) for s, f, p, a in site_examples if s != hold]
                model = _compile_regret_table(tr, m)
                tbl = model['table']
                for s, f, p, a in site_examples:
                    if s == hold:
                        br, bqp, bqa = table_bins(f)
                        loss += p if tbl[(br << 4) | (bqp << 2) | bqa] == 'P' else a
            cv_ns[str(m)] = loss
        best_m = min(min_counts, key=lambda m: (cv_ns[str(m)], m))
    else:
        best_m = min_counts[0]
    all_examples = [(f, p, a) for _, f, p, a in site_examples]
    spec = _compile_regret_table(all_examples, best_m)
    spec['cv_ns'] = cv_ns
    return spec


def fit_strong(examples, grid=STRONG_GRID, passes=2):
    """Coordinate descent on TRAIN only for the 4-weight cheap rule + tune()."""
    weights = [1.0, 1.0, 0.0, 1.0]

    def eval_weights(w):
        recs = [(strong_ratio_from_features(f, w), p, a) for f, p, a in examples]
        thr = tune(recs)
        loss = sum(p if r <= thr else a for r, p, a in recs)
        return loss, thr

    best_loss, best_thr = eval_weights(weights)
    base_loss, base_thr = best_loss, best_thr
    evals = 1
    for _ in range(passes):
        changed = False
        for dim in range(4):
            cur = weights[dim]
            for val in grid:
                if val == cur:
                    continue
                cand = list(weights)
                cand[dim] = val
                loss, thr = eval_weights(cand)
                evals += 1
                if loss < best_loss:
                    best_loss = loss
                    best_thr = thr
                    weights = cand
                    cur = val
                    changed = True
        if not changed:
            break
    return dict(
        weights=tuple(weights),
        threshold=best_thr,
        train_loss_ns=best_loss,
        baseline_loss_ns=base_loss,
        baseline_threshold=base_thr,
        evals=evals,
    )


class OrigPolicy:
    def __init__(self, stats, threshold):
        self.stats = stats
        self.threshold = threshold

    def choose(self, q):
        x = self.stats.features(q)
        ratio = x[0] / (x[1] if x[1] > 1e-9 else 1e-9)
        return 'P' if ratio <= self.threshold else 'A'


class LiteRulePolicy:
    def __init__(self, lite, threshold):
        self.top = lite.top
        self.inv_top = lite.inv_top
        self.dp = lite.dp
        self.da = lite.da
        self.pseek = lite.pseek
        self.aseek = lite.aseek
        self.psurv = lite.psurv
        self.asurv = lite.asurv
        self.threshold = threshold

    def choose(self, q):
        lo, hi, ps, start, end, sa, _ = q
        top = self.top
        l0 = 1 if lo < 1 else lo
        h0 = top if hi > top else hi
        wp = h0 - l0 + 1
        if wp < 0:
            wp = 0
        s0 = 1 if start < 1 else start
        e0 = top if end > top else end
        wa = e0 - s0 + 1
        if wa < 0:
            wa = 0
        np_est = wp * self.dp
        na_est = wa * self.da
        ip = ps + SCORE_OFFSET
        if ip < 0:
            ip = 0
        elif ip > SCORE_MAX_IDX:
            ip = SCORE_MAX_IDX
        ia = sa + SCORE_OFFSET
        if ia < 0:
            ia = 0
        elif ia > SCORE_MAX_IDX:
            ia = SCORE_MAX_IDX
        qp = self.psurv[ip]
        qa = self.asurv[ia]
        links = na_est * wp * self.inv_top
        pseek = self.pseek
        aseek = self.aseek
        p_cost = pseek + np_est + qp * (np_est * aseek + links)
        a_cost = aseek + na_est + qa * links * pseek
        ratio = p_cost / (a_cost if a_cost > 1e-9 else 1e-9)
        return 'P' if ratio <= self.threshold else 'A'


class TablePolicy:
    def __init__(self, lite, table):
        self.top = lite.top
        self.dp = lite.dp
        self.da = lite.da
        self.pseek = lite.pseek
        self.aseek = lite.aseek
        self.psurv = lite.psurv
        self.asurv = lite.asurv
        self.table = tuple(table)

    def choose(self, q):
        lo, hi, ps, start, end, sa, _ = q
        top = self.top
        l0 = 1 if lo < 1 else lo
        h0 = top if hi > top else hi
        wp = h0 - l0 + 1
        if wp < 0:
            wp = 0
        s0 = 1 if start < 1 else start
        e0 = top if end > top else end
        wa = e0 - s0 + 1
        if wa < 0:
            wa = 0
        ep = self.pseek + wp * self.dp
        ea = self.aseek + wa * self.da
        if ep <= ea:
            if ep <= 0.25 * ea:
                br = 0 if ep <= 0.125 * ea else 1
            else:
                br = 2 if ep <= 0.5 * ea else 3
        elif ep <= 4.0 * ea:
            br = 4 if ep <= 2.0 * ea else 5
        else:
            br = 6 if ep <= 8.0 * ea else 7
        ip = ps + SCORE_OFFSET
        if ip < 0:
            ip = 0
        elif ip > SCORE_MAX_IDX:
            ip = SCORE_MAX_IDX
        ia = sa + SCORE_OFFSET
        if ia < 0:
            ia = 0
        elif ia > SCORE_MAX_IDX:
            ia = SCORE_MAX_IDX
        bqp = int(self.psurv[ip] * 4.0)
        if bqp < 0:
            bqp = 0
        elif bqp > 3:
            bqp = 3
        bqa = int(self.asurv[ia] * 4.0)
        if bqa < 0:
            bqa = 0
        elif bqa > 3:
            bqa = 3
        return self.table[(br << 4) | (bqp << 2) | bqa]


class StrongRulePolicy:
    def __init__(self, lite, weights, threshold):
        self.top = lite.top
        self.inv_top = lite.inv_top
        self.dp = lite.dp
        self.da = lite.da
        self.pseek = lite.pseek
        self.aseek = lite.aseek
        self.psurv = lite.psurv
        self.asurv = lite.asurv
        self.w_pq, self.w_pl, self.w_aq, self.w_al = weights
        self.threshold = threshold

    def choose(self, q):
        lo, hi, ps, start, end, sa, _ = q
        top = self.top
        l0 = 1 if lo < 1 else lo
        h0 = top if hi > top else hi
        wp = h0 - l0 + 1
        if wp < 0:
            wp = 0
        s0 = 1 if start < 1 else start
        e0 = top if end > top else end
        wa = e0 - s0 + 1
        if wa < 0:
            wa = 0
        np_est = wp * self.dp
        na_est = wa * self.da
        ip = ps + SCORE_OFFSET
        if ip < 0:
            ip = 0
        elif ip > SCORE_MAX_IDX:
            ip = SCORE_MAX_IDX
        ia = sa + SCORE_OFFSET
        if ia < 0:
            ia = 0
        elif ia > SCORE_MAX_IDX:
            ia = SCORE_MAX_IDX
        qp = self.psurv[ip]
        qa = self.asurv[ia]
        links = na_est * wp * self.inv_top
        pseek = self.pseek
        aseek = self.aseek
        p_cost = pseek + np_est + qp * (self.w_pq * np_est * aseek + self.w_pl * links)
        a_cost = aseek + na_est + qa * (self.w_aq * na_est + self.w_al * links * pseek)
        ratio = p_cost / (a_cost if a_cost > 1e-9 else 1e-9)
        return 'P' if ratio <= self.threshold else 'A'


def _verify_policy_equality(orig_stats, lite_stats, policies, panel):
    """Assert fast choose(q) matches unfolded reference expressions exactly."""
    orig_thr = policies['orig_rule'].threshold
    lite_thr = policies['lite_rule'].threshold
    tbl = policies['lite_table'].table
    strong_w = (
        policies['strong_rule'].w_pq,
        policies['strong_rule'].w_pl,
        policies['strong_rule'].w_aq,
        policies['strong_rule'].w_al,
    )
    strong_thr = policies['strong_rule'].threshold
    for q in panel:
        ox = orig_stats.features(q)
        oratio = ox[0] / max(ox[1], 1e-9)
        expected_orig = 'P' if oratio <= orig_thr else 'A'
        assert policies['orig_rule'].choose(q) == expected_orig
        lf = lite_stats.features(q)
        lratio = lite_ratio_from_features(lf)
        assert lratio == lite_stats.ratio(q)
        assert policies['lite_rule'].choose(q) == ('P' if lratio <= lite_thr else 'A')
        br, bqp, bqa = table_bins(lf)
        assert policies['lite_table'].choose(q) == tbl[(br << 4) | (bqp << 2) | bqa]
        sratio = strong_ratio_from_features(lf, strong_w)
        assert policies['strong_rule'].choose(q) == ('P' if sratio <= strong_thr else 'A')


def collect_train(site_rows, n=TRAIN_N, seed_base=TRAIN_SEED_BASE):
    """Build TRAIN snapshots, precompute orig/lite features, collect P/A labels."""
    timings = Counter()
    orig_train = []
    lite_site_examples = []
    saved_records = []
    train_meta = {}
    for i, (site, rows) in enumerate(site_rows):
        seed = seed_base + i
        t = clock()
        snap = Snapshot(rows)
        db_build = clock() - t
        timings['train_db_build_ns'] += db_build

        t = clock()
        orig_stats = Stats(snap.questions, snap.answers)
        orig_setup = clock() - t
        timings['train_orig_stats_ns'] += orig_setup

        t = clock()
        lite_stats = LiteStats(snap.questions, snap.answers)
        lite_setup = clock() - t
        timings['train_lite_stats_ns'] += lite_setup

        panel = queries(rows, n, seed)

        t = clock()
        orig_ratios = []
        for q in panel:
            x = orig_stats.features(q)
            orig_ratios.append(x[0] / max(x[1], 1e-9))
        orig_feat_ns = clock() - t
        timings['train_orig_feature_ns'] += orig_feat_ns

        t = clock()
        lite_feats = [lite_stats.features(q) for q in panel]
        lite_feat_ns = clock() - t
        timings['train_lite_feature_ns'] += lite_feat_ns

        rng = random.Random(seed + 100)
        label_ns = 0
        for q, oratio, lf in zip(panel, orig_ratios, lite_feats):
            order = ['P', 'A']
            rng.shuffle(order)
            counts = set()
            pair = {}
            for k in order:
                t = clock()
                val = snap.run(k, q)
                dt = clock() - t
                label_ns += dt
                pair[k] = dt
                counts.add(val)
            if len(counts) != 1:
                raise ValueError((site, q, counts))
            p_ns, a_ns = pair['P'], pair['A']
            orig_train.append((oratio, p_ns, a_ns))
            lite_site_examples.append((i, lf, p_ns, a_ns))
            saved_records.append([i, oratio, list(lf), p_ns, a_ns])
        timings['train_label_ns'] += label_ns
        snap.db.close()
        train_meta[site] = dict(
            seed=seed,
            queries=digest(panel),
            db_build_ns=db_build,
            orig_stats_ns=orig_setup,
            lite_stats_ns=lite_setup,
            orig_feature_ns=orig_feat_ns,
            lite_feature_ns=lite_feat_ns,
            label_ns=label_ns,
        )
    return orig_train, lite_site_examples, saved_records, dict(timings), train_meta


def fit_all(orig_train, lite_site_examples):
    """Fit all four selectors on TRAIN only, charging each fit separately."""
    t = clock()
    orig_threshold = tune(orig_train)
    orig_fit_ns = clock() - t

    lite_recs = [(lite_ratio_from_features(f), p, a) for _, f, p, a in lite_site_examples]
    t = clock()
    lite_threshold = tune(lite_recs)
    lite_fit_ns = clock() - t

    t = clock()
    table_spec = fit_table(lite_site_examples)
    table_fit_ns = clock() - t

    lite_flat = [(f, p, a) for _, f, p, a in lite_site_examples]
    t = clock()
    strong_spec = fit_strong(lite_flat)
    strong_fit_ns = clock() - t

    params = dict(
        orig_rule=dict(threshold=orig_threshold, fit_ns=orig_fit_ns),
        lite_rule=dict(threshold=lite_threshold, fit_ns=lite_fit_ns),
        lite_table=dict(
            min_count=table_spec['min_count'],
            table=list(table_spec['table']),
            levels=list(table_spec['levels']),
            level_cells=table_spec['level_cells'],
            populated_3d=table_spec['populated_3d'],
            default=table_spec['default'],
            cv_ns=table_spec['cv_ns'],
            fit_ns=table_fit_ns,
        ),
        strong_rule=dict(
            weights=list(strong_spec['weights']),
            threshold=strong_spec['threshold'],
            train_loss_ns=strong_spec['train_loss_ns'],
            baseline_loss_ns=strong_spec['baseline_loss_ns'],
            baseline_threshold=strong_spec['baseline_threshold'],
            evals=strong_spec['evals'],
            fit_ns=strong_fit_ns,
        ),
    )
    return params


def measure_site(rows, n, seed, params, repeats=2):
    """Measure all policies with actual inference + SQL in counterbalanced order."""
    t = clock()
    snap = Snapshot(rows)
    db_build_ns = clock() - t

    t = clock()
    orig_stats = Stats(snap.questions, snap.answers)
    orig_stats_ns = clock() - t

    t = clock()
    lite_stats = LiteStats(snap.questions, snap.answers)
    lite_stats_ns = clock() - t

    panel = queries(rows, n, seed)
    plans = {k: [r[3] for r in snap.db.execute('EXPLAIN QUERY PLAN ' + sql, panel[0])]
             for k, sql in SQL.items()}
    policies = dict(
        orig_rule=OrigPolicy(orig_stats, params['orig_rule']['threshold']),
        lite_rule=LiteRulePolicy(lite_stats, params['lite_rule']['threshold']),
        lite_table=TablePolicy(lite_stats, params['lite_table']['table']),
        strong_rule=StrongRulePolicy(
            lite_stats, params['strong_rule']['weights'], params['strong_rule']['threshold']
        ),
    )
    _verify_policy_equality(orig_stats, lite_stats, policies, panel)

    rng = random.Random(seed + 100)
    records = []
    for q in panel:
        order = list(POLICIES)
        rng.shuffle(order)
        reps = []
        counts = set()
        for _ in range(repeats):
            row = {}
            for k in order:
                if k in policies:
                    pol = policies[k]
                    t0 = clock()
                    choice = pol.choose(q)
                    t1 = clock()
                    val = snap.run(choice, q)
                    t2 = clock()
                    row[k] = [choice, t1 - t0, t2 - t1, t2 - t0]
                else:
                    t0 = clock()
                    val = snap.run(k, q)
                    t1 = clock()
                    row[k] = [k, 0, t1 - t0, t1 - t0]
                counts.add(val)
            reps.append(row)
            order.reverse()
        if len(counts) != 1:
            raise ValueError((q, counts))
        # Record exact reference choices for independent equality auditing.
        ox = orig_stats.features(q)
        oratio = ox[0] / max(ox[1], 1e-9)
        lf = lite_stats.features(q)
        refs = dict(
            orig_rule='P' if oratio <= params['orig_rule']['threshold'] else 'A',
            lite_rule='P' if lite_ratio_from_features(lf) <= params['lite_rule']['threshold'] else 'A',
            lite_table=params['lite_table']['table'][
                (table_bins(lf)[0] << 4) | (table_bins(lf)[1] << 2) | table_bins(lf)[2]
            ],
            strong_rule='P' if strong_ratio_from_features(
                lf, params['strong_rule']['weights']
            ) <= params['strong_rule']['threshold'] else 'A',
        )
        for k, exp in refs.items():
            for rep in reps:
                assert rep[k][0] == exp, (q, k, rep[k][0], exp)
        records.append([list(q), counts.pop(), reps, [oratio, refs]])
    snap.db.close()
    meta = dict(
        seed=seed,
        queries=digest(panel),
        db_build_ns=db_build_ns,
        orig_stats_ns=orig_stats_ns,
        lite_stats_ns=lite_stats_ns,
        plans=plans,
        nonempty=sum(1 for r in records if r[1] > 0),
    )
    return records, meta


def aggregate_site(records):
    """Average counterbalanced repetitions per policy plus replay/min diagnostics."""
    totals = {k: Counter() for k in POLICIES}
    choices = {k: Counter() for k in SELECTORS}
    agreements = 0
    rep_diff = {k: [0.0, 0.0] for k in POLICIES}
    diag = Counter()
    repeats = len(records[0][2])
    assert repeats == 2
    for q, count, pair, _ in records:
        assert len(pair) == 2
        p0, a0 = pair[0]['P'][3], pair[0]['A'][3]
        p1, a1 = pair[1]['P'][3], pair[1]['A'][3]
        if (p0 <= a0) == (p1 <= a1):
            agreements += 1
        for j, rep in enumerate(pair):
            other = pair[1 - j]
            for k in POLICIES:
                choice, infer_ns, sql_ns, total_ns = rep[k]
                totals[k]['infer_ns'] += infer_ns
                totals[k]['sql_ns'] += sql_ns
                totals[k]['total_ns'] += total_ns
                rep_diff[k][j] += total_ns
                if k in SELECTORS:
                    choices[k][choice] += 1
            pick = 'P' if other['P'][3] <= other['A'][3] else 'A'
            diag['replay_sql_ns'] += rep[pick][3]
            diag['minimum_sql_ns'] += min(rep['P'][3], rep['A'][3])
    out = {k: {m: v / repeats for m, v in totals[k].items()} for k in POLICIES}
    choice_out = {k: {p: c / repeats for p, c in choices[k].items()} for k in SELECTORS}
    diag_out = {m: v / repeats for m, v in diag.items()}
    diag_out['pa_agreements'] = agreements
    diag_out['rep_total_ns'] = rep_diff
    return out, choice_out, diag_out


def deployment_costs(site_metas, train_timings, params, agg_policies):
    """Break down one-deployment costs separately: build, stats, train, fit, loop."""
    db_build_ns = sum(m['db_build_ns'] for m in site_metas.values())
    orig_stats_ns = sum(m['orig_stats_ns'] for m in site_metas.values())
    lite_stats_ns = sum(m['lite_stats_ns'] for m in site_metas.values())

    per_policy = {}
    for k in POLICIES:
        infer_ns = agg_policies[k]['infer_ns']
        sql_ns = agg_policies[k]['sql_ns']
        loop_ns = agg_policies[k]['total_ns']
        if k == 'orig_rule':
            stats_ns = orig_stats_ns
            tr_build = train_timings['train_db_build_ns']
            tr_stats = train_timings['train_orig_stats_ns']
            tr_feat = train_timings['train_orig_feature_ns']
            tr_label = train_timings['train_label_ns']
            fit_ns = params[k]['fit_ns']
        elif k in LITE_SELECTORS:
            stats_ns = lite_stats_ns
            tr_build = train_timings['train_db_build_ns']
            tr_stats = train_timings['train_lite_stats_ns']
            tr_feat = train_timings['train_lite_feature_ns']
            tr_label = train_timings['train_label_ns']
            fit_ns = params[k]['fit_ns']
        else:
            stats_ns = 0.0
            tr_build = 0.0
            tr_stats = 0.0
            tr_feat = 0.0
            tr_label = 0.0
            fit_ns = 0.0
        serving_fixed = db_build_ns + stats_ns
        offline_fixed = tr_build + tr_stats + tr_feat + tr_label + fit_ns
        per_policy[k] = dict(
            db_build_ns=db_build_ns,
            stats_setup_ns=stats_ns,
            train_db_build_ns=tr_build,
            train_stats_setup_ns=tr_stats,
            train_feature_ns=tr_feat,
            train_label_ns=tr_label,
            fit_ns=fit_ns,
            serving_fixed_ns=serving_fixed,
            offline_fixed_ns=offline_fixed,
            all_fixed_ns=serving_fixed + offline_fixed,
            infer_ns=infer_ns,
            sql_ns=sql_ns,
            loop_ns=loop_ns,
            serving_total_ns=serving_fixed + loop_ns,
            full_deploy_ns=serving_fixed + offline_fixed + loop_ns,
        )
    return per_policy


def sensitivity_tables(deploy, n_queries):
    """Amortization over query volume and repeated-query decision caching."""
    horizon = {}
    for mult in (1, 10, 100, 1000):
        nq = n_queries * mult
        horizon[str(nq)] = {
            k: dict(
                serving_ns_per_q=(d['serving_fixed_ns'] + mult * d['loop_ns']) / nq,
                full_ns_per_q=(d['all_fixed_ns'] + mult * d['loop_ns']) / nq,
            )
            for k, d in deploy.items()
        }
    repeat_cache = {}
    for reps in (1, 2, 10, 100):
        repeat_cache[str(reps)] = {
            k: dict(
                infer_per_q_ns=d['infer_ns'] / (n_queries * reps),
                sql_per_q_ns=d['sql_ns'] / n_queries,
                loop_per_q_ns=(d['infer_ns'] / reps + d['sql_ns']) / n_queries,
            )
            for k, d in deploy.items()
        }
    breakeven = {}
    for cand in ('orig_rule', 'lite_rule', 'lite_table', 'strong_rule'):
        breakeven[cand] = {}
        for ref in ('native', 'orig_rule'):
            if cand == ref:
                continue
            rate_save = (deploy[ref]['loop_ns'] - deploy[cand]['loop_ns']) / n_queries
            if rate_save > 0:
                srv_diff = deploy[cand]['serving_fixed_ns'] - deploy[ref]['serving_fixed_ns']
                full_diff = deploy[cand]['all_fixed_ns'] - deploy[ref]['all_fixed_ns']
                breakeven[cand][ref] = dict(
                    loop_save_ns_per_q=rate_save,
                    serving_queries=max(0.0, srv_diff / rate_save),
                    full_deploy_queries=max(0.0, full_diff / rate_save),
                )
            else:
                breakeven[cand][ref] = dict(
                    loop_save_ns_per_q=rate_save,
                    serving_queries=None,
                    full_deploy_queries=None,
                )
    return dict(horizon=horizon, repeat_cache=repeat_cache, breakeven=breakeven)


def pilot_lite(sources):
    """Run the fresh TRAIN + PILOT cheap-inference experiment (no TEST data)."""
    allowed = set(TRAIN + PILOT)
    assert set(sources).issubset(allowed) and allowed.issubset(sources), (
        'Only TRAIN and PILOT sites are allowed'
    )
    train_rows = [(site, read(site, sources)) for site in TRAIN]
    orig_train, lite_site_examples, saved_train, train_timings, train_meta = collect_train(
        train_rows, TRAIN_N, TRAIN_SEED_BASE
    )
    params = fit_all(orig_train, lite_site_examples)

    site_metas = {}
    site_policies = {}
    site_choices = {}
    site_diag = {}
    agg_policies = {k: Counter() for k in POLICIES}
    agg_choices = {k: Counter() for k in SELECTORS}
    agg_diag = Counter()

    for i, site in enumerate(PILOT):
        rows = read(site, sources)
        records, meta = measure_site(rows, PILOT_N, PILOT_SEED_BASE + i, params, repeats=2)
        pol, ch, dg = aggregate_site(records)
        site_metas[site] = meta
        site_policies[site] = pol
        site_choices[site] = ch
        site_diag[site] = dg
        for k in POLICIES:
            agg_policies[k].update(pol[k])
        for k in SELECTORS:
            agg_choices[k].update(ch[k])
        for m in ('replay_sql_ns', 'minimum_sql_ns', 'pa_agreements'):
            agg_diag[m] += dg[m]
        (OUT / f'{site}.json').write_text(json.dumps(records))

    (OUT / 'train_records.json').write_text(json.dumps(saved_train))
    agg_pol_dict = {k: dict(v) for k, v in agg_policies.items()}
    deploy = deployment_costs(site_metas, train_timings, params, agg_pol_dict)
    total_q = PILOT_N * len(PILOT)
    sens = sensitivity_tables(deploy, total_q)

    summary = dict(
        sqlite=sqlite3.sqlite_version,
        seeds=dict(train_base=TRAIN_SEED_BASE, pilot_base=PILOT_SEED_BASE,
                   train_n=TRAIN_N, pilot_n=PILOT_N),
        train_sites=list(TRAIN),
        pilot_sites=list(PILOT),
        train_timings=train_timings,
        train_meta=train_meta,
        params=params,
        sites={
            site: dict(
                meta=site_metas[site],
                policies=site_policies[site],
                choices=site_choices[site],
                diag=site_diag[site],
            )
            for site in PILOT
        },
        aggregate=dict(
            policies=agg_pol_dict,
            choices={k: dict(v) for k, v in agg_choices.items()},
            diag=dict(agg_diag),
        ),
        deployment=deploy,
        sensitivity=sens,
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('orig_thr', params['orig_rule']['threshold'],
          'lite_thr', params['lite_rule']['threshold'],
          'table_m', params['lite_table']['min_count'],
          'strong', params['strong_rule']['weights'], params['strong_rule']['threshold'],
          flush=True)
    for k in POLICIES:
        d = deploy[k]
        print(k, 'loop_ms', round(d['loop_ns'] / 1e6, 3),
              'infer_ms', round(d['infer_ns'] / 1e6, 3),
              'sql_ms', round(d['sql_ns'] / 1e6, 3),
              'srv_ms', round(d['serving_total_ns'] / 1e6, 3),
              'full_ms', round(d['full_deploy_ns'] / 1e6, 3), flush=True)


def audit_lite(root):
    """Independently recompute all fits, choices, sums, and sensitivities."""
    root = Path(root)
    summary = json.loads((root / 'summary.json').read_text())
    train_saved = json.loads((root / 'train_records.json').read_text())
    assert set(summary['train_sites']) == set(TRAIN)
    assert set(summary['pilot_sites']) == set(PILOT)
    assert len(train_saved) == len(TRAIN) * summary['seeds']['train_n']

    # Re-verify every fit on TRAIN only.
    orig_train = [(r[1], r[3], r[4]) for r in train_saved]
    lite_site = [(r[0], tuple(r[2]), r[3], r[4]) for r in train_saved]
    re_orig_thr = tune(orig_train)
    assert re_orig_thr == summary['params']['orig_rule']['threshold']

    lite_recs = [(lite_ratio_from_features(f), p, a) for _, f, p, a in lite_site]
    re_lite_thr = tune(lite_recs)
    assert re_lite_thr == summary['params']['lite_rule']['threshold']

    re_tbl = fit_table(lite_site)
    assert re_tbl['min_count'] == summary['params']['lite_table']['min_count']
    assert list(re_tbl['table']) == summary['params']['lite_table']['table']
    assert list(re_tbl['levels']) == summary['params']['lite_table']['levels']
    assert re_tbl['cv_ns'] == summary['params']['lite_table']['cv_ns']

    re_strong = fit_strong([(f, p, a) for _, f, p, a in lite_site])
    assert list(re_strong['weights']) == summary['params']['strong_rule']['weights']
    assert re_strong['threshold'] == summary['params']['strong_rule']['threshold']

    # Re-verify PILOT records, query digests, exact equality, and sums.
    site_metas = {}
    agg_pol = {k: Counter() for k in POLICIES}
    agg_choices = {k: Counter() for k in SELECTORS}
    agg_diag = Counter()
    for site in PILOT:
        sdata = summary['sites'][site]
        meta = sdata['meta']
        rows = json.loads((root / f'{site}.json').read_text())
        panel = [tuple(r[0]) for r in rows]
        assert digest(panel) == meta['queries']
        assert len(set(panel)) == len(panel) == summary['seeds']['pilot_n']
        assert sum(1 for r in rows if r[1] > 0) == meta['nonempty']
        for q, count, pair, ref_pair in rows:
            oratio, refs = ref_pair
            assert count >= 0 and len(pair) == 2
            assert refs['orig_rule'] == ('P' if oratio <= re_orig_thr else 'A')
            for rep in pair:
                assert set(rep) == set(POLICIES)
                for k in POLICIES:
                    ch, inf_ns, sql_ns, tot_ns = rep[k]
                    assert inf_ns >= 0 and sql_ns > 0 and tot_ns == inf_ns + sql_ns
                    if k in SELECTORS:
                        assert ch == refs[k]
                    else:
                        assert ch == k and inf_ns == 0
        pol, ch, dg = aggregate_site(rows)
        assert pol == sdata['policies']
        assert ch == sdata['choices']
        assert dg == sdata['diag']
        site_metas[site] = meta
        for k in POLICIES:
            agg_pol[k].update(pol[k])
        for k in SELECTORS:
            agg_choices[k].update(ch[k])
        for m in ('replay_sql_ns', 'minimum_sql_ns', 'pa_agreements'):
            agg_diag[m] += dg[m]

    agg_pol_dict = {k: dict(v) for k, v in agg_pol.items()}
    assert agg_pol_dict == summary['aggregate']['policies']
    assert {k: dict(v) for k, v in agg_choices.items()} == summary['aggregate']['choices']
    assert dict(agg_diag) == summary['aggregate']['diag']

    re_deploy = deployment_costs(
        site_metas, summary['train_timings'], summary['params'], agg_pol_dict
    )
    assert re_deploy == summary['deployment']
    re_sens = sensitivity_tables(re_deploy, summary['seeds']['pilot_n'] * len(PILOT))
    assert re_sens == summary['sensitivity']

    # Also verify query panels are disjoint from first pilot (if present).
    old_pilot = root.parent / 'pilot.json'
    disjoint_from_first = None
    if old_pilot.exists():
        old = json.loads(old_pilot.read_text())
        disjoint_from_first = {}
        for site in TRAIN:
            disjoint_from_first[site] = (
                summary['train_meta'][site]['queries'] != old['sites'][site]['queries']
            )
        for site in PILOT:
            disjoint_from_first[site] = (
                summary['sites'][site]['meta']['queries'] != old['sites'][site]['queries']
            )
        assert all(disjoint_from_first.values())

    report = dict(
        verified=True,
        disjoint_from_first_pilot=disjoint_from_first,
        deployment=re_deploy,
        diag=dict(agg_diag),
        choices={k: dict(v) for k, v in agg_choices.items()},
        sensitivity=re_sens,
    )
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
