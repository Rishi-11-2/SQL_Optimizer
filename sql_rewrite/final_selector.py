"""Final SQL learned join-order selector experiment on 100,000 unique queries.

Trains a compact pure-Python compiled cost-sensitive decision tree (`cost_tree`)
on 8 TRAIN sites only, excludes the 2 PILOT sites, and evaluates on 10 held-out
arrival TEST sites (10,000 globally unique 7-tuples each = 100,000 total) in
two full counterbalanced reversed passes with strict exact result equality.
"""
import base64
from bisect import bisect_right
from collections import Counter
import gzip
import hashlib
import json
from math import exp, log
from pathlib import Path
import random
import sqlite3
from time import perf_counter_ns as clock

from .arrival import OUT, digest
from .arrival_sources import PILOT, TEST, TRAIN
from .sibling import SQL, Snapshot, queries, tune
from .sibling_lite import (
    MIN_COUNTS,
    SCORE_MAX_IDX,
    SCORE_OFFSET,
    LiteStats,
    fit_table,
    lite_ratio_from_features,
    table_bins,
)

# Exact SHA-256 digests of prior sibling panels (verified in Stage 0 for exclusion).
PREV_P1_DIGESTS = {
    '3dprinting': 'a77abd026ae79371ce1fdaab8104ab2106c191ee07aba93ecfc87fa95d541cd4',
    'astronomy': '9818095abb0c7ccb5d53b95a1f8f858b3142f7e87b533a578297738005924823',
    'devops': '7c3323e194b59c75b10de7a96e503ff1cf719fce77232e7e41d4180aa92da9e1',
    'anime': '64e1e3e0ed44e50d50324be036c05d45a9fd3c0c6b8766bb1e4fd799b93dc2d4',
    'bioinformatics': '363a857b0bf79c1059ef500a97e542ef17126d70ec2c23653d704d9a5d5f6a24',
    'engineering': 'b47b6ec3ac74e5234bde31dd55e1fda47b134c34c8f79137b2b970a499b60d22',
    'economics': 'ef559510f68ce96b66dd5a9c4bfffb8daed0e288dc528367f8dfec255c64ca1d',
    'chinese': 'ec27389a8bca29364d60c62fdb3cada9bade70f3fa6ce91375a1631ca01ba343',
    'ham': 'a335cf4a527c76ed0ac8b52b600120d21c60ebec9c2009d68ed23f595be59628',
    'cogsci': '5994599483dfdf4b2db7c69e5fcd8f21ca82a11fc15f8f54dce7ad38ca404013',
}
PREV_P2_TRAIN_DIGESTS = {
    '3dprinting': '086274fd38e5c7b9b7fa9745ff70dee6c048706e43e79120b3ff504dc207f438',
    'astronomy': '3fa99d2b4a41780c6a283572e5ee764d16cda107a3cba1f7f38a82887e89849b',
    'devops': '91a5362ad422907327ed8ce94450ded5a76ee596145c968e88168728f41da354',
    'anime': '793cbb8774dfd146b6730d46319c38c6a430967b27b48a5773a083fbf19dd323',
    'bioinformatics': '8833e6d425e6aafb87295fb9d98392380207d017feced61f9b75e1ba188925dc',
    'engineering': '95fbafdea99ecc03a21a93fbfd697df6c62622ee7a9067ece8f773bef22b6b3b',
    'economics': 'b6e34c2bd530380e0acd5ca3f3a100f6f253d8c8d5454519c36ad7be5c1c3983',
    'chinese': 'f96f49cc4e49b7757a2e7daa4539726dd6731317b7cbba3d9eaaf3d06faca648',
}
PREV_P2_PILOT_DIGESTS = {
    'ham': '48c7514521ec62fb7fba800c2332b56367c69d0162f30d9689fe4871f4fc2bec',
    'cogsci': 'b82399ff9069db600f9c9fabd48d9d3aa3acd1a673c465a3d198881c6f7824f7',
}

TRAIN_N = 512
TRAIN_REPS = 2
TEST_N = 10000
TEST_REPS = 2
TRAIN_SEED_BASE = 980100
TEST_SEED_BASE = 990100
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_AUDIT_SEED = 20261223
BOOTSTRAP_REPS = 10000

POLICIES = ('P', 'A', 'native', 'cheap_ratio', 'strong_rule', 'prev_table', 'cost_tree')
SELECTORS = ('cheap_ratio', 'strong_rule', 'prev_table', 'cost_tree')
TUNED_RULES = ('cheap_ratio', 'strong_rule')
BASELINES_ALL = ('P', 'A', 'native', 'cheap_ratio', 'strong_rule')

STRONG_W_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
STRONG_OV_GRID = (0.0, 0.5, 1.0)
TREE_CRITERIA = ('regret', 'weighted_gini')
TREE_DEPTHS = (2, 3, 4, 5)
TREE_MIN_LEAVES = (24, 48, 96)
TREE_BINS = 24

FEATURE_NAMES = (
    'log_p_over_a',       # 0: log((p_work + 1e-6) / (a_work + 1e-6))
    'log_p_over_a_orig',  # 1: log((p_work + 1e-6) / (a_work_orig + 1e-6))
    'log_ep_over_ea',     # 2: log((ep + 1e-6) / (ea + 1e-6))
    'log_npp_over_nap',   # 3: log((np_pass + 1.0) / (na_pass + 1.0))
    'log_npp_over_na',    # 4: log((np_pass + 1.0) / (na_est + 1.0))
    'log_np_over_nap',    # 5: log((np_est + 1.0) / (na_pass + 1.0))
    'log_probe_ratio',    # 6: log((np_pass * aseek + 1.0) / (na_pass * pseek + 1.0))
    'log_qp_over_qa',     # 7: log((qp + 1e-4) / (qa + 1e-4))
    'log_wp_over_wa',     # 8: log((wp + 1.0) / (wa + 1.0))
    'np_est',             # 9
    'na_est',             # 10
    'qp',                 # 11
    'qa',                 # 12
    'ov_frac_p',          # 13: ov / max(wp, 1)
    'ov_frac_a',          # 14: ov / max(wa, 1)
    'a_after_p',          # 15: 1.0 if (wp > 0 and wa > 0 and e0 >= l0) else 0.0
)
LOG_FEATURE_IDS = frozenset(range(9))


class GuardedReader:
    """Enforces strict phase separation and logs every site file opened."""

    def __init__(self, sources):
        self.sources = sources
        self.phase = 'prep'
        self.log = []

    def set_phase(self, phase):
        allowed_order = ('prep', 'train', 'test', 'done')
        assert allowed_order.index(phase) >= allowed_order.index(self.phase), (
            f'Invalid phase transition {self.phase} -> {phase}'
        )
        self.phase = phase

    def read_site(self, name):
        if self.phase == 'prep':
            assert name in TRAIN or name in PILOT, f'Forbidden prep read: {name}'
        elif self.phase == 'train':
            assert name in TRAIN, f'Forbidden train read: {name}'
        elif self.phase == 'test':
            assert name in TEST, f'Forbidden test read: {name}'
        else:
            raise AssertionError(f'Reads forbidden in phase {self.phase}')
        f = next(Path('/kaggle/input').rglob(name + '.posts'))
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == self.sources[name]['numeric_sha'], f'SHA mismatch for {name}'
        rows = json.loads(data)
        self.log.append(dict(phase=self.phase, site=name, numeric_sha=sha, rows=len(rows)))
        return rows


def generate_unique_panel(rows, n, seed, excluded):
    """Exact same distribution as sibling.queries, rejecting any duplicate tuple."""
    top = rows[-1][0]
    rng = random.Random(seed)
    panel = []
    panel_set = set()
    max_attempts = n * 50
    attempts = 0
    while len(panel) < n:
        if attempts >= max_attempts:
            raise ValueError(f'Insufficient unique parameters: {len(panel)}/{n}')
        attempts += 1
        center = rng.randint(1, top)
        wp = max(1, round(top * 10 ** rng.uniform(-2.6, -0.5)))
        lo = max(1, min(top - wp + 1, center - rng.randrange(wp)))
        hi = lo + wp - 1
        anchor = center if rng.getrandbits(1) else rng.randint(1, top)
        wa = max(1, round(top * 10 ** rng.uniform(-2.6, -0.5)))
        start = max(1, min(top - wa + 1, anchor - rng.randrange(wa)))
        end = start + wa - 1
        q = (
            lo, hi, rng.choice((-1, 0, 1, 2, 5, 10)),
            start, end, rng.choice((-1, 0, 1, 2, 5, 10)),
            rng.choice((-1, 0, 1, 2, 5, 10)),
        )
        if q in excluded or q in panel_set:
            continue
        panel_set.add(q)
        panel.append(q)
    excluded.update(panel_set)
    return panel, attempts - n


def window_geom(top, q):
    """Cheap O(1) clamped widths, overlap width, and causal order flag."""
    lo, hi, _, start, end, _, _ = q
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
    ol = l0 if l0 > s0 else s0
    oh = h0 if h0 < e0 else e0
    ov = oh - ol + 1
    if ov < 0:
        ov = 0
    a_after_p = 1.0 if (wp > 0 and wa > 0 and e0 >= l0) else 0.0
    return wp, wa, ov, a_after_p


def tree_features_from_base(lf, wp, wa, ov, a_after_p):
    """Compute the 16-feature vector from LiteStats 7-tuple and window geometry."""
    np_est, na_est, qp, qa, links, pseek, aseek = lf
    ep = pseek + np_est
    ea = aseek + na_est
    np_pass = np_est * qp
    na_pass = na_est * qa
    p_work = ep + np_pass * aseek + qp * links
    a_work = ea + na_pass * pseek
    a_work_orig = ea + qa * links * pseek
    wpd = wp if wp > 0 else 1
    wad = wa if wa > 0 else 1
    return (
        log((p_work + 1e-6) / (a_work + 1e-6)),
        log((p_work + 1e-6) / (a_work_orig + 1e-6)),
        log((ep + 1e-6) / (ea + 1e-6)),
        log((np_pass + 1.0) / (na_pass + 1.0)),
        log((np_pass + 1.0) / (na_est + 1.0)),
        log((np_est + 1.0) / (na_pass + 1.0)),
        log((np_pass * aseek + 1.0) / (na_pass * pseek + 1.0)),
        log((qp + 1e-4) / (qa + 1e-4)),
        log((wp + 1.0) / (wa + 1.0)),
        np_est,
        na_est,
        qp,
        qa,
        ov / wpd,
        ov / wad,
        a_after_p,
    )


def strong_ratio_ov(lf, ov, inv_top, weights):
    """5-weight strong rule ratio; equals sibling_lite strong_rule when w_ov == 0."""
    np_est, na_est, qp, qa, links, pseek, aseek = lf
    w_pq, w_pl, w_aq, w_al, w_ov = weights
    if w_ov == 0.0:
        links_eff = links
    else:
        links_ov = na_est * ov * inv_top
        links_eff = links * (1.0 - w_ov) + links_ov * w_ov
    p_cost = pseek + np_est + qp * (w_pq * np_est * aseek + w_pl * links_eff)
    a_cost = aseek + na_est + qa * (w_aq * na_est + w_al * links_eff * pseek)
    return p_cost / (a_cost if a_cost > 1e-9 else 1e-9)


def fit_strong_ov(examples, w_grid=STRONG_W_GRID, ov_grid=STRONG_OV_GRID, passes=2):
    """Coordinate descent on TRAIN only for the 5-weight rule + exact tune()."""
    weights = [1.0, 1.0, 0.0, 1.0, 0.0]

    def eval_w(w):
        recs = [(strong_ratio_ov(lf, ov, inv_top, w), p, a) for lf, ov, inv_top, p, a in examples]
        thr = tune(recs)
        loss = sum(p if r <= thr else a for r, p, a in recs)
        return loss, thr

    best_loss, best_thr = eval_w(weights)
    base_loss, base_thr = best_loss, best_thr
    evals = 1
    grids = (w_grid, w_grid, w_grid, w_grid, ov_grid)
    for _ in range(passes):
        changed = False
        for dim in range(5):
            cur = weights[dim]
            for val in grids[dim]:
                if val == cur:
                    continue
                cand = list(weights)
                cand[dim] = val
                loss, thr = eval_w(cand)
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
        weights=list(weights),
        threshold=best_thr,
        train_loss_ns=best_loss,
        baseline_loss_ns=base_loss,
        baseline_threshold=base_thr,
        evals=evals,
    )


def _quantile_thresholds(values, n_bins=TREE_BINS):
    """Return sorted unique split thresholds (midpoints) from training values only."""
    sv = sorted(values)
    n = len(sv)
    if n <= 1:
        return ()
    uniq = sorted(set(sv))
    if len(uniq) <= 1:
        return ()
    if len(uniq) <= n_bins + 1:
        return tuple(0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1))
    cuts = []
    for k in range(1, n_bins):
        idx = (k * n) // n_bins
        if idx >= n:
            idx = n - 1
        cuts.append(sv[idx])
    uniq_cuts = sorted(set(cuts))
    # Remove any threshold >= max or < min that cannot split.
    lo, hi = sv[0], sv[-1]
    return tuple(c for c in uniq_cuts if lo <= c < hi)


def _make_node_threshold(feat_idx, raw_thr):
    """Store both raw feature threshold and algebraically transformed cmp threshold."""
    cmp_thr = exp(raw_thr) if feat_idx in LOG_FEATURE_IDS else raw_thr
    return dict(feat=feat_idx, thr=raw_thr, cmp_thr=cmp_thr)


def _collapse_same_leaves(node):
    """Collapse sibling leaves with identical predictions (zero loss change)."""
    if 'leaf' in node:
        return node
    left = _collapse_same_leaves(node['left'])
    right = _collapse_same_leaves(node['right'])
    if 'leaf' in left and 'leaf' in right and left['leaf'] == right['leaf']:
        return dict(leaf=left['leaf'])
    return dict(feat=node['feat'], thr=node['thr'], cmp_thr=node['cmp_thr'], left=left, right=right)


def _truncate_tree(node, max_depth, depth=0):
    """Truncate a fitted tree to max_depth using stored majority-regret action."""
    if 'leaf' in node:
        return dict(leaf=node['leaf'])
    if depth >= max_depth:
        return dict(leaf=node['default'])
    left = _truncate_tree(node['left'], max_depth, depth + 1)
    right = _truncate_tree(node['right'], max_depth, depth + 1)
    if 'leaf' in left and 'leaf' in right and left['leaf'] == right['leaf']:
        return dict(leaf=left['leaf'])
    return dict(
        feat=node['feat'],
        thr=node['thr'],
        cmp_thr=node['cmp_thr'],
        default=node['default'],
        left=left,
        right=right,
    )


def _strip_defaults(node):
    """Return compact serializable tree dictionary without training-only metadata."""
    if 'leaf' in node:
        return dict(leaf=node['leaf'])
    return dict(
        feat=node['feat'],
        thr=node['thr'],
        cmp_thr=node['cmp_thr'],
        left=_strip_defaults(node['left']),
        right=_strip_defaults(node['right']),
    )


def tree_stats(node):
    """Count total nodes, internal nodes, leaves, max depth, and used feature IDs."""
    used = set()

    def walk(cur, d):
        if 'leaf' in cur:
            return 1, 0, 1, d
        used.add(cur['feat'])
        ln, li, ll, ld = walk(cur['left'], d + 1)
        rn, ri, rl, rd = walk(cur['right'], d + 1)
        return 1 + ln + rn, 1 + li + ri, ll + rl, max(ld, rd)

    nodes, internal, leaves, depth = walk(node, 0)
    return dict(
        nodes=nodes,
        internal=internal,
        leaves=leaves,
        depth=depth,
        used_features=[FEATURE_NAMES[i] for i in sorted(used)],
        used_ids=sorted(used),
    )


def fit_single_tree(feats, diffs, max_depth, min_leaf, criterion='regret', n_bins=TREE_BINS):
    """Fit a cost-sensitive decision tree using pre-binned quantile histograms."""
    n = len(diffs)
    assert n == len(feats) and n > 0
    num_f = len(feats[0])
    thresholds = [_quantile_thresholds([row[f] for row in feats], n_bins) for f in range(num_f)]
    bins = [
        [bisect_right(thresholds[f], row[f]) for row in feats] if thresholds[f] else None
        for f in range(num_f)
    ]
    abs_d = [abs(x) for x in diffs]

    def build(indices, depth):
        sum_d = 0.0
        sum_w = 0.0
        for i in indices:
            di = diffs[i]
            sum_d += di
            sum_w += abs_d[i]
        action = 'P' if sum_d <= 0.0 else 'A'
        if depth >= max_depth or len(indices) < 2 * min_leaf or sum_w <= 0.0:
            return dict(leaf=action, default=action)

        best_score = 0.0 if criterion == 'regret' else 1e-12
        best_key = None
        best_feat = -1
        best_bin = -1
        ni = len(indices)
        abs_total = abs(sum_d)
        base_gini = (sum_d * sum_d) / sum_w if criterion == 'weighted_gini' else 0.0

        for f in range(num_f):
            fb = bins[f]
            if fb is None:
                continue
            k_bins = len(thresholds[f]) + 1
            cnt = [0] * k_bins
            sd = [0.0] * k_bins
            if criterion == 'regret':
                for i in indices:
                    b = fb[i]
                    cnt[b] += 1
                    sd[b] += diffs[i]
                l_cnt = 0
                l_d = 0.0
                for b in range(k_bins - 1):
                    l_cnt += cnt[b]
                    l_d += sd[b]
                    r_cnt = ni - l_cnt
                    if l_cnt < min_leaf:
                        continue
                    if r_cnt < min_leaf:
                        break
                    r_d = sum_d - l_d
                    gain = 0.5 * (abs(l_d) + abs(r_d) - abs_total)
                    if gain > best_score:
                        key = (gain, -f, -b)
                        best_score = gain
                        best_key = key
                        best_feat = f
                        best_bin = b
                    elif gain == best_score and best_key is not None:
                        key = (gain, -f, -b)
                        if key > best_key:
                            best_key = key
                            best_feat = f
                            best_bin = b
            else:
                sw = [0.0] * k_bins
                for i in indices:
                    b = fb[i]
                    cnt[b] += 1
                    sd[b] += diffs[i]
                    sw[b] += abs_d[i]
                l_cnt = 0
                l_d = 0.0
                l_w = 0.0
                for b in range(k_bins - 1):
                    l_cnt += cnt[b]
                    l_d += sd[b]
                    l_w += sw[b]
                    r_cnt = ni - l_cnt
                    if l_cnt < min_leaf:
                        continue
                    if r_cnt < min_leaf:
                        break
                    r_w = sum_w - l_w
                    if l_w <= 0.0 or r_w <= 0.0:
                        continue
                    r_d = sum_d - l_d
                    score = (l_d * l_d) / l_w + (r_d * r_d) / r_w - base_gini
                    if score > best_score:
                        key = (score, -f, -b)
                        best_score = score
                        best_key = key
                        best_feat = f
                        best_bin = b
                    elif score == best_score and best_key is not None:
                        key = (score, -f, -b)
                        if key > best_key:
                            best_key = key
                            best_feat = f
                            best_bin = b

        if best_feat < 0:
            return dict(leaf=action, default=action)
        fb = bins[best_feat]
        left_idx = [i for i in indices if fb[i] <= best_bin]
        right_idx = [i for i in indices if fb[i] > best_bin]
        left = build(left_idx, depth + 1)
        right = build(right_idx, depth + 1)
        meta = _make_node_threshold(best_feat, thresholds[best_feat][best_bin])
        return dict(
            feat=meta['feat'],
            thr=meta['thr'],
            cmp_thr=meta['cmp_thr'],
            default=action,
            left=left,
            right=right,
        )

    return _truncate_tree(build(list(range(n)), 0), max_depth)


def eval_tree_flat_cmp(node, lf, wp, wa, ov, a_after_p):
    """Reference interpreter using the exact algebraic cmp_thr predicate."""
    np_est, na_est, qp, qa, links, pseek, aseek = lf
    ep = pseek + np_est
    ea = aseek + na_est
    np_pass = np_est * qp
    na_pass = na_est * qa
    p_work = ep + np_pass * aseek + qp * links
    a_work = ea + na_pass * pseek
    a_work_orig = ea + qa * links * pseek
    wpd = wp if wp > 0 else 1
    wad = wa if wa > 0 else 1
    cur = node
    while 'leaf' not in cur:
        f = cur['feat']
        c = cur['cmp_thr']
        if f == 0:
            go_left = (p_work + 1e-6) <= c * (a_work + 1e-6)
        elif f == 1:
            go_left = (p_work + 1e-6) <= c * (a_work_orig + 1e-6)
        elif f == 2:
            go_left = (ep + 1e-6) <= c * (ea + 1e-6)
        elif f == 3:
            go_left = (np_pass + 1.0) <= c * (na_pass + 1.0)
        elif f == 4:
            go_left = (np_pass + 1.0) <= c * (na_est + 1.0)
        elif f == 5:
            go_left = (np_est + 1.0) <= c * (na_pass + 1.0)
        elif f == 6:
            go_left = (np_pass * aseek + 1.0) <= c * (na_pass * pseek + 1.0)
        elif f == 7:
            go_left = (qp + 1e-4) <= c * (qa + 1e-4)
        elif f == 8:
            go_left = (wp + 1.0) <= c * (wa + 1.0)
        elif f == 9:
            go_left = np_est <= c
        elif f == 10:
            go_left = na_est <= c
        elif f == 11:
            go_left = qp <= c
        elif f == 12:
            go_left = qa <= c
        elif f == 13:
            go_left = ov <= c * wpd
        elif f == 14:
            go_left = ov <= c * wad
        elif f == 15:
            go_left = a_after_p <= c
        else:
            raise ValueError(f'Unknown feature index: {f}')
        cur = cur['left'] if go_left else cur['right']
    return cur['leaf']


def eval_tree_log(node, vec):
    """Reference interpreter in original log space (for 1-ULP rounding check)."""
    cur = node
    while 'leaf' not in cur:
        cur = cur['left'] if vec[cur['feat']] <= cur['thr'] else cur['right']
    return cur['leaf']


def _tree_node_expr(feat, cmp_thr):
    """Return exact Python boolean expression for a split with zero log/division."""
    c = repr(cmp_thr)
    if feat == 0:
        return f'p_work + 1e-6 <= {c} * (a_work + 1e-6)'
    if feat == 1:
        return f'p_work + 1e-6 <= {c} * (a_work_orig + 1e-6)'
    if feat == 2:
        return f'ep + 1e-6 <= {c} * (ea + 1e-6)'
    if feat == 3:
        return f'np_pass + 1.0 <= {c} * (na_pass + 1.0)'
    if feat == 4:
        return f'np_pass + 1.0 <= {c} * (na_est + 1.0)'
    if feat == 5:
        return f'np_est + 1.0 <= {c} * (na_pass + 1.0)'
    if feat == 6:
        return f'np_pass * aseek + 1.0 <= {c} * (na_pass * pseek + 1.0)'
    if feat == 7:
        return f'qp + 1e-4 <= {c} * (qa + 1e-4)'
    if feat == 8:
        return f'wp + 1.0 <= {c} * (wa + 1.0)'
    if feat == 9:
        return f'np_est <= {c}'
    if feat == 10:
        return f'na_est <= {c}'
    if feat == 11:
        return f'qp <= {c}'
    if feat == 12:
        return f'qa <= {c}'
    if feat == 13:
        return f'ov <= {c} * (wp if wp > 0 else 1)'
    if feat == 14:
        return f'ov <= {c} * (wa if wa > 0 else 1)'
    if feat == 15:
        return f'a_after_p <= {c}'
    raise ValueError(f'Unknown feature index: {feat}')


def generate_tree_source(node):
    """Generate compact pure-Python function source with dead-feature elimination."""
    used = set(tree_stats(node)['used_ids'])
    lines = ['def choose(q):']
    if not used:
        lines.append(f"    return {node['leaf']!r}")
        return '\n'.join(lines) + '\n'

    need_p_range = bool(used & {0, 1, 2, 3, 4, 5, 6, 8, 9, 13, 14, 15})
    need_a_range = bool(used & {0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 14, 15})
    need_ov = bool(used & {13, 14})
    need_after = 15 in used
    need_qp = bool(used & {0, 1, 3, 4, 6, 7, 11})
    need_qa = bool(used & {0, 1, 3, 5, 6, 7, 12})
    need_np = bool(used & {0, 1, 2, 3, 4, 5, 6, 9})
    need_na = bool(used & {0, 1, 2, 3, 4, 5, 6, 10})
    need_links = bool(used & {0, 1})
    need_npp = bool(used & {0, 1, 3, 4, 6})
    need_nap = bool(used & {0, 3, 5, 6})
    need_ep = bool(used & {0, 1, 2})
    need_ea = bool(used & {0, 1, 2})
    need_pw = bool(used & {0, 1})
    need_aw = 0 in used
    need_awo = 1 in used

    lines.append('    lo, hi, ps, start, end, sa, _ = q')
    if need_p_range:
        lines.extend([
            '    l0 = 1 if lo < 1 else lo',
            '    h0 = top if hi > top else hi',
            '    wp = h0 - l0 + 1',
            '    if wp < 0:',
            '        wp = 0',
        ])
    if need_a_range:
        lines.extend([
            '    s0 = 1 if start < 1 else start',
            '    e0 = top if end > top else end',
            '    wa = e0 - s0 + 1',
            '    if wa < 0:',
            '        wa = 0',
        ])
    if need_ov:
        lines.extend([
            '    ol = l0 if l0 > s0 else s0',
            '    oh = h0 if h0 < e0 else e0',
            '    ov = oh - ol + 1',
            '    if ov < 0:',
            '        ov = 0',
        ])
    if need_after:
        lines.append('    a_after_p = 1.0 if (wp > 0 and wa > 0 and e0 >= l0) else 0.0')
    if need_qp:
        lines.extend([
            f'    ip = ps + {SCORE_OFFSET}',
            '    if ip < 0:',
            '        ip = 0',
            f'    elif ip > {SCORE_MAX_IDX}:',
            f'        ip = {SCORE_MAX_IDX}',
            '    qp = psurv[ip]',
        ])
    if need_qa:
        lines.extend([
            f'    ia = sa + {SCORE_OFFSET}',
            '    if ia < 0:',
            '        ia = 0',
            f'    elif ia > {SCORE_MAX_IDX}:',
            f'        ia = {SCORE_MAX_IDX}',
            '    qa = asurv[ia]',
        ])
    if need_np:
        lines.append('    np_est = wp * dp')
    if need_na:
        lines.append('    na_est = wa * da')
    if need_links:
        lines.append('    links = na_est * wp * inv_top')
    if need_npp:
        lines.append('    np_pass = np_est * qp')
    if need_nap:
        lines.append('    na_pass = na_est * qa')
    if need_ep:
        lines.append('    ep = pseek + np_est')
    if need_ea:
        lines.append('    ea = aseek + na_est')
    if need_pw:
        lines.append('    p_work = ep + np_pass * aseek + qp * links')
    if need_aw:
        lines.append('    a_work = ea + na_pass * pseek')
    if need_awo:
        lines.append('    a_work_orig = ea + qa * links * pseek')

    def emit(cur, indent):
        pad = '    ' * indent
        if 'leaf' in cur:
            lines.append(f"{pad}return {cur['leaf']!r}")
            return
        expr = _tree_node_expr(cur['feat'], cur['cmp_thr'])
        lines.append(f'{pad}if {expr}:')
        emit(cur['left'], indent + 1)
        lines.append(f'{pad}else:')
        emit(cur['right'], indent + 1)

    emit(node, 1)
    return '\n'.join(lines) + '\n'


def compile_tree_policy(lite, node):
    """Compile the decision tree directly into a native Python closure."""
    src = generate_tree_source(node)
    env = dict(
        top=lite.top,
        inv_top=lite.inv_top,
        dp=lite.dp,
        da=lite.da,
        pseek=lite.pseek,
        aseek=lite.aseek,
        psurv=lite.psurv,
        asurv=lite.asurv,
    )
    code = compile(src, '<cost_tree>', 'exec')
    exec(code, env)
    return env['choose'], src


def compile_cheap_ratio_policy(lite, threshold):
    """Compiled division-free pure-Python closure for cheap_ratio."""
    src = f"""def choose(q):
    lo, hi, ps, start, end, sa, _ = q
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
    np_est = wp * dp
    na_est = wa * da
    ip = ps + {SCORE_OFFSET}
    if ip < 0:
        ip = 0
    elif ip > {SCORE_MAX_IDX}:
        ip = {SCORE_MAX_IDX}
    ia = sa + {SCORE_OFFSET}
    if ia < 0:
        ia = 0
    elif ia > {SCORE_MAX_IDX}:
        ia = {SCORE_MAX_IDX}
    qp = psurv[ip]
    qa = asurv[ia]
    links = na_est * wp * inv_top
    p_cost = pseek + np_est + qp * (np_est * aseek + links)
    a_cost = aseek + na_est + qa * links * pseek
    return 'P' if p_cost <= {threshold!r} * a_cost else 'A'
"""
    env = dict(
        top=lite.top, inv_top=lite.inv_top, dp=lite.dp, da=lite.da,
        pseek=lite.pseek, aseek=lite.aseek, psurv=lite.psurv, asurv=lite.asurv,
    )
    exec(compile(src, '<cheap_ratio>', 'exec'), env)
    return env['choose'], src


def compile_strong_rule_policy(lite, weights, threshold):
    """Compiled division-free pure-Python closure for strong_rule."""
    w_pq, w_pl, w_aq, w_al, w_ov = weights
    if w_ov == 0.0:
        geom_ov = ''
        links_expr = 'links = na_est * wp * inv_top'
    else:
        geom_ov = """    ol = l0 if l0 > s0 else s0
    oh = h0 if h0 < e0 else e0
    ov = oh - ol + 1
    if ov < 0:
        ov = 0
"""
        c0 = 1.0 - w_ov
        links_expr = f'links = na_est * ({c0!r} * wp + {w_ov!r} * ov) * inv_top'
    src = f"""def choose(q):
    lo, hi, ps, start, end, sa, _ = q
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
{geom_ov}    np_est = wp * dp
    na_est = wa * da
    ip = ps + {SCORE_OFFSET}
    if ip < 0:
        ip = 0
    elif ip > {SCORE_MAX_IDX}:
        ip = {SCORE_MAX_IDX}
    ia = sa + {SCORE_OFFSET}
    if ia < 0:
        ia = 0
    elif ia > {SCORE_MAX_IDX}:
        ia = {SCORE_MAX_IDX}
    qp = psurv[ip]
    qa = asurv[ia]
    {links_expr}
    p_cost = pseek + np_est + qp * ({w_pq!r} * np_est * aseek + {w_pl!r} * links)
    a_cost = aseek + na_est + qa * ({w_aq!r} * na_est + {w_al!r} * links * pseek)
    return 'P' if p_cost <= {threshold!r} * a_cost else 'A'
"""
    env = dict(
        top=lite.top, inv_top=lite.inv_top, dp=lite.dp, da=lite.da,
        pseek=lite.pseek, aseek=lite.aseek, psurv=lite.psurv, asurv=lite.asurv,
    )
    exec(compile(src, '<strong_rule>', 'exec'), env)
    return env['choose'], src


def compile_table_policy(lite, table):
    """Compiled pure-Python closure for sibling_lite 3D 8x4x4 lookup table."""
    src = f"""def choose(q):
    lo, hi, ps, start, end, sa, _ = q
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
    ep = pseek + wp * dp
    ea = aseek + wa * da
    if ep <= ea:
        if ep <= 0.25 * ea:
            br = 0 if ep <= 0.125 * ea else 1
        else:
            br = 2 if ep <= 0.5 * ea else 3
    elif ep <= 4.0 * ea:
        br = 4 if ep <= 2.0 * ea else 5
    else:
        br = 6 if ep <= 8.0 * ea else 7
    ip = ps + {SCORE_OFFSET}
    if ip < 0:
        ip = 0
    elif ip > {SCORE_MAX_IDX}:
        ip = {SCORE_MAX_IDX}
    ia = sa + {SCORE_OFFSET}
    if ia < 0:
        ia = 0
    elif ia > {SCORE_MAX_IDX}:
        ia = {SCORE_MAX_IDX}
    bqp = int(psurv[ip] * 4.0)
    if bqp < 0:
        bqp = 0
    elif bqp > 3:
        bqp = 3
    bqa = int(asurv[ia] * 4.0)
    if bqa < 0:
        bqa = 0
    elif bqa > 3:
        bqa = 3
    return tbl[(br << 4) | (bqp << 2) | bqa]
"""
    env = dict(
        top=lite.top, dp=lite.dp, da=lite.da,
        pseek=lite.pseek, aseek=lite.aseek, psurv=lite.psurv, asurv=lite.asurv,
        tbl=tuple(table),
    )
    exec(compile(src, '<prev_table>', 'exec'), env)
    return env['choose'], src


def fit_cost_tree(
    site_examples,
    criteria=TREE_CRITERIA,
    depths=TREE_DEPTHS,
    min_leaves=TREE_MIN_LEAVES,
    n_bins=TREE_BINS,
):
    """Select (criterion, max_depth, min_leaf) by LOSO site CV on TRAIN, then refit."""
    sites = sorted({ex[0] for ex in site_examples})
    max_d = max(depths)
    cv_ns = {}
    if len(sites) >= 2:
        for crit in criteria:
            for ml in min_leaves:
                for d in depths:
                    cv_ns[f'{crit}:{d}:{ml}'] = 0.0
                for hold in sites:
                    tr_f = [ex[1] for ex in site_examples if ex[0] != hold]
                    tr_p = [ex[6] for ex in site_examples if ex[0] != hold]
                    tr_a = [ex[7] for ex in site_examples if ex[0] != hold]
                    tr_diff = [p - a for p, a in zip(tr_p, tr_a)]
                    full = fit_single_tree(tr_f, tr_diff, max_d, ml, criterion=crit, n_bins=n_bins)
                    val_rows = [ex for ex in site_examples if ex[0] == hold]
                    for d in depths:
                        sub = _truncate_tree(full, d)
                        loss = 0.0
                        for _, _, lf, wp, wa, ov, p_ns, a_ns, a_after_p in val_rows:
                            pred = eval_tree_flat_cmp(sub, lf, wp, wa, ov, a_after_p)
                            loss += p_ns if pred == 'P' else a_ns
                        cv_ns[f'{crit}:{d}:{ml}'] += loss
        best_cfg = min(
            ((crit, d, ml) for crit in criteria for ml in min_leaves for d in depths),
            key=lambda cfg: (
                cv_ns[f'{cfg[0]}:{cfg[1]}:{cfg[2]}'],
                cfg[1],
                -cfg[2],
                0 if cfg[0] == 'regret' else 1,
            ),
        )
    else:
        best_cfg = (criteria[0], depths[0], min_leaves[0])

    best_crit, best_d, best_ml = best_cfg
    all_f = [ex[1] for ex in site_examples]
    all_diff = [ex[6] - ex[7] for ex in site_examples]
    tree = _strip_defaults(
        fit_single_tree(all_f, all_diff, best_d, best_ml, criterion=best_crit, n_bins=n_bins)
    )
    train_loss = sum(
        ex[6] if eval_tree_flat_cmp(tree, ex[2], ex[3], ex[4], ex[5], ex[8]) == 'P' else ex[7]
        for ex in site_examples
    )
    train_default_p = sum(ex[6] for ex in site_examples)
    train_default_a = sum(ex[7] for ex in site_examples)
    train_oracle = sum(min(ex[6], ex[7]) for ex in site_examples)
    # Check 1-ULP rounding gap between exact log-space and compiled cmp_thr evaluation.
    ulp_diffs = sum(
        1
        for ex in site_examples
        if eval_tree_flat_cmp(tree, ex[2], ex[3], ex[4], ex[5], ex[8]) != eval_tree_log(tree, ex[1])
    )
    return dict(
        criterion=best_crit,
        max_depth=best_d,
        min_leaf=best_ml,
        n_bins=n_bins,
        tree=tree,
        stats=tree_stats(tree),
        train_loss_ns=train_loss,
        train_oracle_ns=train_oracle,
        train_default_p_ns=train_default_p,
        train_default_a_ns=train_default_a,
        train_ulp_diffs=ulp_diffs,
        cv_ns=cv_ns,
    )


def build_excluded_prior(reader, train_sites=TRAIN, pilot_sites=PILOT,
                         p1_digests=PREV_P1_DIGESTS, p2_tr_digests=PREV_P2_TRAIN_DIGESTS,
                         p2_pi_digests=PREV_P2_PILOT_DIGESTS,
                         p1_train_n=256, p1_pilot_n=2000, p2_train_n=256, p2_pilot_n=2000):
    """Stage 0: Regenerate prior sibling v1 and sibling_lite panels and assert SHA-256."""
    excluded = set()
    saved = dict(p1_train={}, p1_pilot={}, p2_train={}, p2_pilot={})
    for i, site in enumerate(train_sites):
        rows = reader.read_site(site)
        p1 = queries(rows, p1_train_n, 774100 + i)
        p2 = queries(rows, p2_train_n, 910100 + i)
        if p1_digests is not None:
            assert digest(p1) == p1_digests[site], f'p1 train digest mismatch: {site}'
        if p2_tr_digests is not None:
            assert digest(p2) == p2_tr_digests[site], f'p2 train digest mismatch: {site}'
        excluded.update(p1)
        excluded.update(p2)
        saved['p1_train'][site] = [list(q) for q in p1]
        saved['p2_train'][site] = [list(q) for q in p2]
    for i, site in enumerate(pilot_sites):
        rows = reader.read_site(site)
        p1 = queries(rows, p1_pilot_n, 804201 + i)
        p2 = queries(rows, p2_pilot_n, 920201 + i)
        if p1_digests is not None:
            assert digest(p1) == p1_digests[site], f'p1 pilot digest mismatch: {site}'
        if p2_pi_digests is not None:
            assert digest(p2) == p2_pi_digests[site], f'p2 pilot digest mismatch: {site}'
        excluded.update(p1)
        excluded.update(p2)
        saved['p1_pilot'][site] = [list(q) for q in p1]
        saved['p2_pilot'][site] = [list(q) for q in p2]
        del rows
    return excluded, saved


def collect_train(reader, train_sites, excluded, n=TRAIN_N, reps=TRAIN_REPS,
                  seed_base=TRAIN_SEED_BASE):
    """Stage 1: Build TRAIN snapshots, extract features, collect identical 2-rep P/A labels."""
    timings = Counter()
    saved_records = []
    train_panels = {}
    train_meta = {}
    for i, site in enumerate(train_sites):
        rows = reader.read_site(site)
        seed = seed_base + i
        panel, rejects = generate_unique_panel(rows, n, seed, excluded)
        train_panels[site] = [list(q) for q in panel]

        t = clock()
        snap = Snapshot(rows)
        db_build_ns = clock() - t
        timings['train_db_build_ns'] += db_build_ns

        t = clock()
        lite = LiteStats(snap.questions, snap.answers)
        stats_ns = clock() - t
        timings['train_stats_setup_ns'] += stats_ns

        t = clock()
        base_feats = [lite.features(q) for q in panel]
        base_feat_ns = clock() - t
        timings['train_base_feature_ns'] += base_feat_ns

        t = clock()
        geoms = [window_geom(lite.top, q) for q in panel]
        ov_feat_ns = clock() - t
        timings['train_ov_feature_ns'] += ov_feat_ns

        t = clock()
        _ = [
            tree_features_from_base(lf, wp, wa, ov, af)
            for lf, (wp, wa, ov, af) in zip(base_feats, geoms)
        ]
        tree_feat_ns = clock() - t
        timings['train_tree_feature_ns'] += tree_feat_ns

        rng = random.Random(seed + 100)
        db_exec = snap.db.execute
        sql_p, sql_a = SQL['P'], SQL['A']
        label_ns = 0
        for q, lf, (wp, wa, ov, af) in zip(panel, base_feats, geoms):
            order = ['P', 'A']
            rng.shuffle(order)
            counts = set()
            pair_list = []
            for _ in range(reps):
                cur = {}
                for k in order:
                    sql_stmt = sql_p if k == 'P' else sql_a
                    t0 = clock()
                    val = db_exec(sql_stmt, q).fetchone()[0]
                    dt = clock() - t0
                    label_ns += dt
                    cur[k] = dt
                    counts.add(val)
                pair_list.append(cur)
                order.reverse()
            if len(counts) != 1:
                raise ValueError((site, q, counts))
            p0, a0 = pair_list[0]['P'], pair_list[0]['A']
            p1, a1 = pair_list[1]['P'], pair_list[1]['A']
            saved_records.append([i, list(lf), wp, wa, ov, af, p0, a0, p1, a1])
        timings['train_label_ns'] += label_ns
        snap.db.close()
        train_meta[site] = dict(
            seed=seed,
            n=n,
            rejects=rejects,
            queries=digest(panel),
            inv_top=lite.inv_top,
            db_build_ns=db_build_ns,
            stats_setup_ns=stats_ns,
            base_feature_ns=base_feat_ns,
            ov_feature_ns=ov_feat_ns,
            tree_feature_ns=tree_feat_ns,
            label_ns=label_ns,
        )
        del rows
    return saved_records, dict(timings), train_panels, train_meta


def fit_all_from_records(saved_records, train_meta, train_sites,
                         min_counts=MIN_COUNTS, strong_w_grid=STRONG_W_GRID,
                         strong_ov_grid=STRONG_OV_GRID, tree_criteria=TREE_CRITERIA,
                         tree_depths=TREE_DEPTHS, tree_min_leaves=TREE_MIN_LEAVES,
                         tree_bins=TREE_BINS):
    """Fit all 4 tuned contenders on identical 2-rep mean TRAIN labels."""
    inv_tops = [train_meta[s]['inv_top'] for s in train_sites]
    cheap_recs = []
    strong_ex = []
    table_ex = []
    tree_ex = []
    for r in saved_records:
        site_idx, lf_list, wp, wa, ov, af, p0, a0, p1, a1 = r
        lf = tuple(lf_list)
        p_ns = 0.5 * (p0 + p1)
        a_ns = 0.5 * (a0 + a1)
        cheap_recs.append((lite_ratio_from_features(lf), p_ns, a_ns))
        strong_ex.append((lf, ov, inv_tops[site_idx], p_ns, a_ns))
        table_ex.append((site_idx, lf, p_ns, a_ns))
        vec = tree_features_from_base(lf, wp, wa, ov, af)
        tree_ex.append((site_idx, vec, lf, wp, wa, ov, p_ns, a_ns, af))

    t = clock()
    cheap_thr = tune(cheap_recs)
    cheap_fit_ns = clock() - t
    cheap_train_loss = sum(p if r <= cheap_thr else a for r, p, a in cheap_recs)

    t = clock()
    strong_spec = fit_strong_ov(strong_ex, w_grid=strong_w_grid, ov_grid=strong_ov_grid, passes=2)
    strong_fit_ns = clock() - t

    t = clock()
    tbl_spec = fit_table(table_ex, min_counts=min_counts)
    tbl_fit_ns = clock() - t
    tbl_train_loss = sum(
        p if tbl_spec['table'][(table_bins(f)[0] << 4) | (table_bins(f)[1] << 2) | table_bins(f)[2]] == 'P' else a
        for _, f, p, a in table_ex
    )

    t = clock()
    tree_spec = fit_cost_tree(
        tree_ex,
        criteria=tree_criteria,
        depths=tree_depths,
        min_leaves=tree_min_leaves,
        n_bins=tree_bins,
    )
    tree_fit_ns = clock() - t

    # Record compiled Python source sizes using a minimal dummy LiteStats shell.
    class _DummyLite:
        top = 1000
        inv_top = 0.001
        dp = 0.5
        da = 0.5
        pseek = 1.0
        aseek = 1.0
        psurv = (0.5,) * 34
        asurv = (0.5,) * 34

    _, cheap_src = compile_cheap_ratio_policy(_DummyLite(), cheap_thr)
    _, strong_src = compile_strong_rule_policy(_DummyLite(), strong_spec['weights'], strong_spec['threshold'])
    _, table_src = compile_table_policy(_DummyLite(), tbl_spec['table'])
    _, tree_src = compile_tree_policy(_DummyLite(), tree_spec['tree'])

    params = dict(
        cheap_ratio=dict(
            threshold=cheap_thr,
            train_loss_ns=cheap_train_loss,
            fit_ns=cheap_fit_ns,
            model_bytes=len(json.dumps(dict(threshold=cheap_thr), separators=(',', ':')).encode()),
            source_bytes=len(cheap_src.encode()),
            param_count=1,
        ),
        strong_rule=dict(
            **strong_spec,
            fit_ns=strong_fit_ns,
            model_bytes=len(json.dumps(
                dict(weights=strong_spec['weights'], threshold=strong_spec['threshold']),
                separators=(',', ':'),
            ).encode()),
            source_bytes=len(strong_src.encode()),
            param_count=6,
        ),
        prev_table=dict(
            min_count=tbl_spec['min_count'],
            table=list(tbl_spec['table']),
            levels=list(tbl_spec['levels']),
            level_cells=tbl_spec['level_cells'],
            populated_3d=tbl_spec['populated_3d'],
            default=tbl_spec['default'],
            cv_ns=tbl_spec['cv_ns'],
            train_loss_ns=tbl_train_loss,
            fit_ns=tbl_fit_ns,
            model_bytes=len(json.dumps(list(tbl_spec['table']), separators=(',', ':')).encode()),
            source_bytes=len(table_src.encode()),
            param_count=128,
        ),
        cost_tree=dict(
            **tree_spec,
            fit_ns=tree_fit_ns,
            model_bytes=len(json.dumps(tree_spec['tree'], separators=(',', ':')).encode()),
            source_bytes=len(tree_src.encode()),
            param_count=tree_spec['stats']['internal'] * 3 + tree_spec['stats']['leaves'],
        ),
    )
    return params


def pack_choices(bits):
    """Pack a sequence of 0/1 ints ('P'=0, 'A'=1) into compact base64 bytes."""
    buf = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            buf[i >> 3] |= 1 << (i & 7)
    return base64.b64encode(bytes(buf)).decode('ascii')


def unpack_choices(b64, length):
    raw = base64.b64decode(b64.encode('ascii'))
    return [(raw[i >> 3] >> (i & 7)) & 1 for i in range(length)]


def _percentile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _push_top5(top_list, item):
    """Maintain top-5 slowest single-query events in descending total_ns order."""
    if len(top_list) < 5:
        top_list.append(item)
        top_list.sort(reverse=True)
    elif item[0] > top_list[-1][0]:
        top_list[-1] = item
        top_list.sort(reverse=True)


def measure_test_site(rows, panel, seed, params):
    """Run two full counterbalanced reversed passes over all 7 contenders on one site."""
    n = len(panel)
    t = clock()
    snap = Snapshot(rows)
    db_build_ns = clock() - t

    t = clock()
    lite = LiteStats(snap.questions, snap.answers)
    stats_setup_ns = clock() - t

    plans = {k: [r[3] for r in snap.db.execute('EXPLAIN QUERY PLAN ' + sql, panel[0])]
             for k, sql in SQL.items()}

    cheap_fn, _ = compile_cheap_ratio_policy(lite, params['cheap_ratio']['threshold'])
    strong_fn, _ = compile_strong_rule_policy(
        lite, params['strong_rule']['weights'], params['strong_rule']['threshold']
    )
    table_fn, _ = compile_table_policy(lite, params['prev_table']['table'])
    tree_fn, _ = compile_tree_policy(lite, params['cost_tree']['tree'])
    policy_fns = dict(
        cheap_ratio=cheap_fn,
        strong_rule=strong_fn,
        prev_table=table_fn,
        cost_tree=tree_fn,
    )

    # Verify compiled inference matches reference expressions on 100% of queries before timing.
    cheap_thr = params['cheap_ratio']['threshold']
    strong_w = params['strong_rule']['weights']
    strong_thr = params['strong_rule']['threshold']
    tbl = params['prev_table']['table']
    tree_node = params['cost_tree']['tree']
    inv_top = lite.inv_top
    ulp_diffs_test = 0
    for q in panel:
        lf = lite.features(q)
        wp, wa, ov, af = window_geom(lite.top, q)
        assert cheap_fn(q) == ('P' if lite_ratio_from_features(lf) <= cheap_thr else 'A')
        assert strong_fn(q) == ('P' if strong_ratio_ov(lf, ov, inv_top, strong_w) <= strong_thr else 'A')
        br, bqp, bqa = table_bins(lf)
        assert table_fn(q) == tbl[(br << 4) | (bqp << 2) | bqa]
        tf = tree_fn(q)
        assert tf == eval_tree_flat_cmp(tree_node, lf, wp, wa, ov, af)
        vec = tree_features_from_base(lf, wp, wa, ov, af)
        if tf != eval_tree_log(tree_node, vec):
            ulp_diffs_test += 1

    # Prepare counterbalanced full passes: Pass 0 shuffled query & arm order, Pass 1 exact reverse.
    rng = random.Random(seed + 1000)
    q_order = list(range(n))
    rng.shuffle(q_order)
    arm_orders = []
    for _ in range(n):
        ao = list(POLICIES)
        rng.shuffle(ao)
        arm_orders.append(tuple(ao))

    db_exec = snap.db.execute
    sql_map = SQL
    ref_counts = [None] * n
    choice_bits = {k: [0] * n for k in SELECTORS}
    pass_totals = [
        {k: dict(infer_ns=0, sql_ns=0, total_ns=0) for k in POLICIES}
        for _ in range(TEST_REPS)
    ]
    infer_samples = {k: [] for k in SELECTORS}
    sql_samples = {k: [] for k in POLICIES}
    slow_top5 = {k: [] for k in POLICIES}
    p_times = [[0, 0] for _ in range(n)]
    a_times = [[0, 0] for _ in range(n)]

    # Pass 0
    for qi in q_order:
        q = panel[qi]
        ref_val = None
        for k in arm_orders[qi]:
            if k in policy_fns:
                fn = policy_fns[k]
                t0 = clock()
                ch = fn(q)
                t1 = clock()
                val = db_exec(sql_map[ch], q).fetchone()[0]
                t2 = clock()
                inf_ns = t1 - t0
                sql_ns = t2 - t1
                tot_ns = t2 - t0
                choice_bits[k][qi] = 0 if ch == 'P' else 1
                infer_samples[k].append(inf_ns)
            else:
                ch = k
                t0 = clock()
                val = db_exec(sql_map[k], q).fetchone()[0]
                t1 = clock()
                inf_ns = 0
                sql_ns = t1 - t0
                tot_ns = sql_ns
                if k == 'P':
                    p_times[qi][0] = tot_ns
                elif k == 'A':
                    a_times[qi][0] = tot_ns
            if ref_val is None:
                ref_val = val
            elif val != ref_val:
                raise ValueError(('count_mismatch', 0, qi, q, k, val, ref_val))
            pt = pass_totals[0][k]
            pt['infer_ns'] += inf_ns
            pt['sql_ns'] += sql_ns
            pt['total_ns'] += tot_ns
            sql_samples[k].append(sql_ns)
            _push_top5(slow_top5[k], (tot_ns, 0, qi, ch, inf_ns, sql_ns))
        ref_counts[qi] = ref_val

    # Pass 1 (exact reverse of query order and arm order)
    for qi in reversed(q_order):
        q = panel[qi]
        ref_val = ref_counts[qi]
        for k in reversed(arm_orders[qi]):
            if k in policy_fns:
                fn = policy_fns[k]
                t0 = clock()
                ch = fn(q)
                t1 = clock()
                val = db_exec(sql_map[ch], q).fetchone()[0]
                t2 = clock()
                inf_ns = t1 - t0
                sql_ns = t2 - t1
                tot_ns = t2 - t0
                bit = 0 if ch == 'P' else 1
                assert bit == choice_bits[k][qi], ('nondeterministic_choice', k, qi)
                infer_samples[k].append(inf_ns)
            else:
                ch = k
                t0 = clock()
                val = db_exec(sql_map[k], q).fetchone()[0]
                t1 = clock()
                inf_ns = 0
                sql_ns = t1 - t0
                tot_ns = sql_ns
                if k == 'P':
                    p_times[qi][1] = tot_ns
                elif k == 'A':
                    a_times[qi][1] = tot_ns
            if val != ref_val:
                raise ValueError(('count_mismatch', 1, qi, q, k, val, ref_val))
            pt = pass_totals[1][k]
            pt['infer_ns'] += inf_ns
            pt['sql_ns'] += sql_ns
            pt['total_ns'] += tot_ns
            sql_samples[k].append(sql_ns)
            _push_top5(slow_top5[k], (tot_ns, 1, qi, ch, inf_ns, sql_ns))

    snap.db.close()

    # Diagnostic oracle bounds (offline only; not contenders).
    replay_sql_ns = 0
    min_sql_ns = 0
    pa_agreements = 0
    for qi in range(n):
        p0, p1 = p_times[qi]
        a0, a1 = a_times[qi]
        if (p0 <= a0) == (p1 <= a1):
            pa_agreements += 1
        replay_sql_ns += (p0 if p1 <= a1 else a0) + (p1 if p0 <= a0 else a1)
        min_sql_ns += min(p0, a0) + min(p1, a1)

    choice_counts = {}
    choice_digests = {}
    choice_b64 = {}
    for k in SELECTORS:
        bits = choice_bits[k]
        a_cnt = sum(bits)
        choice_counts[k] = dict(P=n - a_cnt, A=a_cnt)
        choice_b64[k] = pack_choices(bits)
        choice_digests[k] = hashlib.sha256(bytes(bits)).hexdigest()

    pcts = {}
    for k in POLICIES:
        ss = sorted(sql_samples[k])
        entry = dict(p50_sql_ns=_percentile(ss, 0.5), p99_sql_ns=_percentile(ss, 0.99), max_sql_ns=ss[-1])
        if k in SELECTORS:
            ins = sorted(infer_samples[k])
            entry['p50_infer_ns'] = _percentile(ins, 0.5)
            entry['p99_infer_ns'] = _percentile(ins, 0.99)
        pcts[k] = entry

    result_digest = hashlib.sha256(json.dumps(ref_counts, separators=(',', ':')).encode()).hexdigest()
    site_summary = dict(
        seed=seed,
        n=n,
        nonempty=sum(1 for c in ref_counts if c > 0),
        queries_digest=digest(panel),
        result_digest=result_digest,
        db_build_ns=db_build_ns,
        stats_setup_ns=stats_setup_ns,
        plans=plans,
        ulp_diffs_test=ulp_diffs_test,
        pass_totals=pass_totals,
        mean_totals={
            k: {
                m: 0.5 * (pass_totals[0][k][m] + pass_totals[1][k][m])
                for m in ('infer_ns', 'sql_ns', 'total_ns')
            }
            for k in POLICIES
        },
        choice_counts=choice_counts,
        choice_digests=choice_digests,
        disagree_tree_vs_strong=sum(
            1 for x, y in zip(choice_bits['cost_tree'], choice_bits['strong_rule']) if x != y
        ),
        disagree_tree_vs_cheap=sum(
            1 for x, y in zip(choice_bits['cost_tree'], choice_bits['cheap_ratio']) if x != y
        ),
        disagree_tree_vs_table=sum(
            1 for x, y in zip(choice_bits['cost_tree'], choice_bits['prev_table']) if x != y
        ),
        percentiles=pcts,
        slow_top5={k: [list(x) for x in v] for k, v in slow_top5.items()},
        diag=dict(
            replay_sql_ns=0.5 * replay_sql_ns,
            min_sql_ns=0.5 * min_sql_ns,
            pa_agreements=pa_agreements,
        ),
    )
    return site_summary, choice_b64


def compute_accounting(sites_data, train_timings, params, test_sites):
    """Exact single-deployment all-in and serving-only cost breakdown per policy."""
    db_build_total = sum(sites_data[s]['db_build_ns'] for s in test_sites)
    stats_total = sum(sites_data[s]['stats_setup_ns'] for s in test_sites)
    per_policy = {}
    per_site_serving = {k: [] for k in POLICIES}
    per_site_loop = {k: [] for k in POLICIES}
    per_site_pass_serving = {0: {k: [] for k in POLICIES}, 1: {k: [] for k in POLICIES}}

    for k in POLICIES:
        is_tuned = k in SELECTORS
        db_b = db_build_total
        st_s = stats_total if is_tuned else 0.0
        inf_ns = sum(sites_data[s]['mean_totals'][k]['infer_ns'] for s in test_sites)
        sql_ns = sum(sites_data[s]['mean_totals'][k]['sql_ns'] for s in test_sites)
        loop_ns = sum(sites_data[s]['mean_totals'][k]['total_ns'] for s in test_sites)
        if is_tuned:
            tr_build = train_timings['train_db_build_ns']
            tr_stats = train_timings['train_stats_setup_ns']
            tr_base_f = train_timings['train_base_feature_ns']
            if k == 'strong_rule':
                tr_extra_f = train_timings['train_ov_feature_ns']
            elif k == 'cost_tree':
                tr_extra_f = train_timings['train_ov_feature_ns'] + train_timings['train_tree_feature_ns']
            else:
                tr_extra_f = 0.0
            tr_label = train_timings['train_label_ns']
            fit_ns = params[k]['fit_ns']
        else:
            tr_build = tr_stats = tr_base_f = tr_extra_f = tr_label = fit_ns = 0.0
        offline_ns = tr_build + tr_stats + tr_base_f + tr_extra_f + tr_label + fit_ns
        serving_ns = db_b + st_s + loop_ns
        total_ns = offline_ns + serving_ns
        for s in test_sites:
            sd = sites_data[s]
            s_fixed = sd['db_build_ns'] + (sd['stats_setup_ns'] if is_tuned else 0.0)
            per_site_loop[k].append(sd['mean_totals'][k]['total_ns'])
            per_site_serving[k].append(s_fixed + sd['mean_totals'][k]['total_ns'])
            per_site_pass_serving[0][k].append(s_fixed + sd['pass_totals'][0][k]['total_ns'])
            per_site_pass_serving[1][k].append(s_fixed + sd['pass_totals'][1][k]['total_ns'])
        per_policy[k] = dict(
            train_db_build_ns=tr_build,
            train_stats_setup_ns=tr_stats,
            train_base_feature_ns=tr_base_f,
            train_extra_feature_ns=tr_extra_f,
            train_label_ns=tr_label,
            fit_ns=fit_ns,
            offline_fixed_ns=offline_ns,
            test_db_build_ns=db_b,
            test_stats_setup_ns=st_s,
            infer_ns=inf_ns,
            sql_ns=sql_ns,
            loop_ns=loop_ns,
            serving_total_ns=serving_ns,
            total_ns=total_ns,
            model_bytes=params[k]['model_bytes'] if is_tuned else 0,
            source_bytes=params[k]['source_bytes'] if is_tuned else 0,
            param_count=params[k]['param_count'] if is_tuned else 0,
        )
    return per_policy, per_site_serving, per_site_loop, per_site_pass_serving


def paired_bootstrap(cand_sites, ref_sites, cand_off=0.0, ref_off=0.0,
                     reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Paired site bootstrap CI on relative saving: 1 - (cand / ref)."""
    m = len(cand_sites)
    rng = random.Random(seed)
    point = 1.0 - (cand_off + sum(cand_sites)) / (ref_off + sum(ref_sites))
    samples = []
    for _ in range(reps):
        c_sum = cand_off
        r_sum = ref_off
        for _ in range(m):
            idx = rng.randrange(m)
            c_sum += cand_sites[idx]
            r_sum += ref_sites[idx]
        samples.append(1.0 - c_sum / r_sum)
    samples.sort()
    loso = []
    for skip in range(m):
        c_sum = cand_off + sum(v for i, v in enumerate(cand_sites) if i != skip)
        r_sum = ref_off + sum(v for i, v in enumerate(ref_sites) if i != skip)
        loso.append(1.0 - c_sum / r_sum)
    site_wins_serving = sum(1 for c, r in zip(cand_sites, ref_sites) if c < r)
    site_wins_all_in = sum(
        1 for c, r in zip(cand_sites, ref_sites) if (c + cand_off / m) < (r + ref_off / m)
    )
    return dict(
        saving=point,
        ci95_low=_percentile(samples, 0.025),
        ci95_high=_percentile(samples, 0.975),
        loso_min=min(loso),
        loso_max=max(loso),
        site_wins_serving=site_wins_serving,
        site_wins_all_in=site_wins_all_in,
        n_sites=m,
        reps=reps,
        seed=seed,
    )


def evaluate_comparisons(per_policy, per_site_srv, per_site_pass_srv, seed=BOOTSTRAP_SEED,
                         reps=BOOTSTRAP_REPS):
    """Compute pre-declared primary comparisons, baseline winners, and verdict."""
    best_tuned_rule = min(TUNED_RULES, key=lambda k: per_policy[k]['total_ns'])
    fastest_baseline = min(BASELINES_ALL, key=lambda k: per_policy[k]['total_ns'])
    fastest_serving_baseline = min(BASELINES_ALL, key=lambda k: per_policy[k]['serving_total_ns'])

    def compare(cand, ref):
        all_in = paired_bootstrap(
            per_site_srv[cand], per_site_srv[ref],
            per_policy[cand]['offline_fixed_ns'], per_policy[ref]['offline_fixed_ns'],
            reps=reps, seed=seed,
        )
        serving = paired_bootstrap(
            per_site_srv[cand], per_site_srv[ref], 0.0, 0.0, reps=reps, seed=seed
        )
        p0 = 1.0 - (per_policy[cand]['offline_fixed_ns'] + sum(per_site_pass_srv[0][cand])) / (
            per_policy[ref]['offline_fixed_ns'] + sum(per_site_pass_srv[0][ref])
        )
        p1 = 1.0 - (per_policy[cand]['offline_fixed_ns'] + sum(per_site_pass_srv[1][cand])) / (
            per_policy[ref]['offline_fixed_ns'] + sum(per_site_pass_srv[1][ref])
        )
        p0_srv = 1.0 - sum(per_site_pass_srv[0][cand]) / sum(per_site_pass_srv[0][ref])
        p1_srv = 1.0 - sum(per_site_pass_srv[1][cand]) / sum(per_site_pass_srv[1][ref])
        return dict(
            all_in=all_in,
            serving=serving,
            pass0_all_in_saving=p0,
            pass1_all_in_saving=p1,
            pass0_serving_saving=p0_srv,
            pass1_serving_saving=p1_srv,
        )

    vs = {ref: compare('cost_tree', ref) for ref in ('cheap_ratio', 'strong_rule', 'native', 'P', 'A', 'prev_table')}
    primary_rule = vs[best_tuned_rule]['all_in']
    primary_base = vs[fastest_baseline]['all_in']
    pass_vs_tuned = (primary_rule['saving'] >= 0.10) and (primary_rule['ci95_low'] > 0.0)
    pass_vs_fastest = (primary_base['saving'] >= 0.10) and (primary_base['ci95_low'] > 0.0)
    return dict(
        best_tuned_rule=best_tuned_rule,
        fastest_baseline=fastest_baseline,
        fastest_serving_baseline=fastest_serving_baseline,
        vs=vs,
        pass_vs_cheapest_tuned_rule=pass_vs_tuned,
        pass_vs_fastest_baseline=pass_vs_fastest,
        verdict='PASS' if (pass_vs_tuned and pass_vs_fastest) else 'FAIL',
    )


def _write_json_gz(path, obj):
    raw = json.dumps(obj, separators=(',', ':')).encode('utf-8')
    with gzip.open(path, 'wb', compresslevel=6) as fh:
        fh.write(raw)


def _read_json_gz(path):
    with gzip.open(path, 'rb') as fh:
        return json.loads(fh.read().decode('utf-8'))


def run_experiment(sources, out_dir=OUT, train_sites=TRAIN, pilot_sites=PILOT, test_sites=TEST,
                   train_n=TRAIN_N, test_n=TEST_N,
                   p1_digests=PREV_P1_DIGESTS, p2_tr_digests=PREV_P2_TRAIN_DIGESTS,
                   p2_pi_digests=PREV_P2_PILOT_DIGESTS,
                   p1_train_n=256, p1_pilot_n=2000, p2_train_n=256, p2_pilot_n=2000,
                   min_counts=MIN_COUNTS, strong_w_grid=STRONG_W_GRID,
                   strong_ov_grid=STRONG_OV_GRID, tree_criteria=TREE_CRITERIA,
                   tree_depths=TREE_DEPTHS, tree_min_leaves=TREE_MIN_LEAVES,
                   tree_bins=TREE_BINS, bootstrap_reps=BOOTSTRAP_REPS,
                   reader=None):
    """Run Stage 0 (exclusion), Stage 1 (train only), Stage 2 (test eval)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reader is None:
        reader = GuardedReader(sources)

    # Verify manifest contains all required sites with no overlap.
    all_needed = list(train_sites) + list(pilot_sites) + list(test_sites)
    assert len(all_needed) == len(set(all_needed))
    assert set(all_needed).issubset(sources)

    # Stage 0: Reproduce prior sibling & sibling_lite panels for exclusion only.
    reader.set_phase('prep')
    excluded, excluded_prior = build_excluded_prior(
        reader, train_sites, pilot_sites,
        p1_digests, p2_tr_digests, p2_pi_digests,
        p1_train_n, p1_pilot_n, p2_train_n, p2_pilot_n,
    )
    prior_count = len(excluded)
    print(f'STAGE0 excluded prior unique tuples: {prior_count}', flush=True)

    # Stage 1: TRAIN only (zero TEST files opened).
    reader.set_phase('train')
    saved_train, train_timings, train_panels, train_meta = collect_train(
        reader, train_sites, excluded, n=train_n, reps=TRAIN_REPS, seed_base=TRAIN_SEED_BASE
    )
    params = fit_all_from_records(
        saved_train, train_meta, train_sites,
        min_counts=min_counts, strong_w_grid=strong_w_grid,
        strong_ov_grid=strong_ov_grid, tree_criteria=tree_criteria,
        tree_depths=tree_depths, tree_min_leaves=tree_min_leaves,
        tree_bins=tree_bins,
    )
    assert all(entry['site'] not in test_sites for entry in reader.log)
    print(
        'STAGE1 frozen params:',
        'cheap_thr', round(params['cheap_ratio']['threshold'], 4),
        'strong', params['strong_rule']['weights'], round(params['strong_rule']['threshold'], 4),
        'table_m', params['prev_table']['min_count'],
        'tree', params['cost_tree']['criterion'],
        'd', params['cost_tree']['max_depth'],
        'ml', params['cost_tree']['min_leaf'],
        'leaves', params['cost_tree']['stats']['leaves'],
        'fit_ms', round(params['cost_tree']['fit_ns'] / 1e6, 1),
        flush=True,
    )

    # Stage 2: TEST only (no training/tuning).
    reader.set_phase('test')
    sites_data = {}
    test_panels = {}
    choices_b64 = {}
    seen_test = set()
    total_rejects = 0
    for i, site in enumerate(test_sites):
        rows = reader.read_site(site)
        seed = TEST_SEED_BASE + i
        panel, rejects = generate_unique_panel(rows, test_n, seed, excluded)
        total_rejects += rejects
        # Explicit global uniqueness check across TEST sites.
        for q in panel:
            assert q not in seen_test, f'Global TEST duplicate: {q}'
            seen_test.add(q)
        assert len(panel) == test_n
        site_summary, site_choices = measure_test_site(rows, panel, seed, params)
        site_summary['rejects'] = rejects
        sites_data[site] = site_summary
        test_panels[site] = [list(q) for q in panel]
        choices_b64[site] = site_choices
        print(
            f'STAGE2 {site} ({i + 1}/{len(test_sites)}):',
            'nonempty', site_summary['nonempty'],
            'tree_ms', round(site_summary['mean_totals']['cost_tree']['total_ns'] / 1e6, 2),
            'strong_ms', round(site_summary['mean_totals']['strong_rule']['total_ns'] / 1e6, 2),
            'cheap_ms', round(site_summary['mean_totals']['cheap_ratio']['total_ns'] / 1e6, 2),
            'native_ms', round(site_summary['mean_totals']['native']['total_ns'] / 1e6, 2),
            'table_ms', round(site_summary['mean_totals']['prev_table']['total_ns'] / 1e6, 2),
            flush=True,
        )
        del rows
    reader.set_phase('done')

    assert len(seen_test) == test_n * len(test_sites)
    per_policy, per_site_srv, per_site_loop, per_site_pass_srv = compute_accounting(
        sites_data, train_timings, params, test_sites
    )
    comparisons = evaluate_comparisons(
        per_policy, per_site_srv, per_site_pass_srv,
        seed=BOOTSTRAP_SEED, reps=bootstrap_reps,
    )
    total_diag = dict(
        replay_sql_ns=sum(sites_data[s]['diag']['replay_sql_ns'] for s in test_sites),
        min_sql_ns=sum(sites_data[s]['diag']['min_sql_ns'] for s in test_sites),
        pa_agreements=sum(sites_data[s]['diag']['pa_agreements'] for s in test_sites),
        total_queries=len(seen_test),
        total_executions=len(seen_test) * TEST_REPS * len(POLICIES),
        total_rejects=total_rejects,
        prior_excluded_unique=prior_count,
    )

    summary = dict(
        sqlite=sqlite3.sqlite_version,
        attribution=(
            'Numeric post projections from SEqlite (2024-04-01), remixed by Jason Punyon '
            'from Stack Exchange contributor data under CC BY-SA 4.0.'
        ),
        disclosure=(
            'The 10 TEST databases were never seen by sibling, sibling_lite, or this selector, '
            'but were reused by unrelated prior SQL studies (e.g., sql-arrival-test).'
        ),
        seeds=dict(
            train_base=TRAIN_SEED_BASE,
            test_base=TEST_SEED_BASE,
            train_n=train_n,
            train_reps=TRAIN_REPS,
            test_n=test_n,
            test_reps=TEST_REPS,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_reps=bootstrap_reps,
        ),
        splits=dict(train=list(train_sites), pilot_excluded=list(pilot_sites), test=list(test_sites)),
        read_log=reader.log,
        train_timings=train_timings,
        train_meta=train_meta,
        params=params,
        sites=sites_data,
        policies=per_policy,
        per_site_serving_ns=per_site_srv,
        per_site_loop_ns=per_site_loop,
        comparisons=comparisons,
        diag=total_diag,
    )
    excluded_all = dict(**excluded_prior, new_train=train_panels)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out_dir / 'train_records.json').write_text(json.dumps(saved_train))
    _write_json_gz(out_dir / 'test_queries.json.gz', test_panels)
    _write_json_gz(out_dir / 'excluded_queries.json.gz', excluded_all)
    _write_json_gz(out_dir / 'choices.json.gz', choices_b64)

    print('VERDICT:', comparisons['verdict'],
          'best_tuned_rule:', comparisons['best_tuned_rule'],
          'fastest_baseline:', comparisons['fastest_baseline'], flush=True)
    for k in POLICIES:
        p = per_policy[k]
        print(
            k,
            'total_s', round(p['total_ns'] / 1e9, 4),
            'srv_s', round(p['serving_total_ns'] / 1e9, 4),
            'loop_s', round(p['loop_ns'] / 1e9, 4),
            'infer_s', round(p['infer_ns'] / 1e9, 4),
            'off_s', round(p['offline_fixed_ns'] / 1e9, 4),
            flush=True,
        )
    return summary


def audit_final(
    root,
    check_prior_digests=True,
    min_counts=MIN_COUNTS,
    strong_w_grid=STRONG_W_GRID,
    strong_ov_grid=STRONG_OV_GRID,
    tree_criteria=TREE_CRITERIA,
    tree_depths=TREE_DEPTHS,
    tree_min_leaves=TREE_MIN_LEAVES,
    tree_bins=TREE_BINS,
    bootstrap_reps=BOOTSTRAP_REPS,
):
    """Independent offline audit from compact traces."""
    root = Path(root)
    summary = json.loads((root / 'summary.json').read_text())
    train_saved = json.loads((root / 'train_records.json').read_text())
    test_panels = _read_json_gz(root / 'test_queries.json.gz')
    excluded_all = _read_json_gz(root / 'excluded_queries.json.gz')
    choices_b64 = _read_json_gz(root / 'choices.json.gz')

    train_sites = summary['splits']['train']
    pilot_sites = summary['splits']['pilot_excluded']
    test_sites = summary['splits']['test']
    test_n = summary['seeds']['test_n']
    train_n = summary['seeds']['train_n']

    # 1. Verify strict phase ordering in read_log (zero TEST read before Stage 2).
    seen_phase = []
    for entry in summary['read_log']:
        ph, site = entry['phase'], entry['site']
        if ph == 'prep':
            assert site in train_sites or site in pilot_sites
        elif ph == 'train':
            assert site in train_sites
        elif ph == 'test':
            assert site in test_sites
        else:
            raise AssertionError(f'Unknown phase {ph}')
        seen_phase.append(ph)
    order_map = dict(prep=0, train=1, test=2)
    assert all(order_map[a] <= order_map[b] for a, b in zip(seen_phase, seen_phase[1:]))

    # 2. Verify global uniqueness and zero overlap with prior sibling + new TRAIN panels.
    excluded = set()
    for bucket in ('p1_train', 'p1_pilot', 'p2_train', 'p2_pilot', 'new_train'):
        for site, qs in excluded_all[bucket].items():
            if check_prior_digests:
                if bucket == 'p1_train':
                    assert digest(qs) == PREV_P1_DIGESTS[site]
                elif bucket == 'p1_pilot':
                    assert digest(qs) == PREV_P1_DIGESTS[site]
                elif bucket == 'p2_train':
                    assert digest(qs) == PREV_P2_TRAIN_DIGESTS[site]
                elif bucket == 'p2_pilot':
                    assert digest(qs) == PREV_P2_PILOT_DIGESTS[site]
                elif bucket == 'new_train':
                    assert digest(qs) == summary['train_meta'][site]['queries']
                    assert len(qs) == train_n
            for q in qs:
                assert len(q) == 7
                excluded.add(tuple(q))

    seen_test = set()
    for site in test_sites:
        qs = test_panels[site]
        assert len(qs) == test_n
        assert digest(qs) == summary['sites'][site]['queries_digest']
        for q in qs:
            assert len(q) == 7 and all(type(v) is int for v in q)
            qt = tuple(q)
            assert qt not in excluded, f'Overlap with excluded panel: {site} {qt}'
            assert qt not in seen_test, f'Global TEST duplicate: {site} {qt}'
            seen_test.add(qt)
    assert len(seen_test) == test_n * len(test_sites)

    # 3. Independently refit all 4 tuned policies from train_records.json.
    assert len(train_saved) == len(train_sites) * train_n
    re_params = fit_all_from_records(
        train_saved, summary['train_meta'], train_sites,
        min_counts=min_counts, strong_w_grid=strong_w_grid,
        strong_ov_grid=strong_ov_grid, tree_criteria=tree_criteria,
        tree_depths=tree_depths, tree_min_leaves=tree_min_leaves,
        tree_bins=tree_bins,
    )
    assert re_params['cheap_ratio']['threshold'] == summary['params']['cheap_ratio']['threshold']
    assert re_params['strong_rule']['weights'] == summary['params']['strong_rule']['weights']
    assert re_params['strong_rule']['threshold'] == summary['params']['strong_rule']['threshold']
    assert re_params['prev_table']['min_count'] == summary['params']['prev_table']['min_count']
    assert re_params['prev_table']['table'] == summary['params']['prev_table']['table']
    assert re_params['prev_table']['levels'] == summary['params']['prev_table']['levels']
    assert re_params['cost_tree']['criterion'] == summary['params']['cost_tree']['criterion']
    assert re_params['cost_tree']['max_depth'] == summary['params']['cost_tree']['max_depth']
    assert re_params['cost_tree']['min_leaf'] == summary['params']['cost_tree']['min_leaf']
    assert re_params['cost_tree']['tree'] == summary['params']['cost_tree']['tree']
    assert re_params['cost_tree']['cv_ns'] == summary['params']['cost_tree']['cv_ns']

    # 4. Verify per-site arithmetic, choice bitstrings, digests, and totals.
    for site in test_sites:
        sd = summary['sites'][site]
        assert sd['n'] == test_n
        assert len(sd['pass_totals']) == 2
        for k in POLICIES:
            for m in ('infer_ns', 'sql_ns', 'total_ns'):
                p0 = sd['pass_totals'][0][k][m]
                p1 = sd['pass_totals'][1][k][m]
                assert sd['mean_totals'][k][m] == 0.5 * (p0 + p1)
            for p_idx in (0, 1):
                pt = sd['pass_totals'][p_idx][k]
                assert pt['infer_ns'] >= 0 and pt['sql_ns'] > 0
                assert pt['total_ns'] == pt['infer_ns'] + pt['sql_ns']
                if k not in SELECTORS:
                    assert pt['infer_ns'] == 0
        for k in SELECTORS:
            bits = unpack_choices(choices_b64[site][k], test_n)
            a_cnt = sum(bits)
            assert sd['choice_counts'][k] == dict(P=test_n - a_cnt, A=a_cnt)
            assert hashlib.sha256(bytes(bits)).hexdigest() == sd['choice_digests'][k]
        t_bits = unpack_choices(choices_b64[site]['cost_tree'], test_n)
        s_bits = unpack_choices(choices_b64[site]['strong_rule'], test_n)
        c_bits = unpack_choices(choices_b64[site]['cheap_ratio'], test_n)
        b_bits = unpack_choices(choices_b64[site]['prev_table'], test_n)
        assert sd['disagree_tree_vs_strong'] == sum(x != y for x, y in zip(t_bits, s_bits))
        assert sd['disagree_tree_vs_cheap'] == sum(x != y for x, y in zip(t_bits, c_bits))
        assert sd['disagree_tree_vs_table'] == sum(x != y for x, y in zip(t_bits, b_bits))

    re_policy, re_srv, re_loop, re_pass_srv = compute_accounting(
        summary['sites'], summary['train_timings'], summary['params'], test_sites
    )
    assert re_policy == summary['policies']
    assert re_srv == summary['per_site_serving_ns']
    assert re_loop == summary['per_site_loop_ns']

    re_comp = evaluate_comparisons(
        re_policy, re_srv, re_pass_srv, seed=BOOTSTRAP_SEED, reps=bootstrap_reps
    )
    assert re_comp == summary['comparisons']

    # Independent bootstrap seed cross-check.
    audit_comp = evaluate_comparisons(
        re_policy, re_srv, re_pass_srv, seed=BOOTSTRAP_AUDIT_SEED, reps=bootstrap_reps
    )
    report = dict(
        verified=True,
        global_unique_test=len(seen_test),
        prior_and_train_excluded=len(excluded),
        verdict=re_comp['verdict'],
        best_tuned_rule=re_comp['best_tuned_rule'],
        fastest_baseline=re_comp['fastest_baseline'],
        fastest_serving_baseline=re_comp['fastest_serving_baseline'],
        pass_vs_cheapest_tuned_rule=re_comp['pass_vs_cheapest_tuned_rule'],
        pass_vs_fastest_baseline=re_comp['pass_vs_fastest_baseline'],
        primary_bootstrap=re_comp['vs'],
        independent_seed_bootstrap=audit_comp['vs'],
        policies=re_policy,
        diag=summary['diag'],
    )
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
