"""File-backed SQLite physical-fetch feasibility study (index lookup vs scan)."""
from bisect import bisect_left, bisect_right
from collections import Counter
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile
from time import perf_counter_ns as clock

from .arrival import OUT, digest, read
from .arrival_sources import PILOT, TEST, TRAIN

PAGE_SIZE = 4096
CACHE_KIB = 64
CACHE_PAGES = (CACHE_KIB * 1024) // PAGE_SIZE
PAD_BYTES = 256
STRIDE = 8
KINDS = (1, 2)
REGIMES = ('selective_tail', 'broad_mass', 'mid_transition', 'mixed_drift')
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TABLES = {
    'index': 'posts INDEXED BY by_score',
    'scan': 'posts NOT INDEXED',
    'native': 'posts',
    'covering': 'posts INDEXED BY cov_kind_score',
}
PASS_A_PATHS = ('index', 'scan', 'native')
TRAIN_PER_REGIME = 60
PILOT_PER_REGIME = 150
TRAIN_SEED = 910100
PILOT_SEED = 920200


def sql(path, q):
    shape, lo, hi, kind = q
    tbl = TABLES[path]
    if shape == 'ge':
        return (
            f'SELECT count(*), coalesce(sum(score), 0) FROM {tbl} '
            'WHERE kind=? AND score>=?',
            (kind, lo),
        )
    if shape == 'between':
        return (
            f'SELECT count(*), coalesce(sum(score), 0) FROM {tbl} '
            'WHERE kind=? AND score BETWEEN ? AND ?',
            (kind, lo, hi),
        )
    raise ValueError(f'unknown query shape: {shape!r}')


def _sample_regime(regime, rng):
    """Prior-only parameter draw; never inspects site data or target outcomes."""
    kind = rng.choice(KINDS)
    if regime == 'selective_tail':
        if rng.random() < 0.35:
            return ('ge', rng.randint(8, 120), None, kind)
        lo = rng.randint(5, 80)
        return ('between', lo, lo + rng.randint(0, 40), kind)
    if regime == 'broad_mass':
        if rng.random() < 0.15:
            return ('ge', rng.randint(-15, 1), None, kind)
        return ('between', rng.randint(-15, 0), rng.randint(0, 40), kind)
    if regime == 'mid_transition':
        if rng.random() < 0.20:
            return ('ge', rng.randint(1, 15), None, kind)
        lo = rng.randint(-2, 12)
        return ('between', lo, lo + rng.randint(0, 20), kind)
    if regime == 'mixed_drift':
        arm = rng.randrange(3)
        if arm == 0:
            lo = rng.randint(-30, -1)
            return ('between', lo, rng.randint(lo, -1), kind)
        if arm == 1:
            if rng.random() < 0.20:
                return ('ge', rng.randint(-10, 1), None, kind)
            return ('between', rng.randint(-10, 0), rng.randint(1, 35), kind)
        if rng.random() < 0.45:
            return ('ge', rng.randint(15, 150), None, kind)
        lo = rng.randint(15, 100)
        return ('between', lo, lo + rng.randint(0, 50), kind)
    raise ValueError(f'unknown regime: {regime!r}')


def generate_queries(per_regime, seed):
    """Generate distinct prior-only queries grouped into chronological regimes."""
    rng = random.Random(seed)
    panel = []
    for idx, regime in enumerate(REGIMES):
        seen = {}
        attempts = 0
        limit = max(200, per_regime * 40)
        while len(seen) < per_regime and attempts < limit:
            attempts += 1
            seen[_sample_regime(regime, rng)] = None
        if len(seen) < per_regime:
            raise ValueError(f'insufficient distinct prior queries for {regime}')
        for q in seen:
            panel.append((idx, regime, q))
    return panel


class TruthIndex:
    """Exact pure-Python reference for (count, sum(score)) verification."""

    def __init__(self, rows):
        buckets = {}
        self.all_scores = []
        for _, _, score, kind in rows:
            buckets.setdefault(kind, []).append(score)
            self.all_scores.append(score)
        self.all_scores.sort()
        self.total_rows = len(self.all_scores)
        self.scores = {}
        self.prefix = {}
        for kind, vals in buckets.items():
            vals.sort()
            pref = [0] * (len(vals) + 1)
            acc = 0
            for i, v in enumerate(vals):
                acc += v
                pref[i + 1] = acc
            self.scores[kind] = vals
            self.prefix[kind] = pref

    def exact(self, q):
        shape, lo, hi, kind = q
        vals = self.scores.get(kind)
        if not vals:
            return (0, 0)
        i = bisect_left(vals, lo)
        j = len(vals) if shape == 'ge' else bisect_right(vals, hi)
        if j <= i:
            return (0, 0)
        pref = self.prefix[kind]
        return (j - i, pref[j] - pref[i])

    def score_selectivity(self, q):
        shape, lo, hi, _ = q
        if self.total_rows == 0:
            return 0.0
        i = bisect_left(self.all_scores, lo)
        j = self.total_rows if shape == 'ge' else bisect_right(self.all_scores, hi)
        return max(0, j - i) / self.total_rows


class ScoreStats:
    """Strided score histogram built directly from SQLite (no free memory access)."""

    def __init__(self, scores, n_rows, heap_pages, cache_pages=CACHE_PAGES):
        self.scores = sorted(scores)
        self.m = len(self.scores)
        self.n = max(n_rows, 1)
        self.pages = max(heap_pages, 1)
        self.cache_pages = cache_pages
        self.miss_prob = max(0.0, 1.0 - cache_pages / self.pages)

    @classmethod
    def from_db(cls, con, stride, heap_pages, row_limit=None):
        t0 = clock()
        if row_limit is None:
            cur = con.execute('SELECT score FROM posts')
        else:
            cur = con.execute('SELECT score FROM posts ORDER BY id LIMIT ?', (row_limit,))
        sampled = []
        n = 0
        for (score,) in cur:
            if n % stride == 0:
                sampled.append(score)
            n += 1
        stats = cls(sampled, n, heap_pages)
        return stats, clock() - t0

    def est_selectivity(self, q):
        shape, lo, hi, _ = q
        if self.m == 0:
            return 0.0
        i = bisect_left(self.scores, lo)
        j = self.m if shape == 'ge' else bisect_right(self.scores, hi)
        return min(1.0, max(0, j - i) / self.m)


def cost_ratio(sel, miss_prob, alpha):
    return sel * (alpha + (1.0 - alpha) * miss_prob)


def tune(records):
    """Exact grid-over-alpha + sweep-over-threshold minimizing training latency."""
    if not records:
        return (1.0, -1.0)
    best_global = None
    for alpha in ALPHAS:
        diffs = Counter()
        loss = 0
        for sel, miss_prob, idx_ns, scan_ns in records:
            loss += scan_ns
            r = cost_ratio(sel, miss_prob, alpha)
            diffs[r] += idx_ns - scan_ns
        best = (loss, -1.0)
        for r, delta in sorted(diffs.items()):
            loss += delta
            best = min(best, (loss, r))
        cand = (best[0], alpha, best[1])
        if best_global is None or cand < best_global:
            best_global = cand
    return (best_global[1], best_global[2])


def _open_readonly(db_path, cache_kib=CACHE_KIB):
    con = sqlite3.connect(str(db_path), cached_statements=64)
    con.execute(f'PRAGMA cache_size=-{cache_kib}')
    con.execute('PRAGMA mmap_size=0')
    con.execute('PRAGMA temp_store=MEMORY')
    con.execute('PRAGMA query_only=ON')
    return con


def _verify_plans(con, expected_kind):
    plans = {}
    for shape in ('ge', 'between'):
        q = (shape, 1, 10, 1) if shape == 'between' else (shape, 1, None, 1)
        stmt, args = sql(expected_kind, q)
        detail = ' | '.join(r[3] for r in con.execute('EXPLAIN QUERY PLAN ' + stmt, args))
        plans[shape] = detail
        if expected_kind == 'index':
            if 'USING INDEX by_score' not in detail or 'COVERING' in detail:
                raise RuntimeError(f'unexpected index plan: {detail}')
        elif expected_kind == 'scan':
            if 'SCAN posts' not in detail or 'INDEX' in detail:
                raise RuntimeError(f'unexpected scan plan: {detail}')
        elif expected_kind == 'covering':
            if 'COVERING INDEX cov_kind_score' not in detail:
                raise RuntimeError(f'unexpected covering plan: {detail}')
    return plans


def measure_site(
    rows,
    per_regime,
    seed,
    repeats,
    pad_bytes=PAD_BYTES,
    cache_kib=CACHE_KIB,
    stride=STRIDE,
):
    """Build file-backed SQLite DB, time Pass A (index/scan/native) and Pass B (covering)."""
    assert len(rows) >= 2, 'need at least 2 rows'
    truth = TruthIndex(rows)
    panel = generate_queries(per_regime, seed)
    pad = 'x' * pad_bytes
    rng = random.Random(seed + 1000)
    db_rows = [(i, k, s, p, pad) for i, p, s, k in rows]

    with tempfile.TemporaryDirectory(prefix='fetch_pilot_') as tmpdir:
        db_path = Path(tmpdir) / 'posts.sqlite'

        # Build base table without any secondary index.
        t0 = clock()
        con = sqlite3.connect(str(db_path))
        con.execute(f'PRAGMA page_size={PAGE_SIZE}')
        con.execute(f'PRAGMA cache_size=-{cache_kib}')
        con.execute('PRAGMA mmap_size=0')
        con.execute('PRAGMA temp_store=MEMORY')
        con.execute('PRAGMA synchronous=NORMAL')
        con.execute(
            'CREATE TABLE posts('
            'id INTEGER PRIMARY KEY, '
            'kind INTEGER NOT NULL, '
            'score INTEGER NOT NULL, '
            'parent INTEGER, '
            'body TEXT NOT NULL)'
        )
        con.executemany('INSERT INTO posts VALUES(?,?,?,?,?)', db_rows)
        con.commit()
        table_build_ns = clock() - t0
        heap_pages = con.execute('PRAGMA page_count').fetchone()[0]
        table_bytes = os.path.getsize(db_path)

        # Build non-covering secondary index and ANALYZE.
        t1 = clock()
        con.execute('CREATE INDEX by_score ON posts(score)')
        con.commit()
        by_score_ns = clock() - t1
        pages_after_by_score = con.execute('PRAGMA page_count').fetchone()[0]
        by_score_bytes = os.path.getsize(db_path)

        t2 = clock()
        con.execute('ANALYZE')
        con.commit()
        analyze_ns = clock() - t2
        con.close()

        # Pass A: readonly connection with small cache.
        con = _open_readonly(db_path, cache_kib=cache_kib)
        try:
            plans = {
                'index': _verify_plans(con, 'index'),
                'scan': _verify_plans(con, 'scan'),
            }
            plans['native'] = {
                shape: ' | '.join(
                    r[3]
                    for r in con.execute(
                        'EXPLAIN QUERY PLAN ' + sql('native', (shape, 1, 10 if shape == 'between' else None, 1))[0],
                        sql('native', (shape, 1, 10 if shape == 'between' else None, 1))[1],
                    )
                )
                for shape in ('ge', 'between')
            }

            stats, stats_ns = ScoreStats.from_db(con, stride, heap_pages)
            stale_stats, stale_stats_ns = ScoreStats.from_db(
                con, stride, heap_pages, row_limit=len(rows) // 2
            )

            records = []
            native_index_count = 0
            for idx, regime, q in panel:
                expected = truth.exact(q)
                true_sel = truth.score_selectivity(q)

                tf0 = clock()
                est_sel = stats.est_selectivity(q)
                feature_ns = clock() - tf0

                ts0 = clock()
                stale_est_sel = stale_stats.est_selectivity(q)
                stale_feature_ns = clock() - ts0

                native_stmt, native_args = sql('native', q)
                native_plan = ' | '.join(
                    r[3] for r in con.execute('EXPLAIN QUERY PLAN ' + native_stmt, native_args)
                )
                native_used_index = 'USING INDEX' in native_plan
                if native_used_index:
                    native_index_count += 1

                order = list(PASS_A_PATHS)
                rng.shuffle(order)
                times = []
                for _ in range(repeats):
                    costs = {}
                    for path in order:
                        stmt, args = sql(path, q)
                        tq = clock()
                        got = con.execute(stmt, args).fetchone()
                        costs[path] = clock() - tq
                        if got != expected or type(got[0]) is not int or type(got[1]) is not int:
                            raise AssertionError(
                                f'exact mismatch path={path} q={q} got={got} expected={expected}'
                            )
                    times.append(costs)
                    order.reverse()

                records.append(
                    dict(
                        regime_idx=idx,
                        regime=regime,
                        q=list(q),
                        true_sel=true_sel,
                        est_sel=est_sel,
                        stale_est_sel=stale_est_sel,
                        feature_ns=feature_ns,
                        stale_feature_ns=stale_feature_ns,
                        native_used_index=native_used_index,
                        expected=list(expected),
                        times=times,
                    )
                )
        finally:
            con.close()

        # Build covering index and explicitly price construction time and size.
        con = sqlite3.connect(str(db_path))
        con.execute(f'PRAGMA cache_size=-{cache_kib}')
        con.execute('PRAGMA mmap_size=0')
        con.execute('PRAGMA temp_store=MEMORY')
        con.execute('PRAGMA synchronous=NORMAL')
        t3 = clock()
        con.execute('CREATE INDEX cov_kind_score ON posts(kind, score)')
        con.commit()
        cover_build_ns = clock() - t3
        pages_after_cover = con.execute('PRAGMA page_count').fetchone()[0]
        cover_bytes = os.path.getsize(db_path)
        con.close()

        # Pass B: covering index queries under the same small-cache settings.
        con = _open_readonly(db_path, cache_kib=cache_kib)
        try:
            plans['covering'] = _verify_plans(con, 'covering')
            for rec in records:
                stmt, args = sql('covering', tuple(rec['q']))
                expected = tuple(rec['expected'])
                for r_idx in range(repeats):
                    tq = clock()
                    got = con.execute(stmt, args).fetchone()
                    dt = clock() - tq
                    if got != expected or type(got[0]) is not int or type(got[1]) is not int:
                        raise AssertionError(
                            f'exact mismatch path=covering q={rec["q"]} got={got} expected={expected}'
                        )
                    rec['times'][r_idx]['covering'] = dt
        finally:
            con.close()

    meta = dict(
        rows=len(rows),
        pad_bytes=pad_bytes,
        page_size=PAGE_SIZE,
        cache_kib=cache_kib,
        cache_pages=(cache_kib * 1024) // PAGE_SIZE,
        stride=stride,
        heap_pages=heap_pages,
        pages_after_by_score=pages_after_by_score,
        pages_after_cover=pages_after_cover,
        cover_extra_pages=pages_after_cover - pages_after_by_score,
        table_bytes=table_bytes,
        by_score_bytes=by_score_bytes,
        cover_bytes=cover_bytes,
        miss_prob=stats.miss_prob,
        stale_miss_prob=stale_stats.miss_prob,
        table_build_ns=table_build_ns,
        by_score_ns=by_score_ns,
        analyze_ns=analyze_ns,
        cover_build_ns=cover_build_ns,
        stats_ns=stats_ns,
        stale_stats_ns=stale_stats_ns,
        plans=plans,
        native_index_frac=native_index_count / len(records),
        queries_sha=digest([r['q'] for r in records]),
        n_queries=len(records),
        nonempty_queries=sum(r['expected'][0] > 0 for r in records),
        repeats=repeats,
    )
    return records, meta


def _score_subset(records, miss_prob, alpha, tau):
    q_totals = Counter()
    choices = Counter()
    for rec in records:
        pair = rec['times']
        assert len(pair) == 2, 'two-pass scoring requires repeats=2'
        pick_rule = 'index' if cost_ratio(rec['est_sel'], miss_prob, alpha) <= tau else 'scan'
        pick_stale = (
            'index' if cost_ratio(rec['stale_est_sel'], miss_prob, alpha) <= tau else 'scan'
        )
        choices[f'rule_{pick_rule}'] += 1
        choices[f'stale_{pick_stale}'] += 1
        choices['native_index' if rec['native_used_index'] else 'native_scan'] += 1
        for chooser, timing in (pair, pair[::-1]):
            for path in ('index', 'scan', 'native', 'covering'):
                q_totals[path] += timing[path]
            oracle_pick = min(('index', 'scan'), key=chooser.get)
            choices[f'two_pass_{oracle_pick}'] += 1
            q_totals['rule'] += timing[pick_rule] + rec['feature_ns']
            q_totals['rule_stale'] += timing[pick_stale] + rec['stale_feature_ns']
            q_totals['two_pass_no_overhead'] += timing[oracle_pick]
            q_totals['two_pass'] += timing[oracle_pick] + rec['feature_ns']
            q_totals['min_oracle'] += min(timing['index'], timing['scan'])
            q_totals['feature_ns'] += rec['feature_ns']
    out = {k: v / 2.0 for k, v in q_totals.items()}
    return out, {k: v / 2.0 if k.startswith('two_pass_') else v for k, v in choices.items()}


def score_site(records, meta, alpha, tau):
    query, choices = _score_subset(records, meta['miss_prob'], alpha, tau)
    base_idx = meta['table_build_ns'] + meta['by_score_ns'] + meta['analyze_ns']
    total = {
        'scan_standalone': meta['table_build_ns'] + query['scan'],
        'scan': base_idx + query['scan'],
        'index': base_idx + query['index'],
        'native': base_idx + query['native'],
        'covering_standalone': meta['table_build_ns'] + meta['cover_build_ns'] + query['covering'],
        'covering_added': base_idx + meta['cover_build_ns'] + query['covering'],
        'rule': base_idx + meta['stats_ns'] + query['rule'],
        'rule_stale': base_idx + meta['stale_stats_ns'] + query['rule_stale'],
        'two_pass_no_overhead': base_idx + query['two_pass_no_overhead'],
        'two_pass': base_idx + meta['stats_ns'] + query['two_pass'],
        'min_oracle': base_idx + query['min_oracle'],
    }
    by_regime = {}
    for idx, regime in enumerate(REGIMES):
        sub = [r for r in records if r['regime_idx'] == idx]
        rq, rc = _score_subset(sub, meta['miss_prob'], alpha, tau)
        by_regime[regime] = dict(n=len(sub), query_ns=rq, choices=rc)
    return dict(query_ns=query, total_ns=total, choices=choices, by_regime=by_regime)


def _savings_block(query_ns, total_ns, cover_build_ns, n_queries):
    non_cover_total_keys = ('scan_standalone', 'scan', 'index', 'native', 'rule')
    incl_cover_total_keys = non_cover_total_keys + ('covering_standalone', 'covering_added')
    non_cover_q_keys = ('scan', 'index', 'native', 'rule')
    incl_cover_q_keys = non_cover_q_keys + ('covering',)

    ref_total_nc = min(total_ns[k] for k in non_cover_total_keys)
    ref_total_nc_name = min(non_cover_total_keys, key=total_ns.get)
    ref_total_ic = min(total_ns[k] for k in incl_cover_total_keys)
    ref_total_ic_name = min(incl_cover_total_keys, key=total_ns.get)
    ref_q_nc = min(query_ns[k] for k in non_cover_q_keys)
    ref_q_nc_name = min(non_cover_q_keys, key=query_ns.get)
    ref_q_ic = min(query_ns[k] for k in incl_cover_q_keys)
    ref_q_ic_name = min(incl_cover_q_keys, key=query_ns.get)

    per_q_gap = (ref_q_nc - query_ns['covering']) / max(n_queries, 1)
    breakeven = (cover_build_ns / per_q_gap) if per_q_gap > 0 else None

    return dict(
        ref_total_non_cover=dict(arm=ref_total_nc_name, ns=ref_total_nc),
        ref_total_incl_cover=dict(arm=ref_total_ic_name, ns=ref_total_ic),
        ref_query_non_cover=dict(arm=ref_q_nc_name, ns=ref_q_nc),
        ref_query_incl_cover=dict(arm=ref_q_ic_name, ns=ref_q_ic),
        two_pass_saving_total_non_cover=1.0 - total_ns['two_pass'] / ref_total_nc,
        two_pass_saving_total_incl_cover=1.0 - total_ns['two_pass'] / ref_total_ic,
        two_pass_saving_total_no_oh_non_cover=1.0 - total_ns['two_pass_no_overhead'] / ref_total_nc,
        two_pass_saving_query_non_cover=1.0 - query_ns['two_pass'] / ref_q_nc,
        two_pass_saving_query_no_oh_non_cover=1.0 - query_ns['two_pass_no_overhead'] / ref_q_nc,
        two_pass_saving_query_incl_cover=1.0 - query_ns['two_pass'] / ref_q_ic,
        two_pass_saving_vs_rule_total=1.0 - total_ns['two_pass'] / total_ns['rule'],
        two_pass_saving_vs_rule_query=1.0 - query_ns['two_pass'] / query_ns['rule'],
        rule_saving_vs_native_total=1.0 - total_ns['rule'] / total_ns['native'],
        rule_stale_vs_rule_query=query_ns['rule_stale'] / query_ns['rule'] - 1.0,
        optimistic_saving_total_non_cover=1.0 - total_ns['min_oracle'] / ref_total_nc,
        optimistic_saving_query_non_cover=1.0 - query_ns['min_oracle'] / ref_q_nc,
        covering_breakeven_queries_vs_best_non_cover=breakeven,
        gate_15pct_total_non_cover=(1.0 - total_ns['two_pass'] / ref_total_nc) >= 0.15,
        gate_15pct_total_incl_cover=(1.0 - total_ns['two_pass'] / ref_total_ic) >= 0.15,
        gate_15pct_query_non_cover=(1.0 - query_ns['two_pass'] / ref_q_nc) >= 0.15,
        gate_15pct_query_incl_cover=(1.0 - query_ns['two_pass'] / ref_q_ic) >= 0.15,
    )


def _train_summary(records, meta, alpha, tau):
    q = Counter()
    for rec in records:
        t = rec['times'][0]
        for path in ('index', 'scan', 'native', 'covering'):
            q[path] += t[path]
        pick = 'index' if cost_ratio(rec['est_sel'], meta['miss_prob'], alpha) <= tau else 'scan'
        q['rule'] += t[pick] + rec['feature_ns']
        q['min_oracle'] += min(t['index'], t['scan'])
    return dict(meta=meta, query_ns=dict(q))


def pilot(sources):
    assert set(TRAIN).isdisjoint(TEST) and set(PILOT).isdisjoint(TEST)
    allowed = set(TRAIN) | set(PILOT)
    sources = {k: v for k, v in sources.items() if k in allowed}
    assert set(sources) == allowed, f'expected TRAIN+PILOT only, got {sorted(sources)}'

    train_fit = []
    train_raw = {}
    for i, site in enumerate(TRAIN):
        print(f'[train] {site} start', flush=True)
        rows = read(site, sources)
        records, meta = measure_site(
            rows, per_regime=TRAIN_PER_REGIME, seed=TRAIN_SEED + i, repeats=1
        )
        train_fit.extend(
            (r['est_sel'], meta['miss_prob'], r['times'][0]['index'], r['times'][0]['scan'])
            for r in records
        )
        train_raw[site] = (records, meta)
        print(
            f'[train] {site} rows={meta["rows"]} tbl_ms={meta["table_build_ns"]/1e6:.1f} '
            f'cov_ms={meta["cover_build_ns"]/1e6:.1f} native_idx={meta["native_index_frac"]:.2f}',
            flush=True,
        )

    alpha, tau = tune(train_fit)
    print(f'[tune] alpha={alpha} tau={tau:.6f} n_train={len(train_fit)}', flush=True)

    train_details = {
        site: _train_summary(recs, meta, alpha, tau) for site, (recs, meta) in train_raw.items()
    }

    pilot_details = {}
    agg_query = Counter()
    agg_total = Counter()
    agg_cover_build = 0
    agg_queries = 0
    agg_regimes = {r: dict(n=0, query_ns=Counter(), choices=Counter()) for r in REGIMES}

    for i, site in enumerate(PILOT):
        print(f'[pilot] {site} start', flush=True)
        rows = read(site, sources)
        records, meta = measure_site(
            rows, per_regime=PILOT_PER_REGIME, seed=PILOT_SEED + i, repeats=2
        )
        scored = score_site(records, meta, alpha, tau)
        site_savings = _savings_block(
            scored['query_ns'], scored['total_ns'], meta['cover_build_ns'], meta['n_queries']
        )
        pilot_details[site] = dict(meta=meta, **scored, savings=site_savings)
        agg_query.update(scored['query_ns'])
        agg_total.update(scored['total_ns'])
        agg_cover_build += meta['cover_build_ns']
        agg_queries += meta['n_queries']
        for r in REGIMES:
            agg_regimes[r]['n'] += scored['by_regime'][r]['n']
            agg_regimes[r]['query_ns'].update(scored['by_regime'][r]['query_ns'])
            agg_regimes[r]['choices'].update(scored['by_regime'][r]['choices'])
        (OUT / f'{site}.json').write_text(json.dumps(records))
        print(
            f'[pilot] {site} rows={meta["rows"]} '
            f'2p_tot_nc={site_savings["two_pass_saving_total_non_cover"]:.3f} '
            f'2p_tot_ic={site_savings["two_pass_saving_total_incl_cover"]:.3f} '
            f'2p_q_nc={site_savings["two_pass_saving_query_non_cover"]:.3f}',
            flush=True,
        )

    agg_savings = _savings_block(dict(agg_query), dict(agg_total), agg_cover_build, agg_queries)
    regime_summary = {
        r: dict(
            n=agg_regimes[r]['n'],
            query_ns=dict(agg_regimes[r]['query_ns']),
            choices=dict(agg_regimes[r]['choices']),
            two_pass_saving_vs_best_non_cover=(
                1.0
                - agg_regimes[r]['query_ns']['two_pass']
                / min(agg_regimes[r]['query_ns'][k] for k in ('index', 'scan', 'native', 'rule'))
            ),
            two_pass_saving_vs_best_incl_cover=(
                1.0
                - agg_regimes[r]['query_ns']['two_pass']
                / min(
                    agg_regimes[r]['query_ns'][k]
                    for k in ('index', 'scan', 'native', 'rule', 'covering')
                )
            ),
        )
        for r in REGIMES
    }

    summary = dict(
        study='sql_sqlite_physical_fetch_pilot',
        sqlite=sqlite3.sqlite_version,
        config=dict(
            page_size=PAGE_SIZE,
            cache_kib=CACHE_KIB,
            cache_pages=CACHE_PAGES,
            pad_bytes=PAD_BYTES,
            stride=STRIDE,
            regimes=list(REGIMES),
            train_sites=list(TRAIN),
            pilot_sites=list(PILOT),
            test_sites_accessed=False,
            train_per_regime=TRAIN_PER_REGIME,
            pilot_per_regime=PILOT_PER_REGIME,
            os_page_cache_dropped=False,
            prior_only_query_distribution=True,
        ),
        rule_params=dict(alpha=alpha, tau=tau, n_train_records=len(train_fit)),
        train_sites=train_details,
        pilot_sites=pilot_details,
        pilot_totals=dict(query_ns=dict(agg_query), total_ns=dict(agg_total)),
        pilot_by_regime=regime_summary,
        savings=agg_savings,
        decision=(
            'defer_expensive_training'
            if not agg_savings['gate_15pct_total_incl_cover']
            and not agg_savings['gate_15pct_total_non_cover']
            else 'eligible_for_followup_review'
        ),
        non_causal_note=(
            'two_pass uses a symmetrized held-out repeat as replay headroom (non-causal); '
            'min_oracle suffers winner-curse selection bias and is strictly an optimistic bound.'
        ),
    )
    (OUT / 'pilot.json').write_text(json.dumps(summary, indent=2))
    print(
        'DONE',
        json.dumps(
            dict(
                alpha=alpha,
                tau=tau,
                savings=agg_savings,
                decision=summary['decision'],
            )
        ),
        flush=True,
    )
