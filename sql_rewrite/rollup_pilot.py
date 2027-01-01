"""File-backed SQLite exact grouped prefix aggregate pilot vs covering index."""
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
from .fetch_pilot import (
    CACHE_KIB,
    CACHE_PAGES,
    PAD_BYTES,
    PAGE_SIZE,
    PILOT_PER_REGIME,
    REGIMES,
    TruthIndex,
    generate_queries,
    sql as fetch_sql,
)

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

ARMS = ('covering', 'grouped', 'prefix', 'trigger')
# Fresh seeds disjoint from fetch_pilot (TRAIN_SEED=910100, PILOT_SEED=920200).
PILOT_QUERY_SEED_BASE = 930300
ORDER_SEED_BASE = 940400
TRIGGER_POLICY = 'ski_rental_cum_covering_ge_cov_build'
TRIGGER_BUILD_MULT = 1.0

CREATE_POSTS_SQL = (
    'CREATE TABLE posts('
    'id INTEGER PRIMARY KEY, '
    'kind INTEGER NOT NULL, '
    'score INTEGER NOT NULL, '
    'parent INTEGER, '
    'body TEXT NOT NULL)'
)
CREATE_COVER_SQL = 'CREATE INDEX cov_kind_score ON posts(kind, score)'

CREATE_GRP_SQL = (
    'CREATE TABLE grp_ks('
    'kind INTEGER NOT NULL, '
    'score INTEGER NOT NULL, '
    'cnt INTEGER NOT NULL, '
    'PRIMARY KEY(kind, score)'
    ') WITHOUT ROWID'
)
GRP_SELECT_SQL = (
    'SELECT kind, score, count(*) '
    'FROM posts '
    'GROUP BY kind, score '
    'ORDER BY kind, score'
)
INSERT_GRP_SQL = 'INSERT INTO grp_ks(kind, score, cnt) ' + GRP_SELECT_SQL

CREATE_PFX_SQL = (
    'CREATE TABLE pfx_ks('
    'kind INTEGER NOT NULL, '
    'score INTEGER NOT NULL, '
    'pref_cnt INTEGER NOT NULL, '
    'pref_sum INTEGER NOT NULL, '
    'PRIMARY KEY(kind, score)'
    ') WITHOUT ROWID'
)
PFX_SELECT_FROM_POSTS_SQL = (
    'SELECT '
    'kind, '
    'score, '
    'sum(cnt) OVER (PARTITION BY kind ORDER BY score '
    'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), '
    'sum(grp_sum) OVER (PARTITION BY kind ORDER BY score '
    'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) '
    'FROM ('
    'SELECT kind, score, count(*) AS cnt, sum(score) AS grp_sum '
    'FROM posts '
    'GROUP BY kind, score'
    ') '
    'ORDER BY kind, score'
)
PFX_SELECT_FROM_COVER_SQL = (
    'SELECT '
    'kind, '
    'score, '
    'sum(cnt) OVER (PARTITION BY kind ORDER BY score '
    'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), '
    'sum(grp_sum) OVER (PARTITION BY kind ORDER BY score '
    'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) '
    'FROM ('
    'SELECT kind, score, count(*) AS cnt, sum(score) AS grp_sum '
    'FROM posts INDEXED BY cov_kind_score '
    'GROUP BY kind, score'
    ') '
    'ORDER BY kind, score'
)
INSERT_PFX_SQL = (
    'INSERT INTO pfx_ks(kind, score, pref_cnt, pref_sum) ' + PFX_SELECT_FROM_POSTS_SQL
)
INSERT_PFX_FROM_COVER_SQL = (
    'INSERT INTO pfx_ks(kind, score, pref_cnt, pref_sum) ' + PFX_SELECT_FROM_COVER_SQL
)

GRP_GE_SQL = (
    'SELECT coalesce(sum(cnt), 0), coalesce(sum(cnt * score), 0) '
    'FROM grp_ks WHERE kind=? AND score>=?'
)
GRP_BETWEEN_SQL = (
    'SELECT coalesce(sum(cnt), 0), coalesce(sum(cnt * score), 0) '
    'FROM grp_ks WHERE kind=? AND score BETWEEN ? AND ?'
)
PFX_GE_SQL = (
    'SELECT coalesce(hi.pref_cnt, 0) - coalesce(lo.pref_cnt, 0), '
    'coalesce(hi.pref_sum, 0) - coalesce(lo.pref_sum, 0) '
    'FROM (SELECT 1) AS _ '
    'LEFT JOIN (SELECT pref_cnt, pref_sum FROM pfx_ks '
    'WHERE kind=? ORDER BY score DESC LIMIT 1) AS hi ON 1 '
    'LEFT JOIN (SELECT pref_cnt, pref_sum FROM pfx_ks '
    'WHERE kind=? AND score<? ORDER BY score DESC LIMIT 1) AS lo ON 1'
)
PFX_BETWEEN_SQL = (
    'SELECT coalesce(hi.pref_cnt, 0) - coalesce(lo.pref_cnt, 0), '
    'coalesce(hi.pref_sum, 0) - coalesce(lo.pref_sum, 0) '
    'FROM (SELECT 1) AS _ '
    'LEFT JOIN (SELECT pref_cnt, pref_sum FROM pfx_ks '
    'WHERE ?<=? AND kind=? AND score<=? ORDER BY score DESC LIMIT 1) AS hi ON 1 '
    'LEFT JOIN (SELECT pref_cnt, pref_sum FROM pfx_ks '
    'WHERE ?<=? AND kind=? AND score<? ORDER BY score DESC LIMIT 1) AS lo ON 1'
)


def validate_rows(rows):
    """Enforce exact integer SQLite projection bounds and reject sum overflow."""
    if len(rows) > INT64_MAX:
        raise OverflowError('row count exceeds signed 64-bit integer max')
    global_abs = 0
    per_kind_abs = {}
    for row in rows:
        if len(row) != 4:
            raise ValueError(f'expected 4-tuple row, got {row!r}')
        i, p, s, k = row
        if type(i) is not int or type(s) is not int or type(k) is not int:
            raise TypeError(f'non-int projection field in {row!r}')
        if p is not None and type(p) is not int:
            raise TypeError(f'non-int parent field in {row!r}')
        if not (INT64_MIN <= i <= INT64_MAX):
            raise OverflowError(f'id out of signed 64-bit range: {i}')
        if p is not None and not (INT64_MIN <= p <= INT64_MAX):
            raise OverflowError(f'parent out of signed 64-bit range: {p}')
        if not (INT64_MIN <= k <= INT64_MAX):
            raise OverflowError(f'kind out of signed 64-bit range: {k}')
        # Reject INT64_MIN score so abs(score), cnt * score, and prefix diffs stay in int64.
        if not (-INT64_MAX <= s <= INT64_MAX):
            raise OverflowError(f'score out of symmetric signed 64-bit range: {s}')
        a = abs(s)
        kind_abs = per_kind_abs.get(k, 0) + a
        if kind_abs > INT64_MAX:
            raise OverflowError(f'sum(|score|) exceeds signed 64-bit max for kind={k}')
        per_kind_abs[k] = kind_abs
        global_abs += a
        if global_abs > INT64_MAX:
            raise OverflowError('global sum(|score|) exceeds signed 64-bit max')


def validate_query(q):
    """Validate query shape and signed 64-bit integer parameter bounds."""
    if len(q) != 4:
        raise ValueError(f'expected 4-tuple query, got {q!r}')
    shape, lo, hi, kind = q
    if shape not in ('ge', 'between'):
        raise ValueError(f'unknown query shape: {shape!r}')
    if type(kind) is not int or not (INT64_MIN <= kind <= INT64_MAX):
        raise OverflowError(f'kind out of signed 64-bit range: {kind!r}')
    if type(lo) is not int or not (INT64_MIN <= lo <= INT64_MAX):
        raise OverflowError(f'lo out of signed 64-bit range: {lo!r}')
    if shape == 'between':
        if type(hi) is not int or not (INT64_MIN <= hi <= INT64_MAX):
            raise OverflowError(f'hi out of signed 64-bit range: {hi!r}')
    elif hi is not None:
        raise ValueError(f'expected hi=None for ge query, got {hi!r}')


def sql(arm, q):
    shape, lo, hi, kind = q
    if arm == 'covering':
        return fetch_sql('covering', q)
    if arm == 'grouped':
        if shape == 'ge':
            return (GRP_GE_SQL, (kind, lo))
        if shape == 'between':
            return (GRP_BETWEEN_SQL, (kind, lo, hi))
    elif arm == 'prefix':
        if shape == 'ge':
            return (PFX_GE_SQL, (kind, kind, lo))
        if shape == 'between':
            return (PFX_BETWEEN_SQL, (lo, hi, kind, hi, lo, hi, kind, lo))
    raise ValueError(f'unknown arm/shape: {arm!r}/{shape!r}')


def _open_write(db_path, cache_kib=CACHE_KIB, set_page_size=False):
    con = sqlite3.connect(str(db_path))
    if set_page_size:
        con.execute(f'PRAGMA page_size={PAGE_SIZE}')
    con.execute(f'PRAGMA cache_size=-{cache_kib}')
    con.execute('PRAGMA mmap_size=0')
    con.execute('PRAGMA temp_store=MEMORY')
    con.execute('PRAGMA synchronous=NORMAL')
    return con


def _open_readonly(db_path, cache_kib=CACHE_KIB):
    con = sqlite3.connect(str(db_path), cached_statements=64)
    con.execute(f'PRAGMA cache_size=-{cache_kib}')
    con.execute('PRAGMA mmap_size=0')
    con.execute('PRAGMA temp_store=MEMORY')
    con.execute('PRAGMA query_only=ON')
    return con


def _explain(con, stmt, args=()):
    return ' | '.join(r[3] for r in con.execute('EXPLAIN QUERY PLAN ' + stmt, args))


def _verify_query_plans(con, arm):
    plans = {}
    for shape in ('ge', 'between'):
        q = (shape, 1, 10, 1) if shape == 'between' else (shape, 1, None, 1)
        stmt, args = sql(arm, q)
        detail = _explain(con, stmt, args)
        plans[shape] = detail
        if arm == 'covering':
            if 'COVERING INDEX cov_kind_score' not in detail:
                raise RuntimeError(f'unexpected covering plan: {detail}')
        elif arm == 'grouped':
            if 'grp_ks' not in detail or 'PRIMARY KEY' not in detail or 'TEMP B-TREE' in detail:
                raise RuntimeError(f'unexpected grouped plan: {detail}')
        elif arm == 'prefix':
            if 'pfx_ks' not in detail or 'PRIMARY KEY' not in detail or 'TEMP B-TREE' in detail:
                raise RuntimeError(f'unexpected prefix plan: {detail}')
    return plans


def _assert_exact(arm, q, got, expected):
    if (
        got is None
        or len(got) != 2
        or got != expected
        or type(got[0]) is not int
        or type(got[1]) is not int
    ):
        raise AssertionError(
            f'exact mismatch arm={arm} q={q} got={got!r} expected={expected!r}'
        )


def _run_arm_snapshot(
    arm,
    db_rows,
    panel,
    expected_list,
    cache_kib=CACHE_KIB,
    trigger_build_mult=TRIGGER_BUILD_MULT,
):
    """Build an isolated file-backed SQLite snapshot and execute one arm end-to-end."""
    with tempfile.TemporaryDirectory(prefix=f'rollup_{arm}_') as tmpdir:
        db_path = Path(tmpdir) / 'posts.sqlite'

        # 1. Base table build (identical DDL/PRAGMAs across all arms).
        t0 = clock()
        wcon = _open_write(db_path, cache_kib=cache_kib, set_page_size=True)
        wcon.execute(CREATE_POSTS_SQL)
        wcon.executemany('INSERT INTO posts VALUES(?,?,?,?,?)', db_rows)
        wcon.commit()
        base_build_ns = clock() - t0
        base_pages = wcon.execute('PRAGMA page_count').fetchone()[0]
        base_bytes = os.path.getsize(db_path)

        # 2. Arm-specific initial derived structure build + close + reopen readonly.
        t1 = clock()
        if arm in ('covering', 'trigger'):
            wcon.execute(CREATE_COVER_SQL)
        elif arm == 'grouped':
            wcon.execute(CREATE_GRP_SQL)
            wcon.execute(INSERT_GRP_SQL)
        elif arm == 'prefix':
            wcon.execute(CREATE_PFX_SQL)
            wcon.execute(INSERT_PFX_SQL)
        else:
            wcon.close()
            raise ValueError(f'unknown arm: {arm!r}')
        wcon.commit()
        wcon.close()
        con = _open_readonly(db_path, cache_kib=cache_kib)
        setup_build_ns = clock() - t1

        init_pages = con.execute('PRAGMA page_count').fetchone()[0]
        init_bytes = os.path.getsize(db_path)

        # 3. Online query execution (independent truth verification stays outside timer).
        times_ns = []
        regime_ns = Counter()
        query_ns = 0
        trigger_build_ns = 0
        trigger_check_ns = 0
        built = False
        cum_cov_ns = 0
        cov_threshold_ns = int(setup_build_ns * trigger_build_mult) if arm == 'trigger' else None
        trigger_at_idx = None
        trigger_regime = None
        cum_cov_at_trigger_ns = None
        serving_counts = Counter()

        try:
            for q_idx, ((_, regime, q), expected) in enumerate(zip(panel, expected_list)):
                if arm == 'trigger':
                    tq0 = clock()
                    active = 'prefix' if built else 'covering'
                    stmt, args = sql(active, q)
                    got = con.execute(stmt, args).fetchone()
                    dt_exec = clock() - tq0
                    tc0 = clock()
                    should_build = False
                    if not built:
                        cum_cov_ns += dt_exec
                        if cum_cov_ns >= cov_threshold_ns:
                            should_build = True
                    tc_dt = clock() - tc0
                    trigger_check_ns += tc_dt
                    dt = dt_exec + tc_dt
                    if should_build:
                        tb0 = clock()
                        con.close()
                        wcon = _open_write(db_path, cache_kib=cache_kib)
                        wcon.execute(CREATE_PFX_SQL)
                        wcon.execute(INSERT_PFX_FROM_COVER_SQL)
                        wcon.commit()
                        wcon.close()
                        con = _open_readonly(db_path, cache_kib=cache_kib)
                        trigger_build_ns = clock() - tb0
                        trigger_at_idx = q_idx
                        trigger_regime = regime
                        cum_cov_at_trigger_ns = cum_cov_ns
                        built = True
                    serving_counts[active] += 1
                else:
                    tq0 = clock()
                    stmt, args = sql(arm, q)
                    got = con.execute(stmt, args).fetchone()
                    dt = clock() - tq0
                    serving_counts[arm] += 1

                times_ns.append(dt)
                query_ns += dt
                regime_ns[regime] += dt
                _assert_exact(arm, q, got, expected)

            # 4. Post-run plan & footprint inspection (outside measured timers).
            final_pages = con.execute('PRAGMA page_count').fetchone()[0]
            final_bytes = os.path.getsize(db_path)
            plans = {}
            if arm == 'trigger':
                plans['covering'] = _verify_query_plans(con, 'covering')
                plans['build_prefix_from_cover'] = _explain(con, PFX_SELECT_FROM_COVER_SQL)
                if 'COVERING INDEX cov_kind_score' not in plans['build_prefix_from_cover']:
                    raise RuntimeError(
                        f'unexpected trigger build plan: {plans["build_prefix_from_cover"]}'
                    )
                if built:
                    plans['prefix'] = _verify_query_plans(con, 'prefix')
            else:
                plans[arm] = _verify_query_plans(con, arm)
                if arm == 'grouped':
                    plans['build_grouped'] = _explain(con, GRP_SELECT_SQL)
                elif arm == 'prefix':
                    plans['build_prefix'] = _explain(con, PFX_SELECT_FROM_POSTS_SQL)

            n_groups = None
            max_group_cnt = None
            if arm == 'grouped':
                n_groups, max_group_cnt = con.execute(
                    'SELECT count(*), coalesce(max(cnt), 0) FROM grp_ks'
                ).fetchone()
            elif arm == 'prefix' or (arm == 'trigger' and built):
                n_groups = con.execute('SELECT count(*) FROM pfx_ks').fetchone()[0]
        finally:
            con.close()

    post_base_total_ns = setup_build_ns + trigger_build_ns + query_ns
    total_ns = base_build_ns + post_base_total_ns
    return dict(
        arm=arm,
        base_build_ns=base_build_ns,
        setup_build_ns=setup_build_ns,
        trigger_build_ns=trigger_build_ns,
        trigger_check_ns=trigger_check_ns,
        query_ns=query_ns,
        post_base_total_ns=post_base_total_ns,
        total_ns=total_ns,
        base_pages=base_pages,
        base_bytes=base_bytes,
        init_pages=init_pages,
        init_bytes=init_bytes,
        final_pages=final_pages,
        final_bytes=final_bytes,
        extra_pages=final_pages - base_pages,
        extra_bytes=final_bytes - base_bytes,
        n_groups=n_groups,
        max_group_cnt=max_group_cnt,
        serving_counts=dict(serving_counts),
        trigger=dict(
            policy=TRIGGER_POLICY,
            build_mult=trigger_build_mult,
            threshold_ns=cov_threshold_ns,
            triggered=built,
            trigger_at_idx=trigger_at_idx,
            trigger_regime=trigger_regime,
            cum_cov_at_trigger_ns=cum_cov_at_trigger_ns,
        )
        if arm == 'trigger'
        else None,
        plans=plans,
        by_regime_ns={r: regime_ns[r] for r in REGIMES},
        times_ns=times_ns,
    )


def _mean_metrics(pass_runs):
    keys = (
        'base_build_ns',
        'setup_build_ns',
        'trigger_build_ns',
        'trigger_check_ns',
        'query_ns',
        'post_base_total_ns',
        'total_ns',
    )
    out = {k: sum(r[k] for r in pass_runs) / len(pass_runs) for k in keys}
    out['by_regime_ns'] = {
        reg: sum(r['by_regime_ns'][reg] for r in pass_runs) / len(pass_runs)
        for reg in REGIMES
    }
    return out


def _comparison_block(means, n_queries):
    cov = means['covering']
    out = {}
    for arm in ('grouped', 'prefix', 'trigger'):
        m = means[arm]
        q_gap_per_q = (cov['query_ns'] - m['query_ns']) / max(n_queries, 1)
        breakeven_setup = (m['setup_build_ns'] / q_gap_per_q) if q_gap_per_q > 0 else None
        breakeven_delta = (
            ((m['setup_build_ns'] - cov['setup_build_ns']) / q_gap_per_q)
            if q_gap_per_q > 0
            else None
        )
        out[f'{arm}_vs_covering'] = dict(
            total_saving_frac=1.0 - m['total_ns'] / cov['total_ns'] if cov['total_ns'] else 0.0,
            post_base_saving_frac=(
                1.0 - m['post_base_total_ns'] / cov['post_base_total_ns']
                if cov['post_base_total_ns']
                else 0.0
            ),
            query_saving_frac=1.0 - m['query_ns'] / cov['query_ns'] if cov['query_ns'] else 0.0,
            total_delta_ns=m['total_ns'] - cov['total_ns'],
            post_base_delta_ns=m['post_base_total_ns'] - cov['post_base_total_ns'],
            query_delta_ns=m['query_ns'] - cov['query_ns'],
            beats_covering_total=m['total_ns'] < cov['total_ns'],
            beats_covering_post_base=m['post_base_total_ns'] < cov['post_base_total_ns'],
            beats_covering_query=m['query_ns'] < cov['query_ns'],
            breakeven_queries_from_raw_setup=breakeven_setup,
            breakeven_queries_delta_setup=breakeven_delta,
        )
    best_total = min(ARMS, key=lambda a: means[a]['total_ns'])
    best_post_base = min(ARMS, key=lambda a: means[a]['post_base_total_ns'])
    best_query = min(ARMS, key=lambda a: means[a]['query_ns'])
    out['best_total_arm'] = best_total
    out['best_post_base_arm'] = best_post_base
    out['best_query_arm'] = best_query
    return out


def measure_site(
    rows,
    per_regime,
    query_seed,
    order_seed,
    pad_bytes=PAD_BYTES,
    cache_kib=CACHE_KIB,
    trigger_build_mult=TRIGGER_BUILD_MULT,
):
    """Run paired shuffled then reversed policy order across separate snapshots."""
    validate_rows(rows)
    truth = TruthIndex(rows)
    panel = generate_queries(per_regime, query_seed)
    expected_list = []
    for _, _, q in panel:
        validate_query(q)
        expected_list.append(truth.exact(q))

    pad = 'x' * pad_bytes
    db_rows = [(i, k, s, p, pad) for i, p, s, k in rows]

    pass0_order = list(ARMS)
    random.Random(order_seed).shuffle(pass0_order)
    pass1_order = list(reversed(pass0_order))
    orders = [pass0_order, pass1_order]

    by_arm_runs = {arm: [] for arm in ARMS}
    passes_detail = []
    for pass_idx, order in enumerate(orders):
        pass_map = {}
        for arm in order:
            res = _run_arm_snapshot(
                arm=arm,
                db_rows=db_rows,
                panel=panel,
                expected_list=expected_list,
                cache_kib=cache_kib,
                trigger_build_mult=trigger_build_mult,
            )
            by_arm_runs[arm].append(res)
            # Omit huge per-query lists from summary; save separately in site JSON.
            compact = {k: v for k, v in res.items() if k != 'times_ns'}
            pass_map[arm] = compact
        passes_detail.append(dict(pass_idx=pass_idx, order=order, arms=pass_map))

    arm_means = {arm: _mean_metrics(by_arm_runs[arm]) for arm in ARMS}
    comparisons = _comparison_block(arm_means, len(panel))

    # Sign consistency across both paired passes vs covering.
    pass_consistency = {}
    for arm in ('grouped', 'prefix', 'trigger'):
        pass_consistency[arm] = dict(
            beats_covering_total=[
                passes_detail[p]['arms'][arm]['total_ns']
                < passes_detail[p]['arms']['covering']['total_ns']
                for p in (0, 1)
            ],
            beats_covering_post_base=[
                passes_detail[p]['arms'][arm]['post_base_total_ns']
                < passes_detail[p]['arms']['covering']['post_base_total_ns']
                for p in (0, 1)
            ],
            beats_covering_query=[
                passes_detail[p]['arms'][arm]['query_ns']
                < passes_detail[p]['arms']['covering']['query_ns']
                for p in (0, 1)
            ],
        )

    # Record distinct (kind, score) cardinality and footprint from pass 0 grouped/prefix.
    grp_p0 = passes_detail[0]['arms']['grouped']
    cov_p0 = passes_detail[0]['arms']['covering']
    pfx_p0 = passes_detail[0]['arms']['prefix']
    trg_p0 = passes_detail[0]['arms']['trigger']
    trg_p1 = passes_detail[1]['arms']['trigger']

    meta = dict(
        rows=len(rows),
        n_groups=grp_p0['n_groups'],
        max_group_cnt=grp_p0['max_group_cnt'],
        rows_per_group=(len(rows) / grp_p0['n_groups']) if grp_p0['n_groups'] else None,
        pad_bytes=pad_bytes,
        page_size=PAGE_SIZE,
        cache_kib=cache_kib,
        cache_pages=(cache_kib * 1024) // PAGE_SIZE,
        query_seed=query_seed,
        order_seed=order_seed,
        orders=orders,
        queries_sha=digest([list(q) for _, _, q in panel]),
        n_queries=len(panel),
        nonempty_queries=sum(e[0] > 0 for e in expected_list),
        base_bytes=cov_p0['base_bytes'],
        base_pages=cov_p0['base_pages'],
        footprint=dict(
            covering=dict(
                bytes=cov_p0['final_bytes'],
                pages=cov_p0['final_pages'],
                extra_bytes=cov_p0['extra_bytes'],
                extra_pages=cov_p0['extra_pages'],
            ),
            grouped=dict(
                bytes=grp_p0['final_bytes'],
                pages=grp_p0['final_pages'],
                extra_bytes=grp_p0['extra_bytes'],
                extra_pages=grp_p0['extra_pages'],
            ),
            prefix=dict(
                bytes=pfx_p0['final_bytes'],
                pages=pfx_p0['final_pages'],
                extra_bytes=pfx_p0['extra_bytes'],
                extra_pages=pfx_p0['extra_pages'],
            ),
            trigger_pass0=dict(
                bytes=trg_p0['final_bytes'],
                pages=trg_p0['final_pages'],
                extra_bytes=trg_p0['extra_bytes'],
                extra_pages=trg_p0['extra_pages'],
            ),
            trigger_pass1=dict(
                bytes=trg_p1['final_bytes'],
                pages=trg_p1['final_pages'],
                extra_bytes=trg_p1['extra_bytes'],
                extra_pages=trg_p1['extra_pages'],
            ),
        ),
        plans=dict(
            covering=cov_p0['plans'],
            grouped=grp_p0['plans'],
            prefix=pfx_p0['plans'],
            trigger_pass0=trg_p0['plans'],
            trigger_pass1=trg_p1['plans'],
        ),
    )

    per_query_records = []
    for q_idx, ((r_idx, regime, q), expected) in enumerate(zip(panel, expected_list)):
        per_query_records.append(
            dict(
                idx=q_idx,
                regime_idx=r_idx,
                regime=regime,
                q=list(q),
                expected=list(expected),
                times_ns={
                    arm: [by_arm_runs[arm][p]['times_ns'][q_idx] for p in (0, 1)]
                    for arm in ARMS
                },
            )
        )

    summary = dict(
        meta=meta,
        arm_means=arm_means,
        comparisons=comparisons,
        pass_consistency=pass_consistency,
        passes=passes_detail,
    )
    return summary, per_query_records


def pilot(sources):
    """Run the rollup pilot on PILOT sites only (no TRAIN, no TEST)."""
    assert set(PILOT).isdisjoint(TEST) and set(PILOT).isdisjoint(TRAIN)
    allowed = set(PILOT)
    sources = {k: v for k, v in sources.items() if k in allowed}
    assert set(sources) == allowed, f'expected PILOT only, got {sorted(sources)}'

    site_summaries = {}
    agg_means = {
        arm: dict(
            base_build_ns=0.0,
            setup_build_ns=0.0,
            trigger_build_ns=0.0,
            trigger_check_ns=0.0,
            query_ns=0.0,
            post_base_total_ns=0.0,
            total_ns=0.0,
            by_regime_ns={r: 0.0 for r in REGIMES},
        )
        for arm in ARMS
    }
    agg_queries = 0

    for i, site in enumerate(PILOT):
        query_seed = PILOT_QUERY_SEED_BASE + i
        order_seed = ORDER_SEED_BASE + i
        print(
            f'[rollup] {site} start query_seed={query_seed} order_seed={order_seed}',
            flush=True,
        )
        rows = read(site, sources)
        summary, per_query = measure_site(
            rows=rows,
            per_regime=PILOT_PER_REGIME,
            query_seed=query_seed,
            order_seed=order_seed,
        )
        site_summaries[site] = summary
        agg_queries += summary['meta']['n_queries']
        for arm in ARMS:
            m = summary['arm_means'][arm]
            for k in (
                'base_build_ns',
                'setup_build_ns',
                'trigger_build_ns',
                'trigger_check_ns',
                'query_ns',
                'post_base_total_ns',
                'total_ns',
            ):
                agg_means[arm][k] += m[k]
            for r in REGIMES:
                agg_means[arm]['by_regime_ns'][r] += m['by_regime_ns'][r]

        (OUT / f'{site}.json').write_text(json.dumps(per_query))
        comp = summary['comparisons']
        print(
            f'[rollup] {site} rows={summary["meta"]["rows"]} groups={summary["meta"]["n_groups"]} '
            f'pfx_tot={comp["prefix_vs_covering"]["total_saving_frac"]:+.3f} '
            f'trg_tot={comp["trigger_vs_covering"]["total_saving_frac"]:+.3f} '
            f'grp_tot={comp["grouped_vs_covering"]["total_saving_frac"]:+.3f} '
            f'pfx_pb={comp["prefix_vs_covering"]["post_base_saving_frac"]:+.3f} '
            f'trg_pb={comp["trigger_vs_covering"]["post_base_saving_frac"]:+.3f} '
            f'grp_pb={comp["grouped_vs_covering"]["post_base_saving_frac"]:+.3f} '
            f'best_tot={comp["best_total_arm"]} best_pb={comp["best_post_base_arm"]}',
            flush=True,
        )

    agg_comparisons = _comparison_block(agg_means, agg_queries)
    out = dict(
        study='sql_sqlite_grouped_prefix_rollup_pilot',
        sqlite=sqlite3.sqlite_version,
        config=dict(
            arms=list(ARMS),
            page_size=PAGE_SIZE,
            cache_kib=CACHE_KIB,
            cache_pages=CACHE_PAGES,
            pad_bytes=PAD_BYTES,
            temp_store='MEMORY',
            mmap_size=0,
            synchronous='NORMAL',
            regimes=list(REGIMES),
            pilot_sites=list(PILOT),
            train_sites_accessed=False,
            test_sites_accessed=False,
            pilot_per_regime=PILOT_PER_REGIME,
            query_seed_base=PILOT_QUERY_SEED_BASE,
            order_seed_base=ORDER_SEED_BASE,
            query_generator='sql_rewrite.fetch_pilot.generate_queries',
            paired_order='shuffled_then_reversed_separate_snapshots',
            trigger_policy=TRIGGER_POLICY,
            trigger_build_mult=TRIGGER_BUILD_MULT,
            os_page_cache_dropped=False,
            immutable_integer_projection_only=True,
            overflow_rejected=True,
            no_ml_claim=True,
        ),
        pilot_sites=site_summaries,
        pilot_totals=dict(
            n_queries=agg_queries,
            arm_means=agg_means,
            comparisons=agg_comparisons,
        ),
    )
    (OUT / 'rollup.json').write_text(json.dumps(out, indent=2))
    print(
        'DONE',
        json.dumps(
            dict(
                sqlite=sqlite3.sqlite_version,
                comparisons=agg_comparisons,
            )
        ),
        flush=True,
    )
