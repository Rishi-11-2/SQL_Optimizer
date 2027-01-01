"""Independent 100k-request replication of SQLite rollup_pilot on the 10 TEST sites."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
from time import perf_counter_ns as clock

from .arrival import OUT, digest, read
from .arrival_sources import PILOT, TEST, TRAIN
from .fetch_pilot import (
    CACHE_KIB,
    CACHE_PAGES,
    PAD_BYTES,
    PAGE_SIZE,
    REGIMES,
    TruthIndex,
    generate_queries,
)
from .rollup_pilot import (
    CREATE_COVER_SQL,
    CREATE_GRP_SQL,
    CREATE_PFX_SQL,
    CREATE_POSTS_SQL,
    GRP_SELECT_SQL,
    INSERT_GRP_SQL,
    INSERT_PFX_SQL,
    PFX_SELECT_FROM_POSTS_SQL,
    _assert_exact,
    _explain,
    _open_readonly,
    _open_write,
    _verify_query_plans,
    sql,
    validate_query,
    validate_rows,
)

PRIMARY_ARMS = ('covering', 'grouped', 'prefix')
MEMO_ARMS = ('covering_memo', 'grouped_memo')
ARMS = PRIMARY_ARMS + MEMO_ARMS
MEMO_BASE_ARM = {
    'covering_memo': 'covering',
    'grouped_memo': 'grouped',
}

# Predeclared workload: 25 chronological cycles x (4 regimes x 100 distinct/regime/cycle)
# = 10,000 requests/site = 100,000 requests across 10 TEST sites.
# Uses fetch_pilot.generate_queries directly without modifying pilot score ranges.
N_CYCLES = 25
CYCLE_PER_REGIME = 100
REQUESTS_PER_SITE = N_CYCLES * len(REGIMES) * CYCLE_PER_REGIME
BLOCK_CYCLES = 5

# Fresh seeds disjoint from fetch_pilot (910100, 920200) and rollup_pilot (930300, 940400).
SCALE_QUERY_SEED_BASE = 950500
SCALE_QUERY_SITE_STRIDE = 1000
SCALE_ORDER_SEED_BASE = 960600
BOOTSTRAP_SEED = 970700
BOOTSTRAP_RESAMPLES = 10_000
PRIMARY_SAVING_THRESHOLD = 0.10


class CounterOracle:
    """Second independent pure-Python exact integer oracle using grouped counters."""

    def __init__(self, rows):
        by_kind = {}
        for _, _, score, kind in rows:
            c = by_kind.get(kind)
            if c is None:
                c = Counter()
                by_kind[kind] = c
            c[score] += 1
        self._items = {
            kind: sorted(counter.items()) for kind, counter in by_kind.items()
        }

    def exact(self, q):
        shape, lo, hi, kind = q
        items = self._items.get(kind)
        if not items:
            return (0, 0)
        cnt = 0
        total = 0
        if shape == 'ge':
            for score, c in items:
                if score >= lo:
                    cnt += c
                    total += c * score
            return (cnt, total)
        if shape == 'between':
            if lo > hi:
                return (0, 0)
            for score, c in items:
                if lo <= score <= hi:
                    cnt += c
                    total += c * score
            return (cnt, total)
        raise ValueError(f'unknown query shape: {shape!r}')


def generate_scale_panel(n_cycles, cycle_per_regime, query_seed_base, site_idx):
    """Build repeated chronological cycles using fetch_pilot.generate_queries."""
    panel = []
    site_base = query_seed_base + site_idx * SCALE_QUERY_SITE_STRIDE
    for cycle_idx in range(n_cycles):
        cycle_seed = site_base + cycle_idx
        for r_idx, regime, q in generate_queries(cycle_per_regime, cycle_seed):
            panel.append((cycle_idx, r_idx, regime, q))
    return panel


def _percentile(sorted_vals, pct):
    """Exact nearest-rank integer percentile over a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return None
    rank = (pct * n + 99) // 100
    idx = min(n - 1, max(0, rank - 1))
    return sorted_vals[idx]


def _latency_quantiles(times_ns):
    s = sorted(times_ns)
    return dict(
        min_ns=s[0],
        p50_ns=_percentile(s, 50),
        p95_ns=_percentile(s, 95),
        p99_ns=_percentile(s, 99),
        max_ns=s[-1],
    )


def _memo_shallow_bytes(memo):
    """Shallow Python object size estimate for memo dict, keys, and values."""
    total = sys.getsizeof(memo)
    for k, v in memo.items():
        total += sys.getsizeof(k) + sys.getsizeof(v)
    return total


def _summarize_requests(panel, expected_by_q, n_cycles, block_cycles):
    """Count exact distinct bound requests and repeats (never conflated with unique)."""
    counts = Counter()
    reg_requests = Counter()
    reg_distinct = [set() for _ in REGIMES]
    reg_nonempty_req = Counter()
    reg_nonempty_dist = [set() for _ in REGIMES]

    n_blocks = (n_cycles + block_cycles - 1) // block_cycles
    block_req = [0] * n_blocks
    block_new = [0] * n_blocks
    block_rep = [0] * n_blocks
    block_cum = [0] * n_blocks
    seen_all = set()

    nonempty_requests = 0
    for cycle_idx, r_idx, _, q in panel:
        counts[q] += 1
        reg_requests[r_idx] += 1
        reg_distinct[r_idx].add(q)
        is_nonempty = expected_by_q[q][0] > 0
        if is_nonempty:
            nonempty_requests += 1
            reg_nonempty_req[r_idx] += 1
            reg_nonempty_dist[r_idx].add(q)

        b_idx = cycle_idx // block_cycles
        block_req[b_idx] += 1
        if q in seen_all:
            block_rep[b_idx] += 1
        else:
            seen_all.add(q)
            block_new[b_idx] += 1

    running = 0
    blocks = []
    for b_idx in range(n_blocks):
        running += block_new[b_idx]
        block_cum[b_idx] = running
        c_start = b_idx * block_cycles
        c_end = min(n_cycles, c_start + block_cycles) - 1
        req = block_req[b_idx]
        blocks.append(
            dict(
                block_idx=b_idx,
                cycle_start=c_start,
                cycle_end=c_end,
                n_requests=req,
                new_distinct=block_new[b_idx],
                repeat_requests=block_rep[b_idx],
                cumulative_distinct=running,
                repeat_frac=(block_rep[b_idx] / req) if req else 0.0,
            )
        )

    n_requests = len(panel)
    n_distinct = len(counts)
    n_repeats = n_requests - n_distinct
    max_mult = max(counts.values()) if counts else 0
    repeated_distinct = sum(1 for v in counts.values() if v >= 2)
    nonempty_distinct = sum(1 for q in counts if expected_by_q[q][0] > 0)

    by_regime = {}
    for r_idx, regime in enumerate(REGIMES):
        r_req = reg_requests[r_idx]
        r_dist = len(reg_distinct[r_idx])
        r_rep = r_req - r_dist
        by_regime[regime] = dict(
            n_requests=r_req,
            n_distinct=r_dist,
            n_repeats=r_rep,
            repeat_frac=(r_rep / r_req) if r_req else 0.0,
            nonempty_requests=reg_nonempty_req[r_idx],
            nonempty_distinct=len(reg_nonempty_dist[r_idx]),
        )

    return dict(
        n_requests=n_requests,
        n_distinct=n_distinct,
        n_repeats=n_repeats,
        repeat_frac=(n_repeats / n_requests) if n_requests else 0.0,
        distinct_frac=(n_distinct / n_requests) if n_requests else 0.0,
        repeated_distinct=repeated_distinct,
        max_multiplicity=max_mult,
        mean_multiplicity=(n_requests / n_distinct) if n_distinct else 0.0,
        nonempty_requests=nonempty_requests,
        nonempty_distinct=nonempty_distinct,
        by_regime=by_regime,
        by_block=blocks,
    )


def _run_arm_snapshot(
    arm,
    db_rows,
    panel,
    expected_list,
    n_cycles,
    block_cycles,
    n_distinct,
    n_repeats,
    cache_kib=CACHE_KIB,
):
    """Build an isolated file-backed SQLite snapshot and run one arm over the full loop."""
    is_memo = arm in MEMO_BASE_ARM
    base_arm = MEMO_BASE_ARM[arm] if is_memo else arm
    n_queries = len(panel)
    n_blocks = (n_cycles + block_cycles - 1) // block_cycles
    block_of_q = [cycle_idx // block_cycles for cycle_idx, _, _, _ in panel]

    with tempfile.TemporaryDirectory(prefix=f'rollup_scale_{arm}_') as tmpdir:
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

        # 2. Derived structure build + close + reopen readonly + memo init (when enabled).
        t1 = clock()
        if base_arm == 'covering':
            wcon.execute(CREATE_COVER_SQL)
        elif base_arm == 'grouped':
            wcon.execute(CREATE_GRP_SQL)
            wcon.execute(INSERT_GRP_SQL)
        elif base_arm == 'prefix':
            wcon.execute(CREATE_PFX_SQL)
            wcon.execute(INSERT_PFX_SQL)
        else:
            wcon.close()
            raise ValueError(f'unknown arm: {arm!r}')
        wcon.commit()
        wcon.close()
        con = _open_readonly(db_path, cache_kib=cache_kib)
        memo = {} if is_memo else None
        setup_build_ns = clock() - t1

        results = [None] * n_queries
        times_ns = [0] * n_queries
        regime_ns = [0] * len(REGIMES)
        block_ns = [0] * n_blocks
        block_hits = [0] * n_blocks
        block_misses = [0] * n_blocks
        query_ns = 0
        memo_hits = 0
        memo_misses = 0
        hit_ns = 0
        miss_ns = 0

        try:
            # 3. Full timed execution loop incl. SQL prep, memo lookup/store, fetch/materialization.
            if is_memo:
                t_loop0 = clock()
                for q_idx in range(n_queries):
                    _, r_idx, _, q = panel[q_idx]
                    b_idx = block_of_q[q_idx]
                    tq0 = clock()
                    got = memo.get(q)
                    if got is None:
                        stmt, args = sql(base_arm, q)
                        got = con.execute(stmt, args).fetchone()
                        memo[q] = got
                        memo_misses += 1
                        block_misses[b_idx] += 1
                        dt = clock() - tq0
                        miss_ns += dt
                    else:
                        memo_hits += 1
                        block_hits[b_idx] += 1
                        dt = clock() - tq0
                        hit_ns += dt
                    results[q_idx] = got
                    times_ns[q_idx] = dt
                    query_ns += dt
                    regime_ns[r_idx] += dt
                    block_ns[b_idx] += dt
                loop_wall_ns = clock() - t_loop0
            else:
                t_loop0 = clock()
                for q_idx in range(n_queries):
                    _, r_idx, _, q = panel[q_idx]
                    b_idx = block_of_q[q_idx]
                    tq0 = clock()
                    stmt, args = sql(base_arm, q)
                    got = con.execute(stmt, args).fetchone()
                    dt = clock() - tq0
                    results[q_idx] = got
                    times_ns[q_idx] = dt
                    query_ns += dt
                    regime_ns[r_idx] += dt
                    block_ns[b_idx] += dt
                loop_wall_ns = clock() - t_loop0

            # 4. Exact post-loop verification against independent exact integer oracle (fatal on mismatch).
            tv0 = clock()
            for q_idx in range(n_queries):
                _assert_exact(arm, panel[q_idx][3], results[q_idx], expected_list[q_idx])
            if is_memo:
                if memo_misses != n_distinct or memo_hits != n_repeats or len(memo) != n_distinct:
                    raise AssertionError(
                        f'memo count mismatch arm={arm} misses={memo_misses} '
                        f'hits={memo_hits} len={len(memo)} '
                        f'expected_distinct={n_distinct} expected_repeats={n_repeats}'
                    )
            verify_ns = clock() - tv0

            # 5. Footprint, plan, and cardinality inspection (outside measured timers).
            final_pages = con.execute('PRAGMA page_count').fetchone()[0]
            final_bytes = os.path.getsize(db_path)
            plans = {base_arm: _verify_query_plans(con, base_arm)}
            if base_arm == 'grouped':
                plans['build_grouped'] = _explain(con, GRP_SELECT_SQL)
            elif base_arm == 'prefix':
                plans['build_prefix'] = _explain(con, PFX_SELECT_FROM_POSTS_SQL)

            n_groups = None
            max_group_cnt = None
            if base_arm == 'grouped':
                n_groups, max_group_cnt = con.execute(
                    'SELECT count(*), coalesce(max(cnt), 0) FROM grp_ks'
                ).fetchone()
            elif base_arm == 'prefix':
                n_groups = con.execute('SELECT count(*) FROM pfx_ks').fetchone()[0]
        finally:
            con.close()

    memo_stats = None
    if is_memo:
        memo_stats = dict(
            entries=len(memo),
            hits=memo_hits,
            misses=memo_misses,
            hit_frac=(memo_hits / n_queries) if n_queries else 0.0,
            hit_ns=hit_ns,
            miss_ns=miss_ns,
            mean_hit_ns=(hit_ns / memo_hits) if memo_hits else None,
            mean_miss_ns=(miss_ns / memo_misses) if memo_misses else None,
            shallow_memo_bytes_est=_memo_shallow_bytes(memo),
            by_block=[
                dict(
                    block_idx=b_idx,
                    hits=block_hits[b_idx],
                    misses=block_misses[b_idx],
                    ns=block_ns[b_idx],
                )
                for b_idx in range(n_blocks)
            ],
        )

    post_base_total_ns = setup_build_ns + loop_wall_ns
    total_ns = base_build_ns + post_base_total_ns
    query_sum_total_ns = base_build_ns + setup_build_ns + query_ns
    quantiles = _latency_quantiles(times_ns)

    return dict(
        arm=arm,
        base_arm=base_arm,
        memoized=is_memo,
        base_build_ns=base_build_ns,
        setup_build_ns=setup_build_ns,
        query_ns=query_ns,
        loop_wall_ns=loop_wall_ns,
        loop_overhead_ns=loop_wall_ns - query_ns,
        post_base_total_ns=post_base_total_ns,
        total_ns=total_ns,
        query_sum_total_ns=query_sum_total_ns,
        verify_ns=verify_ns,
        base_pages=base_pages,
        base_bytes=base_bytes,
        final_pages=final_pages,
        final_bytes=final_bytes,
        extra_pages=final_pages - base_pages,
        extra_bytes=final_bytes - base_bytes,
        n_groups=n_groups,
        max_group_cnt=max_group_cnt,
        quantiles_ns=quantiles,
        by_regime_ns={REGIMES[i]: regime_ns[i] for i in range(len(REGIMES))},
        by_block_ns=block_ns,
        memo=memo_stats,
        plans=plans,
    )


def _mean_arm_metrics(pass_runs, n_blocks):
    scalar_keys = (
        'base_build_ns',
        'setup_build_ns',
        'query_ns',
        'loop_wall_ns',
        'loop_overhead_ns',
        'post_base_total_ns',
        'total_ns',
        'query_sum_total_ns',
    )
    out = {k: sum(r[k] for r in pass_runs) / len(pass_runs) for k in scalar_keys}
    out['by_regime_ns'] = {
        reg: sum(r['by_regime_ns'][reg] for r in pass_runs) / len(pass_runs)
        for reg in REGIMES
    }
    out['by_block_ns'] = [
        sum(r['by_block_ns'][b] for r in pass_runs) / len(pass_runs)
        for b in range(n_blocks)
    ]
    q_keys = ('min_ns', 'p50_ns', 'p95_ns', 'p99_ns', 'max_ns')
    out['quantiles_mean_ns'] = {
        k: sum(r['quantiles_ns'][k] for r in pass_runs) / len(pass_runs)
        for k in q_keys
    }
    if pass_runs[0]['memo'] is not None:
        out['memo'] = dict(
            entries=pass_runs[0]['memo']['entries'],
            hits=pass_runs[0]['memo']['hits'],
            misses=pass_runs[0]['memo']['misses'],
            hit_frac=pass_runs[0]['memo']['hit_frac'],
            hit_ns=sum(r['memo']['hit_ns'] for r in pass_runs) / len(pass_runs),
            miss_ns=sum(r['memo']['miss_ns'] for r in pass_runs) / len(pass_runs),
            mean_hit_ns=(
                sum(r['memo']['hit_ns'] for r in pass_runs)
                / (len(pass_runs) * pass_runs[0]['memo']['hits'])
                if pass_runs[0]['memo']['hits']
                else None
            ),
            mean_miss_ns=(
                sum(r['memo']['miss_ns'] for r in pass_runs)
                / (len(pass_runs) * pass_runs[0]['memo']['misses'])
                if pass_runs[0]['memo']['misses']
                else None
            ),
            shallow_memo_bytes_est=pass_runs[0]['memo']['shallow_memo_bytes_est'],
        )
    else:
        out['memo'] = None
    return out


PAIR_COMPARISONS = (
    ('grouped_vs_covering', 'grouped', 'covering'),
    ('prefix_vs_covering', 'prefix', 'covering'),
    ('grouped_vs_prefix', 'grouped', 'prefix'),
    ('grouped_memo_vs_covering_memo', 'grouped_memo', 'covering_memo'),
    ('covering_memo_vs_covering', 'covering_memo', 'covering'),
    ('grouped_memo_vs_grouped', 'grouped_memo', 'grouped'),
    ('grouped_vs_covering_memo', 'grouped', 'covering_memo'),
    ('prefix_vs_covering_memo', 'prefix', 'covering_memo'),
)


def _comparison_block(means, n_requests):
    out = {}
    for label, arm, ref in PAIR_COMPARISONS:
        m = means[arm]
        r = means[ref]
        q_gap = (r['loop_wall_ns'] - m['loop_wall_ns']) / max(n_requests, 1)
        breakeven_delta = (
            ((m['setup_build_ns'] - r['setup_build_ns']) / q_gap) if q_gap > 0 else None
        )
        breakeven_raw = (m['setup_build_ns'] / q_gap) if q_gap > 0 else None
        out[label] = dict(
            arm=arm,
            ref=ref,
            total_saving_frac=(1.0 - m['total_ns'] / r['total_ns']) if r['total_ns'] else 0.0,
            query_sum_total_saving_frac=(
                (1.0 - m['query_sum_total_ns'] / r['query_sum_total_ns'])
                if r['query_sum_total_ns']
                else 0.0
            ),
            post_base_saving_frac=(
                (1.0 - m['post_base_total_ns'] / r['post_base_total_ns'])
                if r['post_base_total_ns']
                else 0.0
            ),
            loop_wall_saving_frac=(
                (1.0 - m['loop_wall_ns'] / r['loop_wall_ns']) if r['loop_wall_ns'] else 0.0
            ),
            query_saving_frac=(1.0 - m['query_ns'] / r['query_ns']) if r['query_ns'] else 0.0,
            total_delta_ns=m['total_ns'] - r['total_ns'],
            post_base_delta_ns=m['post_base_total_ns'] - r['post_base_total_ns'],
            loop_wall_delta_ns=m['loop_wall_ns'] - r['loop_wall_ns'],
            query_delta_ns=m['query_ns'] - r['query_ns'],
            beats_ref_total=m['total_ns'] < r['total_ns'],
            beats_ref_post_base=m['post_base_total_ns'] < r['post_base_total_ns'],
            beats_ref_loop_wall=m['loop_wall_ns'] < r['loop_wall_ns'],
            breakeven_requests_delta_setup=breakeven_delta,
            breakeven_requests_raw_setup=breakeven_raw,
        )
    out['best_primary_total_arm'] = min(PRIMARY_ARMS, key=lambda a: means[a]['total_ns'])
    out['best_primary_post_base_arm'] = min(
        PRIMARY_ARMS, key=lambda a: means[a]['post_base_total_ns']
    )
    out['best_primary_loop_arm'] = min(PRIMARY_ARMS, key=lambda a: means[a]['loop_wall_ns'])
    out['best_all_total_arm'] = min(ARMS, key=lambda a: means[a]['total_ns'])
    out['best_all_post_base_arm'] = min(ARMS, key=lambda a: means[a]['post_base_total_ns'])
    out['best_all_loop_arm'] = min(ARMS, key=lambda a: means[a]['loop_wall_ns'])
    return out


def _paired_bootstrap_ci(site_arm_vals, site_ref_vals, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """Paired site-level bootstrap 95% percentile CI on aggregate saving fraction."""
    k = len(site_arm_vals)
    if k == 0:
        return None
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        s_arm = 0.0
        s_ref = 0.0
        for _ in range(k):
            idx = rng.randrange(k)
            s_arm += site_arm_vals[idx]
            s_ref += site_ref_vals[idx]
        boot.append(1.0 - s_arm / s_ref if s_ref else 0.0)
    boot.sort()
    lo_idx = int(0.025 * resamples)
    hi_idx = min(resamples - 1, int(0.975 * resamples))
    site_fracs = sorted(
        1.0 - a / r if r else 0.0 for a, r in zip(site_arm_vals, site_ref_vals)
    )
    med = (
        site_fracs[k // 2]
        if k % 2 == 1
        else 0.5 * (site_fracs[k // 2 - 1] + site_fracs[k // 2])
    )
    return dict(
        resamples=resamples,
        seed=seed,
        ci95_low=boot[lo_idx],
        ci95_high=boot[hi_idx],
        site_wins=sum(a < r for a, r in zip(site_arm_vals, site_ref_vals)),
        site_saving_min=site_fracs[0],
        site_saving_median=med,
        site_saving_max=site_fracs[-1],
    )


def measure_site(
    rows,
    site_idx,
    n_cycles=N_CYCLES,
    cycle_per_regime=CYCLE_PER_REGIME,
    block_cycles=BLOCK_CYCLES,
    query_seed_base=SCALE_QUERY_SEED_BASE,
    order_seed_base=SCALE_ORDER_SEED_BASE,
    pad_bytes=PAD_BYTES,
    cache_kib=CACHE_KIB,
):
    """Run two balanced reversed passes across fresh isolated snapshots for one site."""
    validate_rows(rows)
    panel = generate_scale_panel(
        n_cycles=n_cycles,
        cycle_per_regime=cycle_per_regime,
        query_seed_base=query_seed_base,
        site_idx=site_idx,
    )
    distinct_queries = list(dict.fromkeys(q for _, _, _, q in panel))
    for q in distinct_queries:
        validate_query(q)

    # Independent exact integer oracle + second independent Counter oracle cross-check.
    to0 = clock()
    truth = TruthIndex(rows)
    counter_oracle = CounterOracle(rows)
    expected_by_q = {}
    for q in distinct_queries:
        e_truth = truth.exact(q)
        e_counter = counter_oracle.exact(q)
        if e_truth != e_counter or type(e_truth[0]) is not int or type(e_truth[1]) is not int:
            raise AssertionError(
                f'oracle disagreement q={q} truth={e_truth!r} counter={e_counter!r}'
            )
        expected_by_q[q] = e_truth
    expected_list = [expected_by_q[q] for _, _, _, q in panel]
    oracle_prep_ns = clock() - to0

    request_stats = _summarize_requests(panel, expected_by_q, n_cycles, block_cycles)
    n_blocks = len(request_stats['by_block'])

    pad = 'x' * pad_bytes
    db_rows = [(i, k, s, p, pad) for i, p, s, k in rows]

    order_seed = order_seed_base + site_idx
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
                n_cycles=n_cycles,
                block_cycles=block_cycles,
                n_distinct=request_stats['n_distinct'],
                n_repeats=request_stats['n_repeats'],
                cache_kib=cache_kib,
            )
            by_arm_runs[arm].append(res)
            pass_map[arm] = res
        passes_detail.append(dict(pass_idx=pass_idx, order=order, arms=pass_map))

    arm_means = {arm: _mean_arm_metrics(by_arm_runs[arm], n_blocks) for arm in ARMS}
    comparisons = _comparison_block(arm_means, request_stats['n_requests'])

    pass_consistency = {}
    for label, arm, ref in PAIR_COMPARISONS:
        pass_consistency[label] = dict(
            beats_ref_total=[
                passes_detail[p]['arms'][arm]['total_ns']
                < passes_detail[p]['arms'][ref]['total_ns']
                for p in (0, 1)
            ],
            beats_ref_post_base=[
                passes_detail[p]['arms'][arm]['post_base_total_ns']
                < passes_detail[p]['arms'][ref]['post_base_total_ns']
                for p in (0, 1)
            ],
            beats_ref_loop_wall=[
                passes_detail[p]['arms'][arm]['loop_wall_ns']
                < passes_detail[p]['arms'][ref]['loop_wall_ns']
                for p in (0, 1)
            ],
        )

    cov_p0 = passes_detail[0]['arms']['covering']
    grp_p0 = passes_detail[0]['arms']['grouped']
    pfx_p0 = passes_detail[0]['arms']['prefix']
    cm_p0 = passes_detail[0]['arms']['covering_memo']
    gm_p0 = passes_detail[0]['arms']['grouped_memo']

    meta = dict(
        rows=len(rows),
        n_groups=grp_p0['n_groups'],
        max_group_cnt=grp_p0['max_group_cnt'],
        rows_per_group=(len(rows) / grp_p0['n_groups']) if grp_p0['n_groups'] else None,
        pad_bytes=pad_bytes,
        page_size=PAGE_SIZE,
        cache_kib=cache_kib,
        cache_pages=(cache_kib * 1024) // PAGE_SIZE,
        n_cycles=n_cycles,
        cycle_per_regime=cycle_per_regime,
        block_cycles=block_cycles,
        query_seed_start=query_seed_base + site_idx * SCALE_QUERY_SITE_STRIDE,
        query_seed_end=query_seed_base + site_idx * SCALE_QUERY_SITE_STRIDE + n_cycles - 1,
        order_seed=order_seed,
        orders=orders,
        queries_sha=digest([[c, r, list(q)] for c, r, _, q in panel]),
        oracle_prep_ns=oracle_prep_ns,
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
            covering_memo=dict(
                bytes=cm_p0['final_bytes'],
                pages=cm_p0['final_pages'],
                extra_bytes=cm_p0['extra_bytes'],
                extra_pages=cm_p0['extra_pages'],
                shallow_memo_bytes_est=cm_p0['memo']['shallow_memo_bytes_est'],
            ),
            grouped_memo=dict(
                bytes=gm_p0['final_bytes'],
                pages=gm_p0['final_pages'],
                extra_bytes=gm_p0['extra_bytes'],
                extra_pages=gm_p0['extra_pages'],
                shallow_memo_bytes_est=gm_p0['memo']['shallow_memo_bytes_est'],
            ),
        ),
        plans=dict(
            covering=cov_p0['plans'],
            grouped=grp_p0['plans'],
            prefix=pfx_p0['plans'],
        ),
    )

    return dict(
        meta=meta,
        requests=request_stats,
        arm_means=arm_means,
        comparisons=comparisons,
        pass_consistency=pass_consistency,
        passes=passes_detail,
    )


def aggregate_sites(site_summaries, sites):
    """Aggregate per-site summaries and compute paired site-level bootstrap CIs."""
    n_blocks = len(site_summaries[sites[0]]['requests']['by_block'])
    agg_means = {
        arm: dict(
            base_build_ns=0.0,
            setup_build_ns=0.0,
            query_ns=0.0,
            loop_wall_ns=0.0,
            loop_overhead_ns=0.0,
            post_base_total_ns=0.0,
            total_ns=0.0,
            query_sum_total_ns=0.0,
            by_regime_ns={r: 0.0 for r in REGIMES},
            by_block_ns=[0.0] * n_blocks,
            memo=dict(
                entries=0,
                hits=0,
                misses=0,
                hit_ns=0.0,
                miss_ns=0.0,
                shallow_memo_bytes_est=0,
            )
            if arm in MEMO_BASE_ARM
            else None,
        )
        for arm in ARMS
    }

    total_requests = 0
    total_distinct_sum = 0
    total_repeats_sum = 0
    total_nonempty_req = 0
    total_nonempty_dist_sum = 0
    total_rows = 0
    total_extra_bytes = Counter()
    total_extra_pages = Counter()
    agg_reg_req = Counter()
    agg_reg_dist = Counter()
    agg_reg_rep = Counter()

    for site in sites:
        s = site_summaries[site]
        req = s['requests']
        total_requests += req['n_requests']
        total_distinct_sum += req['n_distinct']
        total_repeats_sum += req['n_repeats']
        total_nonempty_req += req['nonempty_requests']
        total_nonempty_dist_sum += req['nonempty_distinct']
        total_rows += s['meta']['rows']
        for r in REGIMES:
            agg_reg_req[r] += req['by_regime'][r]['n_requests']
            agg_reg_dist[r] += req['by_regime'][r]['n_distinct']
            agg_reg_rep[r] += req['by_regime'][r]['n_repeats']
        for arm in ARMS:
            total_extra_bytes[arm] += s['meta']['footprint'][arm]['extra_bytes']
            total_extra_pages[arm] += s['meta']['footprint'][arm]['extra_pages']
            m = s['arm_means'][arm]
            a = agg_means[arm]
            for k in (
                'base_build_ns',
                'setup_build_ns',
                'query_ns',
                'loop_wall_ns',
                'loop_overhead_ns',
                'post_base_total_ns',
                'total_ns',
                'query_sum_total_ns',
            ):
                a[k] += m[k]
            for r in REGIMES:
                a['by_regime_ns'][r] += m['by_regime_ns'][r]
            for b in range(n_blocks):
                a['by_block_ns'][b] += m['by_block_ns'][b]
            if a['memo'] is not None:
                a['memo']['entries'] += m['memo']['entries']
                a['memo']['hits'] += m['memo']['hits']
                a['memo']['misses'] += m['memo']['misses']
                a['memo']['hit_ns'] += m['memo']['hit_ns']
                a['memo']['miss_ns'] += m['memo']['miss_ns']
                a['memo']['shallow_memo_bytes_est'] += m['memo']['shallow_memo_bytes_est']

    for arm in ARMS:
        mm = agg_means[arm]['memo']
        if mm is not None:
            tot = mm['hits'] + mm['misses']
            mm['hit_frac'] = (mm['hits'] / tot) if tot else 0.0
            mm['mean_hit_ns'] = (mm['hit_ns'] / mm['hits']) if mm['hits'] else None
            mm['mean_miss_ns'] = (mm['miss_ns'] / mm['misses']) if mm['misses'] else None

    agg_comparisons = _comparison_block(agg_means, total_requests)
    bootstrap = {}
    for label, arm, ref in PAIR_COMPARISONS:
        bootstrap[label] = dict(
            total_ns=_paired_bootstrap_ci(
                [site_summaries[s]['arm_means'][arm]['total_ns'] for s in sites],
                [site_summaries[s]['arm_means'][ref]['total_ns'] for s in sites],
            ),
            post_base_total_ns=_paired_bootstrap_ci(
                [site_summaries[s]['arm_means'][arm]['post_base_total_ns'] for s in sites],
                [site_summaries[s]['arm_means'][ref]['post_base_total_ns'] for s in sites],
            ),
            loop_wall_ns=_paired_bootstrap_ci(
                [site_summaries[s]['arm_means'][arm]['loop_wall_ns'] for s in sites],
                [site_summaries[s]['arm_means'][ref]['loop_wall_ns'] for s in sites],
            ),
        )

    gvc = agg_comparisons['grouped_vs_covering']
    gvc_boot = bootstrap['grouped_vs_covering']['total_ns']
    primary_verdict = dict(
        criterion='grouped_total_ns <= (1 - 0.10) * covering_total_ns (incl. base build, setup, full loop)',
        threshold=PRIMARY_SAVING_THRESHOLD,
        observed_total_saving_frac=gvc['total_saving_frac'],
        observed_ci95_low=gvc_boot['ci95_low'],
        observed_ci95_high=gvc_boot['ci95_high'],
        passes_point_estimate=gvc['total_saving_frac'] >= PRIMARY_SAVING_THRESHOLD,
        passes_ci95_low=gvc_boot['ci95_low'] >= PRIMARY_SAVING_THRESHOLD,
        sites_ge_10pct_total=sum(
            site_summaries[s]['comparisons']['grouped_vs_covering']['total_saving_frac']
            >= PRIMARY_SAVING_THRESHOLD
            for s in sites
        ),
        sites_beat_covering_total_both_passes=sum(
            all(site_summaries[s]['pass_consistency']['grouped_vs_covering']['beats_ref_total'])
            for s in sites
        ),
        sites_ge_10pct_both_passes=sum(
            all(
                1.0
                - site_summaries[s]['passes'][p]['arms']['grouped']['total_ns']
                / site_summaries[s]['passes'][p]['arms']['covering']['total_ns']
                >= PRIMARY_SAVING_THRESHOLD
                for p in (0, 1)
            )
            for s in sites
        ),
        n_sites=len(sites),
    )

    return dict(
        total_rows=total_rows,
        n_requests=total_requests,
        n_distinct_per_site_sum=total_distinct_sum,
        n_repeats_per_site_sum=total_repeats_sum,
        repeat_frac=(total_repeats_sum / total_requests) if total_requests else 0.0,
        nonempty_requests=total_nonempty_req,
        nonempty_distinct_per_site_sum=total_nonempty_dist_sum,
        by_regime_requests={
            r: dict(
                n_requests=agg_reg_req[r],
                n_distinct_per_site_sum=agg_reg_dist[r],
                n_repeats_per_site_sum=agg_reg_rep[r],
                repeat_frac=(agg_reg_rep[r] / agg_reg_req[r]) if agg_reg_req[r] else 0.0,
            )
            for r in REGIMES
        },
        extra_bytes=dict(total_extra_bytes),
        extra_pages=dict(total_extra_pages),
        arm_means=agg_means,
        comparisons=agg_comparisons,
        bootstrap=bootstrap,
        primary_verdict=primary_verdict,
    )


def scale(sources, protocol_sha=None):
    """Run the 100,000-request confirmation across all 10 TEST sites (no TRAIN, no PILOT)."""
    assert set(TEST).isdisjoint(PILOT) and set(TEST).isdisjoint(TRAIN)
    allowed = set(TEST)
    sources = {k: v for k, v in sources.items() if k in allowed}
    assert set(sources) == allowed, f'expected TEST only, got {sorted(sources)}'

    t_job0 = clock()
    site_summaries = {}
    for i, site in enumerate(TEST):
        print(
            f'[scale] {site} ({i + 1}/{len(TEST)}) start '
            f'seed={SCALE_QUERY_SEED_BASE + i * SCALE_QUERY_SITE_STRIDE}',
            flush=True,
        )
        rows = read(site, sources)
        summary = measure_site(rows=rows, site_idx=i)
        site_summaries[site] = summary

        m = summary['meta']
        rq = summary['requests']
        comp = summary['comparisons']
        gvc = comp['grouped_vs_covering']
        pvc = comp['prefix_vs_covering']
        gvp = comp['grouped_vs_prefix']
        gmcm = comp['grouped_memo_vs_covering_memo']
        print(
            f'[scale] {site} rows={m["rows"]} grp={m["n_groups"]} '
            f'req={rq["n_requests"]} dist={rq["n_distinct"]} rep={rq["n_repeats"]} '
            f'({rq["repeat_frac"]:.3f}) '
            f'g/c_tot={gvc["total_saving_frac"]:+.4f} '
            f'p/c_tot={pvc["total_saving_frac"]:+.4f} '
            f'g/p_tot={gvp["total_saving_frac"]:+.4f} '
            f'gm/cm_tot={gmcm["total_saving_frac"]:+.4f} '
            f'best_p={comp["best_primary_total_arm"]}',
            flush=True,
        )

    totals = aggregate_sites(site_summaries, TEST)
    job_elapsed_ns = clock() - t_job0

    out = dict(
        study='sql_sqlite_grouped_rollup_scale_confirmation',
        sqlite=sqlite3.sqlite_version,
        protocol_sha=protocol_sha,
        job_elapsed_ns=job_elapsed_ns,
        config=dict(
            primary_arms=list(PRIMARY_ARMS),
            memo_sensitivity_arms=list(MEMO_ARMS),
            all_arms=list(ARMS),
            test_sites=list(TEST),
            pilot_sites_accessed=False,
            train_sites_accessed=False,
            prior_test_site_use_disclosure=(
                'These 10 TEST sites were previously evaluated in an unrelated ordered-join '
                'experiment (rishichowdhury11/sql-arrival-test v1); unused by fetch_pilot and rollup_pilot.'
            ),
            no_training=True,
            page_size=PAGE_SIZE,
            cache_kib=CACHE_KIB,
            cache_pages=CACHE_PAGES,
            pad_bytes=PAD_BYTES,
            temp_store='MEMORY',
            mmap_size=0,
            synchronous='NORMAL',
            regimes=list(REGIMES),
            n_cycles=N_CYCLES,
            cycle_per_regime=CYCLE_PER_REGIME,
            requests_per_site=REQUESTS_PER_SITE,
            total_requests=REQUESTS_PER_SITE * len(TEST),
            block_cycles=BLOCK_CYCLES,
            query_seed_base=SCALE_QUERY_SEED_BASE,
            query_seed_site_stride=SCALE_QUERY_SITE_STRIDE,
            order_seed_base=SCALE_ORDER_SEED_BASE,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_resamples=BOOTSTRAP_RESAMPLES,
            primary_saving_threshold=PRIMARY_SAVING_THRESHOLD,
            query_generator='sql_rewrite.fetch_pilot.generate_queries (repeated seeded cycles)',
            paired_order='shuffled_then_reversed_independent_snapshots',
            memo_policy='exact Python dict over bound tuple (shape, lo, hi, kind); identical for covering_memo and grouped_memo',
            oracles=['sql_rewrite.fetch_pilot.TruthIndex', 'sql_rewrite.rollup_scale.CounterOracle'],
            os_page_cache_dropped=False,
            immutable_integer_projection_only=True,
            overflow_rejected=True,
            no_ml_claim=True,
        ),
        test_sites=site_summaries,
        totals=totals,
    )
    (OUT / 'rollup_scale.json').write_text(json.dumps(out, indent=2))
    print(
        'DONE',
        json.dumps(
            dict(
                sqlite=sqlite3.sqlite_version,
                job_seconds=round(job_elapsed_ns / 1e9, 3),
                n_requests=totals['n_requests'],
                n_distinct_per_site_sum=totals['n_distinct_per_site_sum'],
                n_repeats_per_site_sum=totals['n_repeats_per_site_sum'],
                primary_verdict=totals['primary_verdict'],
                grouped_vs_covering_total=totals['comparisons']['grouped_vs_covering']['total_saving_frac'],
                prefix_vs_covering_total=totals['comparisons']['prefix_vs_covering']['total_saving_frac'],
                grouped_vs_prefix_total=totals['comparisons']['grouped_vs_prefix']['total_saving_frac'],
                grouped_memo_vs_covering_memo_total=totals['comparisons']['grouped_memo_vs_covering_memo']['total_saving_frac'],
                covering_memo_vs_covering_total=totals['comparisons']['covering_memo_vs_covering']['total_saving_frac'],
                grouped_memo_vs_grouped_total=totals['comparisons']['grouped_memo_vs_grouped']['total_saving_frac'],
                grouped_vs_covering_memo_total=totals['comparisons']['grouped_vs_covering_memo']['total_saving_frac'],
            )
        ),
        flush=True,
    )
