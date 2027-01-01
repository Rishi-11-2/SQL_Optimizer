"""Tiny local unit tests for sql_rewrite.rollup_scale and rollup_scale_package."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest

from sql_rewrite.arrival_sources import PILOT, TEST, TRAIN
from sql_rewrite.fetch_pilot import REGIMES, TruthIndex
from sql_rewrite.rollup_scale import (
    ARMS,
    CounterOracle,
    CYCLE_PER_REGIME,
    MEMO_ARMS,
    N_CYCLES,
    PRIMARY_ARMS,
    REQUESTS_PER_SITE,
    _paired_bootstrap_ci,
    _percentile,
    _summarize_requests,
    aggregate_sites,
    generate_scale_panel,
    measure_site,
)
from sql_rewrite.rollup_scale_package import package


def _make_rows(seed, n=120, neg_ratio=0.25):
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        kind = 1 if rng.random() < 0.45 else 2
        if rng.random() < neg_ratio:
            score = rng.randint(-12, -1)
        elif rng.random() < 0.7:
            score = rng.randint(0, 12)
        else:
            score = rng.randint(13, 85)
        parent = None if kind == 1 else max(1, i - rng.randint(1, min(i, 10)))
        rows.append((i, parent, score, kind))
    return rows


def _brute_force_exact(rows, q):
    shape, lo, hi, kind = q
    cnt = 0
    total = 0
    for _, _, score, k in rows:
        if k != kind:
            continue
        if shape == 'ge':
            if score >= lo:
                cnt += 1
                total += score
        elif shape == 'between':
            if lo <= hi and lo <= score <= hi:
                cnt += 1
                total += score
        else:
            raise ValueError(shape)
    return (cnt, total)


class TestRollupScale(unittest.TestCase):
    def test_constants_and_disjoint_splits(self):
        self.assertEqual(len(TEST), 10)
        self.assertTrue(set(TEST).isdisjoint(PILOT))
        self.assertTrue(set(TEST).isdisjoint(TRAIN))
        self.assertEqual(N_CYCLES * len(REGIMES) * CYCLE_PER_REGIME, 10_000)
        self.assertEqual(REQUESTS_PER_SITE, 10_000)
        self.assertEqual(ARMS, PRIMARY_ARMS + MEMO_ARMS)

    def test_oracles_match_brute_force(self):
        rows = _make_rows(123, n=140)
        truth = TruthIndex(rows)
        counter = CounterOracle(rows)
        edge_queries = [
            ('ge', -100, None, 1),
            ('ge', 0, None, 2),
            ('ge', 999, None, 1),
            ('between', 5, 5, 2),
            ('between', 10, 2, 1),  # reversed empty BETWEEN
            ('between', -20, 20, 3),  # missing kind
            ('between', -5, 10, 2),
        ]
        for q in edge_queries:
            bf = _brute_force_exact(rows, q)
            self.assertEqual(truth.exact(q), bf)
            self.assertEqual(counter.exact(q), bf)

    def test_generate_panel_and_repeat_accounting(self):
        panel = generate_scale_panel(
            n_cycles=6,
            cycle_per_regime=8,
            query_seed_base=980000,
            site_idx=0,
        )
        self.assertEqual(len(panel), 6 * 4 * 8)
        self.assertEqual(panel[0][0], 0)
        self.assertEqual(panel[-1][0], 5)

        # Deterministic across calls with same seed.
        panel2 = generate_scale_panel(
            n_cycles=6,
            cycle_per_regime=8,
            query_seed_base=980000,
            site_idx=0,
        )
        self.assertEqual(panel, panel2)

        # Force exact repeats manually to check accounting arithmetic.
        q_a = ('ge', 1, None, 1)
        q_b = ('between', 0, 5, 2)
        q_c = ('ge', 999, None, 1)
        forced = [
            (0, 0, 'selective_tail', q_a),
            (0, 0, 'selective_tail', q_b),
            (1, 0, 'selective_tail', q_a),
            (2, 1, 'broad_mass', q_c),
            (2, 1, 'broad_mass', q_a),
        ]
        exp = {q_a: (2, 4), q_b: (1, 3), q_c: (0, 0)}
        stats = _summarize_requests(forced, exp, n_cycles=3, block_cycles=2)
        self.assertEqual(stats['n_requests'], 5)
        self.assertEqual(stats['n_distinct'], 3)
        self.assertEqual(stats['n_repeats'], 2)
        self.assertAlmostEqual(stats['repeat_frac'], 2 / 5)
        self.assertEqual(stats['repeated_distinct'], 1)
        self.assertEqual(stats['max_multiplicity'], 3)
        self.assertEqual(stats['nonempty_requests'], 4)
        self.assertEqual(stats['nonempty_distinct'], 2)
        self.assertEqual(stats['by_block'][0]['new_distinct'], 2)
        self.assertEqual(stats['by_block'][0]['repeat_requests'], 1)
        self.assertEqual(stats['by_block'][1]['new_distinct'], 1)
        self.assertEqual(stats['by_block'][1]['repeat_requests'], 1)
        self.assertEqual(stats['by_block'][1]['cumulative_distinct'], 3)

    def test_measure_site_tiny_and_aggregate(self):
        # Tiny 2-site local test: small rows, 4 cycles x 4 regimes x 5 = 80 requests/site.
        sites = ('syn_a', 'syn_b')
        summaries = {}
        for idx, site in enumerate(sites):
            rows = _make_rows(500 + idx, n=90 + idx * 15)
            s = measure_site(
                rows=rows,
                site_idx=idx,
                n_cycles=4,
                cycle_per_regime=5,
                block_cycles=2,
                query_seed_base=985000,
                order_seed_base=986000,
                pad_bytes=64,
            )
            summaries[site] = s
            self.assertEqual(s['requests']['n_requests'], 80)
            self.assertEqual(
                s['requests']['n_distinct'] + s['requests']['n_repeats'],
                s['requests']['n_requests'],
            )
            # Reversed balanced pass order check.
            self.assertEqual(
                s['meta']['orders'][1],
                list(reversed(s['meta']['orders'][0])),
            )
            self.assertEqual(set(s['meta']['orders'][0]), set(ARMS))
            # Check loop wall >= query sum and memo exact counts on both passes.
            for p in (0, 1):
                for arm in ARMS:
                    r = s['passes'][p]['arms'][arm]
                    self.assertGreaterEqual(r['loop_wall_ns'], r['query_ns'])
                    self.assertEqual(
                        r['total_ns'],
                        r['base_build_ns'] + r['setup_build_ns'] + r['loop_wall_ns'],
                    )
                    if arm in MEMO_ARMS:
                        self.assertEqual(r['memo']['misses'], s['requests']['n_distinct'])
                        self.assertEqual(r['memo']['hits'], s['requests']['n_repeats'])
                        self.assertGreater(r['memo']['shallow_memo_bytes_est'], 0)
                    else:
                        self.assertIsNone(r['memo'])

        agg = aggregate_sites(summaries, sites)
        self.assertEqual(agg['n_requests'], 160)
        self.assertIn('grouped_vs_covering', agg['comparisons'])
        self.assertIn('prefix_vs_covering', agg['comparisons'])
        self.assertIn('grouped_memo_vs_covering_memo', agg['comparisons'])
        self.assertIn('primary_verdict', agg)
        self.assertEqual(agg['primary_verdict']['n_sites'], 2)

    def test_measure_site_rejects_overflow(self):
        bad_rows = [(1, None, -(1 << 63), 1)]
        with self.assertRaises(OverflowError):
            measure_site(bad_rows, site_idx=0, n_cycles=1, cycle_per_regime=1, block_cycles=1)

    def test_percentile_and_bootstrap_helpers(self):
        self.assertEqual(_percentile([10, 20, 30, 40], 50), 20)
        self.assertEqual(_percentile([10, 20, 30, 40], 95), 40)
        ci = _paired_bootstrap_ci([80.0, 85.0, 90.0], [100.0, 100.0, 100.0], seed=7, resamples=200)
        self.assertGreaterEqual(ci['ci95_low'], 0.09)
        self.assertLessEqual(ci['ci95_high'], 0.21)
        self.assertEqual(ci['site_wins'], 3)

    def test_package_embeds_test_only_and_protocol_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_sources = {
                name: {'numeric_sha': f'sha_{name}'}
                for name in list(TRAIN) + list(PILOT) + list(TEST)
            }
            src_file = tmp_path / 'sources.json'
            src_file.write_text(json.dumps(fake_sources))
            proto_file = tmp_path / 'PROTOCOL.md'
            proto_file.write_text('# Frozen test protocol\n')
            expected_sha = hashlib.sha256(proto_file.read_bytes()).hexdigest()

            dest = tmp_path / 'pkg'
            out_dir, got_sha = package(dest=dest, sources_path=src_file, protocol_path=proto_file)
            self.assertEqual(got_sha, expected_sha)
            meta = json.loads((out_dir / 'kernel-metadata.json').read_text())
            self.assertTrue(meta['is_private'])
            self.assertFalse(meta['enable_gpu'])
            self.assertFalse(meta['enable_internet'])
            self.assertEqual(meta['kernel_sources'], ['rishichowdhury11/sql-arrival-data'])
            main_code = (out_dir / 'main.py').read_text()
            self.assertIn(expected_sha, main_code)
            for name in TEST:
                self.assertIn(f'sha_{name}', main_code)
            for name in list(TRAIN) + list(PILOT):
                self.assertNotIn(f'sha_{name}', main_code)


if __name__ == '__main__':
    unittest.main()
