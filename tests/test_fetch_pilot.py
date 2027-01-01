"""Tiny offline unit tests for sql_rewrite.fetch_pilot and fetch_package."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from sql_rewrite import fetch_package, fetch_pilot
from sql_rewrite.arrival_sources import PILOT, TEST, TRAIN


def _synthetic_rows(n=300, seed=42):
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        kind = 1 if i % 3 == 0 else 2
        parent = None if kind == 1 else max(1, i - rng.randint(1, 10))
        # Mimic chronological drift: early posts skew higher score.
        if i < n // 3:
            score = rng.choice((-2, 0, 1, 2, 5, 10, 20, 40))
        elif i < (2 * n) // 3:
            score = rng.choice((-1, 0, 0, 1, 2, 3, 6))
        else:
            score = rng.choice((-3, -1, 0, 0, 0, 1, 2))
        rows.append((i, parent, score, kind))
    return rows


class TestFetchPilot(unittest.TestCase):
    def test_prior_query_generation_deterministic_and_distinct(self):
        p1 = fetch_pilot.generate_queries(per_regime=20, seed=123)
        p2 = fetch_pilot.generate_queries(per_regime=20, seed=123)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 20 * len(fetch_pilot.REGIMES))
        for idx, regime in enumerate(fetch_pilot.REGIMES):
            qs = [q for i, r, q in p1 if i == idx and r == regime]
            self.assertEqual(len(qs), 20)
            self.assertEqual(len(set(qs)), 20)
            for shape, lo, hi, kind in qs:
                self.assertIn(shape, ('ge', 'between'))
                self.assertIn(kind, fetch_pilot.KINDS)
                if shape == 'ge':
                    self.assertIsNone(hi)
                else:
                    self.assertLessEqual(lo, hi)

    def test_truth_index_matches_naive_scan(self):
        rows = _synthetic_rows(120, seed=7)
        truth = fetch_pilot.TruthIndex(rows)
        for _, _, q in fetch_pilot.generate_queries(per_regime=10, seed=9):
            shape, lo, hi, kind = q
            if shape == 'ge':
                hit = [s for _, _, s, k in rows if k == kind and s >= lo]
                all_hit = [s for _, _, s, _ in rows if s >= lo]
            else:
                hit = [s for _, _, s, k in rows if k == kind and lo <= s <= hi]
                all_hit = [s for _, _, s, _ in rows if lo <= s <= hi]
            self.assertEqual(truth.exact(q), (len(hit), sum(hit)))
            self.assertAlmostEqual(truth.score_selectivity(q), len(all_hit) / len(rows))

    def test_tune_finds_exact_optimum_and_fixed_endpoints(self):
        # Always index wins.
        recs_idx = [(0.01, 0.9, 10, 100), (0.8, 0.9, 20, 100)]
        alpha, tau = fetch_pilot.tune(recs_idx)
        self.assertGreaterEqual(fetch_pilot.cost_ratio(0.8, 0.9, alpha), 0.0)
        self.assertGreaterEqual(tau, fetch_pilot.cost_ratio(0.8, 0.9, alpha))

        # Always scan wins.
        recs_scan = [(0.01, 0.9, 200, 50), (0.5, 0.9, 300, 50)]
        _, tau_scan = fetch_pilot.tune(recs_scan)
        self.assertEqual(tau_scan, -1.0)

        # Threshold split.
        recs_mix = [(0.05, 0.9, 10, 100), (0.50, 0.9, 200, 50)]
        a_mix, t_mix = fetch_pilot.tune(recs_mix)
        self.assertLessEqual(fetch_pilot.cost_ratio(0.05, 0.9, a_mix), t_mix)
        self.assertGreater(fetch_pilot.cost_ratio(0.50, 0.9, a_mix), t_mix)

    def test_measure_and_score_tiny_file_backed_db(self):
        rows = _synthetic_rows(240, seed=11)
        records, meta = fetch_pilot.measure_site(
            rows, per_regime=4, seed=55, repeats=2, pad_bytes=128, cache_kib=64, stride=4
        )
        self.assertEqual(len(records), 4 * len(fetch_pilot.REGIMES))
        self.assertIn('USING INDEX by_score', meta['plans']['index']['ge'])
        self.assertNotIn('COVERING', meta['plans']['index']['ge'])
        self.assertIn('SCAN posts', meta['plans']['scan']['between'])
        self.assertIn('COVERING INDEX cov_kind_score', meta['plans']['covering']['between'])
        self.assertGreater(meta['cover_bytes'], meta['by_score_bytes'])
        self.assertGreater(meta['table_build_ns'], 0)
        self.assertGreater(meta['cover_build_ns'], 0)
        self.assertGreater(meta['stats_ns'], 0)

        for rec in records:
            self.assertEqual(len(rec['times']), 2)
            for t in rec['times']:
                self.assertEqual(set(t), {'index', 'scan', 'native', 'covering'})

        train_recs = [
            (r['est_sel'], meta['miss_prob'], r['times'][0]['index'], r['times'][0]['scan'])
            for r in records
        ]
        alpha, tau = fetch_pilot.tune(train_recs)
        scored = fetch_pilot.score_site(records, meta, alpha, tau)
        savings = fetch_pilot._savings_block(
            scored['query_ns'], scored['total_ns'], meta['cover_build_ns'], meta['n_queries']
        )
        self.assertLessEqual(
            scored['total_ns']['min_oracle'],
            min(scored['total_ns']['index'], scored['total_ns']['scan']) + 1e-6,
        )
        self.assertLessEqual(
            scored['query_ns']['min_oracle'],
            scored['query_ns']['two_pass_no_overhead'] + 1e-6,
        )
        self.assertIn('gate_15pct_total_incl_cover', savings)
        self.assertEqual(set(scored['by_regime']), set(fetch_pilot.REGIMES))

    def test_package_excludes_test_sites_and_stays_private_no_internet(self):
        fake_sources = {
            name: {'numeric_sha': '0' * 64, 'site': name} for name in TRAIN + PILOT + TEST
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_json = tmp_path / 'sources.json'
            src_json.write_text(json.dumps(fake_sources))
            dest = tmp_path / 'pkg'
            fetch_package.package(dest=dest, sources_path=src_json)
            meta = json.loads((dest / 'kernel-metadata.json').read_text())
            self.assertTrue(meta['is_private'])
            self.assertFalse(meta['enable_gpu'])
            self.assertFalse(meta['enable_internet'])
            self.assertEqual(meta['id'], 'rishichowdhury11/sql-fetch-pilot')
            self.assertEqual(meta['kernel_sources'], ['rishichowdhury11/sql-arrival-data'])

            main_py = (dest / 'main.py').read_text()
            compile(main_py, 'main.py', 'exec')
            for test_site in TEST:
                self.assertNotIn(f"'{test_site}'", main_py)
                self.assertNotIn(f'"{test_site}"', main_py)
            for allowed in TRAIN + PILOT:
                self.assertIn(f"'{allowed}'", main_py)

    def test_pilot_rejects_missing_or_uses_no_test_sites(self):
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertTrue(set(PILOT).isdisjoint(TEST))


if __name__ == '__main__':
    unittest.main()
