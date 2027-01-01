import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from sql_rewrite import final_cost as fc
from sql_rewrite import final_selector as fs


def _tiny_rows():
    return [
        (1, None, -10, 1),
        (2, 1, -8, 2),
        (3, 1, 0, 2),
        (4, 1, 23, 2),
        (5, 1, 30, 2),
        (6, None, 2, 1),
        (7, 6, 5, 2),
        (8, None, 10, 1),
        (9, 8, 1, 2),
        (10, 8, 2, 2),
        (11, 99, 10, 2),
        (12, None, 25, 1),
        (13, 12, -1, 2),
        (14, 12, 10, 2),
        (15, 1, 100, 3),
        (16, None, 1, 1),
        (17, 16, 3, 2),
        (18, 16, 4, 2),
        (19, None, 5, 1),
        (20, 19, 2, 2),
        (21, 19, 8, 2),
        (22, None, -1, 1),
        (23, 22, 0, 2),
        (24, 22, 6, 2),
    ]


class _LocalPostsReader:
    def __init__(self, post_paths, sources, allowed_prep, allowed_train, allowed_test):
        self.post_paths = post_paths
        self.sources = sources
        self.allowed = dict(prep=set(allowed_prep), train=set(allowed_train), test=set(allowed_test))
        self.phase = 'prep'
        self.log = []

    def set_phase(self, phase):
        order = ('prep', 'train', 'test', 'done')
        assert order.index(phase) >= order.index(self.phase)
        self.phase = phase

    def read_site(self, name):
        assert self.phase in self.allowed and name in self.allowed[self.phase], (self.phase, name)
        data = self.post_paths[name].read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == self.sources[name]['numeric_sha']
        rows = json.loads(data)
        self.log.append(dict(phase=self.phase, site=name, numeric_sha=sha, rows=len(rows)))
        return rows


class TestFinalCost(unittest.TestCase):
    def test_balanced_arm_order_covers_all_positions_equally(self):
        counts = {k: [0] * len(fc.COST_POLICIES) for k in fc.COST_POLICIES}
        for site_idx in range(10):
            p0 = fc._balanced_arm_order(site_idx)
            p1 = tuple(reversed(p0))
            for pos, k in enumerate(p0):
                counts[k][pos] += 1
            for pos, k in enumerate(p1):
                counts[k][pos] += 1
        for k, pos_counts in counts.items():
            self.assertEqual(pos_counts, [4, 4, 4, 4, 4], k)

    def test_tiny_end_to_end_cost_audit_matches_primary(self):
        rows = _tiny_rows()
        raw = json.dumps(rows, separators=(',', ':')).encode('utf-8')
        sha = hashlib.sha256(raw).hexdigest()
        tr_sites = ['tr0', 'tr1']
        pi_sites = ['pi0']
        te_sites = ['te0', 'te1']
        all_sites = tr_sites + pi_sites + te_sites
        sources = {s: {'numeric_sha': sha} for s in all_sites}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / 'sql-arrival-data'
            prim_dir = root / 'sql-final-selector'
            cost_dir = root / 'costs'
            data_dir.mkdir()
            prim_dir.mkdir()
            post_paths = {}
            for s in all_sites:
                p = data_dir / (s + '.posts')
                p.write_bytes(raw)
                post_paths[s] = p

            reader = _LocalPostsReader(post_paths, sources, tr_sites + pi_sites, tr_sites, te_sites)
            prim_summary = fs.run_experiment(
                sources,
                out_dir=prim_dir,
                train_sites=tr_sites,
                pilot_sites=pi_sites,
                test_sites=te_sites,
                train_n=12,
                test_n=16,
                p1_digests=None,
                p2_tr_digests=None,
                p2_pi_digests=None,
                p1_train_n=4,
                p1_pilot_n=5,
                p2_train_n=4,
                p2_pilot_n=5,
                min_counts=(2, 4),
                strong_w_grid=(0.0, 1.0, 2.0),
                strong_ov_grid=(0.0, 1.0),
                tree_criteria=('regret', 'weighted_gini'),
                tree_depths=(1, 2),
                tree_min_leaves=(3, 6),
                tree_bins=6,
                bootstrap_reps=200,
                reader=reader,
            )
            art_shas = {
                name: hashlib.sha256((prim_dir / name).read_bytes()).hexdigest()
                for name in fc.ORIG_ARTIFACTS
            }
            res = fc.run_cost_audit(
                sources,
                input_root=root,
                out_dir=cost_dir,
                expected_artifact_shas=art_shas,
                check_prior_digests=False,
                expected_train=tr_sites,
                expected_pilot=pi_sites,
                expected_test=te_sites,
                p1_digests=None,
                p2_tr_digests=None,
                p2_pi_digests=None,
                p1_train_n=4,
                p1_pilot_n=5,
                p2_train_n=4,
                p2_pilot_n=5,
                bootstrap_reps=200,
            )
            self.assertTrue((cost_dir / 'cost_summary.json').exists())
            self.assertEqual(res['verification']['native_executions'], 32 * 2)
            self.assertEqual(res['verification']['equivalence_vs_native_checks'], 32 * 2 * 4)
            self.assertEqual(res['verification']['choice_equality_checks'], 32 * 4)
            self.assertEqual(res['primary_meta']['artifact_shas'], art_shas)
            self.assertEqual(res['primary_meta']['orig_verdict'], prim_summary['comparisons']['verdict'])

            # Check non-negative phase sums and exact total_wall_ns identities.
            for k in fc.COST_POLICIES:
                acc = res['accounting'][k]
                self.assertEqual(
                    acc['wall_serving_ns'],
                    acc['wall_test_load_ns']
                    + acc['wall_test_db_build_ns']
                    + acc['wall_test_stats_ns']
                    + acc['wall_test_compile_ns']
                    + acc['wall_test_loop_ns']
                    + acc['wall_test_close_ns'],
                )
                if k == 'native':
                    self.assertEqual(acc['wall_test_stats_ns'], 0)
                    self.assertEqual(acc['wall_test_compile_ns'], 0)
                    self.assertEqual(acc['offline_core_ns'], 0)
                    self.assertEqual(acc['offline_strict_plus_stage0_ns'], 0)
                else:
                    self.assertGreater(acc['wall_test_compile_ns'], 0)
                    self.assertEqual(acc['orig_offline_fixed_ns'], prim_summary['policies'][k]['offline_fixed_ns'])
                    self.assertGreater(acc['supp_train_load_ns'], 0)
                    self.assertGreaterEqual(acc['total_all_in_core_ns'], acc['orig_offline_fixed_ns'] + acc['wall_serving_ns'])
                    self.assertGreaterEqual(acc['total_all_in_strict_ns'], acc['total_all_in_recomp_ns'])
                    self.assertGreaterEqual(acc['total_all_in_strict_plus_stage0_ns'], acc['total_all_in_strict_ns'])

            # Verify bad SHA is rejected.
            bad_shas = dict(art_shas, **{'summary.json': '0' * 64})
            with self.assertRaises(AssertionError):
                fc._load_and_verify_primary(
                    root,
                    expected_artifact_shas=bad_shas,
                    check_prior_digests=False,
                    expected_train=tr_sites,
                    expected_pilot=pi_sites,
                    expected_test=te_sites,
                )


if __name__ == '__main__':
    unittest.main()
