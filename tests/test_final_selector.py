import math
import tempfile
import unittest
from pathlib import Path

from sql_rewrite import final_selector as fs
from sql_rewrite.sibling import Snapshot, queries
from sql_rewrite.sibling_lite import LiteStats, lite_ratio_from_features, table_bins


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


class _FakeReader:
    def __init__(self, row_map, allowed_prep, allowed_train, allowed_test):
        self.row_map = row_map
        self.allowed = dict(prep=set(allowed_prep), train=set(allowed_train), test=set(allowed_test))
        self.phase = 'prep'
        self.log = []

    def set_phase(self, phase):
        order = ('prep', 'train', 'test', 'done')
        assert order.index(phase) >= order.index(self.phase)
        self.phase = phase

    def read_site(self, name):
        assert self.phase in self.allowed and name in self.allowed[self.phase], (self.phase, name)
        rows = self.row_map[name]
        self.log.append(dict(phase=self.phase, site=name, numeric_sha='fake', rows=len(rows)))
        return rows


class TestFinalSelector(unittest.TestCase):
    def test_unique_panel_rejects_excluded_and_duplicates(self):
        rows = _tiny_rows()
        base = queries(rows, 20, 42)
        excluded = set(base)
        new_panel, rejects = fs.generate_unique_panel(rows, 25, 42, excluded)
        self.assertEqual(len(new_panel), 25)
        self.assertEqual(len(set(new_panel)), 25)
        self.assertTrue(set(base).isdisjoint(new_panel))
        self.assertGreaterEqual(rejects, 0)
        self.assertEqual(len(excluded), len(base) + 25)

    def test_every_feature_compiled_predicate_matches_flat_and_log(self):
        rows = _tiny_rows()
        snap = Snapshot(rows)
        self.addCleanup(snap.db.close)
        lite = LiteStats(snap.questions, snap.answers)
        panel = queries(rows, 40, 123) + [
            (0, 0, -20, 1, 24, -20, -20),
            (1, 50, 50, 30, 40, 50, 50),
            (10, 20, 0, 1, 5, 0, 0),
        ]
        vecs = []
        geoms = []
        lfs = []
        for q in panel:
            lf = lite.features(q)
            wp, wa, ov, af = fs.window_geom(lite.top, q)
            lfs.append(lf)
            geoms.append((wp, wa, ov, af))
            vecs.append(fs.tree_features_from_base(lf, wp, wa, ov, af))
        for f_idx in range(len(fs.FEATURE_NAMES)):
            med = sorted(v[f_idx] for v in vecs)[len(vecs) // 2]
            meta = fs._make_node_threshold(f_idx, med)
            node = dict(
                feat=meta['feat'], thr=meta['thr'], cmp_thr=meta['cmp_thr'],
                left=dict(leaf='P'), right=dict(leaf='A'),
            )
            fn, src = fs.compile_tree_policy(lite, node)
            self.assertNotIn('log(', src)
            self.assertNotIn('/', src)
            for q, lf, (wp, wa, ov, af), vec in zip(panel, lfs, geoms, vecs):
                got = fn(q)
                exp_cmp = fs.eval_tree_flat_cmp(node, lf, wp, wa, ov, af)
                exp_log = fs.eval_tree_log(node, vec)
                self.assertEqual(got, exp_cmp, f'feat={f_idx} q={q}')
                # Check log-vs-exp predicate agreement away from exact float boundary.
                if abs(vec[f_idx] - med) > 1e-12:
                    self.assertEqual(got, exp_log, f'log mismatch feat={f_idx} q={q}')

    def test_regret_gain_identity_and_tree_compile(self):
        # Exact identity: min(P_S, A_S) - min(P_L, A_L) - min(P_R, A_R) == (|D_L|+|D_R|-|D_S|)/2
        p_l, a_l = [10, 20], [50, 40]
        p_r, a_r = [60, 70], [10, 20]
        ps, as_ = sum(p_l + p_r), sum(a_l + a_r)
        pl, al = sum(p_l), sum(a_l)
        pr, ar = sum(p_r), sum(a_r)
        lhs = min(ps, as_) - (min(pl, al) + min(pr, ar))
        rhs = 0.5 * (abs(pl - al) + abs(pr - ar) - abs(ps - as_))
        self.assertAlmostEqual(lhs, rhs)

        # Separable synthetic dataset: tree should recover zero-regret split and compile cleanly.
        feats = [tuple([float(i)] + [0.0] * (len(fs.FEATURE_NAMES) - 1)) for i in range(20)]
        diffs = [-100.0 if i < 10 else 100.0 for i in range(20)]
        for crit in ('regret', 'weighted_gini'):
            tree = fs.fit_single_tree(feats, diffs, max_depth=2, min_leaf=4, criterion=crit, n_bins=8)
            stripped = fs._strip_defaults(tree)
            self.assertEqual(stripped['feat'], 0)
            st = fs.tree_stats(stripped)
            self.assertEqual(st['leaves'], 2)
            self.assertEqual(st['used_features'], ['log_p_over_a'])

    def test_compiled_selectors_match_reference(self):
        rows = _tiny_rows()
        snap = Snapshot(rows)
        self.addCleanup(snap.db.close)
        lite = LiteStats(snap.questions, snap.answers)
        panel = queries(rows, 30, 77)
        cheap_fn, _ = fs.compile_cheap_ratio_policy(lite, 1.15)
        strong_w = [1.0, 4.0, 2.0, 0.5, 0.5]
        strong_fn, _ = fs.compile_strong_rule_policy(lite, strong_w, 1.2)
        strong_w0 = [1.0, 4.0, 2.0, 0.5, 0.0]
        strong_fn0, _ = fs.compile_strong_rule_policy(lite, strong_w0, 1.2)
        tbl = ['P' if i % 2 == 0 else 'A' for i in range(128)]
        tbl_fn, _ = fs.compile_table_policy(lite, tbl)
        for q in panel:
            lf = lite.features(q)
            _, _, ov, _ = fs.window_geom(lite.top, q)
            self.assertEqual(cheap_fn(q), 'P' if lite_ratio_from_features(lf) <= 1.15 else 'A')
            self.assertEqual(
                strong_fn(q),
                'P' if fs.strong_ratio_ov(lf, ov, lite.inv_top, strong_w) <= 1.2 else 'A',
            )
            self.assertEqual(
                strong_fn0(q),
                'P' if fs.strong_ratio_ov(lf, ov, lite.inv_top, strong_w0) <= 1.2 else 'A',
            )
            br, bqp, bqa = table_bins(lf)
            self.assertEqual(tbl_fn(q), tbl[(br << 4) | (bqp << 2) | bqa])

    def test_tiny_end_to_end_roundtrip_and_audit(self):
        rows = _tiny_rows()
        tr_sites = ['tr0', 'tr1']
        pi_sites = ['pi0']
        te_sites = ['te0', 'te1']
        row_map = {k: rows for k in tr_sites + pi_sites + te_sites}
        sources = {k: {'numeric_sha': 'fake'} for k in row_map}
        reader = _FakeReader(row_map, tr_sites + pi_sites, tr_sites, te_sites)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = fs.run_experiment(
                sources,
                out_dir=out,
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
            self.assertEqual(summary['diag']['total_queries'], 32)
            self.assertEqual(summary['diag']['total_executions'], 32 * 2 * len(fs.POLICIES))
            # Check phase log: zero test reads before train completed.
            phases = [e['phase'] for e in summary['read_log']]
            self.assertEqual(phases, ['prep', 'prep', 'prep', 'train', 'train', 'test', 'test'])
            audit = fs.audit_final(
                out,
                check_prior_digests=False,
                min_counts=(2, 4),
                strong_w_grid=(0.0, 1.0, 2.0),
                strong_ov_grid=(0.0, 1.0),
                tree_criteria=('regret', 'weighted_gini'),
                tree_depths=(1, 2),
                tree_min_leaves=(3, 6),
                tree_bins=6,
                bootstrap_reps=200,
            )
            self.assertTrue(audit['verified'])
            self.assertEqual(audit['global_unique_test'], 32)
            self.assertIn(audit['verdict'], ('PASS', 'FAIL'))
            # Confirm compact files exist.
            for fname in (
                'summary.json',
                'train_records.json',
                'test_queries.json.gz',
                'excluded_queries.json.gz',
                'choices.json.gz',
                'audit.json',
            ):
                self.assertTrue((out / fname).exists(), fname)

    def test_guarded_reader_blocks_test_in_train(self):
        reader = fs.GuardedReader({})
        reader.set_phase('train')
        with self.assertRaises(AssertionError):
            reader.read_site('boardgames')


if __name__ == '__main__':
    unittest.main()
