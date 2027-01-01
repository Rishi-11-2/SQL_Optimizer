import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sql_rewrite import sibling_lite as sl
from sql_rewrite.sibling import Snapshot, queries
from sql_rewrite.sibling_stats import Stats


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
    ]


class TestSiblingLite(unittest.TestCase):
    def test_survival_lookup_edges(self):
        scores = [-10, -8, 0, 2, 23, 30]
        surv = sl._build_survival(scores)
        self.assertEqual(len(surv), sl.SCORE_BINS)
        self.assertEqual(surv[0], 1.0)
        self.assertAlmostEqual(surv[1], 5 / 6)  # >= -8
        self.assertAlmostEqual(surv[sl.SCORE_OFFSET], 4 / 6)  # >= 0
        self.assertAlmostEqual(surv[23 + sl.SCORE_OFFSET], 2 / 6)  # >= 23
        self.assertAlmostEqual(surv[-1], 1 / 6)  # > 23

    def test_lite_stats_and_exact_policy_equality(self):
        rows = _tiny_rows()
        snap = Snapshot(rows)
        self.addCleanup(snap.db.close)
        orig = Stats(snap.questions, snap.answers)
        lite = sl.LiteStats(snap.questions, snap.answers)
        self.assertEqual(lite.top, 14)

        panel = queries(rows, 30, 123) + [
            (0, 0, -20, 1, 14, -20, -20),
            (1, 50, 50, 20, 30, 50, 50),
            (1, 14, 0, 1, 14, 0, 0),
        ]
        # Synthetic training examples covering sparse & dense bins.
        examples = [
            (i % 2, lite.features(q), 100 + i * 7, 130 + (i % 5) * 11)
            for i, q in enumerate(panel)
        ]
        tbl_spec = sl.fit_table(examples, min_counts=(2, 4, 8))
        flat = [(f, p, a) for _, f, p, a in examples]
        for q in panel:
            lf = lite.features(q)
            br, bqp, bqa = sl.table_bins(lf)
            fast = tbl_spec['table'][(br << 4) | (bqp << 2) | bqa]
            exp = sl.table_predict_explicit(flat, tbl_spec['min_count'], lf)
            self.assertEqual(fast, exp)

        strong_spec = sl.fit_strong(flat, grid=(0.0, 0.5, 1.0, 2.0), passes=1)
        self.assertLessEqual(strong_spec['train_loss_ns'], strong_spec['baseline_loss_ns'])
        policies = dict(
            orig_rule=sl.OrigPolicy(orig, 1.2),
            lite_rule=sl.LiteRulePolicy(lite, 1.2),
            lite_table=sl.TablePolicy(lite, tbl_spec['table']),
            strong_rule=sl.StrongRulePolicy(lite, strong_spec['weights'], strong_spec['threshold']),
        )
        sl._verify_policy_equality(orig, lite, policies, panel)

    def test_strong_reduces_to_lite_at_unit_weights(self):
        rows = _tiny_rows()
        snap = Snapshot(rows)
        self.addCleanup(snap.db.close)
        lite = sl.LiteStats(snap.questions, snap.answers)
        for q in queries(rows, 20, 77):
            lf = lite.features(q)
            self.assertEqual(
                sl.lite_ratio_from_features(lf),
                sl.strong_ratio_from_features(lf, (1.0, 1.0, 0.0, 1.0)),
            )

    def test_measure_and_accounting_tiny(self):
        rows = _tiny_rows()
        orig_tr, lite_ex, saved_tr, tr_t, _ = sl.collect_train([('s0', rows), ('s1', rows)], 8, 901)
        self.assertEqual(len(saved_tr), 16)
        params = sl.fit_all(orig_tr, lite_ex)
        recs, meta = sl.measure_site(rows, 10, 999, params, repeats=2)
        pol, ch, dg = sl.aggregate_site(recs)
        deploy = sl.deployment_costs({'h': meta}, tr_t, params, pol)
        self.assertEqual(
            deploy['lite_rule']['full_deploy_ns'],
            deploy['lite_rule']['all_fixed_ns'] + deploy['lite_rule']['loop_ns'],
        )
        self.assertEqual(deploy['native']['offline_fixed_ns'], 0.0)
        self.assertEqual(deploy['native']['stats_setup_ns'], 0.0)
        self.assertEqual(deploy['native']['infer_ns'], 0.0)
        sens = sl.sensitivity_tables(deploy, 10)
        self.assertIn('10', sens['horizon'])
        self.assertIn('100', sens['repeat_cache'])
        self.assertIn('lite_rule', sens['breakeven'])
        for k in sl.SELECTORS:
            self.assertEqual(sum(ch[k].values()), 10.0)
        self.assertGreaterEqual(dg['pa_agreements'], 0)

    def test_pilot_lite_and_audit_roundtrip_tiny(self):
        rows = _tiny_rows()
        tiny_train = ['t0', 't1']
        tiny_pilot = ['p0']
        sources = {k: {'numeric_sha': 'unused'} for k in tiny_train + tiny_pilot}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                mock.patch.object(sl, 'OUT', out),
                mock.patch.object(sl, 'TRAIN', tiny_train),
                mock.patch.object(sl, 'PILOT', tiny_pilot),
                mock.patch.object(sl, 'TRAIN_N', 8),
                mock.patch.object(sl, 'PILOT_N', 10),
                mock.patch.object(sl, 'read', side_effect=lambda name, src: rows),
            ):
                sl.pilot_lite(sources)
                audit = sl.audit_lite(out)
            self.assertTrue(audit['verified'])
            self.assertTrue((out / 'summary.json').exists())
            self.assertTrue((out / 'audit.json').exists())
            self.assertTrue((out / 'p0.json').exists())
            # Ensure TEST site injection is rejected.
            bad_sources = dict(sources, leaked={})
            with (
                mock.patch.object(sl, 'TRAIN', tiny_train),
                mock.patch.object(sl, 'PILOT', tiny_pilot),
            ):
                with self.assertRaises(AssertionError):
                    sl.pilot_lite(bad_sources)


if __name__ == '__main__':
    unittest.main()
