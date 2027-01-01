"""Tiny local unit tests for sql_rewrite.rollup_pilot and rollup_package."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sql_rewrite.fetch_pilot import TruthIndex
from sql_rewrite.rollup_package import package
from sql_rewrite.rollup_pilot import (
    ARMS,
    CREATE_COVER_SQL,
    CREATE_GRP_SQL,
    CREATE_PFX_SQL,
    CREATE_POSTS_SQL,
    INSERT_GRP_SQL,
    INSERT_PFX_SQL,
    INT64_MAX,
    INT64_MIN,
    _open_readonly,
    _verify_query_plans,
    measure_site,
    sql,
    validate_query,
    validate_rows,
)


def _load_db(db_path, rows):
    con = sqlite3.connect(str(db_path))
    con.execute(CREATE_POSTS_SQL)
    con.executemany(
        'INSERT INTO posts VALUES(?,?,?,?,?)',
        [(i, k, s, p, 'x' * 32) for i, p, s, k in rows],
    )
    con.execute(CREATE_COVER_SQL)
    con.execute(CREATE_GRP_SQL)
    con.execute(INSERT_GRP_SQL)
    con.execute(CREATE_PFX_SQL)
    con.execute(INSERT_PFX_SQL)
    con.commit()
    con.close()


class TestRollupExactness(unittest.TestCase):
    def _check_all_arms(self, rows, queries):
        validate_rows(rows)
        truth = TruthIndex(rows)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 't.sqlite'
            _load_db(db_path, rows)
            con = _open_readonly(db_path, cache_kib=64)
            try:
                for arm in ('covering', 'grouped', 'prefix'):
                    _verify_query_plans(con, arm)
                for q in queries:
                    validate_query(q)
                    expected = truth.exact(q)
                    for arm in ('covering', 'grouped', 'prefix'):
                        stmt, args = sql(arm, q)
                        got = con.execute(stmt, args).fetchone()
                        self.assertEqual(got, expected, msg=f'arm={arm} q={q}')
                        self.assertIs(type(got[0]), int)
                        self.assertIs(type(got[1]), int)
            finally:
                con.close()

    def test_empty_table(self):
        queries = [
            ('ge', 0, None, 1),
            ('ge', INT64_MIN, None, 1),
            ('between', -10, 10, 1),
            ('between', 10, -10, 1),
            ('between', INT64_MIN, INT64_MAX, 2),
        ]
        self._check_all_arms([], queries)

    def test_duplicates_negatives_and_bounds(self):
        rows = [
            (1, None, -10, 1),
            (2, 1, -10, 1),
            (3, 1, -10, 1),
            (4, None, 0, 1),
            (5, 4, 0, 1),
            (6, None, 5, 1),
            (7, 6, 5, 1),
            (8, None, 100, 1),
            (9, None, -5, 2),
            (10, 9, -5, 2),
            (11, None, 7, 2),
            (12, None, -1, 3),
        ]
        queries = [
            # Below / above / exact single point / missing gap / missing kind
            ('ge', -100, None, 1),
            ('ge', -10, None, 1),
            ('ge', -9, None, 1),
            ('ge', 0, None, 1),
            ('ge', 5, None, 1),
            ('ge', 6, None, 1),
            ('ge', 100, None, 1),
            ('ge', 101, None, 1),
            ('ge', INT64_MIN, None, 1),
            ('ge', INT64_MAX, None, 1),
            ('ge', -100, None, 99),
            ('between', -20, -11, 1),
            ('between', -10, -10, 1),
            ('between', -10, 0, 1),
            ('between', -9, 4, 1),
            ('between', 1, 4, 1),
            ('between', 5, 5, 1),
            ('between', 100, 100, 1),
            ('between', 101, 200, 1),
            # Reversed bounds (must return (0, 0), never negative)
            ('between', 5, -10, 1),
            ('between', 10, 0, 2),
            ('between', INT64_MAX, INT64_MIN, 1),
            # Full int64 query range
            ('between', INT64_MIN, INT64_MAX, 1),
            ('between', INT64_MIN, INT64_MAX, 2),
            ('between', INT64_MIN, INT64_MAX, 3),
            ('between', INT64_MIN, INT64_MAX, 4),
            # Negative-only kind
            ('ge', -10, None, 2),
            ('between', -5, -5, 2),
            ('between', -4, 6, 2),
        ]
        self._check_all_arms(rows, queries)

    def test_large_exact_non_overflow_boundary(self):
        big = INT64_MAX // 3
        rows = [
            (1, None, big, 1),
            (2, None, big, 1),
            (3, None, -big, 1),
        ]
        # sum(|score|) == 3 * (INT64_MAX // 3) <= INT64_MAX
        queries = [
            ('ge', -big, None, 1),
            ('between', big, big, 1),
            ('between', -big, -big, 1),
            ('between', -big, big, 1),
        ]
        self._check_all_arms(rows, queries)


class TestOverflowAndValidation(unittest.TestCase):
    def test_rejects_sum_overflow(self):
        half = (INT64_MAX // 2) + 1
        with self.assertRaises(OverflowError):
            validate_rows([(1, None, half, 1), (2, None, half, 1)])
        # Canceling signs still overflow sum(|score|) and prefix safety check.
        with self.assertRaises(OverflowError):
            validate_rows([(1, None, half, 1), (2, None, -half, 1)])
        # Cross-kind global sum(|score|) check.
        with self.assertRaises(OverflowError):
            validate_rows([(1, None, half, 1), (2, None, half, 2)])

    def test_rejects_int64_min_score_and_out_of_range_fields(self):
        with self.assertRaises(OverflowError):
            validate_rows([(1, None, INT64_MIN, 1)])
        with self.assertRaises(OverflowError):
            validate_rows([(INT64_MAX + 1, None, 0, 1)])
        with self.assertRaises(OverflowError):
            validate_query(('between', 0, INT64_MAX + 1, 1))
        with self.assertRaises(OverflowError):
            validate_query(('ge', INT64_MIN - 1, None, 1))

    def test_rejects_bool_and_float(self):
        with self.assertRaises(TypeError):
            validate_rows([(1, None, True, 1)])
        with self.assertRaises(TypeError):
            validate_rows([(1, None, 1.5, 1)])
        with self.assertRaises(OverflowError):
            validate_query(('ge', True, None, 1))


class TestPairedSnapshotsAndTrigger(unittest.TestCase):
    def _tiny_rows(self):
        return [(i + 1, None, (i % 9) - 3, 1 + (i % 2)) for i in range(36)]

    def test_paired_order_and_trigger_paths(self):
        rows = self._tiny_rows()
        # trigger_build_mult=0.0 forces trigger on query 0; huge value prevents triggering.
        for mult, expect_triggered in ((0.0, True), (1e9, False)):
            summary, per_q = measure_site(
                rows=rows,
                per_regime=3,
                query_seed=930999,
                order_seed=940999,
                pad_bytes=32,
                cache_kib=64,
                trigger_build_mult=mult,
            )
            orders = summary['meta']['orders']
            self.assertEqual(set(orders[0]), set(ARMS))
            self.assertEqual(orders[1], list(reversed(orders[0])))
            self.assertEqual(len(per_q), 12)
            for p_idx in (0, 1):
                trg = summary['passes'][p_idx]['arms']['trigger']['trigger']
                self.assertEqual(trg['triggered'], expect_triggered)
                if expect_triggered:
                    self.assertEqual(trg['trigger_at_idx'], 0)
                    self.assertGreater(
                        summary['passes'][p_idx]['arms']['trigger']['trigger_build_ns'], 0
                    )
                    self.assertEqual(
                        summary['passes'][p_idx]['arms']['trigger']['serving_counts'],
                        {'covering': 1, 'prefix': 11},
                    )
                else:
                    self.assertIsNone(trg['trigger_at_idx'])
                    self.assertEqual(
                        summary['passes'][p_idx]['arms']['trigger']['trigger_build_ns'], 0
                    )
                    self.assertEqual(
                        summary['passes'][p_idx]['arms']['trigger']['serving_counts'],
                        {'covering': 12},
                    )


class TestPackagePilotOnly(unittest.TestCase):
    def test_package_embeds_only_pilot_sources(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / 'sources.json'
            fake = {
                'ham': {'numeric_sha': 'a' * 64},
                'cogsci': {'numeric_sha': 'b' * 64},
                '3dprinting': {'numeric_sha': 'train_secret_marker'},
                'boardgames': {'numeric_sha': 'test_secret_marker'},
            }
            src_path.write_text(json.dumps(fake))
            out_dir = Path(tmpdir) / 'pkg'
            package(dest=out_dir, sources_path=src_path)
            meta = json.loads((out_dir / 'kernel-metadata.json').read_text())
            self.assertEqual(meta['id'], 'rishichowdhury11/sql-rollup-pilot')
            self.assertTrue(meta['is_private'])
            self.assertFalse(meta['enable_gpu'])
            self.assertFalse(meta['enable_internet'])
            self.assertEqual(meta['kernel_sources'], ['rishichowdhury11/sql-arrival-data'])
            main_py = (out_dir / 'main.py').read_text()
            self.assertIn('ham', main_py)
            self.assertIn('cogsci', main_py)
            self.assertNotIn('train_secret_marker', main_py)
            self.assertNotIn('test_secret_marker', main_py)


if __name__ == '__main__':
    unittest.main()
