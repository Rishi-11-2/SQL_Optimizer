from sql_rewrite.rank_index import PrefixIndex, _OPS
import random
import sqlite3
import unittest


def _sqlite_oracle(con, x, opx, vx, y, opy, vy, z, desc, k):
    d = "DESC" if desc else "ASC"
    q = f"SELECT a.rid FROM a JOIN b ON a.rid = b.rid WHERE a.{x} {opx} ? AND b.{y} {opy} ? ORDER BY a.{z} {d}, a.rid {d} LIMIT ?"
    return [r[0] for r in con.execute(q, (vx, vy, k))]


class TestPrefixIndex(unittest.TestCase):
    def _build_db(self, cols):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE a (rid INT PRIMARY KEY, c0 REAL, c1 REAL, c2 REAL)")
        con.execute("CREATE TABLE b (rid INT PRIMARY KEY, c0 REAL, c1 REAL, c2 REAL)")
        rows = [(i + 1, cols["c0"][i], cols["c1"][i], cols["c2"][i]) for i in range(len(cols["c0"]))]
        con.executemany("INSERT INTO a VALUES (?,?,?,?)", rows)
        con.executemany("INSERT INTO b VALUES (?,?,?,?)", rows)
        return con

    def test_randomized_and_boundaries(self):
        rng = random.Random(42)
        pool = [None, -2.5, -0.0, 0.0, 1.0, 1.0, 2.5]
        probes = pool + [-10.0, 0.5, 1.5, 10.0]
        for stride in (1, 2, 4, 8, 64):
            for n in sorted({m for m in (0, 1, stride - 1, stride, stride + 1, 2 * stride - 1, 2 * stride, 2 * stride + 1) if m >= 0}):
                cols = {c: [rng.choice(pool) for _ in range(n)] for c in ("c0", "c1", "c2")}
                idx = PrefixIndex(cols, "c2", stride=stride)
                con = self._build_db(cols)
                for _ in range(20):
                    x, y = rng.choice(("c0", "c1", "c2")), rng.choice(("c0", "c1", "c2"))
                    opx, opy = rng.choice(_OPS), rng.choice(_OPS)
                    vx, vy = rng.choice(probes), rng.choice(probes)
                    desc = rng.choice((False, True))
                    k = rng.choice((0, 1, 3, max(1, n // 2), n + 2))
                    self.assertEqual(idx.ids(x, opx, vx, y, opy, vy, desc, k), _sqlite_oracle(con, x, opx, vx, y, opy, vy, "c2", desc, k))
                con.close()

    def test_nulls_ties_edges_and_errors(self):
        cols = {"c0": [None] * 5, "c1": [1] * 5, "c2": [None, 2.0, 2.0, None, -1.0]}
        idx, con = PrefixIndex(cols, "c2", stride=2), self._build_db(cols)
        for desc in (False, True):
            for args in (("c0", "=", 1, "c1", "=", 1, 5), ("c1", "=", 1, "c1", "=", 1, 5), ("c2", "<=", 2.0, "c1", ">=", 1, 10), ("c2", ">=", -1.0, "c1", "=", 1, 10), ("c2", "=", 2.0, "c1", "=", 1, 2)):
                self.assertEqual(idx.ids(*args[:6], desc, args[6]), _sqlite_oracle(con, *args[:6], "c2", desc, args[6]))
        con.close()
        cols2 = {"c0": [float(i) for i in range(9)], "c1": [float(i // 3) for i in range(9)], "c2": [float(8 - i) for i in range(9)]}
        idx2, con2 = PrefixIndex(cols2, "c2", stride=2), self._build_db(cols2)
        for v in (-1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 9.0):
            for op in _OPS:
                for desc in (False, True):
                    self.assertEqual(idx2.ids("c1", op, v, "c0", ">=", 0.0, desc, 9), _sqlite_oracle(con2, "c1", op, v, "c0", ">=", 0.0, "c2", desc, 9))
        con2.close()
        with self.assertRaises(ValueError):
            PrefixIndex(cols, "c2", stride=0)
        with self.assertRaises(ValueError):
            idx.ids("c0", "<", 1, "c1", "=", 1, False, 1)


if __name__ == "__main__":
    unittest.main()

