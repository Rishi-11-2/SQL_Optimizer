"""Standard-library correctness checks for the CPU-only access path selector."""
import sqlite3
import unittest

from sql_rewrite.access_model import AccessModel, parse_read
from sql_rewrite.aggregate_model import AggregateModel
from sql_rewrite.evaluator import difference, execute
from sql_rewrite.snapshot_access import ColumnSample, SnapshotAccess


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE e(x INTEGER, y TEXT, z INTEGER);
            CREATE INDEX x_lookup ON e(x);
            CREATE INDEX y_lookup ON e(y);
        """)
        self.db.executemany("INSERT INTO e VALUES (?,?,?)",
                            ((i%19 if i%29 else None, "isn't" if i%5 else "A", i%37)
                             for i in range(2600)))
        self.weights = {"threshold":0,"bias":1,"trees":[]}
        self.model = SnapshotAccess(self.db,self.weights)

    def test_bitsets(self):
        col = ColumnSample([3,1,1,None,2])
        for op,expected in (("=",16),(">",1),(">=",17),("<",6),("<=",22)):
            self.assertEqual(col.matches(op,2),expected)

    def test_equivalent_features_and_rows(self):
        original = AccessModel(self.db,self.weights)
        for predicate in ("x>=5 AND x<=15","x<14 AND y='isn''t'","y='A'","x > -1 AND z>=5",
                          "x >= '2'", "x=2", "x <= 10.5"):
            q = f"SELECT sum(z),count(z) FROM e WHERE {predicate}"
            before,after = original.options(q),self.model.options(q)
            self.assertEqual(before,after)
            self.assertGreaterEqual(len(after),2)
            for opt in after:
                self.assertIsNone(difference(execute(self.db,q),execute(self.db,opt.query),False))

    def test_refresh_invalidates_sample_and_choice(self):
        q = "SELECT count(z) FROM e WHERE x>1"
        self.assertNotEqual(q,self.model.suggest(q))
        self.db.execute("UPDATE e SET x=0")
        self.model.refresh()
        self.assertEqual(q,self.model.suggest(q))

    def test_unsupported(self):
        for q in ("SELECT sum(z) FROM e WHERE x=1 OR x=2",
                  "SELECT x,sum(z) FROM e WHERE x>1",
                  "SELECT z FROM e WHERE x>1 ORDER BY z LIMIT 1",
                  "SELECT count(*) FROM e WHERE x=1; DELETE FROM e",
                  "SELECT random() FROM e WHERE x>4"):
            self.assertIsNone(parse_read(q))
            self.assertEqual(self.model.suggest(q),q)

    def test_guard_indexed_join(self):
        self.db.executescript("""
            CREATE TABLE tags(k INTEGER PRIMARY KEY, tag TEXT);
            INSERT INTO tags VALUES (1,'q'),(2,'r');
            INSERT INTO e SELECT * FROM e;
        """)
        self.db.execute("PRAGMA automatic_index=OFF")
        m = AggregateModel(self.db,self.weights)
        q = ("SELECT t.tag,COUNT(*) FROM tags t CROSS JOIN e ON t.k=e.x "
             "WHERE t.tag='q' GROUP BY t.tag")
        self.assertTrue(m.skip_indexed_join(q))
        self.assertEqual(m.suggest(q),q)

    def test_sparse_table(self):
        self.db.execute("UPDATE e SET rowid=-rowid*1000")
        self.model.refresh()
        q = "SELECT sum(z) FROM e WHERE x>=0"
        self.assertEqual(self.model.suggest(q),q)
