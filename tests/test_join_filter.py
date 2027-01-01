"""Tiny SQLite checks. No package installation or data download."""
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.join_filter import JoinFilter,Option,parse_block,grouped_projection_safe,TOKEN
from sql_rewrite.evaluator import execute,difference,has_outer_order


class JoinFilterTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE parent(id INTEGER PRIMARY KEY, state TEXT);
            CREATE TABLE child(parent INTEGER, amount INTEGER);
            INSERT INTO parent VALUES(1,'O''Neil'),(2,NULL),(3,'Texas'),(4,'Texas');
            INSERT INTO child VALUES(1,1),(2,2),(1,1),(3,NULL),(4,4),(77,22),(NULL,8);
        """)
        self.model = JoinFilter(self.db)
        self.sql = "SELECT c.amount,p.state FROM child c JOIN parent AS p ON p.id=c.parent WHERE "

    def test_predicate_and_duplicates(self):
        for condition in ("p.state = 'O''Neil'", "p.state IS NULL", "p.state LIKE 'Tex%'",
                          "c.amount>=0 AND p.state='Texas' ORDER BY c.amount LIMIT 2;",
                          "p.id>1 AND p.id<4 GROUP BY c.amount,p.state"):
            q = self.sql+condition
            opts = self.model.options(q)
            self.assertTrue(opts,q)
            for opt in opts:
                self.assertIsNone(difference(execute(self.db,q),execute(self.db,opt.query),
                                             has_outer_order(q)))

    def test_skip(self):
        q = self.sql+"p.id=1"
        for other in (q+" OR c.amount=4",q+" LIMIT 1",q+";DELETE FROM child",
                      q.replace("JOIN","LEFT JOIN"),q+" UNION "+q,
                      q+" AND EXISTS (SELECT 1)",q+" /* flag */",q+" AND random()=1",
                      q.replace("p.id=1","p.id BETWEEN 1 AND 3")):
            self.assertIsNone(parse_block(other),other)

    def test_special_names_and_literals(self):
        q = self.sql.replace("child c","[child] AS c")+"p.state='OR AND ORDER BY'"
        opt, = self.model.options(q)
        self.assertEqual(execute(self.db,q),execute(self.db,opt.query))

    def test_unstable_group(self):
        unsafe = self.sql+"p.id>=1 GROUP BY p.state ORDER BY COUNT(*) DESC LIMIT 1"
        safe = unsafe.replace("c.amount,p.state","SUM(c.amount)/12 AS n,p.state")
        self.assertFalse(grouped_projection_safe(TOKEN.findall(unsafe)))
        self.assertTrue(grouped_projection_safe(TOKEN.findall(safe)))
        policy = JoinFilter(self.db,{"threshold":0,"trees":[{"leaf":1.}]})
        self.assertEqual(policy.select(unsafe)[1],"group_guard")
        self.assertEqual(policy.suggest(unsafe),unsafe)

    def test_new_inner_scan(self):
        policy = JoinFilter(self.db,{"threshold":0,"trees":[{"leaf":1.}]})
        q = self.sql+"p.id>=1"
        candidate = Option("filter","alternative",[])
        before = ("SCAN c","SEARCH p USING INTEGER PRIMARY KEY (rowid=?)")
        after = ("SEARCH p USING INTEGER PRIMARY KEY (rowid=?)","SCAN c")
        with patch.object(policy,"options",return_value=[candidate]), \
             patch("sql_rewrite.join_filter.plan",side_effect=[before,after]):
            self.assertEqual(policy.select(q),(q,"scan_guard",1))

    def test_snapshot_refresh(self):
        self.assertEqual(self.model.profile("parent")[0],4)
        self.db.execute("INSERT INTO parent VALUES (42,'Utah')")
        self.model.refresh()
        self.assertEqual(self.model.profile("parent")[0],42)
