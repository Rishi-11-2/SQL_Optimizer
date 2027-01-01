"""Run with Python -B and sqlglot 26.33.0. No dataset or trained weights needed."""
import importlib.util
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.aggregate_model import AggregateModel
from sql_rewrite.evaluator import difference, execute


@unittest.skipUnless(importlib.util.find_spec("sqlglot"),"requires sqlglot")
class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE owners(id INTEGER, Label TEXT, code INTEGER);
            CREATE TABLE orders(owner_id INTEGER, amount INTEGER, note TEXT);
            INSERT INTO owners VALUES (1,'a',3),(1,'a',4),(2,'a',3),(3,NULL,2),(4,'b',4);
            INSERT INTO orders VALUES (1,3,'x'),(2,12,'y'),(2,NULL,'y'),(2,-4,'x'),
                (NULL,5,'x'), (8,-2,'z'), (3,NULL,'y');
        """)
        self.policy = AggregateModel(self.db,{"threshold":0,"trees":[],"bias":1})
        self.source = " FROM owners a JOIN orders b ON a.id=b.owner_id "

    def check(self,project,where="",group="a.label"):
        q = "SELECT "+project+self.source+where+" GROUP BY "+group
        p = self.policy.propose(q)
        self.assertIsNotNone(p)
        self.assertIsNone(difference(execute(self.db,q),execute(self.db,p.sql),False))
        return q

    def test_weighted_mean_nulls_duplicates_and_case(self):
        self.check("a.label, avg(b.amount), SUM(b.amount), count(*), count(b.amount)")
        self.check('a.label AS "segment", max(b.amount), min(b.amount)',"WHERE a.code>2")
        self.check("a.code, a.label, COUNT(*)","WHERE b.amount > -1","a.code,a.label")
        self.db.execute("DELETE FROM orders")
        self.check("COUNT(*),a.label")

    def test_keep_and_refresh(self):
        sql = self.check("a.label, sum(amount)")
        self.assertEqual(sql,self.policy.suggest(sql))
        self.db.executemany("INSERT INTO orders(owner_id,amount) VALUES (?,?)",[(1,1)]*4100)
        self.policy.refresh()
        self.assertNotEqual(sql,self.policy.suggest(sql))
        self.assertIsNone(difference(execute(self.db,sql),execute(self.db,self.policy.suggest(sql)),False))

    def test_unsupported_forms(self):
        q = "SELECT a.label, COUNT(*)"+self.source+"GROUP BY a.label"
        for variant in (q+" ORDER BY a.label", q+" LIMIT 1", q+"; SELECT 1",
                        q.replace("JOIN","LEFT JOIN"),q.replace("COUNT(*)","COUNT(DISTINCT b.amount)"),
                        q.replace("COUNT(*)","SUM(b.note)"), q.replace("COUNT(*)","MAX(a.code)"),
                        q.replace("a.id=b.owner_id","a.id>b.owner_id"),
                        q.replace("GROUP BY","WHERE a.code > b.amount GROUP BY")):
            with self.subTest(sql=variant):
                self.assertIsNone(self.policy.propose(variant))

    def test_fast_parser_matches_sqlglot(self):
        for expression in ("COUNT(*) AS n", "avg(b.amount)", "MAX(b.amount),MIN(b.amount)",
                           "sum(b.amount),COUNT(b.amount)"):
            for condition in ("", "WHERE b.amount >= -4", "WHERE a.Label='a'"):
                sql = f"SELECT a.Label,{expression} {self.source} {condition} GROUP BY a.Label"
                fast = self.policy.propose(sql)
                with patch("sql_rewrite.aggregate_model.quick_parse",return_value=None):
                    full = self.policy.propose(sql)
                self.assertIsNotNone(fast)
                self.assertIsNotNone(full)
                self.assertEqual(fast.features,full.features)
                self.assertIsNone(difference(execute(self.db,sql),execute(self.db,fast.sql),False))
