"""Tiny in-memory tests, independent of Kaggle and scikit-learn."""
from random import Random
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.transfer import Transfer,guarded
from sql_rewrite.transfer_eval import benchmark,summary
from sql_rewrite.transfer_data import NEW,signature
from sql_rewrite.transfer_train import TRAIN


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE product(id INTEGER PRIMARY KEY, category INTEGER);
            CREATE TABLE sales(product_id INTEGER, amount INTEGER);
            INSERT INTO product VALUES(1,0),(2,0),(3,1),(4,NULL),(5,0),(6,0),(7,0),(8,0);
            INSERT INTO sales VALUES(3,2),(3,2),(1,5),(2,3),(NULL,1),(7,10);
        """)
        self.q = ("SELECT s.amount FROM sales s JOIN product p ON s.product_id=p.id "
                  "WHERE p.category=1 AND s.amount>1")
        self.w = dict(rule=[0,.01,.01,5],threshold=0.,trees=[{"leaf":1.}])
        self.p = {k:Transfer(db,self.w) for k in ("rule","model")}

    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&set(NEW))
        self.assertEqual(signature("SELECT  a FROM b"),signature("select a from b"))

    def test_probe_and_validation(self):
        opts = self.p["model"].alternatives(self.q)
        self.assertEqual(len(opts),1)
        self.assertEqual(len(opts[0].features),36)
        self.assertAlmostEqual(opts[0].features[14],5/6)
        self.assertEqual(self.db.execute(opts[0].query).fetchall(),[(2,),(2,)])
        r = benchmark(self.p,1,self.q,Random(5))
        self.assertEqual(r["changed"],["model"])
        self.assertTrue(r["different"])
        self.assertEqual([len(times) for times in r["total_ms"].values()],[10,10])
        self.assertEqual(summary([r])["model"]["changed"],1)

    def test_fallback(self):
        with patch.object(self.p["model"],"choose",return_value=("SELECT 1 AS amount","filter")):
            r = benchmark(self.p,1,self.q,Random(5))
            self.assertEqual(self.p["model"].verified(self.q),(self.q,"rejected_row_multiset"))
        self.assertEqual(r["rejected"],{"model":"row_multiset"})
        self.assertFalse(r["different"])
        self.assertEqual(len(r["total_ms"]["model"]),4)
        self.assertEqual(r["plans"]["rule"],r["plans"]["model"])

    def test_suggest_uses_extended_features(self):
        self.w["trees"] = [{"key":14,"cut":.3,"left":{"leaf":-1},"right":{"leaf":1}}]
        policy = self.p["model"]
        q,kind = policy.verified(self.q)
        self.assertEqual(kind,"filter")
        self.assertEqual(policy.suggest(self.q),q)

    def test_unsupported(self):
        q = "SELECT count(*) FROM sales"
        r = benchmark(self.p,2,q,Random(4))
        self.assertFalse(r["different"])
        self.assertEqual(r["actions"],dict(rule="keep",model="keep"))
        self.assertIn("error",benchmark(self.p,3,"SELECT * FROM missing",Random(23)))
        self.assertFalse(guarded(self.q,["SCAN s"],["SEARCH p","SCAN s"],"filter"))
