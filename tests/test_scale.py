"""Light checks of the large benchmark's sampling and timing accounting."""
from collections import Counter
from contextlib import closing
import io
import json
from random import Random
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.scale_eval import shape,stage
from sql_rewrite.scale_report import Stats,timing,TRANSFER,read
from sql_rewrite.scale_stress import layout,statements
from sql_rewrite.transfer import Transfer
from sql_rewrite.transfer_data import signature
from sql_rewrite.transfer_eval import ARMS,benchmark
from sql_rewrite.transfer_report import aggregate


class ScaleTest(unittest.TestCase):
    def setUp(self):
        self.weights = read(TRANSFER/"fit/model.json")

    def test_grouping(self):
        a = "SELECT p.id FROM products p WHERE p.amount>=143"
        b = "select x.val from clients x where x.cost>=93"
        self.assertEqual(shape(a),shape(b))
        self.assertNotEqual(signature(a),signature(b))
        self.assertNotEqual(shape(a),shape(b+" GROUP BY x.val"))

    def test_stage(self):
        f = io.StringIO()
        c = Counter()
        queries = ["SELECT 1","SELECT * FROM missing"]
        with patch("sql_rewrite.scale_eval.populate",return_value=sqlite3.connect(":memory:")):
            stage(0,"test",{"schema_id":"schema_000045"},
                  [(str(i),q,signature(q),"easy") for i,q in enumerate(queries)],self.weights,f,c)
        self.assertEqual(c["total"],2)
        self.assertEqual(c["scored"],1)
        self.assertEqual(c["different"],0)
        self.assertEqual(sum("error" in json.loads(r) for r in f.getvalue().splitlines()),1)

    def test_costs(self):
        acc = Stats()
        batch = []
        for i in [0,1,2]:
            with closing(sqlite3.connect(":memory:")) as db:
                rng = Random(1+i)
                dims = layout(db,i,rng)["dims"]
                sql = next(statements(i,dims,rng))
                row = benchmark({k:Transfer(db,self.weights) for k in ARMS},0,sql,rng)
                row.update(db=str(i),join=True,shape=shape(sql))
                acc.add(row,timing(row))
                batch.append(row)
        a,b = acc.final(),aggregate(batch)
        for k in ARMS:
            for m in ("ms","first_ms","planning_ms","changed","wins"):
                self.assertAlmostEqual(a[k][m],b[k][m])
            self.assertAlmostEqual(a[k]["median_us"],b[k]["decision_us"])
            self.assertAlmostEqual(a[k]["tie_adjusted_ms"],b[k]["shared_ms"])
        batch[0]["total_ms"]["rule"].pop()
        with self.assertRaises(AssertionError):
            timing(batch[0])
