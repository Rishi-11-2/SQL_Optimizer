"""Lightweight physical-design contract and frozen policy checks."""
import unittest
from sql_rewrite.cost_data import from_fields
from sql_rewrite.layout import Advisor,Design,MENU
from sql_rewrite.layout_work import workloads,check,fetch,execute
from sql_rewrite.layout_eval import FROZEN,digest,measure
from sql_rewrite.layout_report import OPEN,ROOT,read


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.db,tables=from_fields("fixture", {f"x{i}":[float(j%(8+i)) if (j+i)%7 else None
                                               for j in range(60)] for i in range(6)})
        self.addCleanup(self.db.close)
        self.db.execute("PRAGMA query_only=OFF")
        self.tables=tables
        self.payload=dict(base=read(OPEN/"early/weights.json"),cover=read(OPEN/"cover/weights.json"),
                          weights=read(ROOT/"f0/weights.json"))
        self.advisor=Advisor(self.db,tables,self.payload)
        self.groups=workloads(self.db,tables,"fixture",40,80)

    def test_every_layout(self):
        for group in self.groups:
            b=self.advisor.summarize(group)
            self.assertEqual(len(MENU),len(b.choices))
            ref=[fetch(self.db,q) for q in group]
            for design in b.choices:
                got,timing=execute(self.db,self.advisor,b,design)
                check(ref,got)
                self.assertTrue(all(v>=0 for v in timing))
            for arm in ["rule","model"]:
                d=self.advisor.recommend(group,self.payload["weights"],arm)
                self.assertIn(d,b.choices)

    def test_failure_drops_temporary_indexes(self):
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with self.advisor.apply(self.db,Design(True,("x1",))):
                self.assertTrue(self.db.execute("SELECT 1 FROM temp.sqlite_schema WHERE type='index'").fetchone())
                raise RuntimeError("interrupted")
        self.assertFalse(self.db.execute("SELECT 1 FROM temp.sqlite_schema").fetchone())
        with self.assertRaises(ValueError):
            self.advisor.summarize(["DROP TABLE fixture_base"])

    def test_paired_timing(self):
        self.assertEqual(digest(self.payload["weights"]),FROZEN)
        data=measure(self.db,self.tables,self.payload,self.groups,73)
        for row in data["batches"]:
            for arm in ["rule","model"]:
                self.assertEqual(len(row["timings"][arm]),4)
                self.assertTrue(all(t[0]>=sum(t[1:]) for t in row["timings"][arm]))

    def test_summary_contract(self):
        d=read(ROOT/"summary.json")
        self.assertEqual(d["a"]["digest"],d["b"]["digest"])
        for key in ["a","b"]:
            for arm in ["rule","model"]:
                s=d[key]["totals"][arm]
                self.assertEqual(s["queries"],100000)
                self.assertGreater(s["including_collection"],s["including_fit"])
                self.assertGreater(s["including_fit"],s["total"])
                self.assertGreater(s["total"],s["execute"]+s["build"])
