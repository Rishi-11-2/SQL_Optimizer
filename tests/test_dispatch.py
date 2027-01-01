import unittest
from sql_rewrite.cost_data import from_fields
from sql_rewrite.dispatch import ARMS,Dispatcher,parameters
from sql_rewrite.dispatch_eval import measure,digest,FROZEN
from sql_rewrite.dispatch_package import read,RESULT,OPEN
from sql_rewrite.layout_work import workloads


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.db,self.tables=from_fields("fixture", {f"x{i}":[float(j%(8+i)) if (j+i)%7 else None
                                                for j in range(60)] for i in range(6)})
        self.addCleanup(self.db.close)
        self.db.execute("PRAGMA query_only=OFF")
        self.p=dict(base=read(OPEN/"early/weights.json"),cover=read(OPEN/"cover/weights.json"),
                    weights=read(RESULT/"fit/weights.json"))

    def test_freeze(self):
        self.assertEqual(digest([self.p[k] for k in ("weights","base","cover")]),FROZEN)
        self.assertNotIn("tree",parameters(self.p,"rule")["base"]["topk"])
        self.assertEqual(read(RESULT/"refit/weights.json"),self.p["weights"])

    def test_audit(self):
        result=read(RESULT/"summary.json")
        self.assertEqual(result["weights"],FROZEN)
        self.assertEqual(result["a"]["digest"],result["b"]["digest"])
        for tag in "ab":
            data=result[tag]
            self.assertEqual(len(data["databases"]),15)
            self.assertEqual(data["counts"]["ordered"],50000)
            for arm in ARMS:
                self.assertEqual(data["totals"][arm]["queries"],100000)
            r,m=(data["totals"][arm]["total"] for arm in ("rule","model"))
            self.assertAlmostEqual(100*(1-m/r),data["comparisons"]["rule_to_model"]["saved_pct"])
            if m<r:
                self.assertAlmostEqual(data["offline"]["break_even_queries"]*(r-m)/100000,
                                       result["charges"]["model"]+result["charges"]["label_s"])

    def test_routes(self):
        for arm in ARMS:
            d=Dispatcher(self.db,self.tables,parameters(self.p,arm),arm)
            if arm in ("skip","full"):
                self.assertEqual(d.fast(200),arm=="skip")
            if arm in ("model","gate"):
                d.gate=0
                self.assertTrue(d.fast(2))
                d.gate=1
                self.assertFalse(d.fast(2))
                d.gate=0
                with self.assertRaises(ValueError):
                    d.trial(self.db,["DROP TABLE anything"])

    def test_paired_results(self):
        groups=workloads(self.db,self.tables,"fixture",40,120)
        log=measure(self.db,self.tables,self.p,groups,42)
        for b in log["batches"]:
            self.assertEqual(b["choices"]["model"][:4],b["choices"]["gate"][:4])
            for arm in ARMS:
                self.assertEqual(len(b["timings"][arm]),4)
                self.assertTrue(all(t[0]>=sum(t[1:]) for t in b["timings"][arm]))
