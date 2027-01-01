"""Tiny fixture tests only. No dataset downloads."""
import random,unittest
from sql_rewrite.blind_eval import orders,panel,SEEDS,measure,workloads
from sql_rewrite.blind_report import expected_order,read,BLIND
from sql_rewrite.blind_changes import changed
from sql_rewrite.dispatch_package import OPEN,RESULT
from sql_rewrite.cost_data import from_fields


class BlindTests(unittest.TestCase):
    def test_crossover(self):
        rng=random.Random(35)
        for _ in range(16):
            a=orders(rng)
            self.assertTrue(expected_order(a))
            self.assertFalse(expected_order(a[:3]+a[:1]))

    def test_no_overlap(self):
        c=read(BLIND/"catalog.json")
        x,y=[set(panel(c,seed)) for seed in SEEDS]
        self.assertEqual(len(x|y),30)
        self.assertFalse(x&y or (x|y)&set(read(OPEN/"catalog/catalog.json")))

    def test_matched_routes(self):
        db,tables=from_fields("fixture",{f"x{i}":[float(j%(i+15)) for j in range(90)] for i in range(6)})
        self.addCleanup(db.close)
        db.execute("PRAGMA query_only=OFF")
        p=dict(base=read(OPEN/"early/weights.json"),cover=read(OPEN/"cover/weights.json"),
               weights=read(RESULT/"fit/weights.json"))
        groups=workloads(db,tables,"fixture",160,0)
        diff={}
        for row in measure(db,tables,p,groups,77)["batches"]:
            q=row["choices"]
            self.assertEqual(q["rule"][:4],q["specialists"][:4])
            self.assertEqual(q["model"][:4],q["gate"][:4])
            for key,x,y in zip(row["hashes"],q["gate"][4],q["model"][4]):
                if x!=y:
                    diff[key]=(x,y)
        self.assertTrue(diff)
        self.assertEqual(diff,{h:(x,y) for h,_,x,y,*t in changed(db,tables,p,groups,77)})
