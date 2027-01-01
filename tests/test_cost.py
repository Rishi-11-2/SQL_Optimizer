"""Small deterministic checks for the trained plan selector."""
from pathlib import Path
import json
import random
import sqlite3
import unittest

from sql_rewrite.cost_eval import digest,trial,validate
from sql_rewrite.cost_report import measured,stats
from sql_rewrite.cost_model import Access,Masks,rank,rule,estimates,predict,augment
from sql_rewrite.cost_queries import queries
from sql_rewrite.cost_data import DEV,TEST

ROOT = Path(__file__).resolve().parents[1]/"results/sql_selector/cost"


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.weights = json.loads((ROOT/"wide/weights.json").read_text())
        db = self.db = sqlite3.connect(":memory:",cached_statements=0)
        self.addCleanup(db.close)
        self.tables = {"source":["price","qty"],"detail":["age","score"]}
        for t,cols in self.tables.items():
            db.execute(f"CREATE TABLE {t}(rid INTEGER PRIMARY KEY,{cols[0]} REAL,{cols[1]} REAL)")
            db.executemany(f"INSERT INTO {t} VALUES(?,?,?)",
                           [(k,k%9,None if k%5==0 else k%12) for k in range(1,100)])
            for c in cols:
                db.execute(f"CREATE INDEX ix_{c} ON {t}({c})")
        self.p = Access(db,self.tables,self.weights)
        self.q = ("SELECT a.price, b.age FROM source AS a JOIN detail AS b ON a.rid = b.rid "
                  "WHERE a.price >= 1.0 AND b.age <= 6.0 ORDER BY a.qty DESC, a.rid DESC LIMIT 12")

    def test_masks_duplicate_null(self):
        m = Masks([1,2,2,None,4],range(5))
        self.assertEqual(m.match("=",2),6)
        self.assertEqual(m.match(">=",2),22)
        self.assertEqual(m.match("<=",2),7)
        for v in (0,1,2,3,4,8):
            for op,fn in [("=",lambda x:x==v),(">=",lambda x:x>=v),("<=",lambda x:x<=v)]:
                expected = sum(1<<i for i,x in enumerate([1,2,2,None,4]) if x is not None and fn(x))
                self.assertEqual(m.match(op,v),expected)

    def test_select_rank(self):
        for bits in [1,3,65,85,127]:
            for reverse in (True,False):
                indexes = [i for i in range(7) if bits>>i&1]
                if reverse:
                    indexes.reverse()
                for j,i in enumerate(indexes):
                    self.assertEqual(rank(bits,j+1,reverse,7),7-i if reverse else i+1)

    def test_all_candidates(self):
        for _,q in queries(self.db,self.tables,"tiny",24):
            m,x = self.p.analyze(q)
            plans = [self.p.render(m,i) for i in range(5)]
            validate(self.db,q,plans)
            self.assertEqual(self.p.choose(q,"rule")[1],rule(x,self.weights["params"]))
            p = predict(self.weights["tree"],augment(x,estimates(x,self.weights["params"])))
            self.assertEqual(self.p.choose(q)[0],plans[p])
        with self.assertRaises(ValueError):
            validate(self.db,self.q,["SELECT 0"])

    def test_parse_guard(self):
        for q in (self.q+";",self.q.replace("JOIN","LEFT JOIN"),self.q.replace("a.price","a.bad"),
                  self.q.replace("DESC,","ASC,"),self.q.replace("AND","OR"),"SELECT 1"):
            self.assertEqual(self.p.choose(q),(q,-1))

    def test_pair(self):
        obj = {k:Access(self.db,self.tables,self.weights) for k in ("rule","model")}
        r = trial(self.db,obj,self.q,random.Random(77))
        self.assertEqual(r["n"],12)
        self.assertEqual(r["decision"][2],0)
        self.assertTrue(all(d>0 for d in r["decision"][:2]))
        self.assertTrue(all(len(v)==(4 if r["choice"][0]==r["choice"][1] else 10) for v in r["times"]))

    def test_splits(self):
        self.assertEqual(digest(self.weights),json.loads((ROOT/"wide/fit.json").read_text())["weights"])
        self.assertTrue({n.split("/")[0] for n in DEV}.isdisjoint(n.split("/")[0] for n in TEST))
        meta = json.loads((ROOT/"catalog/catalog.json").read_text())
        self.assertEqual(len({meta[n]["sha"] for n in DEV+TEST if len(meta[n]["cols"])>=4}),50)
        self.assertEqual(len(self.weights["train"]),20)

    def test_paired_audit_charges_setup(self):
        row = dict(n=1,choice=[0,1,-1],ordered=True,decision=[5,10,0],
                   times=[[100]*10,[80]*10,[200]*10])
        totals = measured(row)
        self.assertEqual(totals["model_wins"],1)
        totals["model_setup"] = 30
        self.assertAlmostEqual(stats(totals)["vs_rule"],-10)
        row["choice"][1] = 0
        with self.assertRaises(AssertionError):
            measured(row)
        row["times"] = [v[:4] for v in row["times"]]
        costs = measured(row)
        self.assertEqual(costs["model_equal"]-costs["rule_equal"],5)
