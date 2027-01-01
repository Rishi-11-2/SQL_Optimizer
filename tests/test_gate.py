"""Small in-memory regressions. No remote data or training dependencies."""
from io import StringIO
import json
from random import Random
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.gate_eval import ARMS,checksum,measure,trial
from sql_rewrite.gate_report import timing,ROOT,DIGEST,ROUTER,read
from sql_rewrite.gate_fixtures import generate
from sql_rewrite.route_fit import fit
from sql_rewrite.router import Router,inner_scan
from sql_rewrite.two_stage import score,TwoStage
from sql_rewrite.transfer_data import signature


class GateTests(unittest.TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE p(id INTEGER PRIMARY KEY, flag INTEGER);
            INSERT INTO p VALUES(1,1),(2,0),(3,0),(4,0),(5,1),(6,0),(7,1),(8,0);
            CREATE TABLE s(pid INTEGER REFERENCES p(id), val INTEGER);
            INSERT INTO s VALUES(1,9),(1,9),(2,3),(4,NULL),(NULL,7);
        """)
        self.q = "SELECT s.val FROM s AS s JOIN p AS p ON s.pid=p.id WHERE p.flag=1"
        self.w = read(ROOT/"router/model.json")

    def test_export(self):
        self.assertEqual(checksum(self.w),ROUTER)
        self.w.pop("router")
        self.assertEqual(checksum(self.w),DIGEST)
        self.assertEqual(len(self.w["trees"]),32)
        self.assertEqual(len(self.w["train"]),26)

    def test_gate(self):
        for cls in (TwoStage,Router):
            p = cls(self.db,self.w)
            with patch.object(p,"options",side_effect=AssertionError):
                self.assertEqual(p.choose(self.q,"model"),(self.q,"skip"))
                self.assertEqual(p.choose(self.q,"fast_rule"),(self.q,"skip"))
                self.assertEqual(p.verified(self.q),(self.q,"keep"))
            self.assertRaises(ValueError,p.choose,self.q,"typo")
            self.assertEqual(p.choose("SELECT 1","model"),("SELECT 1","skip"))
        self.db.execute("INSERT INTO s(rowid,pid,val) VALUES(25000,1,90)")
        p.refresh()
        self.assertNotEqual(p.choose(self.q,"model")[1],"skip")
        self.assertEqual(p.path,"rule")

    def test_utility(self):
        rows = [{"x":[i]*12,"model":m,"rule":r} for i,(m,r) in enumerate([(-1,-1),(0,1),(4,-2)])]
        tree = fit(rows,2,1)
        self.assertEqual([score(tree,x["x"]) for x in rows],["skip","rule","model"])

    def test_trial_and_fallback(self):
        policies = {k:TwoStage(self.db,self.w) for k in ARMS if k!="sqlite"}
        r = trial(policies,Random(1),self.q)
        timing(r)
        self.assertTrue(all(len(x)==4 for x in r["ns"].values()))
        # Both matched arms must pass the gate, even when only one rewrites.
        policies["matched_rule"].choose = lambda q,k:(q,"keep")
        with patch.object(policies["model"],"choose",return_value=("SELECT 9 AS val","filter")):
            r = trial(policies,Random(2),self.q)
            self.assertEqual(r["rejected"]["model"],"row_multiset")
            self.assertEqual(r["choice"]["model"],0)
            timing(r)
        # Force a valid filter only on one side to exercise the ten-pair path.
        with patch.object(policies["model"],"choose",return_value=(self.q+" AND 1","filter")):
            r = trial(policies,Random(3),self.q)
            self.assertEqual(len(r["ns"]["sqlite"]),10)
            self.assertTrue(timing(r)["rule"]["different"])
            r["ns"]["model"].pop()
            self.assertRaises(AssertionError,timing,r)

    def test_costs_and_error_record(self):
        sink = StringIO()
        rows = [(1,self.q),(2,"SELECT count(*) FROM missing")]
        stats = measure(self.db,self.w,Random(9),rows,sink,"example",Router)
        self.assertEqual(stats["errors"],1)
        good,bad = map(json.loads,sink.getvalue().splitlines())
        self.assertEqual(bad["hash"],signature(rows[1][1]))
        self.assertEqual(good["path"],"skip")
        self.assertEqual(timing(good)["sqlite"]["decision"],0)
        self.assertGreater(timing(good)["model"]["decision"],0)

    def test_scan_repair(self):
        initial = ["SEARCH p USING INDEX ix (flag=?)","SCAN s"]
        self.assertIsNone(inner_scan(self.db,self.q.replace("JOIN","LEFT JOIN"),initial))
        self.assertIsNone(inner_scan(self.db,self.q,["SCAN s","SCAN p"]))
        with patch("sql_rewrite.router.plan",return_value=initial):
            self.assertIsNone(inner_scan(self.db,self.q,initial))
        with patch("sql_rewrite.router.plan",return_value=["SCAN s","SEARCH p USING INTEGER PRIMARY KEY (rowid=?)"]):
            q = inner_scan(self.db,self.q,initial)
            self.assertIn("NOT INDEXED",q)
            self.assertEqual(self.db.execute(q).fetchall(),[(9,),(9,)])
        def plan(db,sql):
            if "CROSS JOIN" not in sql:
                return initial
            return ["SCAN s","SEARCH p USING INTEGER PRIMARY KEY (rowid=?)"]
        with patch("sql_rewrite.router.plan",side_effect=plan):
            self.assertIsNone(inner_scan(self.db,self.q,initial))
            pinned = inner_scan(self.db,self.q,initial,pin=True)
            self.assertEqual(self.db.execute(pinned).fetchall(),[(9,),(9,)])

    def test_generator(self):
        self.db.executemany("INSERT INTO s VALUES(?,?)",[(i%8+1,i) for i in range(200)])
        meta = {"sizes":{"s":205,"p":8}}
        a = list(generate(self.db,meta,"employees",10))
        b = list(generate(self.db,meta,"employees",15))
        self.assertEqual(a,b[:10])
        self.assertEqual(len({signature(q) for _,q in b}),15)
        for _,q in b:
            self.db.execute(q).fetchall()
