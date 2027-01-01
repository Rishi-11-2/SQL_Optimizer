"""Small SQLite fixtures only. All policy training and workload timing run on Kaggle."""
import sqlite3
import unittest

from sql_rewrite.cost_data import from_fields
from sql_rewrite.cost_eval import digest, validate
from sql_rewrite.cost_model import predict, rule
from sql_rewrite.cost_queries import queries
from sql_rewrite.projection import Projection, materialize, render
from sql_rewrite.open_model import Specialists
from sql_rewrite.open_report import ROOT, FROZEN, read
from sql_rewrite.optimizer import Optimizer


class FrozenTests(unittest.TestCase):
    def test_projection(self):
        db,tables = from_fields("orders", {f"v{i}":[None if j%5==0 else float(j%(i+3))
                                                   for j in range(60)] for i in range(6)})
        self.addCleanup(db.close)
        db.execute("PRAGMA query_only=OFF")
        materialize(db,tables)
        policy = Projection(db,tables,read(ROOT/"cover/weights.json"))
        for i,q in queries(db,tables,"projection",32,balanced=True):
            m,_ = policy.analyze(q)
            validate(db,q,[render(m,k) for k in range(3+i%2)])
            for arm in ("rule","model"):
                candidate,p = policy.choose(q,arm)
                self.assertIn(p,range(3+i%2))
                self.assertEqual(candidate,render(m,p))
        db.execute("DROP TABLE temp.opt_join")
        db.execute("DELETE FROM orders_base WHERE rid=1")
        with self.assertRaises(ValueError):
            materialize(db,tables)
        self.assertIsNone(db.execute("SELECT 1 FROM temp.sqlite_schema WHERE name='opt_join'").fetchone())

    def test_tree_parity(self):
        w = read(ROOT/"early/weights.json")
        self.assertEqual(digest(w), FROZEN)
        db,tables = from_fields("test", {f"f{i}":[None if j%11==0 else float(j%(31+i))
                                                  for j in range(405)] for i in range(6)})
        self.addCleanup(db.close)
        p = Specialists(db,tables,w)
        for i,q in queries(db,tables,"tiny",200,balanced=True):
            m,x = p.analyze(q)
            self.assertEqual(bool(m["z"]),bool(i%2))
            policy = w["topk" if m["z"] else "aggregate"]
            action = rule(x,policy["params"])
            self.assertEqual(action,p.choose(q,"rule")[1])
            if m["z"]:
                v = x[:11]+[x[2]*x[9]/x[10],x[0]/x[1]]
                chosen = predict(policy["tree"],v)
                self.assertEqual(action if chosen==5 else chosen,p.choose(q)[1])
            if i<=12:
                validate(db,q,[p.choose(q)[0],p.choose(q,"rule")[0]])
        with self.assertRaises(ValueError):
            p.choose(q,"bad")


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        for t,k in (("Sales","item_id"),("Stock","sku")):
            db.execute(f"CREATE TABLE {t}({k} INTEGER PRIMARY KEY, age REAL, score REAL)")
            db.executemany(f"INSERT INTO {t} VALUES (?,?,?)",
                           [(5*i-3,i%8,None if i%9==0 else i%6) for i in range(64)])
            for c in ["age","score"]:
                db.execute(f'CREATE INDEX "{t} {c}" ON {t}({c})')
        self.p = Optimizer(db)
        self.source = " from Sales s INNER JOIN Stock AS T on s.item_id=T.sku where s.age>=? AND T.age<=?"
        self.q = "select s.age,T.score"+self.source+" order by s.score desc, s.item_id DESC limit ?;"
        self.params = (2,6,8)

    def test_bind_and_verify(self):
        for q,params,policy in [(self.q,self.params,"topk"),
                                ("SELECT count(*),MaX(T.score)"+self.source,(0,7),"aggregate")]:
            d = self.p.verified(q,params)
            self.assertEqual(d.policy,policy)
            self.assertTrue(d.verified)
            self.assertIn("CROSS JOIN",d.sql)
            self.assertEqual(d.sql.count("?"),len(params))
            self.assertEqual(self.db.execute(q,params).fetchall(),self.db.execute(d.sql,params).fetchall())
        self.assertEqual(self.p.verified(self.q,self.params,max_rows=1).action,"keep")

    def test_pass_through(self):
        for q in ("DROP TABLE Sales", "SELECT random()", "WITH x AS (SELECT 1) SELECT * FROM x",
                  self.q+" DELETE FROM Stock",self.q.replace("s.age","s.unknown"),
                  self.q.replace("item_id DESC","item_id ASC"),self.q.replace("INNER","LEFT"),
                  self.q.replace("item_id=T.sku","item_id=T.age")):
            self.assertEqual(self.p.suggest(q,self.params).sql,q)
        for params in ((),(1,"2",3),(1,2,-4),(1,2,3,4)):
            self.assertEqual(self.p.suggest(self.q,params).action,"keep")

    def test_refresh_and_partial_indexes(self):
        self.assertTrue(self.p.verified(self.q,self.params).verified)
        self.db.execute('DROP INDEX "Stock age"')
        self.db.execute("CREATE INDEX some_rows ON Stock(age) WHERE age>5")
        self.p.refresh()
        self.assertEqual(self.p.suggest(self.q,self.params).action,"keep")

    def test_unpaired(self):
        self.db.execute("UPDATE Stock SET sku=99999 WHERE sku=-3")
        self.assertEqual(self.p.suggest(self.q,self.params).action,"keep")

    def test_projected_user_schema(self):
        for arm in ("rule","model"):
            with self.p.project("Sales","Stock",arm=arm):
                for q,params in ((self.q,self.params),
                                 ("SELECT count(*), MIN(s.score),max(T.age)"+self.source,(1,6))):
                    d = self.p.verified(q,params)
                    self.assertTrue(d.verified,d)
                    self.assertEqual(d.policy,"projection_"+arm)
                    self.assertEqual(d.sql.count("?"),len(params))
                self.db.execute("UPDATE Sales SET age=age+1")
                self.assertEqual(self.p.suggest(self.q,self.params).action,"keep")
            self.assertEqual(self.db.execute("SELECT count(*) FROM temp.sqlite_schema").fetchone()[0],0)

    def test_projection_cleanup_user_exception(self):
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with self.p.project("Sales","Stock"):
                raise RuntimeError("interrupted")
        self.assertIsNone(self.p.snapshot)
        self.assertEqual(self.db.execute("SELECT count(*) FROM temp.sqlite_schema").fetchone()[0],0)

    def test_lazy_safety(self):
        q = "SELECT count(*) FROM Sales s WHERE s.age>2 OR s.score<=1"
        p = Optimizer(self.db, explore=True)
        self.assertEqual(self.p.suggest(q).sql,q)
        self.assertEqual(p.verified(q).action,"scan_0")
        self.assertTrue(p.verified(q).verified)
        for s in (q+" LIMIT 3",q+"; DELETE FROM Sales",q.replace("count(*)","random()"),
                  q.replace("Sales","unknown"),q.replace("OR","AND")):
            self.assertEqual(p.suggest(s).sql,s)
