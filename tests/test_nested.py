"""Small, standard-library differential tests for nested SQLite plans."""
import sqlite3
import unittest
from unittest.mock import patch

from sql_rewrite.evaluator import difference,execute,has_outer_order
from sql_rewrite.nested import NestedSelector,certain,materializations,membership,repeated_scan


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE city(id INTEGER, population INTEGER);
            CREATE TABLE scores(city_id INTEGER, score INTEGER);
            CREATE INDEX by_city ON scores(city_id);
            INSERT INTO city VALUES (NULL,8),(1,7),(2,2),(2,2),(3,NULL);
            INSERT INTO scores VALUES (1,10),(1,10),(2,NULL),(NULL,20),(5,8);
        """)
        self.policy=NestedSelector(self.db,{"join":{},"ratio":.25,"threshold":0,"trees":[{"v":1}]})

    def same(self,a,b):
        self.assertIsNone(difference(execute(self.db,a),execute(self.db,b),has_outer_order(a)))

    def test_exists_nulls_duplicates_and_empty(self):
        for _ in range(2):
            for neg in ("","NOT "):
                for eq in ("s.city_id=c.id","c.id=s.city_id"):
                    q = ("SELECT c.id,COUNT(*) FROM city c WHERE c.population>=2 AND "
                         f"{neg}EXISTS (SELECT 1 FROM scores s WHERE {eq} AND s.score>5) GROUP BY c.id")
                    opt,kind = self.policy.select(q)
                    # An empty relation has no profile. Prefer KEEP in this case.
                    self.assertEqual(kind,"list" if _==0 else "keep")
                    self.same(q,membership(q)[1])
                    self.same(q,opt)
            self.db.execute("DELETE FROM scores")
            self.policy.refresh()

    def test_in_and_unsupported(self):
        q = "SELECT p.population FROM city p WHERE p.id IN (SELECT t.city_id FROM scores t WHERE t.score>0)"
        opt,kind = self.policy.select(q)
        self.assertEqual(kind,"probe")
        self.same(q,opt)
        for variant in (q.replace(" IN "," NOT IN "),q+" OR p.id IS NULL",q+" LIMIT 1",
                        q.replace("t.score>0","p.population>0"),q+"; DELETE FROM city"):
            self.assertIsNone(membership(variant))
        self.db.execute("DROP INDEX by_city")
        self.db.execute("PRAGMA automatic_index=OFF")
        self.policy.refresh()
        self.assertEqual(self.policy.select(q),(q,"keep"))

    def test_coroutine_aliases(self):
        for s in ("JOIN peak p","JOIN peak AS p","JOIN \"Peak\" AS [p]"):
            self.assertTrue(repeated_scan(s,{"peak"},["SEARCH c","SCAN p"]))
            self.assertFalse(repeated_scan(s,{"peak"},["SCAN p","SEARCH c"]))
            self.assertFalse(repeated_scan(s,{"peak"},["SCAN c","SCAN b"]))

    def test_uncertain_branch_must_sample(self):
        split = {"k":0,"cut":.5,"l":{"v":1},"r":{"v":-1}}
        self.assertIsNone(certain(split,[0.],[1.],0.))
        self.assertTrue(certain(split,[0.],[.5],0.))
        self.assertFalse(certain(split,[.51],[1.],0.))
        self.assertTrue(certain(dict(split,r={"v":.2}),[0.],[1.],0.))

    def test_verified_falls_back_on_name_value_or_execution_error(self):
        sql = "SELECT id FROM city"
        for alt,reason in (("SELECT id AS other FROM city","rejected_columns"),
                           ("SELECT id FROM missing","unverified")):
            with patch.object(self.policy,"select",return_value=(alt,"test")):
                self.assertEqual(self.policy.verified(sql),(sql,reason))
        with patch.object(self.policy,"select",return_value=(sql+" LIMIT 1","test")):
            self.assertEqual(self.policy.verified(sql)[0],sql)
        with patch.object(self.policy,"select",return_value=(sql+" WHERE 1","test")):
            self.assertEqual(self.policy.verified(sql),(sql+" WHERE 1","test"))

    def test_lazy_samples(self):
        sql = ("SELECT c.id FROM city c WHERE c.population>0 AND "
               "EXISTS (SELECT 1 FROM scores s WHERE c.id=s.city_id AND s.score>5)")
        tree = {"k":4,"cut":.9,"l":{"v":1},"r":{"v":-1}}
        weights = dict(self.policy.weights,compact=True,trees=[tree])
        early = NestedSelector(self.db,dict(weights,bounds=True))
        full = NestedSelector(self.db,weights)
        for arm in ("model","rule"):
            self.assertEqual(early.select(sql,arm),full.select(sql,arm))
        self.assertEqual(early.select(sql)[1],"list")
        tree["cut"] = .5
        self.assertEqual(early.select(sql)[1],"keep")

    def test_hoist_aggregate_and_cte(self):
        for q in (
                "SELECT c.id FROM city c JOIN (SELECT MAX(score) AS peak FROM scores) s ON c.population<s.peak",
                "WITH s AS (SELECT MAX(score) AS peak FROM scores) SELECT c.id FROM city c JOIN s ON c.population<s.peak",
                "SELECT COUNT(*) FROM (SELECT city_id FROM scores GROUP BY city_id)",
                "SELECT * FROM (SELECT score FROM scores WHERE ')' <> '(') t"):
            (_,variant), = materializations(q)
            self.same(q,variant)
        self.assertEqual(list(materializations("SELECT * FROM (SELECT random()) t")),[])
