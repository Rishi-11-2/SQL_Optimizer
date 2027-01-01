import unittest
from sql_rewrite import sibling as s


class TestSibling(unittest.TestCase):
    def test_pairs(self):
        rows = [(1,None,2,1),(2,1,2,2),(3,1,1,2),(4,1,3,2),(5,99,10,2),
                (7,None,0,1),(11,7,4,2),(12,None,5,2),(13,1,100,3)]
        snap = s.Snapshot(rows)
        self.addCleanup(snap.db.close)
        for q, count in [((1,10,0,1,20,0,0),6), ((1,7,0,2,2,2,3),1),
                         ((1,1,0,2,2,2,2),1), ((7,7,0,1,20,0,0),0),
                         ((1,7,3,1,20,0,0),0)]:
            for path in s.SQL:
                self.assertEqual(snap.run(path,q),count)
        r, meta = s.measure(rows,25,42,2)
        self.assertEqual(len({q for q,*_ in r}),25)
        self.assertIn('features',s.score(r,meta,1.))

    def test_tuning(self):
        records = [(0.2,2,10),(0.2,5,1),(4,100,1)]
        self.assertEqual(s.tune(records),0.2)
        self.assertEqual(s.tune([(1,10,1)]),-1.)
        self.assertEqual(s.tune([(1,1,10)]),1.)

    def test_replay(self):
        pair = [{'A':1,'P':5,'native':10},{'A':7,'P':2,'native':10}]
        costs = s.score([([],1,1,pair,1)],dict(stats=3,build=2),2)
        self.assertEqual(costs['replay'],12)
        self.assertEqual(costs['minimum'],3.5)
        self.assertEqual(costs['rule'],9.5)


if __name__ == '__main__':
    unittest.main()
