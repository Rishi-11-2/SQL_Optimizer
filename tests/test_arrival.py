import unittest

from sql_rewrite.arrival import (ARMS, NONE, Snapshot, execute, generate, rotate,
                                 sql, tree_predict, verify)
from sql_rewrite.arrival_audit import audit


def example():
    return [[i,None,i%9,1] if i%4==1 else [i,i-(i-1)%4,i%6,2]
            for i in range(1,4004) if i%4!=0 or i%8==0]


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.data=example()
        self.s=Snapshot(self.data,True)

    def tearDown(self):
        self.s.close()

    def test_training_pairs_preserve_full_counts(self):
        changed=rotate(self.data)
        self.assertNotEqual(changed,self.data)
        twin=Snapshot(changed,True)
        try:
            for q in generate(self.data,64,3,False):
                counts=[]
                for snap in (self.s,twin):
                    stmt,params=sql("ordered",q)
                    params[-1]=-1
                    counts.append(len(snap.db.execute(stmt,params).fetchall()))
                self.assertEqual(*counts)
        finally:
            twin.close()

    def test_restarts_and_cursor(self):
        accept=[[-1,1]]
        reject=[[-1,0]]
        q=(1,61,0,40,0,5,5)
        rows,action=execute(self.s,q,"model",[reject,accept])
        self.assertEqual(action,"retry")
        verify(rows,self.s.query("native",q))
        self.assertTrue(self.s.db.in_transaction)
        for q in generate(self.data,32,22,True):
            self.assertNotIn(NONE,q[-2:])
            expected=self.s.query("native",q)
            for arm,policy in [("rule",(1.,2.,0,0,50)),("timeout",None),
                               ("model",[reject,accept]),("model",[reject,reject]),
                               ("real",[accept,reject])]:
                actual,_=execute(self.s,q,arm,policy)
                verify(actual,expected)

    def test_checkpoint_never_exposes_partial_rows(self):
        q=(1,3900,0,4000,0,0,0)
        records=[]
        answer,observed,aborted=self.s.ordered(q,self.s.features(q),
                                                lambda z: records.append(z) or True)
        self.assertTrue(aborted)
        self.assertEqual([observed],records)
        self.assertGreater(observed[-4],0)
        verify(answer,self.s.query('native',q))

    def test_verifier_detects_type_order_multiplicity(self):
        truth=[(1,2),(2,2)]
        for wrong in [truth[::-1],truth+truth,[(1.,2),(2,2)]]:
            with self.assertRaises(AssertionError):
                verify(wrong,truth)

    def test_tree(self):
        nodes=[[0,2,1,2],[-1,0],[-1,1]]
        self.assertFalse(tree_predict(nodes,[2]))
        self.assertTrue(tree_predict(nodes,[2.1]))


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.records=[dict(db=str(i),n=10000,verified=10000,
                           times={a:[8.,8.] if a=='model' else [10.,10.] for a in ARMS})
                      for i in range(10)]
        self.off=dict.fromkeys(ARMS,0.)

    def test_once_only_and_verification(self):
        self.off['model']=5
        r=audit(self.records,self.off,20)
        self.assertAlmostEqual(r['primary']['gain'],.15)
        self.assertAlmostEqual(r['bootstrap_ci']['lower'],.15)
        self.assertTrue(r['criterion']['passed'])
        self.records[-1]['verified']=9999
        self.assertFalse(audit(self.records,self.off,20)['criterion']['passed'])

    def test_fail_closed(self):
        for change in [dict(db="0"),dict(n=True),dict(n=8000),dict(times={})]:
            with self.assertRaises(ValueError):
                audit(self.records[:-1]+[dict(self.records[-1],**change)],self.off,20)
        with self.assertRaises(ValueError):
            audit(self.records,dict(self.off,rule=float('nan')),20)
        with self.assertRaises(ValueError):
            audit(self.records[:-1],self.off,20)
