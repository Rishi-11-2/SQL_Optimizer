import unittest
from contextlib import closing
from sql_rewrite.cost_data import from_fields
from sql_rewrite.layout_work import check, fetch, queries
from sql_rewrite.rank_snapshot import Snapshot, prune, checkpoints


class TestSnapshot(unittest.TestCase):
    def test_cutoff(self):
        cp = checkpoints((1<<i for i in range(10)),3)
        for mask in range(1024):
            for desc in (True,False):
                order = sorted((i for i in range(10) if mask>>i&1), reverse=desc)
                for k in (1,3,8):
                    small=prune(mask,k,cp,desc)
                    self.assertLessEqual(small.bit_count(),k+2)
                    self.assertTrue(all(small>>i&1 for i in order[:k]))
                    self.assertEqual(mask & small,small)

    def test_both_layouts(self):
        fields = {f"c{j}":[None if i%13==0 else (i*j)%23/29 for i in range(123)] for j in range(1,7)}
        db,tables = from_fields("tiny",fields)
        with closing(db):
            for mode in ("rank","shared","unpruned"):
                snapshot=Snapshot(db,tables,mode)
                for _,q in queries(db,tables,"tiny",240,True):
                    check([fetch(db,q)],[snapshot.read(q)])
                self.assertEqual(snapshot.read("SELECT 1"),fetch(db,"SELECT 1"))
