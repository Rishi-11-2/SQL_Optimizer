"""Kaggle smoke check using the same pinned SQaLe loader as the full run."""
from contextlib import closing
from collections import Counter
from .scale_data import file
from .scale_eval import loader,populate


def run():
    loader()
    counts = Counter()
    for rec in next(file("Schemas","test").iter_batches(60)).to_pylist():
        with closing(populate(rec)) as db:
            assert db.execute("PRAGMA query_only").fetchone()==(1,)
            tables = db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0]
            assert tables>0
            counts["tables"]+=tables
            counts["databases"]+=1
    print(counts,flush=True)
