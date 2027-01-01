"""Time the same five options on balanced, explicitly licensed training data."""
from concurrent.futures import ProcessPoolExecutor
import json
from .open_data import database,split,TRAIN,TEST,OUT
from .cost_train import train_one

def worker(item):
    return train_one(item,database,1200,True)

def run(payload):
    c = payload["catalog"]
    names = split(c,TRAIN)
    assert len(names)==20 and len(split(c,TEST))==15
    with ProcessPoolExecutor(2) as pool:
        rows=[r for block in pool.map(worker,[(n,c[n]) for n in names]) for r in block]
    assert len(rows)==24000
    (OUT/"train.json").write_text(json.dumps(rows,separators=(",",":")))
