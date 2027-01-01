"""New mixed probes after the first 300 rows per source. Same weights."""
from concurrent.futures import ProcessPoolExecutor
import json
from .general_bench import worker, digest, split, TRAIN, TEST, OUT


def run(payload):
    c,w = payload["catalog"],payload["weights"]
    train,test = split(c,TRAIN),split(c,TEST)
    assert len(train)==20 and len(test)==15 and set(train)==set(w["train"])
    assert digest(w)=="b00ca923baad2a921fede7af1a144fd74247c4c29273034390393555c8eaf7e8"
    with ProcessPoolExecutor(2) as pool:
        result = dict(zip(test,pool.map(worker,[(n,c[n],w,True) for n in test])))
    assert all(len(d["rows"])==1000 for d in result.values())
    (OUT/"general.json").write_text(json.dumps(dict(weights=digest(w),results=result)))
