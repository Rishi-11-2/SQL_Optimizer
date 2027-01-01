"""Wall-clock replication on every valid disagreement from the primary run."""
import hashlib
import random
from statistics import median
import time

from .bird_data import stream
from .bird_test import ARMS
from .evaluator import execute, difference, has_outer_order
from .join_filter import JoinFilter
from .spider_benchmark import OUT,elapsed,save


def run(weights,ids,guarded=False):
    if guarded:
        from .bird_retry import fetch
    output = {}
    rng = random.Random(52819)
    for name,db,queries in stream(True):
        policies = {k:JoinFilter(db,weights) for k in ARMS}
        def choose(arm,sql):
            p = policies[arm]
            if guarded:
                return p.select(sql,arm)[0]
            opts = p.options(sql)
            selection = p.rule(opts,weights["rule"]) if arm=="rule" else p.model(opts)
            return selection.query if selection else sql
        for sql,idx in queries.items():
            if idx not in ids:
                continue
            if guarded:
                _,_,expected = fetch(db,sql,has_outer_order(sql))
            else:
                expected = execute(db,sql,seconds=10)
            choices = {a:choose(a,sql) for a in ARMS}
            assert choices["rule"]!=choices["model"]
            for q in set(choices.values())-{sql}:
                if guarded:
                    fetch(db,q,has_outer_order(sql),expected)
                else:
                    assert not difference(expected,execute(db,q,seconds=10),has_outer_order(sql))
            del expected
            samples = {a:[] for a in ARMS}
            for _ in range(5):
                order = list(ARMS)
                rng.shuffle(order)
                for seq in (order,reversed(order)):
                    for a in seq:
                        start = time.perf_counter_ns()
                        q = choose(a,sql)
                        if guarded:
                            fetch(db,q,False,verify=False)
                        else:
                            execute(db,q,seconds=10)
                        samples[a].append(elapsed(start))
                        assert choices[a]==q
            output[idx] = {"db":name,"hash":hashlib.sha256(sql.encode()).hexdigest(),"samples":samples}
        print(name,len(output),flush=True)
        save(OUT/("direct_guarded.json" if guarded else "direct.json"),output)
    assert set(output)==set(ids)
    print({k:sum(median(r["samples"][k]) for r in output.values()) for k in ARMS},flush=True)
