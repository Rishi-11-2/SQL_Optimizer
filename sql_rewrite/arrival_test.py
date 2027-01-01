"""Frozen workload, two-pass crossover and exact output audit on Kaggle CPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from time import perf_counter_ns as ns
from .arrival_sources import TEST, TRAIN, PILOT
from .arrival import OUT, ARMS, Snapshot, digest, execute, generate, read, verify
from .arrival_audit import audit

SEED = 78866231
N = 10000
PINNED = {}


def workload(sources):
    assert len(set(TRAIN + PILOT + TEST)) == 20
    assert len({sources[n]['numeric_sha'] for n in TRAIN+PILOT+TEST})==20
    signatures=set()
    panel={}
    for j,name in enumerate(TEST):
        rows = read(name,sources)
        qs = generate(rows,N+200,SEED+j,True)
        qs = [q for q in qs if q not in signatures][:N]
        assert len(qs)==len(set(qs))==N
        signatures.update(qs)
        panel[name]=qs
    assert len(signatures)==100000
    return panel


def run_arm(name, queries, arm, paths, policy_paths):
    # The measured block starts with opening the numeric snapshot. Timings and
    # raw results are kept in RAM, compared and archived outside this block.
    start=ns()
    rows = json.loads(paths[name].read_bytes())
    s = Snapshot(rows,arm in ('model','real','rule'))
    policy=json.loads(policy_paths[arm].read_text()) if arm in policy_paths else None
    ready=ns()
    results=[]
    costs=[]
    choices=[]
    for q in queries:
        before=ns()
        result, action = execute(s,q,arm,policy)
        costs.append(ns()-before)
        results.append(result)
        choices.append(action)
    done=ns()
    s.close()
    del rows,s,policy
    end=ns()
    info=dict(total_ns=end-start,setup_ns=ready-start,close_ns=end-done,
              loop_ns=done-ready,actions=dict(Counter(choices)),
              calls_ns=costs,decisions=''.join(a[0] for a in choices))
    return results,info


def evaluate(sources):
    root=Path('/kaggle/input')
    paths={name:next(root.rglob(name+'.posts')) for name in TEST}
    files={arm:next(root.rglob(arm+'.policy')) for arm in ('model','real','rule')}
    train=json.loads(next(root.rglob('training.json')).read_text())
    hashes={arm:hashlib.sha256(path.read_bytes()).hexdigest() for arm,path in files.items()}
    assert hashes==PINNED
    assert set(train['sites'])==set(TRAIN) and not set(TEST)&set(TRAIN+PILOT)
    panel=workload(sources)
    plan = dict(n=100000,seed=SEED,queries=digest(panel),policies=hashes,
                sqlite=sqlite3.sqlite_version,stats=sqlite3.connect(':memory:').execute(
                    "select sqlite_compileoption_used('ENABLE_STAT4')").fetchone()[0])
    (OUT/'manifest.json').write_text(json.dumps(plan,indent=2))
    (OUT/'queries.json').write_text(json.dumps(panel,separators=(',',':')))
    print('Frozen panel',plan,flush=True)
    # Counterbalance ordinal position per pass, reverse execution of the second pass.
    base=list(ARMS)
    random.Random(SEED).shuffle(base)
    records=[]
    for j,name in enumerate(TEST):
        qs=panel[name]
        ref=Snapshot(read(name,sources),False)
        explains=[ref.explain(next(q for q in qs if q[4]==i)) for i in (0,1)]
        truth=[ref.query('native',q) for q in qs]
        ref.close()
        counts=Counter(map(len,truth))
        info=dict(db=name,reference=digest(truth),sizes=dict(counts),plans=explains,blocks=[])
        times={a:[] for a in ARMS}
        shift=j%len(base)
        order=base[shift:]+base[:shift]
        for cycle in (0,1):
            offset=list(range(N))
            random.Random(SEED+80*cycle+j).shuffle(offset)
            work=[qs[i] for i in offset]
            for a in (order if not cycle else order[::-1]):
                out,block=run_arm(name,work,a,paths,files)
                assert len(out)==len(offset)==N
                for rows,i in zip(out,offset):
                    verify(rows,truth[i])
                del out
                block.update(arm=a,cycle=cycle,verified=N,order_hash=digest(offset))
                info['blocks'].append(block)
                times[a].append(block['total_ns']*1e-9)
            print(name,cycle,'validated',len(work),times,flush=True)
        (OUT/(name+'.trace')).write_text(json.dumps(info,separators=(',',':')))
        records.append(dict(db=name,n=N,verified=N,times=times))
    # Separate training and evaluation from common data acquisition.
    acquisition=sum(sources[n]['seconds'] for n in TEST)
    development=sum(sources[n]['seconds'] for n in PILOT+TRAIN)+train['pilot']['seconds']
    offline={a:train['offline'][a]+acquisition+
             (development if a in ('rule','real','model') else 0.) for a in ARMS}
    stats=audit(records,offline)
    report=dict(records=records,offline=offline,acquisition=acquisition,development=development,
                audit=stats)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print('RESULT',stats['primary'],stats['bootstrap_ci'],stats['criterion'],flush=True)
