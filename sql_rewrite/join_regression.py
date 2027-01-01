"""Compare the frozen aggregate selector with and without the indexed-join guard."""
from contextlib import closing
import json
import random
import sqlite3
import subprocess
import sys
import time

from .access_benchmark import summarize, trial
from .aggregate_benchmark import stress
from .aggregate_model import AggregateModel
from .spider_benchmark import OUT, elapsed, save


def filtered():
    # Repeat all ten selective joins including cases that previously worked.
    for name,db,sqls in stress():
        yield name,db,[sqls[2]]


def fresh():
    rng = random.Random(11209)
    for i in range(8):
        with closing(sqlite3.connect(":memory:")) as db:
            n = [8700,25370,33489,60000][i//2]
            m = 600+(i//2)*127
            db.executescript("""
                CREATE TABLE machines(machine_id INTEGER PRIMARY KEY, zone TEXT, age INTEGER);
                CREATE TABLE jobs(machine INTEGER, minutes INTEGER, class INTEGER);
            """)
            db.executemany("INSERT INTO machines VALUES (?,?,?)",
                           ((j,f"area {j%47}",rng.randrange(101)) for j in range(m)))
            db.executemany("INSERT INTO jobs VALUES (?,?,?)",
                           ((rng.randrange(m+1),None if j%9==0 else rng.randrange(200),j%4) for j in range(n)))
            if i%2:
                db.execute("CREATE INDEX job_key ON jobs(machine)")
            db.execute("PRAGMA query_only=ON")
            head = "SELECT d.zone, {} FROM jobs f JOIN machines d ON d.machine_id=f.machine "
            yield f"jobs_{i}",db,[
                head.format("COUNT(f.minutes)")+"WHERE d.age > 97 GROUP BY d.zone",
                head.format("SUM(f.minutes)")+"WHERE d.age >= 23 GROUP BY d.zone",
                head.format("AVG(f.minutes), COUNT(*)")+"WHERE f.class > 1 GROUP BY d.zone"]


def run(weights):
    subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","sqlglot==26.33.0"],check=True)
    import sqlglot
    print(sqlite3.sqlite_version,sqlglot.__version__,flush=True)
    for label,stream in [("regression",filtered()),("fresh_join",fresh())]:
        results = []
        setup = 0
        rng = random.Random(738)
        for name,db,queries in stream:
            start = time.perf_counter_ns()
            model = AggregateModel(db,weights)
            setup += elapsed(start)
            def old(sql):
                option = model.eligible(sql)
                if option and model.score(option.features)>weights["threshold"]:
                    return option.sql
                return sql
            def rule(sql):
                proposal = model.eligible(sql)
                return proposal.sql if proposal else sql
            def guarded_rule(sql):
                return sql if model.skip_indexed_join(sql) else rule(sql)
            arms = {"sqlite":lambda q:q,"old":old,"push":rule,
                    "rule":guarded_rule,"model":model.uncached}
            for sql in queries:
                row = trial(db,sql,arms,rng)
                row.update(sql=sql,database=name,guard=model.skip_indexed_join(sql))
                results.append(row)
            print(label,name,len(results),flush=True)
        summary = summarize(results,setup)
        print(json.dumps(summary),flush=True)
        save(OUT/(label+".json"),{"summary":summary,"rows":results})
