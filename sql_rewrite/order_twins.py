"""Tiny synthetic control. VM instructions are a work proxy, never elapsed time."""
import json
import sqlite3
from statistics import median
from time import perf_counter_ns

PLANS = {
    "ordered": "events AS e CROSS JOIN dim AS d",
    "filtered": "dim AS d CROSS JOIN events AS e",
}


def measure(shift, mirrored=False):
    con = sqlite3.connect(":memory:", cached_statements=0)
    try:
        con.executescript("""
            CREATE TABLE events(t INTEGER PRIMARY KEY, k INTEGER NOT NULL);
            CREATE TABLE dim(k INTEGER PRIMARY KEY, hit INTEGER NOT NULL);
            CREATE INDEX events_k ON events(k);
            CREATE INDEX dim_hit ON dim(hit);
        """)
        con.executemany("INSERT INTO dim VALUES(?,?)", ((k, int(k < 200)) for k in range(400)))
        def key(t):
            if mirrored:
                # Every key has observations at equal distances from the midpoint.
                return ((min(t,3999-t)-shift) % 2000)//5
            return ((t-shift) % 4000)//10

        con.executemany("INSERT INTO events VALUES(?,?)", ((t, key(t)) for t in range(4000)))
        if mirrored:
            assert all(key(t) == key(3999-t) for t in range(2000))
        con.execute("ANALYZE")
        stat = con.execute("SELECT * FROM sqlite_stat1 ORDER BY tbl,idx").fetchall()
        count, = con.execute("SELECT count(*) FROM events JOIN dim USING(k) WHERE hit=1").fetchone()
        assert count == 2000
        results = {}
        statements = {}
        for name, tables in PLANS.items():
            sql = f"SELECT e.t FROM {tables} WHERE e.k=d.k AND d.hit=1 ORDER BY e.t LIMIT 10"
            statements[name] = sql
            plan = [r[3] for r in con.execute("EXPLAIN QUERY PLAN "+sql)]
            work = 0

            def tick():
                nonlocal work
                work += 1
                return 0

            con.set_progress_handler(tick, 1)
            rows = con.execute(sql).fetchall()
            con.set_progress_handler(None, 0)
            assert rows == [(shift+i,) for i in range(10)]
            results[name] = dict(steps=work, plan=plan)
        # Separate timing calls with no progress handler. Include prepare and fetch.
        from itertools import permutations
        times = {name: [] for name in (*PLANS, "restart")}
        restarts = 0

        def bounded():
            # Diagnostic chosen after looking at the static plans. No rows are streamed.
            con.set_progress_handler(lambda: 1, 2000)
            try:
                return con.execute(statements["ordered"]).fetchall(), False
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_INTERRUPT:
                    raise
            finally:
                con.set_progress_handler(None, 0)
            return con.execute(statements["filtered"]).fetchall(), True

        orders = list(permutations(times))
        for i in range(48):
            for name in orders[i % len(orders)]:
                start = perf_counter_ns()
                if name == "restart":
                    rows, restarted = bounded()
                else:
                    rows = con.execute(statements[name]).fetchall()
                duration = perf_counter_ns() - start
                assert rows == [(shift+j,) for j in range(10)]
                if i >= 6:
                    times[name].append(duration)
                    if name == "restart":
                        restarts += int(restarted)
        results["restart"] = dict(restarts=restarts, approximate_step_budget=2000)
        for name, values in times.items():
            results[name].update(median_us=median(values)/1000, timings_ns=values)
        return dict(shift=shift, stat1=stat, matches=count, paths=results)
    finally:
        con.close()


def experiment(mirrored=False):
    early, late = measure(0, mirrored), measure(1000 if mirrored else 2000, mirrored)
    assert early["stat1"] == late["stat1"]
    for path in PLANS:
        assert early["paths"][path]["plan"] == late["paths"][path]["plan"]
    return dict(sqlite=sqlite3.sqlite_version, mirrored=mirrored, early=early, late=late)


if __name__ == "__main__":
    import sys
    print(json.dumps(experiment("--mirrored" in sys.argv), indent=2))
