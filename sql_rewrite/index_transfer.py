"""Generate new range and equality filters on real Spider data, without timing filters."""
from contextlib import closing
import hashlib
import sqlite3
import time
import zipfile

from .plan_model import quote
from .snapshot_benchmark import compare
from .spider_benchmark import OUT, ARCHIVE, databases, save, split, elapsed


def describe(db,table):
    t = quote(table)
    cols = {row[1]:row[2].upper() for row in db.execute(f"PRAGMA table_info({t})") if not row[5]}
    indexes = []
    for _,idx,_,origin,partial in db.execute(f"PRAGMA index_list({t})"):
        if origin=="pk" or partial:
            continue
        first = db.execute(f"PRAGMA index_info({quote(idx)})").fetchone()
        if first and first[2] in cols:
            indexes.append(first[2])
    usable = [c for c,k in cols.items() if ("INT" in k or "CHAR" in k or "TEXT" in k)]
    return usable,indexes


def workload(db,table,columns,keys):
    t = quote(table)
    queries = {}
    for key in keys[:2]:
        values = [r[0] for r in db.execute(
            f"SELECT {quote(key)} FROM {t} NOT INDEXED WHERE {quote(key)} IS NOT NULL LIMIT 512")
            if type(r[0]) in (str,int) and len(str(r[0]))<=72 and "\x00" not in str(r[0])
            and str(r[0]).isascii()]
        if len(values)<20 or len({type(v) for v in values})!=1:
            continue
        values.sort()
        others = [c for c in columns if c not in keys]
        if not others:
            continue
        y = quote(others[0])
        x = quote(key)
        def literal(percent):
            return db.execute("SELECT quote(?)",(values[percent*len(values)//100],)).fetchone()[0]
        conditions = [f"{x} < {literal(10)}", f"{x} <= {literal(53)}",
                      f"{x} >= {literal(13)}",f"{x} = {literal(70)}",
                      f"{x} > {literal(21)} AND {x} <= {literal(87)}"]
        for cond in conditions:
            queries[f"SELECT count({y}),count(*) FROM {t} WHERE {cond}"] = None
    return list(queries)


def sources(z,records,added,manifest):
    for name,source,_ in databases(z,records):
        tables = list(source.execute("SELECT name FROM sqlite_schema WHERE type='table' "
                                     "AND name NOT LIKE 'sqlite_%' ORDER BY name"))
        for (table,) in tables:
            t = quote(table)
            n = source.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            if not 2048<=n<=50000:
                continue
            columns,indexes = describe(source,table)
            if len(columns)<2:
                continue
            keys = [col for col in columns if col in indexes]
            if added:
                keys = [col for col in columns if col not in indexes][:min(2,len(columns)-1)]
            if not keys:
                continue
            sqls = workload(source,table,columns,keys)
            if not sqls:
                continue
            label = name+"."+table
            info = {"rows":n,"keys":keys[:2],"queries":len(sqls),"ddl_ms":0}
            manifest[label] = info
            if not added:
                yield label,source,sqls
            else:
                # Only the in-memory copy gets new indexes. Each policy sees the same copy.
                with closing(sqlite3.connect(":memory:")) as db:
                    source.backup(db)
                    db.text_factory = source.text_factory
                    db.execute("PRAGMA trusted_schema=OFF")
                    start = time.perf_counter_ns()
                    for i,col in enumerate(keys):
                        db.execute(f"CREATE INDEX experiment_{i} ON {t}({quote(col)})")
                    info["ddl_ms"] = elapsed(start)
                    db.execute("PRAGMA query_only=ON")
                    yield label,db,sqls


def run(weights):
    from huggingface_hub import hf_hub_download
    from itertools import chain
    path = hf_hub_download("HAL-9001/spider-databases","spider_data.zip",repo_type="dataset")
    with open(path,"rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with zipfile.ZipFile(path) as z:
        # This index model learned from generated databases exclusively.
        records = {name:[] for split_name in ("train_spider.json","dev.json","test.json","train_others.json")
                   for name in split(z,split_name)}
        for label,added in [("existing",False),("new_index",True)]:
            manifest = {}
            rows = sources(z,records,added,manifest)
            first = next(rows,None)
            if first is not None:
                compare(chain([first],rows),weights,OUT/(label+".json"))
            save(OUT/(label+"_tables.json"),manifest)
            print(label,len(manifest),flush=True)
