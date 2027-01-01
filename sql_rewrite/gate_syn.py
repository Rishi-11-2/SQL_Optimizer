"""External replication on published single-block joins, selected before scoring."""
from collections import defaultdict, Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
import random
import re
import sqlite3
import tempfile
import zipfile

from .gate_eval import OUT, checksum, measure
from .transfer_data import signature

DATA = "cca2c84cc3b41afa6b51534762a6a3a4a420baca"
QUERIES = "56fed46215366defbbc3d7d13064349bbd990a8f"
SHARDS = (0,12,25)


def candidates(members):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    seen = {}
    for j in SHARDS:
        p = hf_hub_download("iNeil77/SynSQL-2.5M",f"data/train-{j:05d}-of-00026.parquet",
                            repo_type="dataset",revision=QUERIES)
        offset = 0
        for batch in pq.ParquetFile(p).iter_batches(2048,columns=["db_id","sql"]):
            for row in batch.to_pylist():
                offset += 1
                q = (row["sql"] or "").strip()
                if row["db_id"] not in members or len(q)>4096:
                    continue
                if not re.match(r"SELECT\b",q,re.I) or not re.search(r"\bJOIN\b",q,re.I):
                    continue
                if len(re.findall(r"\bSELECT\b",q,re.I))!=1:
                    continue
                seen.setdefault(signature(q),(row["db_id"],f"{j}-{offset}",q))
        print("shard",j,offset,len(seen),flush=True)
    groups = defaultdict(list)
    for h in sorted(seen)[:110000]:
        db,i,q = seen[h]
        groups[db].append((i,q))
    if len(seen)<100000:
        raise ValueError("insufficient eligible queries")
    return groups,len(seen)


def run(payload):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("seeklhy/SynSQL-2.5M","databases.zip",repo_type="dataset",revision=DATA)
    w = payload["model"]
    out = dict(weights=checksum(w),sqlite=sqlite3.sqlite_version,shards=SHARDS,data=DATA,queries=QUERIES)
    total = Counter()
    rng = random.Random(1551)
    with zipfile.ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        members = {Path(n).stem:n for n in z.namelist() if n.endswith(".sqlite") and z.getinfo(n).file_size}
        groups,out["eligible"] = candidates(members)
        out["databases"] = len(groups)
        print(out,flush=True)
        p = Path(tmp)/"input.db"
        with gzip.open(OUT/"rows-syn.jsonl.gz","wt",compresslevel=2) as sink:
            for i,name in enumerate(sorted(groups)):
                p.write_bytes(z.read(members[name]))
                with closing(sqlite3.connect(p.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA query_only=ON")
                    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,1000000)
                    total.update(measure(db,w,rng,groups[name],sink,name))
                if i%500==0:
                    print(i,dict(total),flush=True)
    out["parts"] = dict(total)
    print(out,flush=True)
    (OUT/"manifest.json").write_text(json.dumps(out,indent=2))
