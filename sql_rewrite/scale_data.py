"""Deterministic sampling of external SQaLe-2 SQL and schema shards."""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path

QREV = "85fc905c3484f9d197ee8736d672a7d0e4903fc6"
SREV = "091b1a9e946dec386470c7dc381af166d2b41c38"
REPO = "trl-lab/SQaLe-2-text-to-SQL-"
OUT = Path("/kaggle/working")


def file(kind,split,j=0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rev = QREV if kind=="Queries" else SREV
    count = 16 if split=="train" and kind=="Schemas" else 1
    path = hf_hub_download(REPO+kind,f"data/{split}-{j:05d}-of-{count:05d}.parquet",
                           repo_type="dataset",revision=rev)
    return pq.ParquetFile(path)


def queries():
    seen = set()
    for split in ("test","train"):
        f = file("Queries",split)
        for batch in f.iter_batches(2048,columns=["schema_id","question_id","sql","difficulty"]):
            for r in batch.to_pylist():
                q = r["sql"].strip()
                h = hashlib.sha256(" ".join(q.casefold().split()).encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                yield r["schema_id"],r["question_id"],q,h,r["difficulty"]


def run():
    r = next(file("Schemas","test").iter_batches(1)).to_pylist()[0]
    print("DDL",repr(r["full_schema"][:1000]),"data",repr(r["schema_content"][:420]),flush=True)
    counts = Counter()
    for sid,qid,q,h,d in queries():
        counts["all"]+=1
        if re.search(r"\bJOIN\b",q,re.I):
            counts["joins"]+=1
            if len(re.findall(r"\bSELECT\b",q,re.I))==1:
                counts["single"]+=1
    print(counts,flush=True)
    (OUT/"counts.json").write_text(json.dumps(counts))
