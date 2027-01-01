"""Independent BIRD train-release databases. No database from the old dev suite."""
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

REPO = "prem-research/birdbench"
REV = "4d033eb86e648b20a6cad11fe1c51b46cc0e185d"
LIMIT = 256_000_000
DEV = {"cs_semester","retail_world","book_publishing_company","student_loan",
       "ice_hockey_draft","regional_sales","legislator","movie_3","trains",
       "hockey","shakespeare","app_store","college_completion","airline"}


def download(path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO,path,repo_type="dataset",revision=REV)


def records(limit=LIMIT):
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(REPO,revision=REV,files_metadata=True)
    names = {f.rfilename.split("/")[-2] for f in info.siblings if "train_databases/" in f.rfilename
             and f.rfilename.endswith(".sqlite") and f.size<=limit}
    assert DEV <= names
    rows = json.loads(Path(download("train/train.json")).read_text())
    groups = defaultdict(dict)
    for i,row in enumerate(rows):
        sql = row["SQL"].strip()
        if row["db_id"] in names and len(re.findall(r"\bSELECT\b",sql,re.I))>1:
            groups[row["db_id"]].setdefault(sql,i)
    return groups


def corpus(held,exclude=(),large=False):
    groups = records(1_600_000_000 if large else LIMIT)
    prior = set(records()) if large else DEV
    used = {re.sub(r"\s+"," ",q).casefold() for name in prior for q in groups[name]}
    for name,queries in sorted(groups.items()):
        if (name in prior)==held:
            continue
        if held:
            queries = {q:i for q,i in queries.items() if re.sub(r"\s+"," ",q).casefold() not in used and
                       hashlib.sha256(q.encode()).hexdigest() not in exclude}
        if not queries:
            continue
        path = Path(download(f"train/train_databases/{name}/{name}.sqlite"))
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.text_factory = lambda b:b.decode("utf-8","surrogateescape")
            yield name,db,queries


def run():
    from .plan_model import plan
    for name,db,queries in corpus(False):
        stats = Counter()
        for q in queries:
            try:
                details = " ".join(plan(db,q))
            except sqlite3.Error:
                stats["invalid"]+=1
                continue
            for key in ("CORRELATED","LIST SUBQUERY","CO-ROUTINE","SCALAR SUBQUERY","MATERIALIZE","AUTOMATIC"):
                if key in details:
                    stats[key]+=1
        print(name,len(queries),dict(stats),next(iter(queries))[:330],flush=True)
