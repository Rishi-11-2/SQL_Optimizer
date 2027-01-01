"""BIRD dev, Li et al. (NeurIPS 2023), CC BY-NC 4.0. Research only.

https://bird-bench.github.io/ and https://huggingface.co/datasets/HAL-9001/bird-dev
"""
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import zipfile

SHA = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"
TRAIN = {"european_football_2","formula_1","financial","student_club"}


def member(archive,name):
    paths = [k for k in archive.namelist() if k.split("/")[-1]==name and "__MACOSX" not in k]
    if len(paths)!=1:
        raise ValueError((name,paths))
    return paths[0]


def stream(held=False,shard=None):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("HAL-9001/bird-dev","dev.zip",repo_type="dataset")
    with open(path,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Unexpected BIRD archive")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as outer:
        groups = defaultdict(dict)
        for r in json.loads(outer.read(member(outer,"dev.json"))):
            groups[r["db_id"]].setdefault(r["SQL"].strip(),r["question_id"])
        assert TRAIN <= groups.keys() and len(groups)==11
        seen = {q.casefold() for k in TRAIN for q in groups[k]}
        print("archive checked",len(groups),"databases",flush=True)
        bundle = Path(tmp)/"db.zip"
        with outer.open(member(outer,"dev_databases.zip")) as src,bundle.open("wb") as dst:
            shutil.copyfileobj(src,dst)
        with zipfile.ZipFile(bundle) as inner:
            for name,queries in sorted(groups.items()):
                if (name in TRAIN)==held:
                    continue
                if shard is not None and sorted(set(groups)-TRAIN).index(name)%2!=shard:
                    continue
                if held:
                    queries = {q:i for q,i in queries.items() if q.casefold() not in seen}
                path = Path(tmp)/"data.sqlite"
                with inner.open(member(inner,name+".sqlite")) as src,path.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
                with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA query_only=ON")
                    db.text_factory = lambda raw:raw.decode("utf-8","surrogateescape")
                    yield name,db,queries


def run():
    for name,db,queries in stream():
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")]
        counts = Counter()
        examples = {}
        for sql in queries:
            try:
                lines = [r[3] for r in db.execute("EXPLAIN QUERY PLAN "+sql)]
            except sqlite3.Error:
                counts["invalid"]+=1
                continue
            counts["join"+str(sql.upper().count("JOIN"))]+=1
            for tag in ("AUTOMATIC","INDEX ","CORRELATED","SCAN ","SEARCH "):
                if any(tag in r for r in lines):
                    counts[tag]+=1
                    examples.setdefault(tag,(sql,lines))
        print(name,len(queries),dict(counts),tables[:15],flush=True)
        for tag in ("AUTOMATIC","INDEX ","CORRELATED","SEARCH "):
            if tag in examples:
                print(str(examples[tag])[:620],flush=True)
