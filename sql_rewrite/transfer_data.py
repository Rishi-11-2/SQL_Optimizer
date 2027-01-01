"""Pinned BIRD release. Inventory by size and query form, no SQL labels."""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .nested_corpus import download, REV

# Exclude every BIRD database used in earlier nested experiments from the
# unseen database evaluation, even if its non-nested SQL is new.
NEW = ("authors","bike_share_1","codebase_comments","donor","language_corpus",
       "menu","movie_platform","shooting","talkingdata","world_development_indicators")


def signature(sql):
    return hashlib.sha256(" ".join(sql.casefold().split()).encode()).hexdigest()


def groups():
    rows = json.loads(Path(download("train/train.json")).read_text())
    out = defaultdict(dict)
    for i,r in enumerate(rows):
        q = r["SQL"].strip()
        if re.search(r"\bJOIN\b",q,re.I) and len(re.findall(r"\bSELECT\b",q,re.I))==1:
            out[r["db_id"]].setdefault(signature(q),(i,q))
    return out


def corpus(names,exclude=()):
    data = groups()
    used = set(exclude)
    used.update(h for k,items in data.items() if k not in names for h in items)
    for name in names:
        queries = [(i,q) for h,(i,q) in data[name].items() if h not in used]
        used.update(data[name])
        if not queries:
            continue
        print("fetch",name,len(queries),flush=True)
        path = Path(download(f"train/train_databases/{name}/{name}.sqlite"))
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.text_factory = lambda b:b.decode("utf-8","surrogateescape")
            yield name,db,queries


def run():
    data = groups()
    print("count only", {k:len(data[k]) for k in NEW},flush=True)
    print("other",{k:len(v) for k,v in data.items() if k not in NEW},flush=True)
    Path("/kaggle/working/counts.json").write_text(json.dumps({k:len(v) for k,v in data.items()}))
