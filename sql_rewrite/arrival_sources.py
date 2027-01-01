"""Private Kaggle CPU inventory. Only numeric post fields survive the extraction."""
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

TRAIN = "3dprinting astronomy devops anime bioinformatics engineering economics chinese".split()
PILOT = "ham cogsci".split()
TEST = "boardgames chess gardening linguistics earthscience emacs aviation pets outdoors fitness".split()
URL = "https://seqlite.puny.engineering/2024-04-01/{}.stackexchange.com.sqlite.br"
OUT = Path("/kaggle/working")


def ingest(name):
    import brotli
    start = time.perf_counter()
    url = URL.format(name)
    raw = subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","75",url])
    con = sqlite3.connect(":memory:")
    try:
        con.deserialize(brotli.decompress(raw))
        con.execute("PRAGMA trusted_schema=OFF")
        con.execute("PRAGMA query_only=ON")
        assert con.execute("SELECT type FROM sqlite_master WHERE name='Posts'").fetchone()==("table",)
        rows = con.execute("SELECT Id, ParentId, Score, PostTypeId FROM Posts ORDER BY Id").fetchall()
        assert all(type(i)==int and (p is None or type(p)==int) and type(s)==type(k)==int
                   for i,p,s,k in rows)
        pairs = con.execute("SELECT count(*) FROM Posts a JOIN Posts p ON p.Id=a.ParentId "
                            "WHERE a.PostTypeId=2 AND p.PostTypeId=1").fetchone()[0]
    finally:
        con.close()
    assert pairs>=1200
    data=json.dumps(rows,separators=(",",":")).encode()
    (OUT/(name+".posts")).write_bytes(data)
    return dict(site=name,url=url,rows=len(rows),pairs=pairs,sha=hashlib.sha256(raw).hexdigest(),
                numeric_sha=hashlib.sha256(data).hexdigest(),seconds=time.perf_counter()-start)


def main():
    try:
        import brotli
    except ImportError:
        subprocess.check_call([sys.executable,"-m","pip","install","-q","brotli"])
    names = TRAIN+PILOT+TEST
    assert len(names)==len(set(names))==20
    result={}
    for name in names:
        try:
            result[name]=ingest(name)
            print(name,result[name]["rows"],result[name]["pairs"],flush=True)
        except Exception as exc:
            result[name]={"error":repr(exc)}
            print(name,repr(exc),flush=True)
    (OUT/"sources.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
