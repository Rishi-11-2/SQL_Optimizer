"""Inventory ordinary tabular data, with no optimization measurements."""
import csv,hashlib,io,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE="https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
def fetch(url):
    import requests
    for i in range(3):
        try:
            r=requests.get(url,timeout=45)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i==2:
                raise

def run(payload):
    try:
        rev=json.loads(fetch("https://api.github.com/repos/vincentarelbundock/Rdatasets/commits/master"))["sha"]
    except Exception:
        rev="master"
    print(rev,flush=True)
    rows=list(csv.DictReader(io.StringIO(fetch(BASE+rev+"/datasets.csv").decode())))
    print(rows[0],flush=True)
    out=[]
    for r in rows:
        if 1200<=int(r["Rows"])<=32000 and 6<=int(r["Cols"])<=50 and int(r.get("n_numeric",4))>=3:
            out.append([r["Package"],r["Item"],r["Rows"],r["Title"]])
    print(len(out),out[:3],flush=True)
    Path("/kaggle/working/data.json").write_text(json.dumps(dict(rev=rev,data=out)))
