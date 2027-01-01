"""Select from explicitly licensed UCI sources only. Pin the bytes on first use."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,io,math,hashlib,json,re
OUT=Path("/kaggle/working")

def database(name,meta):
    from .cost_data import from_fields
    assert meta["license"]=="https://creativecommons.org/licenses/by/4.0/"
    sha,fields=dataset(meta["url"])
    assert sha==meta["sha"] and list(fields)==meta["cols"]
    return from_fields("uci_"+name,fields)


def split(catalog,names):
    return [str(k) for k in names if str(k) in catalog and catalog[str(k)]["n"]>=650]
# Separate source IDs, including related releases in the same split.
TRAIN=[1,9,15,17,19,27,29,30,32,42,45,50,52,53,58,59,60,62,73,78,80,89,94,109,110,121,124,144,159,161,162,165,186,189,193,236,242,275,291,292,294,296,320,327,332,342,350]
TEST=[360,372,374,379,381,390,397,401,409,445,447,451,458,462,468,471,477,485,492,497,502,514,519,544,560,563,571,572,697,760,770,773,848,857,863,878,880,887,891,925,942,951]

def get(url):
    import requests
    for _ in range(2):
        try:
            r=requests.get(url,timeout=20)
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            error=exc
    raise error

def dataset(url, *, raw=None, limit=3500):
    if raw is None:
        raw=get(url)
    f=csv.reader(io.StringIO(raw.decode("utf-8-sig",errors="replace")))
    headers=next(f)
    rows=[]
    for r in f:
        if len(r)==len(headers):
            rows.append(r)
        if len(rows)>=limit:
            break
    fields={}
    for j,h in enumerate(headers):
        col="f_"+re.sub("[^a-z0-9_]+","_",h.lower())[:38]+"_"+str(j)
        try:
            v=[float(r[j]) if r[j].strip() not in ("","?","NA","nan") else None for r in rows]
        except ValueError:
            continue
        if all(a is None or math.isfinite(a) for a in v) and len(set(v))>=10 and v.count(None)<len(v)*.1:
            fields[col]=v
    return hashlib.sha256(raw).hexdigest(),fields

def inspect(i):
    try:
        info=json.loads(get(f"https://archive.ics.uci.edu/api/dataset?id={i}"))["data"]
        url=info.get("data_url")
        if not url or not 650<=info["num_instances"]<=80000 or info["num_features"]>110:
            return
        page=get(info["repository_url"]).decode(errors="replace")
        if "creativecommons.org/licenses/by/4.0" not in page.lower():
            print("excluded",i,page[-200:] if i==1 else "",flush=True)
            return
        license="https://creativecommons.org/licenses/by/4.0/"
        sha,fields=dataset(url)
        if len(fields)<4:
            return
        print(i,info["name"],len(fields),flush=True)
        return dict(name=info["name"],sha=sha,license=license,url=url,doi=info.get("dataset_doi"),
                    n=len(next(iter(fields.values()))),cols=list(fields),authors=info.get("creators"))
    except Exception as e:
        print("skip",i,str(e)[:90],flush=True)

def run(payload):
    with ThreadPoolExecutor(4) as pool:
        data={str(i):m for i,m in zip(TRAIN+TEST,pool.map(inspect,TRAIN+TEST)) if m}
    print("eligible",len(data),flush=True)
    (OUT/"catalog.json").write_text(json.dumps(data,indent=2))
