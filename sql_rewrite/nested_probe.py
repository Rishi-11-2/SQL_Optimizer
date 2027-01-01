"""Inspect old slow-query plans and availability of separate published corpora."""
from collections import Counter
import json

from .bird_data import stream
from .plan_model import plan
from .spider_benchmark import OUT,save


def run():
    from huggingface_hub import HfApi,hf_hub_download
    for repo in ("prem-research/birdbench","Emulated-Inc/text-to-sql-with-evidence-training-pool"):
        try:
            info = HfApi().dataset_info(repo,files_metadata=True)
            dbs = {f.rfilename:f.size for f in info.siblings if f.rfilename.endswith(".sqlite") and "train_databases/" in f.rfilename}
            files = [f.rfilename for f in info.siblings if f.rfilename.endswith("/train.json") and ("bird" in f.rfilename or "train/" in f.rfilename)]
            print(repo,info.sha,len(dbs),files,list(dbs.items())[:2],flush=True)
            if dbs and files:
                path = hf_hub_download(repo,files[0],repo_type="dataset",revision=info.sha)
                data = json.load(open(path))
                print(len(data),list(data[0]),flush=True)
                if "SQL" not in data[0]:
                    continue
                counts = Counter(r["db_id"] for r in data if r["SQL"].upper().count("SELECT")>1)
                save(OUT/"catalogue.json",dict(repo=repo,revision=info.sha,queries=files[0],
                    files=dbs,nested=counts))
                print("nested",sum(counts.values()),len(counts),flush=True)
                break
        except Exception as exc:
            print(repo,type(exc).__name__,str(exc)[:220],flush=True)
    for name,db,queries in stream(True):
        for sql,idx in queries.items():
            if idx in (518,701):
                print(idx,sql,plan(db,sql),flush=True)
