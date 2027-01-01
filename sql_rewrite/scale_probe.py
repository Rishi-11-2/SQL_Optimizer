"""Inspect public dataset catalogues and storage formats on Kaggle."""
from pathlib import Path
import json


def run():
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    sources = {}
    for repo in ("trl-lab/SQaLe-2-text-to-SQL-Queries","trl-lab/SQaLe-2-text-to-SQL-Schemas",
                 "trl-lab/SQaLe-text-to-SQL-dataset","seeklhy/SynSQL-2.5M"):
        try:
            info = HfApi().dataset_info(repo,files_metadata=True)
            files = {f.rfilename:f.size for f in info.siblings}
            print(repo,info.sha,len(files),sum(files.values()),list(files.items())[:7],flush=True)
            sources[repo] = dict(revision=info.sha,files=files)
            parq = [k for k in files if k.endswith(".parquet") and files[k]<600_000_000]
            if parq:
                name = min(parq,key=files.get)
                path = hf_hub_download(repo,name,repo_type="dataset",revision=info.sha)
                p = pq.ParquetFile(path)
                print(p.schema_arrow.names,p.metadata.num_rows,flush=True)
                r = next(p.iter_batches(1)).to_pylist()[0]
                print({k:str(v)[:85] for k,v in r.items() if "id" in k or "sqlite" in k or k=="sql"},flush=True)
                if repo.endswith("Queries"):
                    for q in next(p.iter_batches(12,columns=["sql"])).to_pylist():
                        print(q["sql"][:200],flush=True)
        except Exception as e:
            print(repo,type(e).__name__,str(e)[:220],flush=True)
    Path("/kaggle/working/sources.json").write_text(json.dumps(sources))
