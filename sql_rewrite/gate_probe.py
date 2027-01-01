"""Read only the source formats and database sizes before freezing the policy."""
import sqlite3
import zipfile
from pathlib import Path
import tempfile

def run():
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    for repo in ("seeklhy/SynSQL-2.5M","iNeil77/SynSQL-2.5M"):
        info = HfApi().dataset_info(repo,files_metadata=True)
        files = {f.rfilename:f.size for f in info.siblings}
        print(repo,info.sha,len(files),list(files.items())[:4],flush=True)
        if "databases.zip" in files:
            path = hf_hub_download(repo,"databases.zip",repo_type="dataset",revision=info.sha)
            with zipfile.ZipFile(path) as z:
                names = [k for k in z.namelist() if k.endswith(".sqlite")]
                print(len(names),z.namelist()[:4],flush=True)
                with tempfile.TemporaryDirectory() as tmp:
                    for name in names[::max(1,len(names)//12)]:
                        p = Path(tmp)/"db.sqlite"
                        p.write_bytes(z.read(name))
                        with sqlite3.connect(p.as_uri()+"?immutable=1&mode=ro",uri=True) as db:
                            db.execute("pragma trusted_schema=off")
                            tables = [r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")]
                            print(name,[db.execute('SELECT COUNT(*) FROM "'+t.replace('"','""')+'"').fetchone()[0] for t in tables[:15]],flush=True)
                        db.close()
        else:
            p = hf_hub_download(repo,next(k for k in files if k.endswith(".parquet")),repo_type="dataset",revision=info.sha)
            f = pq.ParquetFile(p)
            print(f.schema_arrow.names,f.metadata.num_rows,flush=True)
            rows=next(f.iter_batches(1000,columns=["sql","db_id"])).to_pylist()
            print(len(set(r["db_id"] for r in rows)),sum("JOIN" in r["sql"].upper() for r in rows),rows[0]["db_id"],flush=True)
