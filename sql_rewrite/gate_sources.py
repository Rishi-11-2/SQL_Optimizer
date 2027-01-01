"""Check public fixture catalogues and digest SQLite files on the worker."""
from contextlib import closing
import hashlib,json,re,sqlite3,tempfile
from pathlib import Path
from urllib.parse import urljoin

from .plan_model import quote

def fetch(url):
    import requests
    resp = requests.get(url,timeout=90)
    resp.raise_for_status()
    return resp.content


def run():
    sources = {}
    for name in ("chinook","northwind","sakila","employees","adventureworks","pubs"):
        try:
            home = f"https://{name}.demodb.dev/downloads/"
            html = fetch(home).decode()
            urls = [urljoin(home,u) for u in re.findall(r'href=["\x27]([^"\x27]+)',html)
                    if u.lower().endswith((".sqlite",".sqlite3",".db"))]
            print(name,urls[:1],flush=True)
            if not urls:
                continue
            data = fetch(urls[0])
            assert data.startswith(b"SQLite format 3")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"sample.sqlite"
                path.write_bytes(data)
                with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
                    db.execute("pragma trusted_schema=off")
                    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'") if not r[0].startswith("sqlite_")]
                    sizes = {t:db.execute(f"select count(*) from {quote(t)}").fetchone()[0] for t in tables}
                    fk = {t:len(list(db.execute(f"pragma foreign_key_list({quote(t)})"))) for t in tables}
                    print(name, len(tables),sum(fk.values()),[(k,sizes[k],v) for k,v in fk.items() if v][:16],flush=True)
                    sources[name] = dict(url=urls[0],sha=hashlib.sha256(data).hexdigest(),sizes=sizes,fk=fk)
        except Exception as exc:
            print(name,type(exc).__name__,str(exc)[:140],flush=True)
    Path("/kaggle/working/sources.json").write_text(json.dumps(sources))
