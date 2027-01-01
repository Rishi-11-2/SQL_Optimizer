"""Build private Kaggle CPU scripts, binding inventory and model hashes at submission."""
import os
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile


def build(stage):
    owner = os.environ.get("KAGGLE_OWNER", "rishichowdhury11").rstrip("/") + "/"
    root=Path(__file__).resolve().parents[1]
    result=root/'results/sql_selector/arrival'
    slug='sql-arrival-'+stage
    dest=root/'kaggle/out'/slug
    dest.mkdir(exist_ok=True, parents=True)
    kernels=[] if stage=='data' else [owner+'sql-arrival-data']
    if stage=='test':
        kernels.append(owner+'sql-arrival-train')
    meta=dict(id=owner+slug,title=slug.replace('-',' '),code_file="main.py",
              kernel_type="script",language="python",is_private=True,enable_gpu=False,
              enable_internet=stage=='data',dataset_sources=[],kernel_sources=kernels,
              model_sources=[],competition_sources=[])
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    if stage=='data':
        code=(root/'sql_rewrite/arrival_sources.py').read_text()
    else:
        assert stage in ('train','test')
        entry='training' if stage=='train' else 'evaluate'
        modules=['arrival_sources','arrival','arrival_'+stage]
        if stage=='test':
            modules.append('arrival_audit')
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as arc:
            arc.writestr("sql_rewrite/__init__.py","")
            for m in modules:
                src=Path('sql_rewrite')/(m+'.py')
                arc.write(root/src,str(src))
        payload=base64.b64encode(buf.getvalue()).decode()
        sources=json.loads((result/'data/sources.json').read_text())
        policy_hashes={a:hashlib.sha256((result/'train'/(a+'.policy')).read_bytes()).hexdigest()
                       for a in ('rule','model','real')} if stage=='test' else {}
        code=f"""import base64,io,sys,zipfile,tempfile,os
from pathlib import Path
root=tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as z:
    z.extractall(root)
sys.path.insert(0,root)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
import sql_rewrite.arrival_{stage} as trial
trial.PINNED={policy_hashes!r}
trial.{entry}({sources!r})
"""
    compile(code,'main.py','exec')
    (dest/'main.py').write_text(code)


if __name__=='__main__':
    build(sys.argv[1])
