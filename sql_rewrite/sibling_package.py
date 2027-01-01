"""Package the three-way join pilot as a private CPU script without internet."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package():
    slug = 'sql-sibling-pilot'
    folder = ROOT/'kaggle/out'/slug
    folder.mkdir(exist_ok=True, parents=True)
    owner = 'rishichowdhury11/'
    metadata = dict(id=owner+slug, title='sql sibling pilot', code_file='main.py',
                    language='python', kernel_type='script', is_private=True, enable_gpu=False,
                    enable_internet=False, kernel_sources=[owner+'sql-arrival-data'],
                    dataset_sources=[], competition_sources=[], model_sources=[])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as arc:
        arc.writestr('sql_rewrite/__init__.py', '')
        for name in ('arrival', 'arrival_sources', 'sibling', 'sibling_stats'):
            path = Path('sql_rewrite')/(name+'.py')
            arc.write(ROOT/path, str(path))
    data = base64.b64encode(buffer.getvalue()).decode()
    sources = json.loads((ROOT/'results/sql_selector/arrival/data/sources.json').read_text())
    code = f"""import base64,io,sys,tempfile,zipfile
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({data!r}))) as archive:
        archive.extractall(root)
    sys.path.insert(0,root)
    from sql_rewrite.sibling import pilot
    pilot({sources!r})
"""
    compile(code, 'main.py', 'exec')
    (folder/'main.py').write_text(code)
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))


if __name__ == '__main__':
    package()
