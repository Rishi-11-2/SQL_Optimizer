"""Package the cheap-inference sibling follow-up as a private no-network CPU script."""
import base64
import io
import json
from pathlib import Path
import zipfile

from .arrival_sources import PILOT, TRAIN

ROOT = Path(__file__).resolve().parents[1]


def package():
    slug = 'sql-sibling-lite'
    folder = ROOT / 'kaggle/out' / slug
    folder.mkdir(exist_ok=True, parents=True)
    owner = 'rishichowdhury11/'
    metadata = dict(
        id=owner + slug,
        title='sql sibling lite',
        code_file='main.py',
        language='python',
        kernel_type='script',
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
        kernel_sources=[owner + 'sql-arrival-data'],
        dataset_sources=[],
        competition_sources=[],
        model_sources=[],
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as arc:
        arc.writestr('sql_rewrite/__init__.py', '')
        for name in ('arrival', 'arrival_sources', 'sibling', 'sibling_stats', 'sibling_lite'):
            path = Path('sql_rewrite') / (name + '.py')
            arc.write(ROOT / path, str(path))
    data = base64.b64encode(buffer.getvalue()).decode()
    all_sources = json.loads((ROOT / 'results/sql_selector/arrival/data/sources.json').read_text())
    # Exclude TEST sites from the packaged manifest entirely.
    sources = {k: all_sources[k] for k in TRAIN + PILOT}
    code = f"""import base64,io,sys,tempfile,zipfile
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({data!r}))) as archive:
        archive.extractall(root)
    sys.path.insert(0,root)
    from sql_rewrite.sibling_lite import pilot_lite
    pilot_lite({sources!r})
"""
    compile(code, 'main.py', 'exec')
    (folder / 'main.py').write_text(code)
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    return folder


if __name__ == '__main__':
    print(package())
