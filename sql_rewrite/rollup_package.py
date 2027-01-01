"""Package the SQLite grouped prefix rollup pilot as a private no-internet CPU script."""
import base64
import io
import json
from pathlib import Path
import zipfile

from .arrival_sources import PILOT, TEST, TRAIN

ROOT = Path(__file__).resolve().parents[1]
SLUG = 'sql-rollup-pilot'
OWNER = 'rishichowdhury11/'


def package(dest=None, sources_path=None):
    folder = Path(dest) if dest is not None else ROOT / 'kaggle/out' / SLUG
    folder.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        id=OWNER + SLUG,
        title=SLUG.replace('-', ' '),
        code_file='main.py',
        language='python',
        kernel_type='script',
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
        kernel_sources=[OWNER + 'sql-arrival-data'],
        dataset_sources=[],
        competition_sources=[],
        model_sources=[],
    )
    src_file = (
        Path(sources_path)
        if sources_path is not None
        else ROOT / 'results/sql_selector/arrival/data/sources.json'
    )
    all_sources = json.loads(src_file.read_text())
    allowed = tuple(PILOT)
    assert set(allowed).isdisjoint(TEST)
    assert set(allowed).isdisjoint(TRAIN)
    missing = [
        name for name in allowed if name not in all_sources or 'numeric_sha' not in all_sources[name]
    ]
    if missing:
        raise ValueError(f'missing PILOT source entries: {missing}')
    # Embed PILOT site hashes only; never embed TRAIN or TEST metadata.
    filtered_sources = {name: all_sources[name] for name in allowed}

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as arc:
        arc.writestr('sql_rewrite/__init__.py', '')
        for name in ('arrival', 'arrival_sources', 'fetch_pilot', 'rollup_pilot'):
            path = Path('sql_rewrite') / (name + '.py')
            arc.write(ROOT / path, str(path))
    data = base64.b64encode(buffer.getvalue()).decode()
    code = f"""import base64, io, os, sys, tempfile, zipfile
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({data!r}))) as archive:
        archive.extractall(root)
    sys.path.insert(0, root)
    from sql_rewrite.rollup_pilot import pilot
    pilot({filtered_sources!r})
"""
    compile(code, 'main.py', 'exec')
    (folder / 'main.py').write_text(code)
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    return folder


if __name__ == '__main__':
    out = package()
    print(f'packaged {out}')
