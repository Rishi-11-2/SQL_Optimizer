"""Package the 100k-request SQLite rollup scale confirmation as a private CPU Kaggle script."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from .arrival_sources import PILOT, TEST, TRAIN

ROOT = Path(__file__).resolve().parents[1]
SLUG = 'sql-rollup-scale'
OWNER = 'rishichowdhury11/'
PROTOCOL_PATH = ROOT / 'results/sql_selector/rollup/scale/PROTOCOL.md'


def package(dest=None, sources_path=None, protocol_path=None):
    folder = Path(dest) if dest is not None else ROOT / 'kaggle/out' / SLUG
    folder.mkdir(exist_ok=True, parents=True)

    proto_file = Path(protocol_path) if protocol_path is not None else PROTOCOL_PATH
    if not proto_file.is_file():
        raise FileNotFoundError(f'frozen protocol file missing: {proto_file}')
    protocol_sha = hashlib.sha256(proto_file.read_bytes()).hexdigest()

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
    allowed = tuple(TEST)
    assert set(allowed).isdisjoint(PILOT)
    assert set(allowed).isdisjoint(TRAIN)
    missing = [
        name for name in allowed if name not in all_sources or 'numeric_sha' not in all_sources[name]
    ]
    if missing:
        raise ValueError(f'missing TEST source entries: {missing}')
    # Embed TEST site hashes only; never embed TRAIN or PILOT metadata.
    filtered_sources = {name: all_sources[name] for name in allowed}

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as arc:
        arc.writestr('sql_rewrite/__init__.py', '')
        for name in ('arrival', 'arrival_sources', 'fetch_pilot', 'rollup_pilot', 'rollup_scale'):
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
    from sql_rewrite.rollup_scale import scale
    scale({filtered_sources!r}, protocol_sha={protocol_sha!r})
"""
    compile(code, 'main.py', 'exec')
    (folder / 'main.py').write_text(code)
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    return folder, protocol_sha


if __name__ == '__main__':
    out, sha = package()
    print(f'packaged {out} protocol_sha={sha}')
