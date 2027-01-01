"""Package the final SQL learned-selector experiment as a private offline CPU script."""
import os
import base64
import io
import json
from pathlib import Path
import zipfile

from .arrival_sources import PILOT, TEST, TRAIN

ROOT = Path(__file__).resolve().parents[1]


def package():
    slug = 'sql-final-selector'
    folder = ROOT / 'kaggle/out' / slug
    folder.mkdir(exist_ok=True, parents=True)
    owner = os.environ.get("KAGGLE_OWNER", "rishichowdhury11").rstrip("/") + "/"
    metadata = dict(
        id=owner + slug,
        title='sql final selector',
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
        for name in (
            'arrival',
            'arrival_sources',
            'sibling',
            'sibling_stats',
            'sibling_lite',
            'final_selector',
        ):
            path = Path('sql_rewrite') / (name + '.py')
            arc.write(ROOT / path, str(path))
    data = base64.b64encode(buffer.getvalue()).decode('ascii')
    all_sources = json.loads((ROOT / 'results/sql_selector/arrival/data/sources.json').read_text())
    needed = TRAIN + PILOT + TEST
    assert len(needed) == len(set(needed)) == 20
    sources = {k: all_sources[k] for k in needed}
    code = f"""import base64, io, sys, tempfile, zipfile
with tempfile.TemporaryDirectory() as root:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({data!r}))) as archive:
        archive.extractall(root)
    sys.path.insert(0, root)
    from sql_rewrite.final_selector import run_experiment
    run_experiment({sources!r})
"""
    compile(code, 'main.py', 'exec')
    (folder / 'main.py').write_text(code)
    (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return folder


if __name__ == '__main__':
    print(package())
