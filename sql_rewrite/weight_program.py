"""A fixed, gradient-free GGUF edit discouraging redundant CTEs and SQL comments."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .run import main
from .workload import CASES, Case

# Fixed before either arm sees results on these additional queries.
HOLDOUT = [
    Case("status_expression", "SELECT count(*) AS n FROM orders WHERE status || '' = 'returned'"),
    Case("customer_arithmetic", "SELECT sum(cents) AS s FROM orders WHERE customer_id + 0 = 4"),
    Case("exists_guard", "SELECT id FROM customers WHERE id=2"),
    Case("nullable_aggregate", "SELECT count(cents) AS n FROM orders WHERE status IS NULL"),
]


def edit(source, temp):
    import numpy as np
    from gguf import GGUFReader, GGMLQuantizationType as Q

    dest = temp / "lfm3-sql-edited.gguf"
    shutil.copyfile(source, dest)
    reader = GGUFReader(str(dest), mode="r+")
    tensors = {t.name: t for t in reader.tensors}
    head = tensors.get("output.weight") or tensors["token_embd.weight"]
    # Q6_K stores a single fp16 block multiplier at the end. Q4_K/Q5_K store
    # two fp16 multipliers at the beginning (scale and minimum).
    layouts = {Q.Q6_K: (210, 208, 1), Q.Q4_K: (144, 0, 2), Q.Q5_K: (176, 0, 2)}
    size, offset, count = layouts[head.tensor_type]
    vocab = reader.fields["tokenizer.ggml.tokens"]
    targets = {"WITH", "With", "with", "--", "/*"}
    rows = {}
    for index, part in enumerate(vocab.data):
        token = bytes(vocab.parts[part]).decode("utf-8")
        if token.lstrip("Ġ▁ ") in targets:
            rows[index] = token
    if not rows or head.data.shape[0] != len(vocab.data):
        raise RuntimeError("Unexpected GGUF vocabulary or output matrix layout")
    for index in rows:
        blocks = head.data[index].reshape(-1, size)
        scales = blocks[:, offset:offset+2*count].view("<f2")
        scales[:] = scales.astype(np.float32) * 0.82
    reader.data.flush()
    manifest = {"source": source.name, "tensor": head.name, "quantization": head.tensor_type.name,
                "scale": 0.82, "rows": rows}
    Path("/kaggle/working/weight_edit.json").write_text(json.dumps(manifest, indent=2))
    return dest


def experiment():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    work = Path("/kaggle/working")
    main(work / "stock_holdout", cases=HOLDOUT)
    main(work / "edited", weight_edit=edit, cases=[*HOLDOUT, *CASES])
