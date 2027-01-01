"""Weight-space extrapolation (ExPO) of LFM3-1.7B for the SQL rewrite benchmark.

    theta(alpha) = theta_post + alpha * (theta_post - theta_base)

theta_post is LiquidAI/LFM3-1.7B; theta_base is LiquidAI/LFM3-1.7B-Base, with identical architecture. Extrapolating
past the post-trained weights, away from the base, amplifies whatever post-training changed, including
instruction-following. This is Zheng et al., "Weak-to-Strong Extrapolation Expedites Alignment" (2024), applied to
base -> post-trained. No gradients, data or labels are used, so nothing here is fitted to the SQL workload.

Everything below was fixed before any run: the alphas, the tensor set, the holdout queries and the decision rule.

Arms. All use the unchanged harness (run.main through its weight_edit hook): same prompt, sampling, llama-server
b11960, evaluator and controls. The publisher arm runs first because it needs no conversion.
  publisher    Liquid's own Q4_K_M, identical to the v1/v2 runs, linking this run to earlier results
  control      LFM3-1.7B safetensors -> convert_hf_to_gguf (b11960, bf16) -> llama-quantize Q4_K_M
  expo_-0.10   the same path, alpha = -0.10: noise control (moves toward Base by the same delta norm as +0.10)
  expo_0.10    the same path, alpha = 0.10
  expo_0.25    the same path, alpha = 0.25
The edited arms differ from `control` only in their weights; `publisher` differs in quantization provenance as well.

Decision rule. N = 16 single samples at a fixed seed, and any weight change flips some samples, so small differences
are noise. An alpha > 0 counts as an improvement over `control` only if both hold:
  (a) it gains accepted rewrites without adding rejected ones, or cuts failures (rejected + truncated +
      invalid_format + timing_error) by at least 3 cases without losing an accepted case;
  (b) expo_-0.10 does not show a change of the same sign and similar size, which would mean perturbation, not
      direction.
Every per-case pair is reported either way.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .run import main as harness
from .weight_program import HOLDOUT as ASTRA_HOLDOUT
from .workload import CASES, Case

INSTRUCT = ("LiquidAI/LFM3-1.7B", "f382538cba9c99c6706a608e91c567c7b530b751")
BASE = ("LiquidAI/LFM3-1.7B-Base", "52affabf8b04f9e77dda82287582feff984472a0")
LLAMA_TAG = "b11960"
ALPHAS = (-0.10, 0.10, 0.25)  # -0.10 is the noise control
TENSORS = "all"  # every tensor, including the tied embedding/output matrix and the norms

# Fixed before any arm saw them; disjoint from CASES and from Astra's HOLDOUT.
NEW_HOLDOUT = [
    Case("year_prefix", "SELECT count(*) AS n FROM orders WHERE substr(ordered_on, 1, 4) = '2023'"),
    Case("like_month", "SELECT sum(cents) AS total FROM orders WHERE ordered_on LIKE '2025-07%'"),
    Case("count_positive", """SELECT c.id FROM customers c
WHERE (SELECT count(*) FROM orders o WHERE o.customer_id = c.id) > 0"""),
    Case("distinct_new", "SELECT DISTINCT o.customer_id FROM orders o WHERE o.status = 'new'"),
    Case("latest_order", """SELECT c.id, (SELECT max(o.ordered_on) FROM orders o WHERE o.customer_id = c.id) AS last_order
FROM customers c ORDER BY c.id""", True),
    Case("coalesce_status", "SELECT count(*) AS n FROM orders WHERE coalesce(status, 'none') = 'paid'"),
]
EVAL_CASES = [*CASES, *ASTRA_HOLDOUT, *NEW_HOLDOUT]
FAILURES = ("rejected", "truncated", "invalid_format", "timing_error")

WORK = Path("/tmp/expo")
OUT = Path("/kaggle/working/expo")


def sh(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def download(repo, revision, dest):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=revision, local_dir=dest,
                                  allow_patterns=["*.json", "*.jinja", "*.py", "model.safetensors"]))


def extrapolate(post_dir, base_dir, alpha, dest):
    """Write theta_post + alpha * (theta_post - theta_base) as a full checkpoint directory. Returns size statistics."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dest.mkdir(parents=True)
    for f in post_dir.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, dest / f.name)
    out, sq_delta, sq_post = {}, 0.0, 0.0
    with safe_open(post_dir / "model.safetensors", "pt") as post, safe_open(base_dir / "model.safetensors", "pt") as base:
        if set(post.keys()) != set(base.keys()):
            raise RuntimeError(f"tensor names differ: {sorted(set(post.keys()) ^ set(base.keys()))[:5]}")
        for name in post.keys():
            p, b = post.get_tensor(name), base.get_tensor(name)
            if p.shape != b.shape:
                raise RuntimeError(f"{name}: shape {tuple(p.shape)} vs {tuple(b.shape)}")
            delta = p.float() - b.float()
            sq_delta += float(delta.square().sum())
            sq_post += float(p.float().square().sum())
            out[name] = (p.float() + alpha * delta).to(p.dtype).contiguous()
    save_file(out, str(dest / "model.safetensors"), metadata={"format": "pt"})
    return {"alpha": alpha, "tensors": len(out), "relative_delta_norm": (sq_delta / sq_post) ** 0.5}


def quantized(hf_dir, name, llama_src, quantize):
    """convert_hf_to_gguf (bf16) then llama-quantize Q4_K_M, the same path for every arm."""
    gguf_dir = WORK / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    bf16, q4 = gguf_dir / f"{name}-bf16.gguf", gguf_dir / f"{name}-Q4_K_M.gguf"
    sh(sys.executable, llama_src / "convert_hf_to_gguf.py", hf_dir, "--outtype", "bf16", "--outfile", bf16)
    sh(quantize, bf16, q4, "Q4_K_M")
    bf16.unlink()
    return q4


def tensor_types(path, llama_src):
    sys.path.insert(0, str(llama_src / "gguf-py"))
    from gguf import GGUFReader
    return {t.name: t.tensor_type.name for t in GGUFReader(str(path)).tensors}


def summarize(arms):
    table, counts = [], {}
    for arm, report in arms.items():
        rows = {r["name"]: r["status"] for r in (report or {}).get("cases", [])}
        statuses = [rows.get(c.name, "missing") for c in EVAL_CASES]
        counts[arm] = {"accepted": statuses.count("accepted"),
                       "passed_equivalence": statuses.count("accepted") + statuses.count("no_reliable_gain"),
                       "kept": statuses.count("kept"),
                       "failures": sum(statuses.count(s) for s in FAILURES),
                       "missing": statuses.count("missing")}
    for c in EVAL_CASES:
        table.append({"case": c.name, **{arm: next((r["status"] for r in (rep or {}).get("cases", [])
                                                    if r["name"] == c.name), "missing")
                                         for arm, rep in arms.items()}})
    return {"counts": counts, "per_case": table}


def provenance(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return {"gguf": str(path), "sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def evaluate_arm(arm, model_path, reports, manifest):
    edit = None if model_path is None else (lambda source, temp, path=model_path: path)
    try:
        harness(OUT / arm, weight_edit=edit, cases=EVAL_CASES)
    except Exception as err:  # keep the other arms; the harness has already saved its incomplete report
        manifest["arms"].setdefault(arm, {})["eval_error"] = f"{type(err).__name__}: {str(err)[-500:]}"
        print(arm, "failed:", type(err).__name__, str(err)[-500:], flush=True)
    path = OUT / arm / "sql_rewrite_report.json"
    reports[arm] = json.loads(path.read_text()) if path.exists() else None
    (OUT / "summary.json").write_text(json.dumps({"manifest": manifest, **summarize(reports)}, indent=2))


def experiment():
    sh(sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "sentencepiece", "protobuf", "safetensors")
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"method": "ExPO extrapolation theta_post + alpha*(theta_post - theta_base)", "instruct": INSTRUCT,
                "base": BASE, "alphas": ALPHAS, "tensors": TENSORS, "llama_cpp": LLAMA_TAG,
                "cases": {c.name: {"sql": c.sql, "ordered": c.ordered} for c in EVAL_CASES}, "arms": {}}
    reports = {}

    # 1. Publisher baseline first: needs no conversion, so a build failure below still leaves a 16-case baseline.
    from huggingface_hub import hf_hub_download
    publisher = hf_hub_download("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf",
                                revision="cd0c74c575b5c416f3011b5b4c298077f26ca8c2")
    manifest["arms"]["publisher"] = provenance(publisher)
    evaluate_arm("publisher", None, reports, manifest)

    # 2. Toolchain: llama.cpp source at the pinned tag (converter + gguf-py), release binaries for llama-quantize.
    import transformers
    manifest["transformers"] = transformers.__version__
    llama_src = WORK / "llama.cpp"
    sh("git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, "https://github.com/ggml-org/llama.cpp", llama_src)
    release = WORK / "release"
    archive = WORK / f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
    sh("curl", "-fLsS", "--retry", "3", "-o", archive,
       f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz")
    shutil.unpack_archive(archive, release)
    quantize = next(release.rglob("llama-quantize"))
    quantize.chmod(0o755)
    post_dir = download(*INSTRUCT, WORK / "post")

    # 3. Control: the same conversion path as every edited arm. If it fails, no edited arm is comparable.
    models = {}
    try:
        t = time.monotonic()
        models["control"] = quantized(post_dir, "control", llama_src, quantize)
        manifest["arms"]["control"] = {**provenance(models["control"]), "build_s": round(time.monotonic() - t)}
        ours, theirs = tensor_types(models["control"], llama_src), tensor_types(publisher, llama_src)
        manifest["control_matches_publisher_quant_types"] = ours == theirs
        manifest["quant_type_differences"] = {k: [ours.get(k), theirs.get(k)] for k in sorted(set(ours) | set(theirs))
                                              if ours.get(k) != theirs.get(k)}
    except Exception as err:
        manifest["arms"]["control"] = {"build_error": f"{type(err).__name__}: {str(err)[-1500:]}"}
        (OUT / "summary.json").write_text(json.dumps({"manifest": manifest, **summarize(reports)}, indent=2))
        print("control build failed; skipping all edited arms:", err, flush=True)
        return

    # 4. Edited arms, each built independently.
    base_dir = download(*BASE, WORK / "base")
    for alpha in ALPHAS:
        name = f"expo_{alpha:.2f}"
        try:
            t = time.monotonic()
            stats = extrapolate(post_dir, base_dir, alpha, WORK / name)
            models[name] = quantized(WORK / name, name, llama_src, quantize)
            manifest["arms"][name] = {**stats, **provenance(models[name]), "build_s": round(time.monotonic() - t)}
            print(name, stats, flush=True)
        except Exception as err:
            manifest["arms"][name] = {"build_error": f"{type(err).__name__}: {str(err)[-1500:]}"}
            print(name, "build failed:", err, flush=True)
        finally:
            shutil.rmtree(WORK / name, ignore_errors=True)
    shutil.rmtree(base_dir, ignore_errors=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 5. Evaluate control and every edited arm that built.
    for arm in ("control", *[f"expo_{a:.2f}" for a in ALPHAS]):
        if arm in models:
            evaluate_arm(arm, models[arm], reports, manifest)
    print(json.dumps(summarize(reports)["counts"], indent=2), flush=True)


def package(owner, slug="lfm3-sql-expo"):
    """Bundle sql_rewrite/*.py into kaggle/out/<slug> (CPU kernel, internet on). Does not push."""
    import base64
    import io
    import zipfile
    src = Path(__file__).resolve().parent
    dest = src.parent / "kaggle" / "out" / slug
    dest.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(src.glob("*.py")):
            bundle.writestr("sql_rewrite/" + p.name, p.read_bytes())
    payload = base64.b64encode(buf.getvalue()).decode()
    (dest / "main.py").write_text(
        "# Generated by sql_rewrite.extrapolate.package\n"
        "import base64, io, sys, tempfile, zipfile\n"
        "with tempfile.TemporaryDirectory() as temp:\n"
        f"    zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))).extractall(temp)\n"
        "    sys.path.insert(0, temp)\n"
        "    from sql_rewrite.extrapolate import experiment\n"
        "    experiment()\n")
    (dest / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug}", "title": slug, "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": [],
        "model_sources": []}, indent=2))
    return dest


if __name__ == "__main__":
    print(package(os.environ.get("KAGGLE_OWNER", "rishi11111111")))
