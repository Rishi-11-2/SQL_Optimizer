"""Stock publisher GGUF on llama.cpp CPU. No training and no model-generated code execution."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from .workload import CONTRACT, SCHEMA

MODEL = "LiquidAI/LFM3-1.7B-GGUF"
WEIGHTS = "LFM3-1.7B-Q4_K_M.gguf"
MODEL_REVISION = "cd0c74c575b5c416f3011b5b4c298077f26ca8c2"
LLAMA_TAG = "b11960"

def fetch_json(url):
    with urllib.request.urlopen(url,timeout=30) as resp:
        return json.load(resp)

def binary(tmp):
    # Prefer the official CPU release. Build the same revision if the host cannot run it.
    try:
        release = fetch_json("https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + LLAMA_TAG)
        asset = next(a for a in release["assets"] if a["name"].endswith(("-bin-ubuntu-x64.tar.gz","-bin-ubuntu-x64.zip")))
        archive = tmp / asset["name"]
        urllib.request.urlretrieve(asset["browser_download_url"],archive)
        shutil.unpack_archive(archive,tmp/"release")
        server = next((tmp/"release").rglob("llama-server"))
        server.chmod(0o755)
        subprocess.run([server,"--version"],check=True,timeout=30)
        return server
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as err:
        print("Building pinned CPU runtime:", type(err).__name__,flush=True)
    src = tmp/"llama.cpp"
    subprocess.run(["git","clone","-q","--depth","1","--branch",LLAMA_TAG,
                    "https://github.com/ggml-org/llama.cpp",src],check=True,timeout=240)
    subprocess.run(["cmake","-S",src,"-B",src/"build","-DGGML_NATIVE=ON","-DGGML_CUDA=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_CURL=OFF","-DCMAKE_BUILD_TYPE=Release"],check=True)
    subprocess.run(["cmake","--build",src/"build","-j","3","--target","llama-server"],check=True,timeout=3600)
    return src/"build/bin/llama-server"

@contextmanager
def cpu_model(weight_edit=None):
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(MODEL, WEIGHTS, revision=MODEL_REVISION)
    with TemporaryDirectory() as d:
        exe = binary(Path(d))
        if weight_edit is not None:
            model = weight_edit(Path(model), Path(d))
        threads = min(4,len(os.sched_getaffinity(0)))
        url = "http://127.0.0.1:18091"
        with open(Path(d)/"server.log","w+") as log:
            proc = subprocess.Popen([exe,"-m",model,"-ngl","0","-np","1","-c","4096","-t",str(threads),
                                     "--host","127.0.0.1","--port","18091","--jinja"],stdout=log,stderr=log)
            try:
                until=time.monotonic()+240
                while time.monotonic()<until and proc.poll() is None:
                    try:
                        if fetch_json(url+"/health").get("status")=="ok":
                            break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    log.seek(0)
                    raise RuntimeError("CPU model failed to start: "+log.read()[-3000:])
                yield url,dict(repo=MODEL,weights=WEIGHTS,revision=MODEL_REVISION,llama_cpp=LLAMA_TAG,threads=threads)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

def propose(url, case, plan):
    prompt = f"""Rewrite this SQLite read-only query only if a faster equivalent is plausible.
Return exactly one SELECT statement (a WITH clause is allowed) in a sql code fence, or KEEP.
Preserve column names, values, NULLs, duplicate multiplicities and required ordering. No DDL or new indexes.
Schema: {SCHEMA}
Data contract: {CONTRACT}
Original SQL: {case.sql}
SQLite EXPLAIN QUERY PLAN: {json.dumps(plan)}
"""
    body = {"messages":[{"role":"user","content":prompt}], "temperature":0.1,"top_k":50,"repeat_penalty":1.1,
            "seed":42,"max_tokens":1200,"chat_template_kwargs":{"enable_thinking":False}}
    req = urllib.request.Request(url+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=900) as resp:
        response=json.load(resp)
    choice=response["choices"][0]
    answer=(choice["message"].get("content") or "").strip()
    if "</think>" in answer:
        answer=answer.split("</think>",1)[1].strip()
    result={"finish_reason":choice.get("finish_reason"), "usage":response.get("usage",{})}
    if choice.get("finish_reason")=="length":
        return dict(result,status="truncated")
    if answer.upper().rstrip(".")=="KEEP":
        return dict(result,status="kept")
    fence=re.fullmatch(r"```(?:sqlite|sql)?\s*\n(.*?)\n?```",answer,re.S|re.I)
    sql=fence.group(1).strip() if fence else answer
    if not re.match(r"^(SELECT|WITH)\b",sql,re.I):
        return dict(result,status="invalid_format")
    return dict(result,status="proposed",sql=sql)
