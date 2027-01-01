"""Kaggle entry point; also supports a stdlib-only evaluator check."""
import argparse
import json
import math
from pathlib import Path
import platform
import sqlite3
import time
from contextlib import ExitStack, closing
from .checks import controls
from .evaluator import evaluate, execute, guard
from .model import cpu_model, propose
from .workload import CASES, fixture

def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

def main(output="/kaggle/working", evaluator_only=False, *, weight_edit=None, cases=CASES):
    folder=Path(output)
    folder.mkdir(parents=True,exist_ok=True)
    report={"status":"running","database":"SQLite "+sqlite3.sqlite_version,
            "platform":platform.platform(),"cases":[], "model":None}
    path=folder/"sql_rewrite_report.json"
    with ExitStack() as stack:
        fixtures={}
        for name,seed in [("empty",0),("edge",0),("random",19),("random",38),("scale",104)]:
            db=stack.enter_context(closing(fixture(name,seed)))
            guard(db)
            fixtures[name if name!="random" else f"random_{seed}"]=db
        report["controls"]=controls(fixtures)
        save(path,report)
        print("Evaluator controls passed",flush=True)
        if evaluator_only:
            report["status"]="evaluator_only"
            save(path,report)
            return
        try:
            with cpu_model(weight_edit) as (url,metadata):
                report["model"]=metadata
                for case in cases:
                    plan=execute(fixtures["scale"],case.sql,explain=True)[1]
                    t=time.monotonic()
                    proposal=propose(url,case,plan)
                    seconds=time.monotonic()-t
                    row=dict(name=case.name,original=case.sql,original_plan=plan,inference_s=seconds,**proposal)
                    if proposal["status"]=="proposed":
                        candidate=proposal["sql"]
                        if candidate.rstrip("; ").strip()==case.sql.rstrip("; ").strip():
                            row["status"]="kept"
                        else:
                            try:
                                row.update(evaluate(case,candidate,fixtures))
                            except (sqlite3.Error,ValueError) as err:
                                row.update(status="timing_error",error=str(err))
                            if row["status"]=="accepted":
                                delta=row["timing"]["original_ms"]-row["timing"]["candidate_ms"]
                                row["break_even_executions"]=math.ceil(1000*seconds/delta)
                    report["cases"].append(row)
                    print(case.name,row["status"],round(seconds,2),"inference seconds",flush=True)
                    save(path,report)
        except Exception as err:
            report.update(status="incomplete",error=str(err)[-3000:])
            save(path,report)
            raise
        report["outcomes"]={s:sum(c["status"]==s for c in report["cases"]) for s in sorted({c["status"] for c in report["cases"]})}
        report["status"]="complete"
        save(path,report)
        print("Final outcomes",report["outcomes"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--evaluator-only",action="store_true")
    args=parser.parse_args()
    main(args.output,args.evaluator_only)
