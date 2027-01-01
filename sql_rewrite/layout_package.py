"""Rebuild private Kaggle CPU scripts from only the listed source files and artifacts."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUTPUT=ROOT/"results/sql_selector/layout"
OPEN=OUTPUT.parent/"open"
MODULES="""__init__ open_data cost_data cost_sources cost_queries cost_model evaluator cost_eval
projection layout layout_work""".split()


def bundle(label):
    tag,i=label[0],int(label[1:])
    account="rishi11111111" if (tag=="t" and i%2==0) or tag in ("f","a") else "legend1112"
    slug="sql-layout-"+label
    out=ROOT/"kaggle/out"/slug
    out.mkdir(parents=True,exist_ok=True)
    files={"catalog":OPEN/"catalog/catalog.json","base":OPEN/"early/weights.json","cover":OPEN/"cover/weights.json"}
    modules=MODULES.copy()
    if tag=="t":
        entry,args="layout_train",[i]
    elif tag=="f":
        entry,args="layout_fit",[]
        modules.append("cost_fit")
        files={f"t{j}":OUTPUT/f"t{j}/train{j}.json" for j in range(4)}
    elif tag in ("a","b"):
        entry,args="layout_eval",[i,7381 if tag=="a" else 9143]
        files["weights"]=OUTPUT/"f0/weights.json"
    else:
        raise ValueError(label)
    data={name:json.loads(path.read_text()) for name,path in files.items()}
    write_script(out,account,slug,"Sql Layout "+label.title(),modules,entry,data,args,tag!="f")


def write_script(out,account,slug,title,modules,entry,data,args,internet):
    src={name+".py":(HERE/(name+".py")).read_text() for name in modules+[entry]}
    script="""import json,sys,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'sql_rewrite'
    p.mkdir()
    files=%s
    for name,src in files.items():
        (p/name).write_text(src)
    sys.path.insert(0,tmp)
    from sql_rewrite.%s import run
    run(json.loads(%r),*%r)
"""%(repr(src),entry,json.dumps(data,separators=(",",":")),args)
    (out/"main.py").write_text(script)
    meta=dict(id=account+"/"+slug,title=title,language="python",
              kernel_type="script",code_file="main.py",is_private=True,enable_gpu=False,
              enable_internet=internet,dataset_sources=[],kernel_sources=[],competition_sources=[],model_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
    print(meta["id"],len(script))


if __name__=="__main__":
    for label in sys.argv[1:]:
        bundle(label)
