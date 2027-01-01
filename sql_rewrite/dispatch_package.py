"""Build the private Kaggle CPU fit and two timing replicates."""
import json,sys
from .layout_package import MODULES,OUTPUT,OPEN,ROOT,write_script

RESULT=OUTPUT.parent/"dispatch"


def read(path):
    return json.loads(path.read_text())


def bundle(label):
    slug="sql-dispatch-"+label
    out=ROOT/"kaggle/out"/slug
    out.mkdir(parents=True,exist_ok=True)
    account="rishi11111111" if label.startswith("b") or label=="fit" else "legend1112"
    if label=="fit":
        data={f"t{j}":read(OUTPUT/f"t{j}/train{j}.json") for j in range(4)}
        data["params"]=read(OUTPUT/"f0/weights.json")["rule"]
        modules=MODULES+["cost_fit"]
        entry,args="dispatch_fit",[]
    elif label in ("a0","a1","a2","b0","b1","b2"):
        data=dict(catalog=read(OPEN/"catalog/catalog.json"),base=read(OPEN/"early/weights.json"),
                  cover=read(OPEN/"cover/weights.json"),weights=read(RESULT/"fit/weights.json"))
        modules=MODULES+["open_model","dispatch"]
        entry,args="dispatch_eval",[int(label[1]),4721 if label[0]=="a" else 6817]
    else:
        raise ValueError(label)
    write_script(out,account,slug,"Sql Dispatch "+label.title(),modules,entry,data,args,label!="fit")


if __name__=="__main__":
    for label in sys.argv[1:]:
        bundle(label)
