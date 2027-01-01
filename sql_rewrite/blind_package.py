"""Kaggle CPU scripts using the fixed dispatch weights on previously unused sources."""
import sys
from .layout_package import ROOT,OPEN,write_script,MODULES
from .dispatch_package import read,RESULT

BLIND=RESULT.parent/"blind"


def bundle(label):
    slug="sql-blind-"+label
    out=ROOT/"kaggle/out"/slug
    out.mkdir(parents=True,exist_ok=True)
    if label=="sources":
        account="rishi11111111"
        entry,modules,data,args="blind_sources",["__init__","open_data"],{},[]
    elif label in ("order0","order1","order2"):
        shard=int(label[-1])
        account=("rishichowdhury11","rishi11111111","legend1112")[shard]
        modules=MODULES+["open_model","dispatch","dispatch_eval","blind_eval","limit_gate"]
        data=dict(catalog=read(BLIND/"catalog.json"),w=read(BLIND/"limit/limit.json"))
        entry,args="limit_eval",[shard]
    elif label in ("a0","a1","a2","b0","b1","b2","changes"):
        account="rishi11111111" if label[0]=="a" else "legend1112"
        modules=MODULES+["open_model","dispatch","dispatch_eval"]
        data=dict(catalog=read(BLIND/"catalog.json"),base=read(OPEN/"early/weights.json"),
                  cover=read(OPEN/"cover/weights.json"),weights=read(RESULT/"fit/weights.json"))
        if label=="changes":
            account="rishichowdhury11"
            modules.append("blind_eval")
            entry,args="blind_changes",[]
        else:
            entry,args="blind_eval",[int(label[1]),12203 if label[0]=="a" else 45077]
    else:
        raise ValueError(label)
    write_script(out,account,slug,"Sql Blind "+label.title(),modules,entry,data,args,True)


if __name__=="__main__":
    for label in sys.argv[1:]:
        bundle(label)
