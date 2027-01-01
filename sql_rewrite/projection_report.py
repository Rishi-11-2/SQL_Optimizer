"""Paired projection evaluation against two tuned controls."""
from collections import Counter
import gzip, hashlib, json, time
from statistics import median
from .open_report import ROOT,FROZEN,read,digest,split,TEST,GROUPS,pct,interval,HASH
from .projection_eval import ARMS
from .projection import price

COVER="eefa15b3f4d4fe8ef1b126dc67d58437f398c700387c5a50cba7158d54c0f77b"


def previous():
    hashes = set()
    for p in sorted(ROOT.glob("a[012]/q*.jsonl.gz")):
        with gzip.open(p) as f:
            for line in f:
                hashes.add(bytes.fromhex(HASH.search(line)[1].decode()))
                if len(hashes)%1000==0:
                    time.sleep(.015)
    assert len(hashes)==100000
    for label in ["general","lazy"]:
        for part in read(ROOT/label/"general.json")["results"].values():
            hashes.update(bytes.fromhex(r[1]) for r in part["rows"])
    assert len(hashes)==119500
    return hashes


def compare(parts):
    result={}
    for control in ARMS[:2]:
        dbs={name:dict(rule={"s":p[control]},model={"s":p[ARMS[2]]}) for name,p in parts.items()}
        r=sum(v[control] for v in parts.values())
        m=sum(v[ARMS[2]] for v in parts.values())
        best=max(parts,key=lambda k:parts[k][control]-parts[k][ARMS[2]])
        result[control]=dict(saved=pct(r,m),db_wins=sum(v[control]>v[ARMS[2]] for v in parts.values()),
                             ci=interval(dbs),without_best=pct(r-parts[best][control],m-parts[best][ARMS[2]]))
    total=Counter()
    for v in parts.values():
        total.update(v)
    result["total"]=dict(total)
    result["databases"]=parts
    return result


def audit(tag,c,excluded):
    seed={"c":3141,"d":9265}[tag]
    names=split(c,TEST)
    shadow={}
    seen=set()
    data={k:{} for k in GROUPS}
    decisions={k:[[],[],[]] for k in GROUPS}
    fingerprint=hashlib.sha256()
    for i,name in enumerate(names):
        folder=ROOT/f"{tag}{i%3}"
        meta=read(folder/"manifest.json")
        assert meta["weights"]==COVER and meta["original"]==FROZEN and meta["arms"]==list(ARMS)
        assert (meta["seed"],meta["shard"])==(seed,i%3)
        p=meta["parts"][str(i)]
        assert p["name"]==name and p["sha"]==c[name]["sha"] and p["bytes"]>0
        assert len(p["setup"])==3 and min(p["setup"]+[p["build"]])>0
        count=6666+2*int(i<5)
        assert p["n"]==count
        shadow[name]=p["bytes"]
        for family in GROUPS[:2]:
            v=Counter(build=p["build"]/2e9)
            for j,key in enumerate(ARMS):
                v[key]=v[key+"_setup"]=p["setup"][j]/2e9+(v["build"] if j else 0)
            data[family][name]=v
        ids={}
        with gzip.open(folder/f"q{i:02}.jsonl.gz") as fp:
            for r in map(json.loads,fp):
                h=bytes.fromhex(r["hash"])
                k=r["id"]
                assert h not in seen and h not in excluded and k not in ids
                seen.add(h)
                f=GROUPS[k%2]
                a,b,m=r["actions"]
                assert 0<=a<4+k%2 and 0<=b<3+k%2 and 0<=m<3+k%2
                ids[k]=h+bytes([a,b,m])+r["n"].to_bytes(4,"big")
                v=data[f][name]
                v["n"]+=1
                v["different"]+=int(b!=m)
                v["empty"]+=int(r["n"]==0)
                for j,key in enumerate(ARMS):
                    t,d=r["times"][j],r["decisions"][j]
                    assert len(t)==(4 if b==m else 10) and min(t)>0 and median(t)>=d>0
                    v[key]+=median(t)/1e9
                    v[key+"_planning"]+=d/1e9
                    decisions[f][j].append(d/1000)
                    decisions["all"][j].append(d/1000)
                if len(seen)%500==0:
                    time.sleep(.015)
        assert len(ids)==count
        for k in range(count+1,2*count+1):
            fingerprint.update(ids[k])
        v=data["aggregate"][name].copy()
        v.update(data["topk"][name])
        data["all"][name]=v
    assert len(seen)==100000
    out=dict(seed=seed,sha=fingerprint.hexdigest(),bytes=shadow)
    for f,d in data.items():
        result=out[f]=compare(d)
        result["median_us"]=dict(zip(ARMS,map(median,decisions[f])))
        assert result["total"]["n"]==(100000 if f=="all" else 50000)
        print(tag,f,[round(result["total"][k],4) for k in ARMS],
              [round(result[k]["saved"],3) for k in ARMS[:2]],flush=True)
    return out


def run():
    if not __debug__:
        raise RuntimeError("Assertions required")
    c=read(ROOT/"catalog/catalog.json")
    assert digest(read(ROOT/"cover/weights.json"))==COVER
    prior=previous()
    a,b=[audit(tag,c,prior) for tag in "cd"]
    assert a["sha"]==b["sha"]
    passes={k:all(r[f][k]["saved"]>=10 for r in (a,b) for f in GROUPS[:2]) for k in ARMS[:2]}
    # Estimate plan-only headroom on training data. This optimistic diagnostic
    # excludes planning and always picks the fastest measured plan per row.
    train=read(ROOT/"cover/projection_train.json")
    weights=read(ROOT/"cover/weights.json")
    headroom={}
    for group in GROUPS[:2]:
        params=weights[group]["params"]
        pairs=[(t[price(x,params)],min(t)) for x,t in train if bool(x[10])==(group=="topk")]
        assert len(pairs)==8000
        headroom[group]=pct(*(sum(v) for v in zip(*pairs)))
    out=dict(c=a,d=b,passes=passes,weights=COVER,development_headroom_pct=headroom)
    (ROOT/"projection.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    run()
