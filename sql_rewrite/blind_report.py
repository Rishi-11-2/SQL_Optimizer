"""Offline audit, paired database-level analysis and attribution of changed plans."""
from collections import Counter,defaultdict
from itertools import permutations
from statistics import median,mean
import gzip,json,math
from .blind_eval import ARMS,SEEDS,CATALOG,FROZEN,panel,digest
from .blind_package import BLIND,RESULT,OPEN,read
from .dispatch_report import previous,bootstrap,pct,PHASES,MENU


def expected_order(rows):
    return (len(rows)==4 and all(set(r)==set(ARMS) and len(r)==4 for r in rows)
            and all(set(p)==set(ARMS) for p in zip(*rows))
            and Counter(edge for r in rows for edge in zip(r,r[1:]))==Counter(permutations(ARMS,2)))


def exclusion():
    seen=previous()
    for p in RESULT.glob("a[012]/db*.json.gz"):
        with gzip.open(p) as f:
            for b in json.load(f)["batches"]:
                seen.update(bytes.fromhex(h) for h in b["hashes"])
    assert len(seen)==419500
    return seen


def compare(dbs,x,y):
    pairs=[(v[x],v[y]) for v in dbs.values()]
    a,b=map(sum,zip(*pairs))
    best=max(pairs,key=lambda t:t[0]-t[1])
    return dict(saved_pct=pct(a,b),ci=bootstrap(pairs),wins=sum(u>v for u,v in pairs),
                equal_db_pct=mean(pct(u,v) for u,v in pairs),without_best=pct(a-best[0],b-best[1]))


def audit(tag,c,seen,changes,charges):
    seed=SEEDS["ab".index(tag)]
    dbs={}
    counts=Counter()
    totals={a:Counter() for a in ARMS}
    for i,name in enumerate(panel(c,seed)):
        root=BLIND/f"{tag}{i%3}"
        m=read(root/"manifest.json")
        assert (m["seed"],m["shard"],m["weights"],m["catalog"])==(seed,i%3,FROZEN,CATALOG)
        assert set(map(int,m["parts"]))==set(range(i%3,15,3))
        part=m["parts"][str(i)]
        assert (part["name"],part["sha"])==(name,c[name]["sha"])
        fields=set(sum(part["tables"].values(),[]))
        with gzip.open(root/f"db{i:02d}.json.gz") as f:
            data=json.load(f)
        assert len(data["batches"])==part["groups"]
        assert set(data["setup"])==set(ARMS) and min(data["setup"].values())>0
        local={k:Counter(total=v/1e9,setup=v/1e9) for k,v in data["setup"].items()}
        for b in data["batches"]:
            assert expected_order(b["order"])
            n=len(b["hashes"])
            assert len(b["counts"])==n>0 and min(b["counts"])>=0
            for key in b["hashes"]:
                h=bytes.fromhex(key)
                assert h not in seen
                seen.add(h)
            q=b["choices"]
            assert q["model"][:4]==q["gate"][:4] and q["specialists"][:4]==q["rule"][:4]
            counts.update(queries=n,ordered=b["ordered"],batches=1,gate_changes=int(q["model"][0]!=q["rule"][0]))
            if q["model"][0]:
                for key,x,y in zip(b["hashes"],q["gate"][4],q["model"][4]):
                    if x!=y:
                        changes[key]=(name,x,y)
                        counts["changed"]+=1
            for a in ARMS:
                fast,pick,join,ix,actions=q[a]
                assert 0<=pick<len(MENU) and join==(pick!=0)
                kind,num=MENU[pick]
                assert len(ix)==len(set(ix)) and set(ix)<=fields
                assert len(ix)==(len(fields) if kind=="all" else min(num,len(fields)))
                if fast:
                    assert not join and len(actions)==n and set(actions)<=set(range(5))
                else:
                    assert not actions and all(x==q[a] for x in q.values() if not x[0])
                trials=b["timings"][a]
                assert len(trials)==4 and all(len(t)==6 and t[0]>=sum(t[1:]) and min(t)>=0 and t[4]>0 for t in trials)
                mid=sorted(trials,key=lambda t:t[0])[1:3]
                local[a].update({k:(x+y)/2e9 for k,x,y in zip(PHASES,*mid)})
                local[a].update(queries=n,shortcuts=fast*n,joins=int(join),indexes=len(ix))
        assert local["rule"]["queries"]==part["queries"]==6666+2*int(i<5)
        dbs[name]={a:local[a]["total"] for a in ARMS}
        for a in ARMS:
            totals[a].update(local[a])
    assert counts["ordered"]==50000 and counts["queries"]==100000
    comparisons={x+"_to_"+y:compare(dbs,x,y) for x,y in [
        ("rule","model"),("rule","gate"),("rule","specialists"),("gate","model"),("specialists","model")]}
    return dict(seed=seed,sqlite=m["sqlite"],counts=counts,totals=totals,databases=dbs,comparisons=comparisons,
                offline=offline(totals,charges))


def offline(totals,charges):
    x,y=totals["rule"]["total"],totals["model"]["total"]
    r,m,l=(charges[k] for k in ("rule","model","label_s"))
    return dict(with_fit=pct(x+r,y+m),with_labels=pct(x+r+l,y+m+l),
                against_installed=pct(x,y+m+l),
                break_even_queries=(l+m)*totals["rule"]["queries"]/(x-y) if x>y else None)


def attribution(path,expected):
    savings=defaultdict(list)
    for line in gzip.open(path):
        name,h,family,x,y,r,m=json.loads(line)
        assert expected.pop(h)==(name,x,y) and x!=y
        assert len(r)==len(m)==2 and min(r+m)>0
        d=(median(r)-median(m))/1e9
        for k in ("all",family,f"{family}_{x}_to_{y}"):
            savings[k].append(d)
    assert not expected
    out={}
    for k,d in savings.items():
        gross=sum(max(0,v) for v in d)
        top=sum(sorted((max(0,v) for v in d),reverse=True)[:math.ceil(.01*len(d))])
        out[k]=dict(n=len(d),wins=sum(v>0 for v in d),net_saved_s=sum(d),
                    gross_saved_s=gross,top_one_pct_share=top/gross if gross else None,without_top_s=sum(d)-top)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    c=read(BLIND/"catalog.json")
    old=read(OPEN/"catalog/catalog.json")
    assert not set(c)&set(old) and not {v["sha"] for v in old.values()}&{v["sha"] for v in c.values()}
    assert all(v["license"]=="https://creativecommons.org/licenses/by/4.0/" for v in c.values())
    assert digest([read(RESULT/"fit/weights.json"),read(OPEN/"early/weights.json"),read(OPEN/"cover/weights.json")])==FROZEN
    charges=read(RESULT/"summary.json")["charges"]
    seen=exclusion()
    changes={}
    data={t:audit(t,c,seen,changes,charges) for t in "ab"}
    assert len(seen)==619500
    dbs=data["a"]["databases"]|data["b"]["databases"]
    assert len(dbs)==30
    data["pooled"]=dict(comparison=compare(dbs,"rule","model"),
                        specialists=compare(dbs,"rule","specialists"),gate=compare(dbs,"rule","gate"),
                        specialists_vs_model=compare(dbs,"specialists","model"),
                        offline=offline({a:data["a"]["totals"][a]+data["b"]["totals"][a] for a in ARMS},charges))
    data["passed"]=all(data[t]["comparisons"]["rule_to_model"]["saved_pct"]>=10 and
                       data[t]["offline"]["with_labels"]>=10 for t in "ab")
    path=BLIND/"changes/changed.jsonl.gz"
    if path.exists():
        data["changed"]=attribution(path,changes)
    (BLIND/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    for t in "ab":
        print(t,data[t]["counts"],data[t]["comparisons"],data[t]["offline"])
    print(data["pooled"],data.get("changed",{}).get("all"))


if __name__=="__main__":
    main()
