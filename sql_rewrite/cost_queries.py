"""Deterministic single-block SQL. Seeds and columns depend on source only."""
import hashlib
import random

def signature(q):
    return hashlib.sha256(" ".join(q.casefold().split()).encode()).hexdigest()


def queries(db,tables,name,count,balanced=False):
    rng = random.Random("join-20261216/"+name)
    values = {c:[r[0] for r in db.execute(f"SELECT {c} FROM {t} WHERE {c} IS NOT NULL ORDER BY {c}")]
              for t in tables for c in tables[t]}
    seen = set()
    def condition(c):
        op = rng.choices(["<=",">=","="],[45,45,10])[0]
        return op+" "+repr(rng.choice(values[c]))
    for _ in range(100*count):
        a,b = rng.sample(list(tables),2)
        x,z = rng.sample(tables[a],2)
        y,w = rng.sample(tables[b],2)
        av,bv = rng.choice([x,z]),rng.choice([y,w])
        if (len(seen)%2==0 if balanced else rng.random()<.75):
            projection = rng.choice([f"a.{av}, b.{bv}",f"b.{bv}, a.{av}, a.rid",f"a.{x}, a.{z}, b.{bv}"])
            direction = rng.choice(["ASC","DESC"])
            tail = f" ORDER BY a.{z} {direction}, a.rid {direction} LIMIT "+str(rng.choice([3,8,12,25,50,100]))
        else:
            projection = rng.choice(["COUNT(*)",f"MIN(a.{av}), MAX(b.{bv})",
                                     f"COUNT(b.{bv}), MAX(a.{av})",f"COUNT(a.{av}), MIN(b.{bv})"])
            tail = ""
        q = (f"SELECT {projection} FROM {a} AS a "+rng.choice(["JOIN","INNER JOIN"])+
             f" {b} AS b ON a.rid = b.rid WHERE a.{x} {condition(x)} AND b.{y} {condition(y)}"+tail)
        h = signature(q.replace(" INNER JOIN "," JOIN "))
        if h in seen:
            continue
        seen.add(h)
        yield len(seen),q
        if len(seen)==count:
            return
    raise ValueError("Insufficient distinct SQL in "+name)
