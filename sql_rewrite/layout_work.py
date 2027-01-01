"""Immutable read batches with either diffuse or concentrated index demand."""
import random
from time import perf_counter_ns as clock
from .cost_model import FORM
from .cost_queries import queries,signature
from .evaluator import difference

LENGTHS=(8,16,24,32,48,64,96,128,192,256,384,512)


def workloads(db,tables,name,count,skip):
    # Advance the existing generator including its duplicate filter, then
    # permute the new block by observable columns only, never by performance.
    rng=random.Random("layout/dec19/"+name)
    pool=[q for i,q in queries(db,tables,name,skip+count,balanced=True) if i>skip]
    assert len(pool)==count
    rng.shuffle(pool)
    groups=[pool[i::4] for i in range(4)]
    for i,key in enumerate([None,"z","x","y"]):
        if key:
            groups[i].sort(key=lambda q:FORM.fullmatch(q)[key] or "")
    chunks=[]
    for group in groups:
        remaining=[]
        while group:
            if not remaining:
                remaining=list(LENGTHS)
                rng.shuffle(remaining)
            size=remaining.pop()
            if len(group)-size<8:
                size=len(group)
            chunk=group[:size]
            del group[:size]
            rng.shuffle(chunk)
            chunks.append(chunk)
    rng.shuffle(chunks)
    return chunks


def fetch(db,q):
    cur=db.execute(q)
    return tuple(c[0] for c in cur.description),cur.fetchall()


def execute(db,advisor,batch,design):
    start=clock()
    with advisor.apply(db,design):
        built=clock()
        out=[fetch(db,q) for q in advisor.statements(batch,design)]
        read=clock()
    end=clock()
    return out,[built-start,read-built,end-read]


def check(expected,actual):
    if len(expected)!=len(actual):
        raise ValueError("Missing outputs")
    for ref,got in zip(expected,actual):
        if difference(ref,got,True):
            raise ValueError("Column, value, row count or order mismatch")
