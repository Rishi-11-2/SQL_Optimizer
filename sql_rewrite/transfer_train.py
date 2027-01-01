"""Kaggle-only labels for the join transfer experiment."""
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median
import time

from .evaluator import execute,difference,has_outer_order
from .transfer import Transfer
from .transfer_data import corpus, NEW, REV, signature

OUT = Path("/kaggle/working")
TRAIN = ("airline","college_completion","works_cycles","sales","social_media",
         "legislator","regional_sales","student_loan","video_games","image_and_language",
         "movies_4","soccer_2016","public_review_platform","hockey","retail_complains",
         "professional_basketball","shipping","university","food_inspection","synthea",
         "olympics","movielens","trains","music_tracker","movie_3","citeseer")


def label(db,sql,opts,stats):
    try:
        original = execute(db,sql,seconds=1.5)
    except (ValueError,sqlite3.Error,OverflowError):
        stats["base_error"]+=1
        return []
    choices = []
    for o in opts:
        try:
            if difference(original,execute(db,o.query,seconds=1.5),has_outer_order(sql)):
                stats["mismatch"]+=1
                continue
            a,b = [],[]
            for i in range(3):
                for q,t in ([(sql,a),(o.query,b)] if i%2 else [(o.query,b),(sql,a)]):
                    start = time.perf_counter_ns()
                    execute(db,q,seconds=1.5)
                    t.append((time.perf_counter_ns()-start)/1e6)
            choices.append(dict(kind=o.kind,x=o.features,a=median(a),b=median(b)))
            stats[o.kind]+=1
        except (ValueError,sqlite3.Error,OverflowError):
            stats["option_error"]+=1
    return choices


def run():
    assert not set(TRAIN).intersection(NEW)
    rows,counts = [],{}
    for name,db,queries in corpus(TRAIN):
        stats = Counter(queries=len(queries))
        policy = Transfer(db)
        for idx,sql in queries:
            start = time.perf_counter_ns()
            opts = policy.alternatives(sql)
            decision = (time.perf_counter_ns()-start)/1e6
            if not opts:
                continue
            choices = label(db,sql,opts,stats)
            if choices:
                rows.append(dict(db=name,id=idx,hash=signature(sql),choices=choices,decision_ms=decision))
        counts[name] = dict(stats)
        print(name,counts[name],len(rows),flush=True)
        (OUT/"pairs.json").write_text(json.dumps(dict(stats=counts,rows=rows,revision=REV)))
