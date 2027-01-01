"""Every remaining BIRD database under 256 MB outside the tree's train and first test."""
import json
import hashlib
import random
import sqlite3
from .transfer import Transfer
from .transfer_data import corpus, REV
from .transfer_eval import ARMS, PRIMARY, OUT, benchmark, summary

NAMES = ("address","app_store","beer_factory","book_publishing_company","books",
         "car_retails","cars","chicago_crime","computer_student","cookbook",
         "craftbeer","cs_semester","disney","european_football_1","food_inspection_2",
         "genes","human_resources","ice_hockey_draft","law_episode","mental_health_survey",
         "mondial_geo","movie","restaurant","retail_world","shakespeare","simpson_episodes",
         "superstore","world")


def run(weights):
    assert not set(NAMES).intersection([*weights["train"],*PRIMARY])
    assert weights["revision"]==REV
    rng = random.Random(87361)
    results = dict(databases={},sqlite=sqlite3.sqlite_version,revision=REV,
                   weights=hashlib.sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest())
    rows = []
    for name,db,queries in corpus(NAMES):
        rng.shuffle(queries)
        policies = {k:Transfer(db,weights) for k in ARMS}
        group = [benchmark(policies,i,q,rng) for i,q in queries]
        rows.extend(group)
        results["databases"][name] = group
        results["summary"] = summary(rows)
        print(name,len(rows),summary(group),flush=True)
        (OUT/"bird.json").write_text(json.dumps(results,separators=(",",":")))
    assert set(results["databases"])==set(NAMES)
    print(results["summary"],flush=True)
