"""Inventory only. Never inspect SQL performance when selecting sources."""
from concurrent.futures import ThreadPoolExecutor
import json
from .open_data import TRAIN, TEST, OUT, inspect

IDS=[2,81,107,146,148,149,155,176,198,222,264,267,312,329,357,365,373,383,
     396,426,464,488,545,551,555,597,601,602,713,755,849,850,851,864,890,915,938]


def run(payload):
    assert not set(IDS).intersection(TRAIN+TEST)
    with ThreadPoolExecutor(3) as pool:
        eligible={str(i):m for i,m in zip(IDS,pool.map(inspect,IDS)) if m and m["n"]>=650}
    print("eligible IDs",list(eligible),flush=True)
    (OUT/"eligible.json").write_text(json.dumps(eligible,indent=2))
