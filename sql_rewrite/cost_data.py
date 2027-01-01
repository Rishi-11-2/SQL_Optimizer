"""Reproducible public tables split vertically using a common integer row key."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sqlite3

from .cost_sources import BASE,fetch

OUT = Path("/kaggle/working")
DEV = """AER/CollegeDistance AER/HMDA AER/CreditCard AER/NMES1988
agridat/lasrosas.corn agridat/edwards.oats agridat/gartner.corn
bayesrules/coffee_ratings bayesrules/airbnb bayesrules/climbers_sub
Ecdat/BudgetUK Ecdat/Catsup Ecdat/Computers Ecdat/Tobacco Ecdat/Yogurt
DAAG/spam7 DAAG/cricketer DAAG/psid1 DAAG/dengue
ISLR/Smarket ISLR/Wage carData/Chile carData/CES11
mosaicData/SaratogaHouses mosaicData/Weather mosaicData/BirthsCDC""".split()
TEST = """fivethirtyeight/bechdel fivethirtyeight/mlb_as_play_talent fivethirtyeight/forecast_results_2018
gapminder/gapminder HSAUR/Forbes2000 gt/nuclides gt/gibraltar
Lahman/Teams Lahman/Managers Lahman/HomeGames
modeldata/attrition modeldata/hpc_data modeldata/credit_data
nycflights13/airports nycflights13/planes openintro/LAhomes openintro/email openintro/acs12
wooldridge/airfare wooldridge/beauty wooldridge/bwght2 wooldridge/crime1 wooldridge/gpa2 wooldridge/k401k
wooldridge/meap01 wooldridge/charity wooldridge/benefits tsibbledata/gafa_stock tsibbledata/nyc_bikes
Stat2Data/MathPlacement Stat2Data/Kershaw insuranceData/AutoBi dslabs/polls_us_election_2016
usdatasets/county_tbl_df crch/RainIbk""".split()


def data(name):
    raw = fetch(BASE+"master/csv/"+name+".csv")
    sha = hashlib.sha256(raw).hexdigest()
    f = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    names = next(f)[1:]
    rows = [r[1:] for r in f]
    fields = {}
    for j,label in enumerate(names):
        key = "v_"+re.sub("[^a-z0-9_]+","_",label.lower())
        if key in fields:
            continue
        try:
            xs = [float(r[j]) if r[j] not in ("","NA") else None for r in rows]
        except (ValueError,IndexError):
            continue
        good = [v for v in xs if v is not None and math.isfinite(v)]
        if len(good)>=.85*len(rows) and len(set(good))>=8 and all(
                v is None or math.isfinite(v) for v in xs):
            fields[key]=xs
    return sha,fields


def inspect(name):
    try:
        sha,f = data(name)
        return dict(sha=sha,cols=list(f),n=len(next(iter(f.values()),[])))
    except Exception as e:
        print(name,type(e).__name__,flush=True)
        return {}


def run(payload):
    meta = {}
    with ThreadPoolExecutor(4) as pool:
        for name,m in zip(DEV+TEST,pool.map(inspect,DEV+TEST)):
            print(name,m.get("n"),len(m.get("cols",[])),flush=True)
            meta[name]=m
    (OUT/"catalog.json").write_text(json.dumps(meta))


def database(name,meta):
    sha,fields = data(name)
    assert sha==meta["sha"] and list(fields)==meta["cols"]
    return from_fields(name,fields)


def from_fields(name,fields):
    cols = list(fields)
    random.Random(name+"/schema-1").shuffle(cols)
    tables = {}
    db = sqlite3.connect(":memory:",cached_statements=0)
    db.execute("PRAGMA temp_store=MEMORY")
    prefix = re.sub("[^a-z0-9_]+","_",name.lower())
    for side in (0,1):
        table = prefix+("_base","_detail")[side]
        columns = cols[side::2][:6]
        assert len(columns)>=2
        tables[table]=columns
        db.execute(f"CREATE TABLE {table}(rid INTEGER PRIMARY KEY,"+
                   ",".join(c+" REAL" for c in columns)+")")
        db.executemany(f"INSERT INTO {table} VALUES(NULL,"+",".join("?" for c in columns)+")",
                       zip(*(fields[c] for c in columns)))
        for c in columns:
            db.execute(f"CREATE INDEX ix_{c} ON {table}({c})")
    db.commit()
    db.execute("ANALYZE")
    db.execute("PRAGMA query_only=ON")
    return db,tables
