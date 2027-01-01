"""SQLite plan ranking on arbitrary schemas. A trained policy only suggests SQL."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sqlite3
from struct import Struct

_FLOAT = Struct("f")


def f32(x):
    return _FLOAT.unpack(_FLOAT.pack(x))[0]


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def catalog(db):
    """Collect table sizes once, independently of the queries used to fit the policy."""
    sizes = {}
    for name, ddl in db.execute("SELECT name, sql FROM main.sqlite_schema WHERE type='table'"):
        if name.startswith("sqlite_") or not ddl or "VIRTUAL TABLE" in ddl.upper():
            continue
        sizes[name.lower()] = db.execute(f"SELECT count(*) FROM main.{quote(name)}").fetchone()[0]
    return sizes


# Lexical recognition keeps the common no-op path cheap. Only replace matched table
# references or a redundant DISTINCT, keeping the original expressions byte for byte.
TOKEN = re.compile(r"""--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|[\w$]+|[^\s]""")
NAME = re.compile(r'[a-zA-Z_][\w$]*|"[^"]+"|`[^`]+`|\[[^\]]+\]')
ENDOFSOURCE = {"ON","WHERE","GROUP","ORDER","HAVING","LIMIT","JOIN","INNER","CROSS","LEFT",
               "RIGHT","OUTER","FULL","NATURAL","INDEXED","NOT","USING","UNION","EXCEPT","INTERSECT"}
UNSTABLE = {"RANDOM","RANDOMBLOB","CURRENT_DATE","CURRENT_TIME","CURRENT_TIMESTAMP","ROW_NUMBER",
            "GROUP_CONCAT","STRING_AGG","JSON_GROUP_ARRAY","JSON_GROUP_OBJECT","OVER","CHANGES","LAST_INSERT_ROWID"}


def alternatives(sql, sizes):
    """Enumerate access paths for a conservative subset of read-only SELECTs."""
    aliases = {}
    options = {}
    if not re.match(r"\s*SELECT\b",sql,re.I):
        return aliases, options
    tokens = list(TOKEN.finditer(sql))
    words = [m.group().upper() for m in tokens]
    flags = set(words)
    if (flags & UNSTABLE or ";" in words[:-1] or
            any(w.startswith(("--","/*")) for w in words)):
        return aliases, options
    # Duplicate elimination is redundant inside IN under SQLite's three-valued logic.
    if not flags.intersection({"LIMIT","OFFSET","UNION","EXCEPT","INTERSECT"}):
        for i in range(len(words)-3):
            if words[i:i+4]==["IN","(","SELECT","DISTINCT"]:
                m = tokens[i+3]
                options["membership"] = sql[:m.start()] + sql[m.end():]
                break
    if (words.count("SELECT")!=1 or words.count("FROM")!=1 or flags.intersection(
            {"LIMIT","OFFSET","INDEXED","CROSS","NATURAL","LEFT","RIGHT","FULL","USING","WINDOW"})):
        return aliases, options
    sources = []
    for i,word in enumerate(words):
        if word not in {"FROM","JOIN"}:
            continue
        if i+1>=len(words) or not NAME.fullmatch(words[i+1]):
            return {}, {}
        name = tokens[i+1].group().strip('"`[]').lower()
        if name not in sizes:
            return {}, {}
        j = i+2
        if j<len(words) and words[j]=="AS":
            j += 1
        alias = name
        if j<len(words) and words[j] not in ENDOFSOURCE and NAME.fullmatch(words[j]):
            alias = tokens[j].group().strip('"`[]').lower()
            j += 1
        if j<len(words) and words[j] not in ENDOFSOURCE | {";"}:
            return {}, {}
        aliases[alias] = sizes[name]
        sources.append((tokens[i+1].start(),tokens[j-1].end()))
    if not sources:
        return {}, {}
    # For simple equijoins a different driving table can avoid a large transient index.
    # Keep join order for unqualified stars, since swapping would change column order.
    if len(sources)==2 and words.count("ON")==1 and not flags.intersection({"MIN","MAX","AVG","TOTAL","SUM"}):
        i = words.index("JOIN")
        first, second = sources
        left, right = (sql[start:end] for start,end in sources)
        if sql[first[1]:second[0]].strip().upper() in ("JOIN","INNER JOIN"):
            prefix, suffix = sql[:first[0]], sql[second[1]:]
            options["left_first"] = prefix + left + " CROSS JOIN " + right + suffix
            if "*" not in words[:i] or re.fullmatch(r"\s*SELECT\s+COUNT\s*\(\s*\*\s*\)\s*",prefix[:prefix.upper().rfind("FROM")],re.I):
                options["right_first"] = prefix + right + " CROSS JOIN " + left + suffix
    if len(sources)<=4:
        for i,(_,end) in enumerate(sources):
            options[f"scan_{i}"] = sql[:end]+" NOT INDEXED"+sql[end:]
    return aliases, options


def plan(db, sql):
    return tuple(row[3] for row in db.execute("EXPLAIN QUERY PLAN "+sql))


def features(details, sizes):
    scans = probes = automatic = covering = temp = correlated = 0
    scan_rows = build_rows = first_size = largest = probes_size = 0
    for line in details:
        temp += int("TEMP B-TREE" in line)
        correlated += int("CORRELATED" in line)
        match = re.match(r"(SCAN|SEARCH) (?:TABLE )?(\S+)",line)
        if not match:
            continue
        n = sizes.get(match[2].strip('"`[]').lower(),0)
        if scans+probes==0:
            first_size = n
        largest = max(largest,n)
        if match[1]=="SCAN":
            scans += 1
            scan_rows += n
        else:
            probes += 1
            probes_size += n
        if "AUTOMATIC" in line:
            automatic += 1
            build_rows += n
        covering += int("COVERING" in line)
    return [scans,probes,automatic,covering,temp,correlated,len(details),
            *[math.log1p(n) for n in (scan_rows,build_rows,first_size,largest,probes_size)]]


@dataclass
class Candidate:
    action: str
    sql: str
    vector: list


def candidates(db, sql, sizes):
    aliases, options = alternatives(sql, sizes)
    if not options:
        return []
    original = plan(db,sql)
    seen = {original}
    context = {**sizes,**aliases}
    base = features(original,context)
    result = []
    for action, variant in options.items():
        try:
            new = plan(db,variant)
        except sqlite3.Error:
            continue
        if new in seen:
            continue
        seen.add(new)
        other = features(new,context)
        vector = base + other + [b-a for a,b in zip(base,other)]
        vector.extend(int(action.startswith(k)) for k in ("membership","left","right","scan"))
        result.append(Candidate(action,variant,list(map(f32,vector))))
    return result


class PlanModel:
    """Score alternatives with an exported XGBoost regressor, without a serving process.

    Use one instance per database snapshot. Refresh after data or schema changes.
    """
    def __init__(self,db,weights):
        self.db = db
        self.weights = weights
        self.refresh()
        self.suggest = lru_cache(maxsize=1024)(self.uncached)

    @classmethod
    def load(cls,db,path):
        return cls(db,json.loads(Path(path).read_text()))

    def refresh(self):
        self.sizes = catalog(self.db)
        if hasattr(self,"suggest"):
            self.suggest.cache_clear()

    def score(self, x):
        total = self.weights["bias"]
        for tree in self.weights["trees"]:
            node = tree
            while "leaf" not in node:
                node = node["yes"] if x[node["feature"]] < node["threshold"] else node["no"]
            total += node["leaf"]
        return total

    def uncached(self, sql):
        best = sql
        threshold = self.weights["threshold"]
        for option in candidates(self.db, sql, self.sizes):
            score = self.score(option.vector)
            if score > threshold:
                threshold, best = score, option.sql
        return best
