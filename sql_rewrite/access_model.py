"""Cost-based access paths for deterministic, single-table SQLite reads.

For trusted rowid tables on a fixed snapshot. The projection must have
order-independent semantics (for SUM use exact, non-overflowing integers).
Sampled values never participate in the result or leave the connection.
"""
from dataclasses import dataclass
import math
import re
import sqlite3

from .plan_model import PlanModel, f32, plan, quote


_ID = r'(?:"[A-Za-z_]\w*"|[A-Za-z_]\w*)'
_COL = rf'(?:{_ID}\.)?{_ID}'
_VALUE = r"(?:-?\d+(?:\.\d+)?|'(?:[^']|'')*')"
_TERM = re.compile(rf"({_COL})\s*(=|>=|<=|>|<)\s*({_VALUE})",re.I|re.ASCII)
_HEAD = re.compile(
    rf"\s*SELECT\s+([\w\".,()\s*]+?)\s+FROM\s+({_ID})(?:\s+(?:AS\s+)?({_ID}))?\s+WHERE\s+",
    re.I|re.ASCII)
_FIELD = re.compile(rf"({_COL}|(?:COUNT|SUM|MIN|MAX|AVG)\s*\(\s*(?:{_COL}|\*)\s*\))"
                    rf"(?:\s+AS\s+{_ID})?",re.I|re.ASCII)
_GROUP = re.compile(rf"\s+GROUP\s+BY\s+({_COL}(?:\s*,\s*{_COL})*)",re.I|re.ASCII)
_AND = re.compile(r"\s+AND\s+",re.I|re.ASCII)
_INDEX = re.compile(r"\bUSING (COVERING )?INDEX (.+?) \(")


@dataclass(frozen=True)
class Read:
    table: str
    source: str
    end: int
    terms: tuple
    grouped: bool
    aggregates: int


def parse_read(sql):
    if len(sql)>8192 or ";" in sql.rstrip().rstrip(";") or "--" in sql or "/*" in sql:
        return None
    head = _HEAD.match(sql)
    if not head:
        return None
    fields,table,alias = head.groups()
    end = head.end(3 if alias else 2)
    start = head.end()
    terms = []
    while len(terms)<6:
        part = _TERM.match(sql,start)
        if not part:
            return None
        terms.append((part[1].split(".")[-1].strip('"').lower(),part[2],part.group()))
        start = part.end()
        sep = _AND.match(sql,start)
        if not sep:
            break
        start = sep.end()
    else:
        return None
    group = _GROUP.match(sql,start)
    if sql[group.end() if group else start:].strip() not in ("",";"):
        return None
    keys = {s.strip().lower() for s in group[1].split(",")} if group else set()
    bare, count = set(), 0
    for item in fields.split(","):
        field = _FIELD.fullmatch(item.strip())
        if not field:
            return None
        if "(" in field[1]:
            count += 1
        else:
            bare.add(field[1].lower())
    if (count or keys) and not bare.issubset(keys):
        return None
    return Read(table.strip('"').lower(),sql[head.start(2):end],end,tuple(terms),bool(keys),count)


@dataclass
class Path:
    query: str
    cost: float
    features: list


class AccessModel(PlanModel):
    """Estimate competing index and scan costs from bounded row samples and plans."""
    def refresh(self):
        super().refresh()
        self.meta = {}

    def metadata(self,table):
        if table in self.meta:
            return self.meta[table]
        db = self.db
        t = quote(table)
        columns = {r[1].lower() for r in db.execute(f"PRAGMA main.table_xinfo({t})")}
        if "_rowid_" in columns:
            return None
        indexes = {}
        for _,name,unique,origin,partial in db.execute(f"PRAGMA main.index_list({t})"):
            if partial or origin=="pk":
                continue
            info = list(db.execute(f"PRAGMA main.index_info({quote(name)})"))
            if info and info[0][2]:
                indexes[name] = info[0][2].lower()
        if not indexes:
            self.meta[table] = None
            return None
        # Deterministic, stratified point lookups avoid scanning a large table.
        lo = db.execute(f"SELECT min(_rowid_) FROM main.{t}").fetchone()[0]
        hi = db.execute(f"SELECT max(_rowid_) FROM main.{t}").fetchone()[0]
        if lo is None:
            return None
        size = 192
        ids = ",".join(str(lo+((i*size+(i*109+79)%size)*(hi-lo+1))//(size*size))
                       for i in range(size))
        self.meta[table] = indexes,columns,ids
        return self.meta[table]

    def options(self,sql):
        try:
            return self._options(sql)
        except sqlite3.Error:
            return []

    def _options(self,sql):
        read = parse_read(sql)
        if not read or self.sizes.get(read.table,0)<2048:
            return []
        meta = self.metadata(read.table)
        if not meta:
            return []
        indexes,columns,ids = meta
        predicates = {}
        for col,op,term in read.terms:
            if col not in columns:
                return []
            predicates.setdefault(col,[]).append(term)
        viable = {k:v for k,v in indexes.items() if v in predicates}
        if not viable or len(viable)>5:
            return []
        base = plan(self.db,sql)
        match = _INDEX.search(base[0])
        if not match or match[1] or match[2] not in viable or not base[0].startswith("SEARCH "):
            return []
        used = match[2]
        keys = list(dict.fromkeys(viable.values()))
        stats = self.statistics(read,keys,predicates,ids)
        if stats is None:
            return []
        frequency,transitions,joint = stats
        first = frequency[viable[used]]
        # A low sample count cannot distinguish rare keys from absent keys.
        if first<.04:
            return []
        n = self.sizes[read.table]
        result = []
        for name in [used,None,*(k for k in viable if k!=used)]:
            hint = " INDEXED BY "+quote(name) if name else " NOT INDEXED"
            q = sql if name==used else sql[:read.end]+hint+sql[read.end:]
            details = base if name==used else plan(self.db,q)
            cover = "COVERING INDEX" in details[0]
            rate = frequency[viable[name]] if name else 1.
            # Rule baseline estimates a random table lookup at four sequential reads.
            cost = rate*(1 if cover or not name else 4)
            vector = [math.log1p(n),first,rate,joint,first-rate,
                      math.log((first+.005)/(rate+.005)),int(not name),int(cover),
                      len(keys),len(read.terms),read.aggregates,int(read.grouped),
                      int(any("TEMP B-TREE" in row for row in details)),
                      sum(op=="=" for _,op,_ in read.terms),transitions[viable[used]],
                      transitions[viable[name]] if name else 0]
            result.append(Path(q,cost,list(map(f32,vector))))
        return result

    def statistics(self,read,keys,predicates,ids):
        # Measure each leading column independently, including both range bounds.
        expr = [" AND ".join(predicates[key]) for key in keys]
        expr.append(" AND ".join(t[2] for t in read.terms))
        sample = ",".join(f"count(CASE WHEN {s} THEN 1 END)" for s in expr)
        # How often do adjacent sampled rowids agree on a predicate? Locality
        # determines whether the second lookup through an index is costly.
        flags = ",".join(f"group_concat(CASE WHEN {s} THEN '1' ELSE '0' END,'')" for s in expr[:-1])
        hits = self.db.execute(f"SELECT count(*),{flags},{sample} FROM {read.source} NOT INDEXED "
                               f"WHERE _rowid_ IN ({ids})").fetchone()
        if hits[0]<96:
            return None
        transitions = {k:(s.count("01")+s.count("10"))/len(s) for k,s in zip(keys,hits[1:])}
        frequency = dict(zip(keys,[k/hits[0] for k in hits[1+len(keys):-1]]))
        return frequency,transitions,hits[-1]/hits[0]

    def heuristic(self,sql):
        options = self.options(sql)
        return min(options,key=lambda opt:opt.cost).query if options else sql

    def uncached(self,sql):
        options = self.options(sql)
        best = sql
        threshold = self.weights["threshold"]
        for option in options[1:]:
            score = self.score(option.features)
            if score>threshold:
                threshold,best = score,option.query
        return best
