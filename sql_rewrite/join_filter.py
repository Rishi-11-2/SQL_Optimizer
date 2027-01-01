"""Plan alternatives for deterministic single-block SQLite inner joins.

Only consider trusted read-only SQL on a fixed snapshot. Keep the source join
and its predicates intact. A proposal still needs differential validation.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sqlite3

from .plan_model import TOKEN, NAME, UNSTABLE, f32, plan, quote

BLOCKED = UNSTABLE | set("LEFT RIGHT OUTER FULL CROSS NATURAL USING WITH UNION EXCEPT INTERSECT INDEXED WINDOW OFFSET".split())
BOUNDARIES = {"GROUP","HAVING","ORDER","LIMIT",";"}
ATOM = re.compile(r"""(?:-?\d+(?:\.\d+)?|'(?:[^']|'')*'|"(?:[^"]|"")*"|NULL)""",re.I)
FILTER = re.compile(r"""\s*(?:=|==|<>|!=|>=|<=|>|<|IS\s+(?:NOT\s+)?|(?:NOT\s+)?LIKE\s+)\s*(.+?)\s*$""",re.I)


@dataclass(frozen=True)
class Table:
    name: str
    alias: str
    end: int
    source: str


def simple_name(s):
    return s.strip('"[]' + chr(96)).casefold()


def grouped_projection_safe(tokens):
    """Conservatively allow grouped keys and plain, aggregate-only expressions."""
    words = [x.upper() for x in tokens]
    if "GROUP" not in words:
        return True
    start = words.index("GROUP")
    if words[start+1:start+2]!=["BY"]:
        return False
    end = next((i for i in range(start+2,len(words))
                if words[i] in {"HAVING","ORDER","LIMIT",";"}),len(words))
    def split(items):
        depth = 0
        field = []
        for word in items:
            depth += (word=="(")-(word==")")
            if depth==0 and word==",":
                yield tuple(field)
                field = []
            else:
                field.append(word)
        yield tuple(field)
    keys = set(split(words[start+2:end]))
    begin = 2 if words[1]=="DISTINCT" else 1
    for expr in split(words[begin:words.index("FROM")]):
        if len(expr)>2 and expr[-2]=="AS":
            expr = expr[:-2]
        if expr in keys:
            continue
        i = 0
        aggregate = False
        while i<len(expr):
            tok = expr[i]
            if tok in {"COUNT","SUM","AVG","TOTAL","MIN","MAX"} and expr[i+1:i+2]==("(",):
                i += 2
                depth = 1
                while i<len(expr) and depth:
                    if depth==1 and expr[i]==",":
                        return False
                    depth += (expr[i]=="(")-(expr[i]==")")
                    i += 1
                if depth:
                    return False
                aggregate = True
            elif tok.isdecimal() or tok in {"+","-","*","/",".","(",")"}:
                i += 1
            else:
                return False
        if not aggregate:
            return False
    return True


def parse_block(sql):
    if len(sql)>16384 or "JOIN" not in sql.upper():
        return None
    spans = list(TOKEN.finditer(sql))
    w = [m.group() for m in spans]
    u = [s.upper() for s in w]
    if (not u or u[0]!="SELECT" or u.count("SELECT")!=1 or u.count("FROM")!=1 or
            set(u)&BLOCKED or ";" in u[:-1] or any(s.startswith(("--","/*")) for s in u)):
        return None
    top = []
    depth = 0
    for i,v in enumerate(u):
        if not depth:
            top.append(i)
        depth += (v=="(")-(v==")")
        if depth<0:
            return None
    if depth:
        return None
    # A limit with no order can silently change which rows survive.
    if "LIMIT" in u and "ORDER" not in u:
        return None
    start = u.index("FROM")
    stop = next((i for i in top if i>start and u[i] in BOUNDARIES),len(w))
    where = next((i for i in top if start<i<stop and u[i]=="WHERE"),stop)
    tables,edges = {},[]
    i = start
    while i<where:
        if u[i]=="INNER":
            i += 1
        if i+1>=where or u[i]!=("JOIN" if tables else "FROM") or not NAME.fullmatch(w[i+1]):
            return None
        i += 1
        source_start = spans[i].start()
        name = alias = simple_name(w[i])
        i += 1
        if i<where and u[i]=="AS":
            i += 1
        if i<where and u[i] not in ("JOIN","INNER","ON") and NAME.fullmatch(w[i]):
            alias = simple_name(w[i])
            i += 1
        end = spans[i-1].end()
        if alias in tables:
            return None
        tables[alias] = Table(name,alias,end,sql[source_start:end])
        if len(tables)>1:
            if (i+8>where or u[i]!="ON" or w[i+2]!="." or w[i+4]!="=" or w[i+6]!="."
                    or not all(NAME.fullmatch(w[i+k]) for k in (1,3,5,7))):
                return None
            a,b = simple_name(w[i+1]),simple_name(w[i+5])
            if a==b or a not in tables or b not in tables or alias not in (a,b):
                return None
            edges.append((a,w[i+3],b,w[i+7]))
            i += 8
    if not edges:
        return None
    predicates = {k:[] for k in tables}
    if where<stop:
        delimiters = [i for i in top if where<i<stop and u[i]=="AND"]
        if any(u[i] in ("OR","BETWEEN","CASE") for i in top if where<i<stop):
            return None
        for left,right in zip([where]+delimiters,delimiters+[stop]):
            j = left+1
            if j+3>=right or w[j+1]!="." or not NAME.fullmatch(w[j+2]):
                continue
            a = simple_name(w[j])
            if a not in tables:
                continue
            rhs = sql[spans[j+2].end():spans[right-1].end()]
            hit = FILTER.fullmatch(rhs)
            if hit and ATOM.fullmatch(hit[1]):
                predicates[a].append(sql[spans[j].start():spans[right-1].end()])
    boundary = spans[stop].start() if stop<len(w) else len(sql)
    return tables,edges,predicates,boundary


@dataclass
class Option:
    kind: str
    query: str
    features: list


class JoinFilter:
    """Cache only table metadata, never test decisions, labels or timings."""
    def __init__(self,db,weights=None):
        self.db = db
        self.weights = weights
        self.profile = lru_cache(maxsize=512)(self._profile)

    @classmethod
    def load(cls,db,path):
        """Load the exported CPU model without a scikit-learn runtime."""
        return cls(db,json.loads(Path(path).read_text()))

    def refresh(self):
        """Invalidate rowid estimates after changes to the database."""
        self.profile.cache_clear()

    def suggest(self,sql):
        """Return a guarded proposal. Validate on the target snapshot before use."""
        return self.select(sql)[0]

    def _profile(self,name):
        table = quote(name)
        try:
            if any(r[1].lower()=="_rowid_" for r in self.db.execute(f"PRAGMA main.table_info({table})")):
                return 0,""
            low = self.db.execute(f"SELECT min(_rowid_) FROM main.{table}").fetchone()[0]
            high = self.db.execute(f"SELECT max(_rowid_) FROM main.{table}").fetchone()[0]
        except sqlite3.Error:
            return 0,""
        if low is None:
            return 0,""
        n = high+1-low
        # Approximate cardinality by rowid span. Sampling is bounded, even for sparse keys.
        count = min(128,n)
        ids = ",".join(str(low+((i*count+(79*i+31)%count)*n)//(count*count)) for i in range(count))
        return n,ids

    def options(self,sql):
        try:
            return self._options(sql)
        except sqlite3.Error:
            return []

    def select(self,sql,arm="model"):
        """Return KEEP if the winner has uncertain grouping or a new inner scan."""
        opts = self.options(sql)
        if arm not in {"rule","model"}:
            raise ValueError(arm)
        selected = self.rule(opts,self.weights["rule"]) if arm=="rule" else self.model(opts)
        if not selected:
            return sql,"keep",len(opts)
        if "GROUP" in sql.upper() and not grouped_projection_safe(TOKEN.findall(sql)):
            return sql,"group_guard",len(opts)
        if selected.kind=="filter":
            # A leading indexed lookup followed by a full scan can repeat that
            # scan for every surviving key. Do not introduce this nested loop.
            try:
                driver = next((s.split()[1] for s in plan(self.db,sql) if s.startswith("SCAN ")),None)
                if not driver:
                    return sql,"scan_guard",len(opts)
                for step in plan(self.db,selected.query):
                    if step.startswith("SCAN ") and step.split()[1]==driver:
                        break
                    if step.startswith("SEARCH "):
                        return sql,"scan_guard",len(opts)
            except sqlite3.Error:
                return sql,"scan_guard",len(opts)
        return selected.query,selected.kind,len(opts)

    def _options(self,sql):
        block = parse_block(sql)
        if not block:
            return []
        tables,edges,filters,end = block
        details = plan(self.db,sql)
        access = {}
        for line in details:
            m = re.match(r"(SCAN|SEARCH) (\S+)",line)
            if m and simple_name(m[2]) in tables:
                access[simple_name(m[2])] = line
        if len(access)!=len(tables):
            return []
        driver = next(iter(access))
        if not access[driver].startswith("SCAN "):
            return []
        n,_ = self.profile(tables[driver].name)
        if not n:
            return []
        result = []
        for alias,step in access.items():
            if alias==driver or not step.startswith("SEARCH "):
                continue
            auto = "AUTOMATIC" in step
            parts = filters[alias]
            if not auto and not parts:
                continue
            table = tables[alias]
            m,ids = self.profile(table.name)
            if not m:
                continue
            if auto:
                # Disallow a transient index only when SQLite still has a keyed join.
                q = sql[:table.end]+" NOT INDEXED"+sql[table.end:]
                other = plan(self.db,q)
                if (other!=details and sum(x.startswith("SCAN ") for x in other)==1
                        and sum("AUTOMATIC" in x for x in other)<=sum("AUTOMATIC" in x for x in details)):
                    result.append(self.option("flip",q,step,n,m,1.,tables,parts,filters[driver],details))
            if not parts:
                continue
            for a,x,b,y in edges:
                if b==driver:
                    a,x,b,y = b,y,a,x
                if a!=driver or b!=alias:
                    continue
                condition = " AND ".join(parts)
                hit,total = self.db.execute(
                    f"SELECT count(CASE WHEN {condition} THEN 1 END),count(*) FROM {table.source} "
                    f"NOT INDEXED WHERE _rowid_ IN ({ids})").fetchone()
                if total<min(8,m):
                    continue
                # Keep the original inner join to preserve duplicate matches and projections.
                guard = f"{quote(driver)}.{x} IN (SELECT {quote(alias)}.{y} FROM {table.source} WHERE {condition})"
                q = sql[:end].rstrip()+" AND "+guard+" "+sql[end:]
                result.append(self.option("filter",q,step,n,m,hit/total,tables,parts,filters[driver],details))
        return result

    @staticmethod
    def option(kind,q,step,n,m,rate,tables,parts,driver_parts,details):
        vals = [kind=="flip",math.log1p(n),math.log1p(m),math.log((n+1)/(m+1)),
                rate,math.log1p(rate*m),len(parts),len(driver_parts),len(tables),
                "AUTOMATIC" in step,"COVERING" in step,"INTEGER PRIMARY KEY" in step,
                any("TEMP B-TREE" in d for d in details),any("=" in p for p in parts)]
        return Option(kind,q,list(map(f32,vals)))

    @staticmethod
    def rule(options,params):
        min_rows,max_ratio,max_rate,auto_ratio = params
        best,score = None,0.
        for o in options:
            flip,n,m,ratio,rate = o.features[:5]
            if flip:
                value = m-n+1 if m>=math.log1p(min_rows) and m-n>=math.log(auto_ratio) else 0.
            else:
                value = (1-rate) if n>=math.log1p(min_rows) and -ratio<=math.log(max_ratio) and rate<=max_rate else 0.
            if value>score:
                best,score = o,value
        return best

    def model(self,options):
        best,score = None,self.weights["threshold"]
        for o in options:
            value = 0.
            for node in self.weights["trees"]:
                while "leaf" not in node:
                    node = node["left" if o.features[node["key"]]<=node["cut"] else "right"]
                value += node["leaf"]
            value /= len(self.weights["trees"])
            if value>score:
                best,score = o,value
        return best
