"""Candidates for read-only SQLite subqueries on deterministic snapshots."""
import json
import math
from pathlib import Path
import re
import sqlite3
from .join_filter import JoinFilter
from .evaluator import difference,execute,has_outer_order
from .plan_model import NAME,TOKEN,UNSTABLE,quote,plan,f32


def blocks(sql):
    """Track matching parentheses, ignoring delimiters inside quoted tokens."""
    if len(sql)>16384 or sql.upper().count("SELECT")<2:
        return
    spans = list(TOKEN.finditer(sql))
    w = [m.group().upper() for m in spans]
    if (not w or w[0] not in ("SELECT","WITH") or set(w)&(UNSTABLE|{"RECURSIVE","MATERIALIZED"})
            or ";" in w[:-1] or any(s.startswith(("--","/*")) for s in w)):
        return
    stack = []
    for i,word in enumerate(w):
        if word=="(":
            stack.append(i)
        elif word==")":
            if not stack:
                return
            j = stack.pop()
            if j and not stack and w[j+1]=="SELECT":
                yield spans,w,j,i


def repeated_scan(sql,routines,scans):
    """SQLite can report the CTE name in CO-ROUTINE but the alias in SCAN."""
    names = {name.casefold() for name in routines}
    tokens = TOKEN.findall(sql)
    for i,word in enumerate(tokens[:-2]):
        if word.upper() not in ("FROM","JOIN"):
            continue
        if tokens[i+1].strip('"`[]').casefold() not in names:
            continue
        alias = i+2+int(tokens[i+2].upper()=="AS")
        if alias<len(tokens) and NAME.fullmatch(tokens[alias]):
            names.add(tokens[alias].strip('"`[]').casefold())
    return any(s.startswith("SCAN ") and s[5:].casefold() in names for s in scans[1:])


def materializations(sql):
    """Hoist a derived table or annotate a named CTE without reprinting its SQL."""
    for spans,w,j,i in blocks(sql):
        if w[0]=="WITH" and w[j-1]=="AS" and j>=3 and NAME.fullmatch(w[j-2]):
            p = spans[j].start()
            yield "cte",sql[:p]+" MATERIALIZED "+sql[p:]
        if w[0]=="SELECT" and w[j-1] in ("FROM","JOIN"):
            name = "__nested_result"
            while name in sql.lower():
                name += "_"
            left,right = spans[j].start(),spans[i].end()
            yield "derived",("WITH "+quote(name)+" AS MATERIALIZED "+sql[left:right]+" "+
                              sql[:left]+quote(name)+sql[right:])


# Restrict decorrelation to a single equality between qualified columns and
# literal predicates local to each side. No inference from table or column names.
ID = r"[a-zA-Z_]\w*"
VAL = r"(?:-?\d+(?:\.\d+)?|'(?:[^']|'')*')"
PRED = rf"{ID}\.{ID}\s*(?:>=|<=|=|<>|>|<)\s*{VAL}"
CONDS = rf"{PRED}(?:\s+AND\s+{PRED})*"
SOURCE = rf"({ID})\s+(?:AS\s+)?({ID})"
HEAD = re.compile(rf"SELECT\s+[\w ,().*]+?\s+FROM\s+{SOURCE}\s+WHERE\s+(?:({CONDS})\s+AND\s+)?",re.I|re.ASCII)
EXISTS = re.compile(rf"(NOT\s+)?EXISTS\s*\(\s*SELECT\s+(?:1|\*)\s+FROM\s+{SOURCE}\s+WHERE\s+"
                    rf"({ID})\.({ID})\s*=\s*({ID})\.({ID})(?:\s+AND\s+({CONDS}))?\s*\)",re.I|re.ASCII)
MEMBER = re.compile(rf"({ID})\.({ID})\s+IN\s*\(\s*SELECT\s+({ID})\.({ID})\s+FROM\s+{SOURCE}"
                    rf"(?:\s+WHERE\s+({CONDS}))?\s*\)",re.I|re.ASCII)
TAIL = re.compile(rf"(?:\s+GROUP\s+BY\s+{ID}\.{ID}(?:\s*,\s*{ID}\.{ID})*)?\s*;?\s*",re.I|re.ASCII)


def local_conditions(condition,alias):
    return not condition or all(t.split(".",1)[0].lower()==alias.lower()
                                for t in re.split(r"\s+AND\s+",condition,flags=re.I))


def membership(sql):
    h = HEAD.match(sql)
    if not h:
        return
    outer,o,outer_cond = h.groups()
    match = EXISTS.match(sql,h.end())
    if match:
        neg,inner,t,a,x,b,y,cond = match.groups()
        if a.lower()==t.lower():
            a,x,b,y = b,y,a,x
        clause = f"{o}.{x} IN (SELECT {t}.{y} FROM {inner} AS {t}"+(f" WHERE {cond}" if cond else "")+")"
        if neg:
            clause = f"NOT COALESCE({clause},0)"
        kind = "list"
    else:
        match = MEMBER.match(sql,h.end())
        if not match:
            return
        a,x,b,y,inner,t,cond = match.groups()
        clause = (f"EXISTS (SELECT 1 FROM {inner} AS {t} WHERE {t}.{y}={o}.{x}"+
                  (f" AND {cond}" if cond else "")+")")
        kind = "probe"
    if (not TAIL.fullmatch(sql[match.end():]) or a.lower()!=o.lower() or b.lower()!=t.lower()
            or o.lower()==t.lower() or not local_conditions(cond,t) or not local_conditions(outer_cond,o)):
        return
    return kind,sql[:h.end()]+clause+sql[match.end():],(outer,o,x,outer_cond),(inner,t,y,cond)


def certain(node,lower,upper,threshold):
    """True/False only when every reachable leaf agrees. None means sample."""
    while "v" not in node:
        k,cut = node["k"],node["cut"]
        if upper[k]<=cut:
            node = node["l"]
        elif lower[k]>cut:
            node = node["r"]
        else:
            left = certain(node["l"],lower,upper,threshold)
            if left is None or left!=certain(node["r"],lower,upper,threshold):
                return None
            return left
    return node["v"]>threshold


class NestedSelector:
    """Per-snapshot model. Cache only metadata, not query results, choices or timings."""
    def __init__(self,db,weights=None):
        self.db = db
        self.weights = weights
        self.joins = JoinFilter(db,weights.get("join") if weights else None)
        self.columns = {}

    @classmethod
    def load(cls,db,path):
        return cls(db,json.loads(Path(path).read_text()))

    def refresh(self):
        self.columns.clear()
        self.joins.refresh()

    def verified(self,sql,arm="rule",seconds=5):
        """Offline advice on a trusted read-only snapshot. Runs both statements
        when proposing a change. Never treat a timeout as a match.
        """
        candidate,action = self.select(sql,arm)
        if candidate==sql:
            return sql,"keep"
        try:
            before = execute(self.db,sql,seconds=seconds)
            after = execute(self.db,candidate,seconds=seconds)
            mismatch = difference(before,after,has_outer_order(sql))
        except (ValueError,sqlite3.Error,OverflowError):
            return sql,"unverified"
        if mismatch:
            return sql,"rejected_"+mismatch["kind"]
        return candidate,action

    def describe(self,source):
        table,alias,key,condition = source
        if table not in self.columns:
            self.columns[table] = {r[1].lower():r[2].upper() for r in self.db.execute(
                f"PRAGMA main.table_info({quote(table)})")}
        if "INT" not in self.columns[table].get(key.lower(),""):
            return None
        n,ids = self.joins.profile(table)
        if not n:
            return None
        if not condition:
            return n,1.
        rate = self.db.execute(f"SELECT avg(CASE WHEN {condition} THEN 1.0 ELSE 0 END) "
                               f"FROM {quote(table)} AS {quote(alias)} NOT INDEXED WHERE _rowid_ IN ({ids})").fetchone()[0]
        return (n,rate) if rate is not None else None

    def candidate(self,sql,fast_arm=None):
        if len(sql)>16384 or sql.upper().count("SELECT")<2:
            return None
        try:
            proposal = membership(sql)
            if proposal:
                if UNSTABLE.intersection(t.upper() for t in TOKEN.findall(sql)):
                    return None
                kind,q,left,right = proposal
                bounds = fast_arm and self.weights.get("bounds")
                outer = self.describe((*left[:3],None) if bounds else left)
                inner = self.describe((*right[:3],None) if fast_arm else right)
                if not outer or not inner:
                    return None
                n,sel = outer
                m,hit = inner
                orig,alt = plan(self.db,sql),plan(self.db,q)
                probe,listplan = (orig,alt) if kind=="list" else (alt,orig)
                indexed = any(s.upper().startswith("SEARCH "+right[1].upper()+" ") for s in probe)
                if not indexed and kind=="probe":
                    return None
                x = [kind=="list",math.log1p(n),math.log1p(m),sel,hit,math.log1p(n*sel),
                     math.log1p(m*hit),math.log((n*sel+1)/(m+1)),indexed,
                     any("COVERING INDEX" in s for s in probe),bool(right[-1]),
                     listplan[0].startswith("SEARCH "), "GROUP BY" in sql.upper(),
                     "NOT EXISTS" in sql.upper(),len(probe),len(listplan),0]
                x = list(map(f32,x))
                if bounds:
                    # All varying features increase monotonically with their
                    # sample rate. x encodes the upper corner (both rates 1).
                    lo = x.copy()
                    if left[-1]:
                        lo[3],lo[5],lo[7] = 0.,0.,f32(math.log(1/(m+1)))
                    if right[-1]:
                        lo[4],lo[6] = 0.,0.
                    if fast_arm=="rule":
                        if self.rule(lo,self.weights["ratio"])==self.rule(x,self.weights["ratio"]):
                            return kind,q,x
                    else:
                        tree, = self.weights["trees"]
                        if certain(tree,lo,x,self.weights["threshold"]) is not None:
                            return kind,q,x
                    if left[-1]:
                        detail = self.describe(left)
                        if not detail:
                            return None
                        sel = detail[1]
                        x[3],x[5],x[7] = f32(sel),f32(math.log1p(n*sel)),f32(math.log((n*sel+1)/(m+1)))
                        if fast_arm=="model" and right[-1]:
                            lo[3],lo[5],lo[7] = x[3],x[5],x[7]
                            if certain(tree,lo,x,self.weights["threshold"]) is not None:
                                return kind,q,x
                if fast_arm=="model" and right[-1]:
                    # The single tree often decides without the inner sample.
                    # Delay that SQL query until the path actually needs it.
                    node, = self.weights["trees"]
                    while "v" not in node:
                        k = node["k"]
                        if k in (4,6):
                            detail = self.describe(right)
                            if not detail:
                                return None
                            x[4],x[6] = f32(detail[1]),f32(math.log1p(m*detail[1]))
                            break
                        node = node["l" if x[k]<=node["cut"] else "r"]
                return kind,q,x
            for kind,q in materializations(sql):
                steps = list(self.db.execute("EXPLAIN QUERY PLAN "+sql))
                original = [s[3] for s in steps]
                routines = {s[11:] for s in original if s.startswith("CO-ROUTINE ")}
                if not routines:
                    continue
                alt = plan(self.db,q)
                if not any("MATERIALIZE" in s for s in alt):
                    continue
                scans = [s for _,parent,_,s in steps if parent==0 and s.startswith(("SCAN ","SEARCH "))]
                # A coroutine scanned *inside* another loop can run once per outer row.
                loop = repeated_scan(sql,routines,scans)
                if loop and "JOIN" in sql.upper():
                    return kind,q,None
                x = [0]*16+[1]
                x[1:6] = [len(scans),len(original),len(alt),len(routines),sql.upper().count("JOIN")]
                x[6:10] = [int(t in sql.upper()) for t in ("GROUP","LIMIT","DISTINCT","WHERE")]
                return kind,q,list(map(f32,x))
        except sqlite3.Error:
            return None

    @staticmethod
    def rule(x,ratio):
        # A lookup per outer row is attractive for a small filtered outer
        # relation when the inner join key is indexed.
        if x[-1]:
            return False
        prefer_probe = x[8] and x[7]<math.log(ratio)
        return bool(x[0])!=bool(prefer_probe)

    def select(self,sql,arm="model"):
        if arm not in ("model","rule"):
            raise ValueError(arm)
        option = self.candidate(sql,arm if self.weights.get("compact",False) else None)
        if option:
            kind,q,x = option
            if x is None:
                return q,kind
            if arm=="rule":
                change = self.rule(x,self.weights["ratio"])
            else:
                value = 0.
                for tree in self.weights["trees"]:
                    while "v" not in tree:
                        tree = tree["l" if x[tree["k"]]<=tree["cut"] else "r"]
                    value += tree["v"]
                change = value/len(self.weights["trees"])>self.weights["threshold"]
            return (q,kind) if change else (sql,"keep")
        # Reuse the separately trained join selector inside a self-contained
        # inner SELECT, preserving the original outer SQL byte for byte.
        if "JOIN" in sql.upper() and sql.upper().count("SELECT")>1:
            for spans,w,j,i in blocks(sql):
                # SQLite uses the expression text as an unaliased projection's
                # output name. Rewriting that expression can change the schema.
                if w[0]!="SELECT" or "FROM" not in w[:j]:
                    continue
                inner = sql[spans[j].end():spans[i].start()].strip()
                if "JOIN" not in inner.upper():
                    continue
                q,kind,_ = self.joins.select(inner,arm)
                if q!=inner:
                    return sql[:spans[j].end()]+q+sql[spans[i].start():],"inner_"+kind
        return sql,"keep"
