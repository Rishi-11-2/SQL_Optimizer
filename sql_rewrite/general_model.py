"""SQLite plan comparison for queries outside the specialized join grammar.

Inference needs no training libraries. Use on trusted SQLite snapshots.
"""
import re
import sqlite3

from .cost_model import predict, ID, NUM
from .plan_model import candidates, catalog

# A single shared action space includes the unchanged query. Mask absent plans.
ACTIONS = ("keep", "membership", "left_first", "right_first",
           "scan_0", "scan_1", "scan_2", "scan_3")
OPERATORS = re.compile(r"\b(?:group|having|distinct|join|in|exists|order|count|where|or|and|between|like|is|select)\b|[<>=]",re.I)
KEYS = "group having distinct join in exists order count where or and between like is select < > =".split()


def extract(db, sql, sizes):
    options = {c.action:c for c in candidates(db,sql,sizes)}
    if not options:
        return (), {}
    tokens = OPERATORS.findall(sql.lower())
    x = [tokens.count(k) for k in KEYS]
    # Features from EXPLAIN QUERY PLAN for the original and each available
    # alternative. Never pass identifiers, database IDs or timing labels.
    x.extend(next(iter(options.values())).vector[:12])
    for name in ACTIONS[1:]:
        candidate = options.get(name)
        x.append(int(candidate is not None))
        x.extend(candidate.vector[12:24] if candidate else [0]*12)
    return x, options


class General:
    def __init__(self, db, weights):
        self.db = db
        self.tree = weights["tree"]
        self.sizes = catalog(db)

    def choose(self,sql):
        if len(sql)>16384 or not re.match(r"\s*SELECT\b",sql,re.I):
            return sql,"keep"
        try:
            x, options = extract(self.db,sql,self.sizes)
        except (sqlite3.Error, ValueError, OverflowError):
            return sql,"keep"
        if options:
            action = ACTIONS[predict(self.tree,x)]
            if action in options:
                return options[action].sql,action
        return sql,"keep"


def compile_tree(node):
    """Precompile cheap splits. Stop at the first actual plan dependency."""
    if isinstance(node,int):
        return node
    feature,cut,left,right = node
    if feature>=len(KEYS):
        return None
    key = KEYS[feature]
    token = re.compile(r"\b"+key+r"\b" if key.isalpha() else key,re.I)
    return (token,cut,compile_tree(left),compile_tree(right))


class LazyGeneral(General):
    """Skip EXPLAIN entirely on keep leaves and render eligible scan hints lazily."""
    def __init__(self,db,weights):
        super().__init__(db,weights)
        self.root = compile_tree(self.tree)

    def choose(self,sql):
        if len(sql)>16384:
            return sql,"keep"
        node = self.root
        while isinstance(node,tuple):
            token,cut,left,right = node
            node = left if len(token.findall(sql))<=cut else right
        if node is None:
            return super().choose(sql)
        if not node:
            return sql,"keep"
        action = ACTIONS[node]
        if action.startswith("scan_"):
            # A scan can change which row supplies bare aggregate columns.
            # Restrict direct suggestions to a single-table count with OR
            # predicates. Unknown expressions and subqueries are left alone.
            m = SAFE_COUNT.fullmatch(sql)
            if not m or action!="scan_0" or m["table"].lower() not in self.sizes:
                return sql,"keep"
            pos = m.end("source")
            return sql[:pos]+" NOT INDEXED"+sql[pos:],action
        return super().choose(sql)


TERM = rf"(?:{ID}\.)?{ID}\s*(?:<=|>=|<|>|=)\s*{NUM}"
SAFE_COUNT = re.compile(
    rf"\s*SELECT\s+count\(\*\)\s+FROM\s+(?P<source>(?P<table>{ID})(?:\s+(?:AS\s+)?{ID})?)\s+"
    rf"WHERE\s+{TERM}(?:\s+(?:OR|AND)\s+{TERM})+\s*;?\s*",re.ASCII|re.I)
