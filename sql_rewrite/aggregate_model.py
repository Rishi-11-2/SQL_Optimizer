"""Learn whether to push partial aggregates through an inner equijoin.

Trusted, static SQLite snapshots only. SUM/AVG require exact integer inputs,
including intermediates whose absolute sums fit in 53 bits. The evaluator
verifies every changed result. No query text or identifier enters the model.
"""
from dataclasses import dataclass
import math
import re
import sqlite3

from .plan_model import PlanModel, f32, plan, quote


@dataclass
class Proposal:
    sql: str
    features: list


def schema(db, table):
    return {r[1].lower(): r[2].upper() for r in db.execute(f"PRAGMA main.table_info({quote(table)})")}


# The common path builds the same expression nodes without tokenizing the entire
# statement in SQLGlot. Fall back to its SQLite parser for other forms.
_ID = r'(?:[A-Za-z_]\w*|"[A-Za-z_]\w*")'
_COL = rf"(?:{_ID}\.)?{_ID}"
_SOURCE = rf"({_ID})\s+(?:AS\s+)?({_ID})"
_SHAPE = re.compile(
    rf"\s*SELECT\s+([\w\".*(),\s]+?)\s+FROM\s+{_SOURCE}\s+(?:INNER\s+)?JOIN\s+{_SOURCE}"
    rf"\s+ON\s+({_ID}\.{_ID})\s*=\s*({_ID}\.{_ID})"
    rf"(?:\s+WHERE\s+({_ID}\.{_ID})\s*(=|>=|<=|>|<)\s*(-?[0-9]+|'[\w ]*'))?"
    rf"\s+GROUP\s+BY\s+([\w\".,\s]+?)\s*;?\s*",re.I|re.ASCII)
_PROJECTION = re.compile(
    rf"(?:({_COL})|(SUM|COUNT|AVG|MIN|MAX)\s*\(\s*({_COL}|\*)\s*\))(?:\s+AS\s+{_ID})?",re.I|re.ASCII)


def quick_parse(sql):
    match = _SHAPE.fullmatch(sql)
    if not match:
        return None
    from sqlglot import exp
    fields,t,a,u,b,left,right,col,op,literal,grouping = match.groups()
    def column(text):
        prefix,_,name = text.rpartition(".")
        return exp.column(name.strip('"'),table=prefix.strip('"') or None)
    projections = []
    for item in fields.split(","):
        part = _PROJECTION.fullmatch(item.strip())
        if not part:
            return None
        name,fn,arg = part.groups()
        if name:
            projections.append(column(name))
        else:
            aggregate = getattr(exp,fn.capitalize())
            projections.append(aggregate(this=exp.Star() if arg=="*" else column(arg)))
    groups = [s.strip() for s in grouping.split(",")]
    if not all(re.fullmatch(_COL,c,re.ASCII) for c in groups):
        return None
    tables = [exp.Table(this=exp.to_identifier(tn.strip('"')),alias=exp.to_identifier(alias.strip('"')))
              for tn,alias in ((t,a),(u,b))]
    where = None
    if col:
        cmp = {"=":exp.EQ,"<":exp.LT,">":exp.GT,"<=":exp.LTE,">=":exp.GTE}[op]
        value = exp.Literal.string(literal[1:-1]) if literal.startswith("'") else exp.Literal.number(literal)
        where = exp.Where(this=cmp(this=column(col),expression=value))
    return (exp.Select(expressions=projections),tables,exp.EQ(this=column(left),expression=column(right)),
            exp.Group(expressions=[column(c) for c in groups]),where)


def parse_query(sql):
    from sqlglot import exp, parse
    from sqlglot.errors import SqlglotError
    try:
        statements = parse(sql, read="sqlite")
    except SqlglotError:
        return None
    if len(statements)!=1 or type(statements[0]) is not exp.Select:
        return None
    root = statements[0]
    allowed = {"expressions","joins","from","from_","group","where"}
    if any(v and k not in allowed for k,v in root.args.items()):
        return None
    tables = list(root.find_all(exp.Table))
    joins = root.args.get("joins",[])
    group = root.args.get("group")
    if len(tables)!=2 or len(joins)!=1 or not group or not group.expressions:
        return None
    if any(t.db or t.catalog or not isinstance(t.this,exp.Identifier) for t in tables):
        return None
    join = joins[0]
    on = join.args.get("on")
    if join.side or join.kind not in ("","INNER") or join.method or type(on) is not exp.EQ:
        return None
    if not all(isinstance(c,exp.Column) and c.table for c in (on.left,on.right)):
        return None
    if any(type(c) is not exp.Column for c in group.expressions):
        return None
    # A filter local to one side can be applied before grouping or after the join.
    where = root.args.get("where")
    if where and any(type(node) not in (
            exp.Where,exp.And,exp.Or,exp.Paren,exp.EQ,exp.NEQ,exp.GT,exp.LT,exp.GTE,exp.LTE,
            exp.Column,exp.Identifier,exp.Literal,exp.Neg,exp.Is,exp.Null,exp.Not) for node in where.walk()):
        return None
    return root,tables,on,group,where


class AggregateModel(PlanModel):
    """Use .suggest(sql) for research proposals, .refresh() after snapshot changes."""

    def refresh(self):
        super().refresh()
        self.columns = {}
        self.small = max(self.sizes.values(),default=0)<4096

    def propose(self, sql):
        upper = sql.upper()
        if "JOIN" not in upper or "GROUP" not in upper or not any(
                k in upper for k in ("SUM","AVG","COUNT","MIN","MAX")):
            return None
        if not re.match(r"\s*select\b",sql,re.I) or re.search(
                r"\b(LIMIT|DISTINCT|HAVING|ORDER|UNION|EXCEPT|INTERSECT)\b|--|/\*",upper):
            return None
        parsed = quick_parse(sql) or parse_query(sql)
        if not parsed:
            return None
        from sqlglot import exp
        root,tables,on,group,where = parsed
        names = {t.alias_or_name.lower():t.name.lower() for t in tables}
        if len(names)!=2 or not all(name in self.sizes for name in names.values()):
            return None
        for name in names.values():
            if name not in self.columns:
                self.columns[name] = schema(self.db,name)
        cols = {a:self.columns[t] for a,t in names.items()}
        def owner(c):
            possible = [a for a in names if (not c.table or a==c.table.lower())
                        and c.name.lower() in cols[a]]
            return possible[0] if len(possible)==1 else None
        keys = {owner(c):c.name.lower() for c in (on.left,on.right)}
        if set(keys)!=set(names) or any("INT" not in cols[a][k] for a,k in keys.items()):
            return None
        grouped = {(owner(c),c.name.lower()) for c in group.expressions}
        dimensions = {a for a,_ in grouped}
        if len(dimensions)!=1 or None in dimensions:
            return None
        dim, = dimensions
        fact, = set(names)-dimensions
        if where:
            owners = {owner(c) for c in where.find_all(exp.Column)}
            if owners not in ({dim},{fact}):
                return None
            filter_side = next(iter(owners))
        else:
            filter_side = None
        def render(e):
            return e.sql(dialect="sqlite",identify=True)
        def ref(a,k):
            return quote(a)+"."+quote(k)
        inner = [ref(fact,keys[fact])+' AS "__key"']
        projection = []
        types = []
        for item in root.expressions:
            expr = item.this if isinstance(item,exp.Alias) else item
            if type(expr) is exp.Column and (owner(expr),expr.name.lower()) in grouped:
                projection.append(ref(dim,expr.name))
                continue
            if type(expr) not in (exp.Count,exp.Sum,exp.Avg,exp.Min,exp.Max) or expr.expressions:
                return None
            c = expr.this
            if type(c) is exp.Star and type(expr) is exp.Count:
                col = "*"
            elif type(c) is exp.Column and owner(c)==fact and "INT" in cols[fact][c.name.lower()]:
                col = ref(fact,c.name)
            else:
                return None
            op = expr.key.upper()
            types.append(op)
            def partial(aggregate):
                alias = "__p"+str(len(inner))
                inner.append(f"{aggregate}({col}) AS {quote(alias)}")
                return ref(fact,alias)
            if op=="AVG":
                value = f"(1.0 * SUM({partial('SUM')}) / SUM({partial('COUNT')}))"
            else:
                outer = "SUM" if op=="COUNT" else op
                value = f"{outer}({partial(op)})"
            projection.append(value)
        if not types:
            return None
        try:
            # SQLite renames columns in a derived table, including case changes
            # and :1 suffixes. Prepare the original SELECT directly instead.
            cur = self.db.execute(sql.strip().rstrip(";")+" LIMIT 0")
            labels = [r[0] for r in cur.description]
            if len(labels)!=len(projection) or len(set(labels))!=len(labels):
                return None
            projection = [f"{p} AS {quote(k)}" for p,k in zip(projection,labels)]
            source = {a:quote(t)+" AS "+quote(a) for a,t in names.items()}
            partial_sql = "SELECT "+", ".join(inner)+" FROM "+source[fact]
            if filter_side==fact:
                partial_sql += " "+render(where)
            partial_sql += " GROUP BY "+ref(fact,keys[fact])
            variant = ("SELECT "+", ".join(projection)+" FROM "+source[dim]+
                       " JOIN ("+partial_sql+") AS "+quote(fact)+" ON "+
                       ref(dim,keys[dim])+" = "+ref(fact,"__key"))
            if filter_side==dim:
                variant += " "+render(where)
            variant += " GROUP BY "+", ".join(ref(dim,c.name) for c in group.expressions)
            original = plan(self.db,sql)
            changed = plan(self.db,variant)
        except sqlite3.Error:
            return None
        n,m = self.sizes[names[fact]],self.sizes[names[dim]]
        x = [math.log1p(n),math.log1p(m),math.log((n+1)/(m+1)),
             len(group.expressions),len(types),int(filter_side==fact),int(filter_side==dim)]
        x.extend(types.count(t) for t in ("SUM","AVG","COUNT","MIN","MAX"))
        for details in (original,changed):
            x.extend(sum(s in line for line in details) for s in
                     ("SCAN ","SEARCH ","TEMP B-TREE","COVERING","AUTOMATIC","PRIMARY KEY","USING INDEX"))
        return Proposal(variant,list(map(f32,x)))

    def eligible(self,sql):
        return None if self.small else self.propose(sql)

    def uncached(self, sql):
        if self.skip_indexed_join(sql):
            return sql
        proposal = self.eligible(sql)
        if proposal and self.score(proposal.features)>self.weights["threshold"]:
            return proposal.sql
        return sql

    def skip_indexed_join(self, sql):
        """Preserve existing selective lookups before paying to parse a grouped join."""
        if self.small:
            return True
        upper = sql.upper()
        if not all(word in upper for word in ("JOIN","WHERE","GROUP")):
            return False
        if not re.match(r"\s*select\b",sql,re.I):
            return True
        try:
            details = plan(self.db,sql)
        except sqlite3.Error:
            return True
        return any(step.startswith("SEARCH ") and
                   ("USING INDEX " in step or "USING COVERING INDEX " in step)
                   for step in details)
