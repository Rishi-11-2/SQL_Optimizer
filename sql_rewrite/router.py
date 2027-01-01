"""Cost-sensitive second-stage selection and a shared inner-scan intervention."""
import math
import re
import sqlite3

from .join_filter import parse_block, simple_name, grouped_projection_safe
from .plan_model import NAME, TOKEN, f32, plan
from .transfer import Transfer
from .two_stage import TwoStage, score, size_rule

TABLE = re.compile(r"\b(?:FROM|JOIN)\s+("+NAME.pattern+r")"
                   r"(?:\s+(?:AS\s+)?(?!(?:INNER|JOIN|ON|WHERE)\b)("+NAME.pattern+r"))?",re.I)


def inner_scan(db,sql,steps,*,pin=False):
    """Allow SQLite to drive from the scanned table instead of scanning it per lookup."""
    access = [s for s in steps if s.startswith(("SCAN ","SEARCH "))]
    if not access or not access[0].startswith("SEARCH ") or not any(
            s.startswith("SCAN ") or "<?" in s or ">?" in s for s in access[1:]):
        return None
    block = parse_block(sql)
    if not block or not grouped_projection_safe(TOKEN.findall(sql)):
        return None
    tables = block[0]
    lead = tables.get(simple_name(access[0].split()[1]))
    if not lead or len(access)!=len(tables):
        return None
    for table in [lead]+[t for t in tables.values() if t!=lead]:
        q = sql[:table.end]+" NOT INDEXED"+sql[table.end:]
        other = [s for s in plan(db,q) if s.startswith(("SCAN ","SEARCH "))]
        if (len(other)==len(access) and other[0].startswith("SCAN ") and
                all(s.startswith("SEARCH ") and "=?" in s for s in other[1:])):
            return q
    if pin:
        # Diagnostic variant only. For the inner equijoins accepted by parse_block,
        # constrain SQLite to visit the first table before the second. Token
        # offsets preserve quoted identifiers, literals and the ON clause.
        first = next(iter(tables.values()))
        hit = re.match(r"\s+(?:INNER\s+)?JOIN\s+",sql[first.end:],re.I)
        if not hit:
            return None
        q = sql[:first.end]+" NOT INDEXED CROSS JOIN "+sql[first.end+hit.end():]
        other = [s for s in plan(db,q) if s.startswith(("SCAN ","SEARCH "))]
        if (len(other)==len(access) and other[0].startswith("SCAN ") and
                all(s.startswith("SEARCH ") and "=?" in s for s in other[1:])):
            return q
    return None


class Router(TwoStage):
    pin = False

    def select(self,sql,arm="model"):
        self.path = "skip"
        if arm not in ("model","matched_rule"):
            return super().select(sql,arm)
        u = sql.upper()
        if len(sql)>16384 or "JOIN" not in u or u.count("SELECT")!=1 or not u.lstrip().startswith("SELECT"):
            return sql,"skip",0
        try:
            steps = plan(self.db,sql)
            if not steps:
                return sql,"skip",0
            if not steps[0].startswith("SCAN "):
                candidate = inner_scan(self.db,sql,steps,pin=self.pin)
                if candidate:
                    self.path = "rescue"
                    return candidate,"rescue",1
                return sql,"skip",0
            driver = simple_name(steps[0].split()[1])
            auto = int(any("AUTOMATIC" in s for s in steps))
            gate = self.weights["gate"]
            sizes = []
            n = 0
            for m in TABLE.finditer(sql):
                name = simple_name(m[1])
                size = self.profile(name)[0]
                sizes.append(size)
                if driver==simple_name(m[2] or name):
                    n = size
                    if not auto:
                        x = [f32(math.log1p(n)),0,0,0,0]
                        if not self.route(x,arm,gate):
                            return sql,"skip",0
            if not n or len(sizes)<2:
                return sql,"skip",0
            x = [f32(math.log1p(n)),f32(math.log1p(max(sizes))),f32(math.log1p(min(sizes))),
                 len(sizes)-1,auto,int("INDEX" in steps[0]),sum("INTEGER PRIMARY KEY" in s for s in steps),
                 int(any("TEMP B-TREE" in s for s in steps)),int("WHERE" in u),u.count(" AND "),
                 int("GROUP BY" in u),int("LIMIT" in u)]
            if auto and not self.route(x,arm,gate):
                return sql,"skip",0
            self.path = "rule" if arm=="matched_rule" else score(self.weights["router"],x)
            if self.path=="skip":
                return sql,"skip",0
            return Transfer.select(self,sql,self.path)
        except (sqlite3.Error,IndexError,OverflowError):
            self.path = "skip"
            return sql,"skip",0

    @staticmethod
    def route(x,arm,gate):
        return size_rule(x,gate["cutoffs"]) if arm=="matched_rule" else score(gate["tree"],x)>0
