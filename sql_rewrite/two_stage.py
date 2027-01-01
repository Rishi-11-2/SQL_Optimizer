"""Route read-only SQLite joins before buying filter samples and alternative plans."""
import math
import re
import sqlite3

from .join_filter import simple_name
from .plan_model import NAME, f32, plan
from .transfer import Transfer

# This recognizer only decides whether to spend time on full analysis. It cannot
# change SQL. The second stage retains the normal parser and safety checks.
SOURCE = re.compile(r"\b(?:FROM|JOIN)\s+("+NAME.pattern+r")(?:\s+(?:AS\s+)?("+NAME.pattern+r"))?", re.I)
FEATURES = ("driver", "largest", "smallest", "joins", "temporary_index", "index_scan",
            "primary_key_lookups", "sort", "where", "and_count", "group", "limit")


def score(tree,x):
    while "leaf" not in tree:
        tree = tree["left" if x[tree["key"]]<=tree["cut"] else "right"]
    return tree["leaf"]


def size_rule(x,t):
    return x[1]>=t[0] if x[4] else x[0]>=t[1]


class TwoStage(Transfer):
    """Cache per-table metadata only. Recreate for a different snapshot."""
    def features(self,sql):
        if len(sql)>16384:
            return None
        u = sql.upper()
        if "JOIN" not in u or u.count("SELECT")!=1 or not u.lstrip().startswith("SELECT"):
            return None
        try:
            steps = plan(self.db,sql)
            if not steps or not steps[0].startswith("SCAN "):
                return None
            driver = simple_name(steps[0].split()[1])
            sizes = []
            n = 0
            for name,alias in SOURCE.findall(sql):
                table = simple_name(name)
                size,_ = self.profile(table)
                sizes.append(size)
                if driver in (table,simple_name(alias)):
                    n = size
            if not n or len(sizes)<2:
                return None
            return [f32(math.log1p(n)),f32(math.log1p(max(sizes))),f32(math.log1p(min(sizes))),
                    len(sizes)-1,int(any("AUTOMATIC" in s for s in steps)),int("INDEX" in steps[0]),
                    sum("INTEGER PRIMARY KEY" in s for s in steps),
                    int(any("TEMP B-TREE" in s for s in steps)),int("WHERE" in u),u.count(" AND "),
                    int("GROUP BY" in u),int("LIMIT" in u)]
        except (sqlite3.Error,IndexError,OverflowError):
            return None

    def select(self,sql,arm="model"):
        if arm in ("rule","legacy","always"):
            return super().select(sql,"model" if arm=="always" else arm)
        if arm not in ("model","fast_rule","matched_rule"):
            raise ValueError(arm)
        x = self.features(sql)
        if x is None:
            return sql,"skip",0
        gate = self.weights["gate"]
        route = size_rule(x,gate["cutoffs"]) if arm=="fast_rule" else score(gate["tree"],x)>0
        if not route:
            return sql,"skip",0
        return super().select(sql,"model" if arm=="model" else "rule")
