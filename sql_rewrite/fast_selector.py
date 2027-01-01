"""Low-latency selection for the project's single-table SQLite data contract."""
import calendar
import json
from pathlib import Path
import re

from .evaluator import execute


class FastSelector:
    """Bind once to a schema with ISO dates and indexed, nullable integer customer IDs."""

    def __init__(self, schema, tree=None):
        self.tree = tree
        if not all(re.fullmatch("[a-z_]+", name) for name in vars(schema).values()):
            raise ValueError("Expected simple SQLite identifiers")
        self.schema = schema
        self.split = f" FROM {schema.table} WHERE "
        # Only plain, unquoted identifiers and simple string literals enter this fast path.
        self.unsupported = re.compile(
            r'--|/\*|[;`"\[\]]|\b(?:JOIN|UNION|INTERSECT|EXCEPT|COLLATE|WITH|WINDOW)\b', re.I)
        prefix = r"(?P<left>^|\bAND\s+|\bOR\s+|\bNOT\s+|\()\s*"
        suffix = r"(?=\s*(?:\)|$|\b(?:AND|OR|GROUP BY|ORDER BY|LIMIT|HAVING)\b))"
        self.month = re.compile(prefix + rf"substr\({schema.date},1,7\) = '(?P<ym>20[0-9]{{2}}-(?:0[1-9]|1[0-2]))'" + suffix)
        self.integer = re.compile(prefix + rf"{schema.customer} \+ 0 = (?P<key>[0-9]{{1,18}})" + suffix)
        self.probe = f"SELECT 1 FROM {schema.table} WHERE {schema.customer} = ? LIMIT 1 OFFSET 512"

    @classmethod
    def load(cls, schema, path):
        return cls(schema, json.loads(Path(path).read_text())["nodes"])

    def menu(self, sql):
        """Return equivalent candidates, or KEEP only for unsupported syntax."""
        options = {"KEEP":sql}
        if not sql.startswith("SELECT ") or self.unsupported.search(sql):
            return options, None
        if len(re.findall(r"\bSELECT\b", sql, re.I)) != 1:
            return options, None
        # Reject literals containing SQL-like text, escaped quotes, or unmatched quotes.
        if "'" in re.sub(r"'[a-zA-Z0-9_-]*'", "", sql) or "''" in sql:
            return options, None
        select, sep, tail = sql.partition(self.split)
        if not sep:
            return options, None
        month = self.month.search(tail)
        integer = self.integer.search(tail)
        if not (month and integer):
            return options, None
        ym = month["ym"]
        year, number = map(int, ym.split("-"))
        if year > 2030:
            return options, None
        last = calendar.monthrange(year, number)[1]
        date = self.schema.date
        interval = f"({date} BETWEEN '{ym}-01' AND '{ym}-{last:02d}')"
        equality = f"({self.schema.customer} = {integer['key']})"
        start = select + sep
        def replace(text, match, predicate):
            return text[:match.end("left")] + predicate + text[match.end():]

        with_date = replace(tail, month, interval)
        with_key = replace(tail, integer, equality)
        # Replace the rightmost span first to preserve the other match offsets.
        if month.start() < integer.start():
            both = replace(with_key, month, interval)
        else:
            both = replace(with_date, integer, equality)
        options.update(MONTH=start+with_date, INTEGER=start+with_key, BOTH=start+both)
        return options, int(integer["key"])

    def features(self, db, options, key):
        # Bounded index probe. No COUNT scan, query timings, or precomputed histogram.
        common = db.execute(self.probe, (key,)).fetchone() is not None
        sql = options["KEEP"]
        values = [int(common), int(" OR " in sql), int(" LIMIT " in sql),
                  int(" GROUP BY " in sql), int(" ORDER BY " in sql), int("NOT (" in sql)]
        for action in ("BOTH", "MONTH", "INTEGER", "KEEP"):
            detail = " ".join(r[-1] for r in execute(db,options[action],explain=True)[1])
            values.extend(int(marker in detail) for marker in
                          ("by_customer", "by_date", "by_status", "PRIMARY KEY", "MULTI-INDEX",
                           "TEMP B-TREE", "SCAN ", "COVERING"))
        return values

    def choose(self, db, sql, *, use_tree=True):
        options, key = self.menu(sql)
        if key is None:
            return "KEEP", sql
        action = "BOTH"
        if use_tree:
            if not self.tree:
                raise ValueError("Load a fitted tree before selection")
            values = self.features(db, options, key)
            node = self.tree[0]
            while "action" not in node:
                node = self.tree[node["left"] if values[node["feature"]] <= node["threshold"] else node["right"]]
            action = node["action"]
        return action, options[action]
