"""Reuse a small index sample across different read queries on one SQLite snapshot."""
from bisect import bisect_left, bisect_right
import sqlite3

from .access_model import AccessModel, _TERM
from .plan_model import quote


class ColumnSample:
    """Each bit represents one sampled row in rowid order. NULL has no bit."""
    def __init__(self, values):
        ordered = sorted((v,i) for i,v in enumerate(values) if v is not None)
        self.keys = []
        self.prefix = [0]
        for value,position in ordered:
            self.keys.append(value)
            self.prefix.append(self.prefix[-1] | (1 << position))

    def matches(self,op,value):
        lo = self.prefix[bisect_left(self.keys,value)]
        hi = self.prefix[bisect_right(self.keys,value)]
        if op=="=":
            return hi ^ lo
        if op=="<":
            return lo
        if op=="<=":
            return hi
        if op==">":
            return self.prefix[-1] ^ hi
        if op==">=":
            return self.prefix[-1] ^ lo
        raise ValueError(op)


class SnapshotAccess(AccessModel):
    """For repeated reads on one stable schema/data snapshot. Refresh after writes."""
    def __init__(self,db,weights,*,tables=None):
        self.tables = None if tables is None else frozenset(t.lower() for t in tables)
        super().__init__(db,weights)

    def refresh(self):
        if self.tables is None:
            super().refresh()
        else:
            if hasattr(self,"suggest"):
                self.suggest.cache_clear()
            self.meta = {}
            self.sizes = {}
            for table in self.tables:
                ddl = self.db.execute("SELECT sql FROM main.sqlite_schema WHERE type='table' "
                                      "AND name=? COLLATE NOCASE",(table,)).fetchone()
                if ddl and ddl[0] and "VIRTUAL TABLE" not in ddl[0].upper() and not table.startswith("sqlite_"):
                    self.sizes[table] = self.db.execute(f"SELECT count(*) FROM main.{quote(table)}").fetchone()[0]
        self.samples = {}
        self.has_index = False
        for table,size in self.sizes.items():
            if size<2048:
                continue
            try:
                meta = self.metadata(table)
                if not meta:
                    continue
                self.has_index = True
                indexes,_,ids = meta
                columns = list(dict.fromkeys(indexes.values()))
                if len(columns)>16:
                    continue
                # Exclude indices with non-binary text ordering from Python comparisons.
                special = {key for name,key in indexes.items()
                           if self.db.execute(f"PRAGMA main.index_xinfo({quote(name)})").fetchone()[4]!="BINARY"}
                columns = [k for k in columns if k not in special]
                if not columns:
                    continue
                projection = ",".join(quote(k) for k in columns)
                rows = self.db.execute(f"SELECT {projection} FROM main.{quote(table)} NOT INDEXED "
                                       f"WHERE _rowid_ IN ({ids}) ORDER BY _rowid_").fetchall()
                if len(rows)<96:
                    continue
                samples = {}
                for key,values in zip(columns,zip(*rows)):
                    if any(isinstance(v,bytes) or (isinstance(v,str) and len(v)>256) for v in values):
                        continue
                    try:
                        samples[key] = ColumnSample(values)
                    except TypeError:
                        continue
                self.samples[table] = len(rows),samples
            except sqlite3.Error:
                # A WITHOUT ROWID table may lack a usable sample.
                continue

    def options(self,sql):
        if not self.has_index or "WHERE" not in sql.upper():
            return []
        return super().options(sql)

    def statistics(self,read,keys,predicates,ids):
        cached = self.samples.get(read.table)
        if not cached or not predicates.keys() <= cached[1].keys():
            return super().statistics(read,keys,predicates,ids)
        size,samples = cached
        all_rows = (1<<size)-1
        masks = {}
        joint = all_rows
        try:
            for key,op,term in read.terms:
                literal = _TERM.fullmatch(term)[3]
                if literal.startswith("'"):
                    value = literal[1:-1].replace("''","'")
                elif "." in literal:
                    value = float(literal)
                else:
                    value = int(literal)
                mask = samples[key].matches(op,value)
                masks[key] = masks.get(key,all_rows) & mask
                joint &= mask
        except (TypeError,ValueError):
            # Let SQLite decide affinity conversions for mixed-type comparisons.
            return super().statistics(read,keys,predicates,ids)
        frequency = {k:masks[k].bit_count()/size for k in keys}
        transitions = {k:(((masks[k]<<1)^masks[k]) & (all_rows-1)).bit_count()/size for k in keys}
        return frequency,transitions,joint.bit_count()/size
