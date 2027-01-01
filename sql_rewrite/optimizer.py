"""Read-only plan suggestions for a trusted, fixed SQLite snapshot.

The developer supplies SQL. The selector supplies a physical access strategy.
No submitted SQL is executed by suggest(). verified() runs both reads.
"""
from dataclasses import dataclass, replace
from contextlib import contextmanager
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import uuid

from .cost_model import ACTIONS, AGG, PLAIN, ID, NUM, Access, predict
from .projection import vector, price
from .evaluator import difference, has_outer_order
from .general_model import LazyGeneral
from .open_model import Specialists, prepare
from .plan_model import quote

ROOT = Path(__file__).resolve().parents[1] / "results/sql_selector/open"
VALUE = rf"(?:{NUM}|\?)"
JOIN = re.compile(
    rf"\s*select\s+(?P<proj>[^;]+?)\s+from\s+"
    rf"(?P<L>(?P<a>{ID})\s+(?:as\s+)?(?P<u>{ID}))\s+(?:inner\s+)?join\s+"
    rf"(?P<R>(?P<b>{ID})\s+(?:as\s+)?(?P<v>{ID}))\s+"
    rf"(?P<tail>on\s+(?P=u)\.(?P<pk>{ID})\s*=\s*(?P=v)\.(?P<fk>{ID})\s+"
    rf"where\s+(?P=u)\.(?P<x>{ID})\s*(?P<op><=|>=|=)\s*(?P<av>{VALUE})\s+and\s+"
    rf"(?P=v)\.(?P<y>{ID})\s*(?P<bp><=|>=|=)\s*(?P<bv>{VALUE})"
    rf"(?:\s+order\s+by\s+(?P=u)\.(?P<z>{ID})\s+(?P<dir>asc|desc)\s*,\s*"
    rf"(?P=u)\.(?P=pk)\s+(?P=dir)\s+limit\s+(?P<k>[1-9][0-9]{{0,4}}|\?))?\s*;?\s*)",
    re.I | re.ASCII)
COLUMN = re.compile(rf"({ID})\.({ID})",re.ASCII | re.I)


@dataclass(frozen=True)
class Decision:
    sql: str
    action: str
    policy: str
    reason: str
    verified: bool = False


def keep(sql, reason):
    return Decision(sql, "keep", "sqlite", reason)


def metadata(db, table):
    name = quote(table)
    ddl = db.execute("SELECT sql FROM main.sqlite_schema WHERE type='table' AND name=? COLLATE NOCASE",
                     (table,)).fetchone()
    if (not ddl or not ddl[0] or "VIRTUAL TABLE" in ddl[0].upper() or
            db.execute("SELECT 1 FROM temp.sqlite_schema WHERE name=? COLLATE NOCASE", (table,)).fetchone()):
        raise ValueError("Expected an ordinary table")
    info = db.execute(f"PRAGMA main.table_xinfo({name})").fetchall()
    keys = [(r[1].lower(), r[2].upper()) for r in info if r[5]]
    if len(keys)!=1 or keys[0][1]!="INTEGER":
        raise ValueError("Expected an integer primary key")
    fields = {r[1].lower() for r in info if r[2].upper() in {"REAL","INTEGER","FLOAT","DOUBLE"}
              and r[6]==0 and r[1].lower()!=keys[0][0]}
    indexes = {}
    for _, index, _, _, partial in db.execute(f"PRAGMA main.index_list({name})"):
        if partial:
            continue
        cols = [r for r in db.execute(f"PRAGMA main.index_xinfo({quote(index)})") if r[5]]
        if len(cols)==1 and cols[0][2] and not cols[0][3] and cols[0][4]=="BINARY":
            column = cols[0][2].lower()
            if column in fields:
                indexes[column] = index
    if not indexes or len(indexes)>16:
        raise ValueError("Profile needs between 1 and 16 indexed numeric columns per table")
    return keys[0][0], indexes


class Profile(Access):
    """Adapt real column names and sparse integer IDs to the frozen tree features."""
    def __init__(self, db, a, b, weights):
        self.weights = weights
        self.tables, self.keys, self.index = {}, {}, {}
        sample = {}
        for alias, table in zip("ab", (a,b)):
            key, indexes = metadata(db,table)
            self.keys[alias], self.index[alias] = key, indexes
            names = [alias+"_"+c for c in indexes]
            self.tables[alias] = names
            source, pk = quote(table), quote(key)
            n = db.execute(f"SELECT count(*) FROM {source}").fetchone()[0]
            if alias=="a":
                if n==0:
                    raise ValueError("Empty table")
                self.n, self.m = n, min(384,n)
                positions = set(random.Random(812).sample(range(n),self.m))
                ids = [r[0] for j,r in enumerate(db.execute(f"SELECT {pk} FROM {source} ORDER BY {pk}"))
                       if j in positions]
            else:
                left = quote(self.keys["a"])
                if n!=self.n or db.execute(
                    f"SELECT count(*) FROM {quote(a)} l JOIN {source} r ON l.{left}=r.{pk}"
                ).fetchone()[0]!=n:
                    raise ValueError("Join must pair every row exactly once")
            cols = ",".join(map(quote,indexes))
            params = ",".join("?" for _ in ids)
            rows = db.execute(f"SELECT {cols} FROM {source} WHERE {pk} IN ({params}) ORDER BY {pk}",ids).fetchall()
            if len(rows)!=self.m or any(v is not None and not isinstance(v,(int,float)) for r in rows for v in r):
                raise ValueError("Unsupported sample")
            sample.update(zip(names,zip(*rows)))
        self.compile_sample(sample)
        self.route = prepare(weights["topk"]["tree"],self.m)

    def suggest(self, sql, m, params, snapshot=None):
        aliases = {m["u"].lower():"a", m["v"].lower():"b"}
        if len(aliases)!=2 or self.keys!={"a":m["pk"].lower(), "b":m["fk"].lower()}:
            return keep(sql,"Join keys outside profile")
        # Translate only the model input. Preserve the original projection and
        # placeholder positions in the actual SQL, even if join order changes.
        def column(match):
            side = aliases[match[1].lower()]
            name = match[2].lower()
            return side+"."+("rid" if name==self.keys[side] else side+"_"+name)
        projection = COLUMN.sub(column,m["proj"])
        projection = re.sub(r"\b(min|max|count)\b(?=\()",lambda s:s[0].upper(),projection,flags=re.I)
        projection = re.sub(r"\s*,\s*",", ",projection)
        if not (PLAIN if m["z"] else AGG).fullmatch(projection):
            return keep(sql,"Unsupported projection")
        if len(params)!=sql.count("?"):
            return keep(sql,"Missing or extra bindings")
        it = iter(params)
        def value(key):
            if m[key]!="?":
                return m[key]
            v = next(it)
            if type(v) not in (int,float) or not math.isfinite(v):
                raise ValueError("Non-numeric binding")
            return str(v)
        x,y = m["x"].lower(),m["y"].lower()
        q = (f"SELECT {projection} FROM a AS a JOIN b AS b ON a.rid = b.rid "
             f"WHERE a.a_{x} {m['op']} {value('av')} AND b.b_{y} {m['bp']} {value('bv')}")
        if m["z"]:
            d = m["dir"].upper()
            q += f" ORDER BY a.a_{m['z'].lower()} {d}, a.rid {d} LIMIT {value('k')}"
        if snapshot is not None:
            parsed = self.analyze(q)
            if parsed is None:
                return keep(sql,"Missing index or unsupported field")
            return snapshot.rewrite(sql,m,parsed,column)
        _,p = Specialists.choose(self,q)
        if p<0:
            return keep(sql,"Missing index or unsupported field")
        side = "b" if p in (1,3) else "a"
        first, second = (m["R"],m["L"]) if side=="b" else (m["L"],m["R"])
        if p in (2,3):
            hint = "NOT INDEXED"
        else:
            col = m["z"].lower() if p==4 else (y if side=="b" else x)
            hint = "INDEXED BY "+quote(self.index[side][col])
        rewritten = f"SELECT {m['proj']} FROM {first} {hint} CROSS JOIN {second} {m['tail']}"
        return Decision(rewritten,ACTIONS[p],"topk" if m["z"] else "aggregate","Learned access path")


class Snapshot:
    """Own a uniquely named temporary projection on one connection."""
    def __init__(self, db, left, right, profile, weights, arm):
        self.db, self.pair, self.profile = db,(left,right),profile
        self.weights,self.arm = weights,arm
        self.table = "opt_"+uuid.uuid4().hex
        self.labels = {}
        self.fields = []
        source = [f"a.{quote(profile.keys['a'])} AS rid"]
        for side,t in zip("ab",self.pair):
            cols = {r[1].lower():r[1] for r in db.execute(f"PRAGMA main.table_info({quote(t)})")}
            self.labels[side+".rid"] = cols[profile.keys[side]]
            for c in profile.index[side]:
                field = side+"_"+c
                if not re.fullmatch(ID,field):
                    raise ValueError("Projection requires simple column names")
                self.labels[side+"."+field] = cols[c]
                self.fields.append(field)
                source.append(f"{side}.{quote(c)} AS {field}")
        keys = [quote(profile.keys[k]) for k in "ab"]
        version = db.execute("PRAGMA main.data_version").fetchone()[0]
        db.execute("SAVEPOINT build_snapshot")
        try:
            db.execute(f"CREATE TEMP TABLE {self.table} AS SELECT "+",".join(source)+
                       f" FROM main.{quote(left)} a JOIN main.{quote(right)} b ON a.{keys[0]}=b.{keys[1]}")
            for field in self.fields:
                columns = [field,"rid"]+[f for f in self.fields if f!=field]
                db.execute(f"CREATE INDEX temp.{self.table}_{field} ON {self.table}("+",".join(columns)+")")
            if version!=db.execute("PRAGMA main.data_version").fetchone()[0]:
                raise ValueError("Database changed during snapshot creation")
            self.version = self.stamp()
        except Exception:
            db.execute("ROLLBACK TO build_snapshot")
            raise
        finally:
            db.execute("RELEASE build_snapshot")

    def stamp(self):
        return (self.db.total_changes, *(self.db.execute("PRAGMA "+pragma).fetchone()[0]
                for pragma in ("main.data_version","main.schema_version","temp.schema_version")))

    def rewrite(self, sql, m, parsed, column):
        if self.stamp()!=self.version:
            return keep(sql,"Snapshot changed")
        internal,x = parsed
        w = self.weights["topk" if m["z"] else "aggregate"]
        p = predict(w["tree"],vector(x)) if self.arm=="model" else price(x,w["params"])
        def flatten(match):
            return "snap."+column(match).split(".")[1]
        output = []
        for expr in m["proj"].split(","):
            expr = expr.strip()
            label = self.labels[column(COLUMN.fullmatch(expr))] if m["z"] else expr
            output.append(COLUMN.sub(flatten,expr)+" AS "+quote(label))
        where = re.search(r"\bwhere\b",m["tail"],re.I)
        tail = COLUMN.sub(flatten,m["tail"][where.start():])
        field = internal[("x","y","x","z")[p]]
        hint = "NOT INDEXED" if p==2 else f"INDEXED BY {self.table}_{field}"
        candidate = "SELECT "+", ".join(output)+f" FROM temp.{self.table} AS snap {hint} "+tail
        return Decision(candidate,("left_index","right_index","scan","order_index")[p],
                        "projection_"+self.arm,"Temporary indexed join")


class Optimizer:
    """Recreate or call refresh after data or schema changes. No result caching."""
    def __init__(self, db, *, explore=False, root=ROOT):
        self.db, self.root, self.explore = db, Path(root), explore
        self.weights = json.loads((self.root/"early/weights.json").read_text())
        if self.weights["topk"].get("kind")!="early":
            raise ValueError("Expected early-exit weights")
        self.profile = lru_cache(maxsize=4)(lambda a,b: Profile(db,a,b,self.weights))
        self.snapshot = None
        self.refresh()

    def refresh(self):
        self.profile.cache_clear()
        self.general = None

    @contextmanager
    def project(self, left, right, *, arm="rule"):
        """Opt in to temporary storage for repeated reads. Execute suggestions inside the block."""
        left,right = left.lower(),right.lower()
        if self.snapshot is not None or left==right or arm not in ("rule","model"):
            raise ValueError("Expected a single pair of distinct tables and a valid policy")
        self.refresh()
        weights = json.loads((self.root/"cover/weights.json").read_text())
        s = Snapshot(self.db,left,right,self.profile(left,right),weights,arm)
        self.snapshot = s
        try:
            yield self
        finally:
            self.snapshot = None
            self.refresh()
            self.db.execute(f"DROP TABLE IF EXISTS temp.{s.table}")

    def suggest(self, sql, params=()):
        if len(sql)>4096 or not re.match(r"\s*select\b",sql,re.I):
            return keep(sql,"Outside read-only grammar")
        try:
            m = JOIN.fullmatch(sql)
            if m and m["a"].lower()!=m["b"].lower():
                pair = m["a"].lower(),m["b"].lower()
                if self.snapshot and self.snapshot.pair==pair:
                    return self.snapshot.profile.suggest(sql,m,params,self.snapshot)
                profile = self.profile(*pair)
                return profile.suggest(sql,m,params)
            if self.explore and not params:
                if self.general is None:
                    w = json.loads((self.root/"general/weights.json").read_text())
                    self.general = LazyGeneral(self.db,w)
                candidate,action = self.general.choose(sql)
                if action!="keep":
                    return Decision(candidate,action,"general","Experimental plan comparison")
        except (KeyError,ValueError,OverflowError,sqlite3.Error):
            return keep(sql,"Unsupported schema or binding")
        return keep(sql,"No eligible alternative selected")

    def verified(self, sql, params=(), *, max_rows=10000):
        """Offline check on this snapshot only. Call with trusted deterministic reads."""
        if max_rows<1:
            raise ValueError("max_rows must be positive")
        d = self.suggest(sql,params)
        if d.action=="keep":
            return d
        def read(q):
            cursor = self.db.execute(q,params)
            rows = cursor.fetchmany(max_rows+1)
            if len(rows)>max_rows:
                raise ValueError("Result too large")
            return tuple(field[0] for field in cursor.description),rows
        try:
            if difference(read(sql),read(d.sql),has_outer_order(sql)):
                return keep(sql,"Results differ")
        except (sqlite3.Error,ValueError,OverflowError):
            return keep(sql,"Verification failed or exceeded row limit")
        return replace(d,verified=True)
