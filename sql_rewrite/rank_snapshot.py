"""Exact top-k over immutable REAL snapshots with a one-to-one rid join.

Two layouts share sorted vectors. 'rank' pays for a separate permutation of
every search column per order key. 'shared' builds each search column once.
Use only with the schema constructed by cost_data.from_fields.
"""
from .cost_model import COL, FORM, PLAIN
from .layout_work import fetch
from .rank_index import PrefixIndex


def checkpoints(bits, stride):
    cp = [0]
    mask = 0
    for i, bit in enumerate(bits, 1):
        mask |= bit
        if not i % stride:
            cp.append(mask)
    if mask != cp[-1]:
        cp.append(mask)
    return cp


def inverse(order):
    ranks = [0]*len(order)
    for r,i in enumerate(order):
        ranks[i] = r
    return ranks


class Bitmap(PrefixIndex):
    def __init__(self, vectors, powers, stride):
        self.stride = stride
        self._cols = {}
        for c,(vals,rows) in vectors.items():
            bits = [powers[i] for i in rows]
            self._cols[c] = vals, bits, checkpoints(bits,stride)

    def _prefix(self, col, idx):
        _,bits,cp = col
        if idx == len(bits):
            return cp[-1]
        b,cut = divmod(idx,self.stride)
        lo = idx-cut
        hi = min(len(bits),lo+self.stride)
        if cut <= hi-idx:
            m = cp[b]
            for i in range(lo,idx):
                m |= bits[i]
        else:
            m = cp[b+1]
            for i in range(idx,hi):
                m ^= bits[i]
        return m

    def predicate(self, name, op, v):
        # PrefixIndex's equality fast path expects integer ranks, not powers.
        if op == '=':
            from bisect import bisect_left, bisect_right
            col = self._cols[name]
            return self._prefix(col,bisect_left(col[0],v)) ^ self._prefix(col,bisect_right(col[0],v))
        return self._pred_mask(name,op,v)


def prune(mask,k,cp,desc):
    """Return a superset of the best k containing at most k+stride-1 rows."""
    if mask.bit_count() <= k:
        return mask
    lo,hi = 0,len(cp)-1
    if desc:
        while hi-lo > 1:
            mid = (lo+hi)//2
            if (mask & ~cp[mid]).bit_count() >= k:
                lo = mid
            else:
                hi = mid
        return mask & ~cp[lo]
    while hi-lo > 1:
        mid = (lo+hi)//2
        if (mask & cp[mid]).bit_count() >= k:
            hi = mid
        else:
            lo = mid
    return mask & cp[hi]


class Snapshot:
    def __init__(self, db, tables, layout, stride=16):
        self.tables = tables
        self.db = db
        self.layout = layout
        if len(tables)!=2 or len(set().union(*tables.values())) != sum(map(len,tables.values())):
            raise ValueError("Expected two tables with distinct projection fields")
        self.columns = {}
        vectors, self.order, self.index = {},{},{}
        self.cuts, self.rank = {},{}
        if not db.execute("PRAGMA query_only").fetchone()[0]:
            raise ValueError("Requires immutable read-only fixture")
        n = None
        for t,cols in tables.items():
            rows = db.execute(f"SELECT rid,{','.join(cols)} FROM {t} ORDER BY rid").fetchall()
            if n is None:
                n = len(rows)
            if not n or len(rows)!=n or any(row[0]!=i for i,row in enumerate(rows,1)):
                raise ValueError("Snapshot needs complete, dense matching row IDs")
            self.columns.update(zip(cols,list(zip(*rows))[1:]))
        if not (1 <= stride and n <= 4096 and layout in ('rank','shared','unpruned')):
            raise ValueError("Unsupported layout or snapshot size")
        self.columns['rid'] = range(1,n+1)
        powers = [1<<i for i in range(n)]
        for c,values in self.columns.items():
            if c=='rid':
                continue
            nonnull = [i for i,v in enumerate(values) if v is not None]
            nonnull.sort(key=values.__getitem__)
            vectors[c] = [values[i] for i in nonnull],nonnull
            self.order[c] = [i for i,v in enumerate(values) if v is None]+nonnull
        if layout == 'rank':
            for z,order in self.order.items():
                ranks = inverse(order)
                self.index[z] = Bitmap({c:v for c,v in vectors.items() if c!=z},
                                       [powers[r] for r in ranks],stride)
        else:
            bitmap = Bitmap(vectors,powers,stride)
            for z,order in self.order.items():
                self.index[z] = bitmap
                self.rank[z] = inverse(order)
                if layout=='shared':
                    self.cuts[z] = checkpoints((powers[i] for i in order),stride)

    def read(self,q):
        m = FORM.fullmatch(q) if len(q)<=4096 else None
        if not m or not m['z'] or not PLAIN.fullmatch(m['proj']):
            return fetch(self.db,q)
        a,b,x,y,z = (m[c] for c in 'abxyz')
        fields = COL.findall(m['proj'])
        if (a==b or x not in self.tables.get(a,()) or y not in self.tables.get(b,())
                or z==x or z not in self.tables[a]
                or any(c!='rid' and c not in self.tables[a if t=='a' else b] for t,c in fields)
                or any(repr(float(m[key]))!=m[key] for key in ('va','vb'))):
            return fetch(self.db,q)
        k,desc = int(m['k']),m['direction']=='DESC'
        idx = self.index[z]
        # SQLite's decimal literal conversion can differ from Python's by an
        # ULP. Parse only the two FORM-validated numeric literals in SQLite.
        vx,vy = self.db.execute(f"SELECT {m['va']},{m['vb']}").fetchone()
        mask = idx.predicate(x,m['ap'],vx) & idx.predicate(y,m['bp'],vy)
        ids = []
        if self.layout!='rank':
            if self.layout=='shared':
                mask = prune(mask,k,self.cuts[z],desc)
            while mask:
                i = mask.bit_length()-1
                ids.append(i)
                mask ^= 1<<i
            ids.sort(key=self.rank[z].__getitem__,reverse=desc)
            del ids[k:]
        else:
            order = self.order[z]
            if desc:
                while mask and len(ids)<k:
                    i = mask.bit_length()-1
                    ids.append(order[i])
                    mask ^= 1<<i
            else:
                while mask and len(ids)<k:
                    bit = mask & -mask
                    ids.append(order[bit.bit_length()-1])
                    mask ^= bit
        names = tuple(c for _,c in fields)
        columns = [self.columns[c] for c in names]
        return names,[tuple(v[i] for v in columns) for i in ids]
