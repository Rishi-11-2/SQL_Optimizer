"""Sparse range indexes for frozen, vertically split numeric tables only.

PrefixIndex is the order-specific reference implementation from Helium.
Snapshot also supports shared row-ID checkpoints and exact top-k pruning.
"""
from bisect import bisect_left, bisect_right

_OPS = ("<=", ">=", "=")


class PrefixIndex:
    """Order-specific sparse checkpoint bitset index for 2-predicate top-K."""

    def __init__(self, columns: dict, order_column: str, stride: int = 64):
        if stride < 1:
            raise ValueError("stride must be >= 1")
        order_vals = list(columns[order_column])
        n = len(order_vals)
        for name, seq in columns.items():
            if len(seq) != n:
                raise ValueError(f"column {name!r} length {len(seq)} != {n}")
        self.stride = stride
        perm = sorted(range(n), key=lambda i: (order_vals[i] is not None, 0 if order_vals[i] is None else order_vals[i], i))
        self.order_rids = [i + 1 for i in perm]
        rank_of = [0] * n
        for r, i in enumerate(perm):
            rank_of[i] = r
        self._cols = {}
        for name, seq in columns.items():
            pairs = sorted((v, rank_of[i]) for i, v in enumerate(seq) if v is not None)
            vals = [v for v, _ in pairs]
            ranks = [r for _, r in pairs]
            cp, mask = [0], 0
            for idx, r in enumerate(ranks, 1):
                mask |= 1 << r
                if idx % stride == 0 or idx == len(ranks):
                    cp.append(mask)
            self._cols[name] = (vals, ranks, cp)

    def _prefix(self, col, idx: int) -> int:
        _, ranks, cp = col
        n = len(ranks)
        if idx <= 0:
            return 0
        if idx >= n:
            return cp[-1]
        s = self.stride
        b = idx // s
        lo = b * s
        hi = lo + s if lo + s < n else n
        if idx - lo <= hi - idx:
            m = cp[b]
            for j in range(lo, idx):
                m |= 1 << ranks[j]
            return m
        m = cp[b + 1]
        for j in range(idx, hi):
            m ^= 1 << ranks[j]
        return m

    def _pred_mask(self, name: str, op: str, v) -> int:
        col = self._cols[name]
        vals, ranks, cp = col
        if op == "<=":
            return self._prefix(col, bisect_right(vals, v))
        if op == ">=":
            return cp[-1] ^ self._prefix(col, bisect_left(vals, v))
        if op == "=":
            lo, hi = bisect_left(vals, v), bisect_right(vals, v)
            if hi - lo <= self.stride:
                m = 0
                for j in range(lo, hi):
                    m |= 1 << ranks[j]
                return m
            return self._prefix(col, hi) ^ self._prefix(col, lo)
        raise ValueError(f"unsupported op: {op!r}")

    def ids(self, x: str, opx: str, vx, y: str, opy: str, vy, desc: bool, k: int) -> list[int]:
        if opx not in _OPS or opy not in _OPS:
            raise ValueError("ops must be in ('<=', '>=', '=')")
        if k <= 0 or vx is None or vy is None or not self.order_rids:
            return []
        mask = self._pred_mask(x, opx, vx) & self._pred_mask(y, opy, vy)
        out = []
        if desc:
            while mask and len(out) < k:
                r = mask.bit_length() - 1
                out.append(self.order_rids[r])
                mask ^= 1 << r
        else:
            while mask and len(out) < k:
                lsb = mask & -mask
                out.append(self.order_rids[lsb.bit_length() - 1])
                mask ^= lsb
        return out


