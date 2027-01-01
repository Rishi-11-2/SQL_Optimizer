"""Cheap estimates of the work that differs between two join orders.

Adapted from Helium's edge histogram design. Use only marginal score survival
and a 2D prefix count of actual (answer id, parent id) edges. Probing B is
common to both plans. Neither oracle lookups nor test timings are features.
"""
from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import log2


class Stats:
    def __init__(self, questions, answers):
        self.pids = [p for p, _ in questions]
        self.aids = [a for a, _, _ in answers]
        self.pscores = sorted(s for _, s in questions)
        self.ascores = sorted(s for _, _, s in answers)
        top = max(self.pids[-1:] + self.aids[-1:] + [1])
        self.width = (top + 63) // 64
        self.pseek = 0.25 * log2(2 + len(questions))
        self.aseek = 0.25 * log2(2 + len(answers))
        # Pad a zero prefix so the same formula handles windows touching ID 1.
        edges = [[0]*65 for _ in range(65)]
        for aid, parent, _ in answers:
            if 0 < parent <= top:
                edges[(aid-1)//self.width+1][(parent-1)//self.width+1] += 1
        for i in range(1,65):
            edges[i] = [x+y for x,y in zip(edges[i-1],accumulate(edges[i]))]
        self.edges = edges

    def features(self, q):
        lo,hi,ps,start,end,sa,_ = q
        np = bisect_right(self.pids,hi)-bisect_left(self.pids,lo)
        na = bisect_right(self.aids,end)-bisect_left(self.aids,start)
        qp = 1 - bisect_left(self.pscores,ps)/max(1,len(self.pscores))
        qa = 1 - bisect_left(self.ascores,sa)/max(1,len(self.ascores))
        # Approximate partial cells uniformly. The score marginal assumes
        # independence from IDs. Strong score or within-cell skew can break it.
        w = self.width
        if not np or not na:
            # No matching pairs. SQLite still scans the selected outer range.
            return self.pseek + np*(1+qp*self.aseek), self.aseek + na
        hi, end = min(hi,64*w), min(end,64*w)
        x0, x1 = (lo-1)//w, (hi-1)//w+1
        y0, y1 = (start-1)//w, (end-1)//w+1
        grid = self.edges
        touched = grid[y1][x1]-grid[y0][x1]-grid[y1][x0]+grid[y0][x0]
        links = min(na, touched * (hi-lo+1)*(end-start+1) /
                    ((x1-x0)*(y1-y0)*w*w))
        return (self.pseek + np + qp*(np*self.aseek + links),
                self.aseek + na + qa*links*self.pseek)
