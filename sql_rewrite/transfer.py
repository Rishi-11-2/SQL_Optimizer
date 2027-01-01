"""Score a join intervention using paired plan deltas on a read-only snapshot."""
import math
import sqlite3

from .evaluator import difference, execute, has_outer_order
from .join_filter import JoinFilter, Option, grouped_projection_safe, parse_block, simple_name
from .plan_model import TOKEN, f32, plan


def guarded(sql, before, after, kind):
    if "GROUP" in sql.upper() and not grouped_projection_safe(TOKEN.findall(sql)):
        return False
    if kind=="filter":
        driver = next((s.split()[1] for s in before if s.startswith("SCAN ")),None)
        if not driver:
            return False
        for step in after:
            if step.startswith("SCAN ") and step.split()[1]==driver:
                break
            if step.startswith("SEARCH "):
                return False
    return True


class Transfer(JoinFilter):
    """Shared candidates and checks. Only the model computes extra features."""
    def augment(self,sql,opt,block,before,after):
        tables,_,predicates,_ = block
        scan = next(s for s in before if s.startswith("SCAN "))
        key = simple_name(scan.split()[1])
        t = tables[key]
        n,ids = self.profile(t.name)
        rate = 1.
        if predicates[key]:
            cond = " AND ".join(predicates[key])
            value = self.db.execute(
                f"SELECT avg(CASE WHEN {cond} THEN 1. ELSE 0. END) "
                f"FROM {t.source} NOT INDEXED WHERE _rowid_ IN ({ids})").fetchone()[0]
            rate = .5 if value is None else value
        def count(steps,part):
            return sum(part in step for step in steps)
        def delta(part):
            return count(after,part)-count(before,part)
        def first(steps):
            return next((s for s in steps if s.startswith(("SCAN ","SEARCH "))),"")
        x = opt.features
        # Approximate how many avoidable probes amortize the scan/build cost.
        active = n*rate
        build = math.expm1(x[2])
        avoid = active*(1-x[4])
        signals = [rate,math.log1p(active),math.log((1+active)/(1+build)),
                   math.log((1+avoid)/(1+build)),x[4]*rate,
                   first(before)!=first(after),len(after)-len(before),
                   delta("AUTOMATIC"),delta("COVERING"),delta("SCAN "),
                   delta("SEARCH "),delta("TEMP B-TREE"),delta("BLOOM FILTER"),
                   "COVERING" in scan, count(before,"AUTOMATIC"),count(before,"SEARCH "),
                   "ORDER BY" in sql.upper(),"LIMIT" in sql.upper(),
                   "GROUP BY" in sql.upper(), "DISTINCT" in sql.upper(),
                   count(after,"LIST SUBQUERY"),len(TOKEN.findall(sql))]
        return Option(opt.kind,opt.query,x+list(map(f32,signals)))

    def alternatives(self,sql):
        opts = self.options(sql)
        if not opts:
            return []
        block = parse_block(sql)
        base = plan(self.db,sql)
        results = []
        for opt in opts:
            try:
                other = plan(self.db,opt.query)
                if guarded(sql,base,other,opt.kind):
                    results.append(self.augment(sql,opt,block,base,other))
            except sqlite3.Error:
                continue
        return results

    def select(self,sql,arm="model"):
        """Use the extended feature vector even through JoinFilter.suggest()."""
        if arm in ("rule","legacy"):
            opts = self.options(sql)
            while (picked := self.rule(opts,self.weights[arm])):
                try:
                    if guarded(sql,plan(self.db,sql),plan(self.db,picked.query),picked.kind):
                        break
                except sqlite3.Error:
                    pass
                opts.remove(picked)
        elif arm=="model":
            opts = self.alternatives(sql)
            picked = self.model(opts)
        else:
            raise ValueError(arm)
        return (picked.query,picked.kind,len(opts)) if picked else (sql,"keep",len(opts))

    def choose(self,sql,arm):
        return self.select(sql,arm)[:2]

    def verified(self,sql,arm="model",seconds=10):
        """Offline snapshot check for trusted read-only SQL. Does not certify speed."""
        proposed,kind = self.choose(sql,arm)
        if proposed==sql:
            return sql,"keep"
        try:
            reason = difference(execute(self.db,sql,seconds),execute(self.db,proposed,seconds),
                                has_outer_order(sql))
        except (sqlite3.Error,ValueError,OverflowError):
            return sql,"unverified"
        if reason:
            return sql,"rejected_"+reason["kind"]
        return proposed,kind
