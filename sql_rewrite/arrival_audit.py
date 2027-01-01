"""Helium XHigh contributed this statistical audit module for the Kaggle SQLite optimization experiment."""
import math
import random

ARMS = ("rule", "model", "real", "native", "timeout")
OTHERS = tuple(a for a in ARMS if a != "model")
REQ_KEYS = {"db", "n", "verified", "times"}
MIN_GAIN = 0.10

def _num(val, pos=False):
    """Validate a finite real number and optionally require positivity."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError("Expected real number")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError("Numeric overflow") from exc
    if not math.isfinite(out) or (out <= 0.0 if pos else out < 0.0):
        raise ValueError("Numeric value out of range")
    return 0.0 if out == 0.0 else out

def _int(val, lo, hi=None):
    """Validate an exact integer within optional inclusive bounds."""
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or (hi is not None and val > hi):
        raise ValueError("Invalid integer value")
    return val

def _fsum(vals):
    """Sum floats accurately and raise ValueError on overflow."""
    try:
        return math.fsum(vals)
    except OverflowError as exc:
        raise ValueError("Sum overflowed float") from exc

def _cmp(target, base):
    """Compute saved seconds, saved fraction, and speedup versus base."""
    if target <= 0.0 or base <= 0.0:
        raise ValueError("Total seconds must be positive")
    saved, gain, speedup = base - target, (base - target) / base, base / target
    if not (math.isfinite(saved) and math.isfinite(gain) and math.isfinite(speedup)):
        raise ValueError("Nonfinite comparison")
    return {"target_s": target, "base_s": base, "saved_s": saved, "gain": gain, "speedup": speedup}

def _pct(vals, q):
    """Return linearly interpolated percentile of a sorted non-empty list."""
    pos = q * (len(vals) - 1)
    lo = int(pos)
    return vals[lo] + (vals[min(lo + 1, len(vals) - 1)] - vals[lo]) * (pos - lo)

def _validate(records, offline, draws):
    """Validate panel rows, offline costs, and bootstrap draw count."""
    draws = _int(draws, 1)
    if not isinstance(offline, dict) or set(offline) != set(ARMS):
        raise ValueError("Offline map must match method names")
    off = {a: _num(offline[a]) for a in ARMS}
    if not isinstance(records, (list, tuple)) or len(records) != 10:
        raise ValueError("Records must hold ten databases")
    seen, rows = set(), []
    for item in records:
        if not isinstance(item, dict) or not REQ_KEYS == set(item):
            raise ValueError("Record missing required fields")
        db = item["db"].strip() if isinstance(item["db"], str) else ""
        if not db or db in seen:
            raise ValueError("Database name must be unique non-empty text")
        seen.add(db)
        n, times = _int(item["n"], 10000, 10000), item["times"]
        if not isinstance(times, dict) or set(times) != set(ARMS) or any(not isinstance(times[a], (list, tuple)) or len(times[a]) != 2 for a in ARMS):
            raise ValueError("Times must map each arm to two pass timings")
        rows.append({"db": db, "n": n, "verified": _int(item["verified"], 0, n), "times": {a: (_num(times[a][0], True), _num(times[a][1], True)) for a in ARMS}})
    return rows, off, draws

def audit(records, offline, draws=10000):
    """Audit SQLite experiment timings and return a JSON serializable dict."""
    rows, off, draws = _validate(records, offline, draws)
    k, om, or_ = len(rows), off["model"], off["rule"]
    avg_db = {a: [_fsum(r["times"][a]) / 2.0 for r in rows] for a in ARMS}
    pass_tot = {a: [_fsum(r["times"][a][p] for r in rows) for p in (0, 1)] for a in ARMS}
    dep_tot = {a: _fsum(pass_tot[a]) / 2.0 for a in ARMS}
    all_tot = {a: _fsum((dep_tot[a], off[a])) for a in ARMS}
    m_db, r_db, rng, boot = avg_db["model"], avg_db["rule"], random.Random(0), []
    for _ in range(draws):
        idxs = rng.choices(range(k), k=k)
        ms, rs = sum(m_db[i] for i in idxs) + om, sum(r_db[i] for i in idxs) + or_
        g = (rs - ms) / rs if rs > 0.0 else math.nan
        if not math.isfinite(g):
            raise ValueError("Bootstrap sample overflow")
        boot.append(g)
    boot.sort()
    primary = _cmp(all_tot["model"], all_tot["rule"])
    ci = {"level": 0.95, "draws": draws, "seed": 0, "lower": _pct(boot, 0.025), "median": _pct(boot, 0.5), "upper": _pct(boot, 0.975)}
    loo = [{"dropped_db": rows[d]["db"], "gain": _cmp(_fsum([m_db[i] for i in range(k) if i != d] + [om]), _fsum([r_db[i] for i in range(k) if i != d] + [or_]))["gain"], "deploy_gain": _cmp(_fsum(m_db[i] for i in range(k) if i != d), _fsum(r_db[i] for i in range(k) if i != d))["gain"]} for d in range(k)]
    passes = [{"pass": p + 1, "model_s": pass_tot["model"][p], "rule_s": pass_tot["rule"][p], "deploy_gain": _cmp(pass_tot["model"][p], pass_tot["rule"][p])["gain"], "all_in_gain": _cmp(_fsum((pass_tot["model"][p], om)), _fsum((pass_tot["rule"][p], or_)))["gain"], "arm_totals": {a: pass_tot[a][p] for a in ARMS}} for p in (0, 1)]
    per_db = [{"db": r["db"], "n": r["n"], "verified": r["verified"], "model_s": m_db[i], "rule_s": r_db[i], "saved_s": r_db[i] - m_db[i], "saved_fraction": _cmp(m_db[i], r_db[i])["gain"], "win": m_db[i] < r_db[i]} for i, r in enumerate(rows)]
    all_ver, gain_ok, ci_ok = all(r["verified"] == r["n"] for r in rows), primary["gain"] >= MIN_GAIN, ci["lower"] > 0.0
    return {"target_arm": "model", "base_arm": "rule", "db_count": k, "total_queries": sum(r["n"] for r in rows), "all_verified": all_ver,
        "arms": {a: {"pass_1_s": pass_tot[a][0], "pass_2_s": pass_tot[a][1], "deploy_s": dep_tot[a], "offline_s": off[a], "all_in_s": all_tot[a]} for a in ARMS},
        "primary": primary, "deployment": _cmp(dep_tot["model"], dep_tot["rule"]), "vs_arms": {"all_in": {a: _cmp(all_tot["model"], all_tot[a]) for a in OTHERS}, "deployment": {a: _cmp(dep_tot["model"], dep_tot[a]) for a in OTHERS}},
        "bootstrap_ci": ci, "leave_one_out": {"folds": loo, "min_gain": min(x["gain"] for x in loo), "max_gain": max(x["gain"] for x in loo)}, "passes": passes, "per_db": per_db,
        "win_count": sum(m_db[i] < r_db[i] for i in range(k)), "tie_count": sum(m_db[i] == r_db[i] for i in range(k)), "loss_count": sum(m_db[i] > r_db[i] for i in range(k)), "win_counts_vs_arms": {a: sum(m_db[i] < avg_db[a][i] for i in range(k)) for a in OTHERS},
        "criterion": {"min_gain": MIN_GAIN, "gain_ok": gain_ok, "ci_ok": ci_ok, "all_verified": all_ver, "passed": gain_ok and ci_ok and all_ver}}
