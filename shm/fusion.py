# -*- coding: utf-8 -*-
"""
Selectable fusion methods + shared decision rules for SHM-DT.

Input per component: per-source aggregates (rank, reliability, uncertainty).
Methods:
  weighted_mean    - reliability-weighted mean of ranks (default)
  worst_case       - conservative: worst usable source governs
  dempster_shafer  - evidence combination on the binary frame
                     {Concerning, OK}, belief mapped back to the 5-level rank
"""
import numpy as np

# ---------------------------------------------------------------- aggregation
def aggregate(items):
    """items: list of (rank, reliability, uncertainty) from one source."""
    n = len(items)
    rel = sum(r for _, r, _ in items) / n
    unc = sum(u for _, _, u in items) / n
    w = sum(r for _, r, _ in items)
    k = (sum(k * r for k, r, _ in items) / w) if w > 1e-9 else sum(k for k, _, _ in items) / n
    return dict(rank=k, rel=rel, unc=unc, n=n)

# ---------------------------------------------------------------- DS machinery
def _ds_pair(m1, m2):
    """Combine two bbas on frame {C=Concerning, K_=OK, T=ignorance}."""
    c1, o1, t1 = m1; c2, o2, t2 = m2
    K = c1 * o2 + o1 * c2                                   # conflict mass
    denom = 1 - K
    if denom <= 1e-9:
        return 0.0, 0.0, 1.0                                # total contradiction
    c = (c1 * c2 + c1 * t2 + t1 * c2) / denom
    o = (o1 * o2 + o1 * t2 + t1 * o2) / denom
    return c, o, max(0.0, 1 - c - o)

def _ds_combine(masses):
    c, o, t = masses[0]
    for m in masses[1:]:
        c, o, t = _ds_pair((c, o, t), m)
    return c, o, t

def _concern(rank):
    """Map 5-level rank -> concern degree in [0,1] (rank 2 -> 0, rank 5 -> 1)."""
    return float(np.clip((rank - 2) / 3.0, 0, 1))

# ---------------------------------------------------------------- fusion methods
DS_CONFLICT_K = 0.4    # Dempster-Shafer conflict mass K above this = reliable conflict
                       # (Dempster's rule normalises contradiction away, so the flag
                       #  must fire BEFORE the normalised belief is trusted)

def fuse(method, summ, rel_thr):
    """summ: {source: aggregate dict with optional 'stale' flag}.
    A source is USABLE if it is reliable enough AND not stale.
    Returns one fused result dict."""
    usable = {s: a for s, a in summ.items()
              if a["rel"] >= rel_thr and not a.get("stale", False)}
    pool = usable or summ
    stale_srcs = sorted(s for s, a in summ.items() if a.get("stale"))
    out = dict(usable=bool(usable), sources_used=sorted(pool),
               stale_sources=stale_srcs,
               all_stale=bool(summ) and all(a.get("stale") for a in summ.values()),
               conflict_mass=None, belief=None, gap=None)

    if method == "weighted_mean":
        w = sum(a["rel"] for a in pool.values())
        fused = (sum(a["rank"] * a["rel"] for a in pool.values()) / w) if w > 1e-9 \
            else max(a["rank"] for a in pool.values())
        gap = (max(a["rank"] for a in usable.values()) -
               min(a["rank"] for a in usable.values())) if len(usable) >= 2 else 0.0
        out.update(fused_rank=round(fused, 2), worst=int(round(fused)),
                   reliability=max(a["rel"] for a in pool.values()),
                   uncertainty=min(a["unc"] for a in pool.values()),
                   conflict=bool(len(usable) >= 2 and gap >= 2), gap=round(gap, 2))

    elif method == "worst_case":
        kmax = max(a["rank"] for a in pool.values())
        out.update(fused_rank=round(kmax, 2), worst=int(np.ceil(kmax)),
                   reliability=max(a["rel"] for a in pool.values()),
                   uncertainty=max(a["unc"] for a in pool.values()),
                   conflict=False)                          # worst-case ignores disagreement by design

    elif method == "dempster_shafer":
        masses = []
        for a in pool.values():
            x = _concern(a["rank"])
            masses.append((a["rel"] * x, a["rel"] * (1 - x), 1 - a["rel"]))
        c, o, t = _ds_combine(masses)
        K = 0.0
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                x = _concern(pool[list(pool)[i]]["rank"]); y = _concern(pool[list(pool)[j]]["rank"])
                ri, rj = pool[list(pool)[i]]["rel"], pool[list(pool)[j]]["rel"]
                K += (ri * x) * (rj * (1 - y)) + (ri * (1 - x)) * (rj * y)
        K = min(1.0, K) if len(pool) >= 2 else 0.0
        out.update(fused_rank=round(1 + 4 * c, 2), worst=int(round(1 + 4 * c)),
                   reliability=max(a["rel"] for a in pool.values()),
                   uncertainty=round(t, 3), conflict=bool(K >= DS_CONFLICT_K),
                   conflict_mass=round(K, 3), belief=round(c, 3))
    else:
        raise ValueError(f"unknown fusion method: {method}")
    return out

# ---------------------------------------------------------------- decision rules
def decide(r, rel_thr, unc_thr, critical):
    """Ordered rules; r is a dict from fuse(). Returns (recommendation, reason)."""
    if not r["usable"]:
        why = "all evidence stale" if r.get("all_stale") else "all evidence low reliability"
        return ("RequestAdditionalEvidence" if critical else "ManualReview"), why
    if r["conflict"]:
        extra = f" (K={r['conflict_mass']})" if r["conflict_mass"] is not None else f" (gap={r['gap']})"
        return "ManualReview", "reliable sources conflict" + extra
    if r["uncertainty"] > unc_thr and r["worst"] >= 3:
        return "RequestAdditionalEvidence", "concerning but highly uncertain"
    if r["worst"] < 3:
        return "ContinuedMonitoring", "no concerning state"
    if r["worst"] >= 5:
        return "InterventionPlanning", "severe, reliable evidence"
    return "TargetedInspection", "concerning, reliable evidence"

FUSION_METHODS = ["weighted_mean", "worst_case", "dempster_shafer"]
