"""16-seed paired ladder, with exact two-sided sign tests. $0."""
import json
import os
import sys
import time
from math import comb
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ladder as L
from truth import hinge_rich

SEEDS = list(range(1000, 1016))
RUNGS = [("r0-naive", lambda K, s: L.r0_naive(K, s)),
         ("euler-naive", lambda K, s: L.euler_naive(K, s)),
         ("r1-conditional", lambda K, s: L.r1_cond(K, s)),
         ("r2-jumpexact", lambda K, s: L.r2_jumpexact(K, s)),
         ("r3-half2d-nojump", lambda K, s: L.r3_half2d_nojump(K, s, nqB=8)),
         ("r4-full-depth3", lambda K, s: L.r4_full(K, s, nqB=8)),
         ("r5-grid2d-depth3", lambda K, s: L.r5_grid2d(K, s, nqB=8))]


def sign_p(ratios):
    n = len(ratios)
    k = int(sum(1 for r in ratios if r > 1.0))
    t = min(k, n - k)
    return k, sum(comb(n, i) for i in range(t + 1)) / 2.0 ** (n - 1)


def run(K):
    truth, _, _ = hinge_rich(K, nq=30, n_ch=160, h=2e-4)
    out = {"K": K, "truth": truth, "rows": []}
    errs = {}
    for name, fn in RUNGS:
        t0 = time.time()
        e = [abs(fn(K, s) / truth - 1.0) for s in SEEDS]
        errs[name] = e
        out["rows"].append({"name": name, "median": float(np.median(e)),
                            "p10": float(np.quantile(e, 0.1)),
                            "p90": float(np.quantile(e, 0.9)),
                            "worst": float(max(e))})
        print(f"  {name:18s} med={np.median(e):.4e} p10={np.quantile(e,.1):.4e} "
              f"p90={np.quantile(e,.9):.4e} worst={max(e):.4e} [{time.time()-t0:.0f}s]",
              flush=True)
    gaps = [("r0-naive", "r1-conditional"), ("r1-conditional", "r2-jumpexact"),
            ("r1-conditional", "r3-half2d-nojump"), ("r1-conditional", "r4-full-depth3"),
            ("r2-jumpexact", "r4-full-depth3"), ("r3-half2d-nojump", "r4-full-depth3"),
            ("r4-full-depth3", "r5-grid2d-depth3"), ("r1-conditional", "r5-grid2d-depth3")]
    out["gaps"] = []
    print("  --- paired gaps (geomean of per-seed ratios, exact sign test) ---")
    for lo, hi in gaps:
        rr = [a / b for a, b in zip(errs[lo], errs[hi], strict=True)]
        g = float(np.exp(np.mean(np.log(rr))))
        k, p = sign_p(rr)
        out["gaps"].append({"from": lo, "to": hi, "geomean": g, "wins": k, "p": p})
        print(f"  {hi:18s} over {lo:18s} {g:9.2f}x  {k}/16  p={p:.5f}", flush=True)
    return out


if __name__ == '__main__':
    res = []
    for K in [float(x) for x in sys.argv[1:]]:
        print(f"=== K = {K}", flush=True)
        res.append(run(K))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'study.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
