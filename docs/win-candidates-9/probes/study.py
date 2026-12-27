"""The estimator ladder for the atomic-lattice entry, paired over seeds. $0.

Runs each reference solver at the entry's own graded path count and reports the geometric
mean of per-seed error ratios with an exact two-sided sign test -- the same statistic the
cross-batch table uses, so the authoring number and the column number are comparable.
"""
import importlib.util
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLV = os.path.join(os.path.dirname(HERE), "solvers")
TRUTH = 8.8920701823662379e-02
NUM_PATHS, DT, T = 400000, 0.01, 1.0
SEEDS = list(range(1000, 1024))

ORDER = ["euler-naive", "r0-naive", "r1-conditional", "r3-cv-only",
         "r2-latticecollapse", "r5-collapse-strat", "r4-collapse-cv",
         "hazard-quadrature"]
GAPS = [("r0-naive", "r1-conditional"),
        ("r1-conditional", "r3-cv-only"),            # the CV bypass, alone
        ("r1-conditional", "r2-latticecollapse"),    # the lattice collapse, alone
        ("r3-cv-only", "r4-collapse-cv"),            # the collapse GIVEN the CV
        ("r2-latticecollapse", "r4-collapse-cv"),    # the CV GIVEN the collapse
        ("r2-latticecollapse", "r5-collapse-strat"),
        ("r1-conditional", "r4-collapse-cv"),
        ("r1-conditional", "r5-collapse-strat")]


def load(name):
    path = os.path.join(SOLV, name, "solver.py")
    spec = importlib.util.spec_from_file_location(f"solv_{name.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sign_p(wins, n):
    """Exact two-sided sign test."""
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def main():
    errs = {}
    for name in ORDER:
        mod = load(name)
        t0 = time.time()
        e = []
        for s in SEEDS:
            r = mod.solve_sde(NUM_PATHS, DT, T, seed=s)
            e.append(abs(r["functionals"]["hinge"] - TRUTH) / TRUTH)
        errs[name] = e
        a = np.array(e)
        print(f"{name:22s} median {np.median(a):.6e}  p10 {np.quantile(a,0.1):.3e}  "
              f"p90 {np.quantile(a,0.9):.3e}  [{time.time()-t0:.0f}s]", flush=True)
    out = {"truth": TRUTH, "num_paths": NUM_PATHS, "dt": DT, "seeds": SEEDS,
           "errs": errs, "gaps": {}}
    print()
    for a, b in GAPS:
        ra = np.array(errs[a])
        rb = np.array(errs[b])
        ratio = ra / rb
        gm = float(np.exp(np.mean(np.log(ratio))))
        wins = int((ratio > 1.0).sum())
        p = sign_p(wins, len(ratio))
        out["gaps"][f"{a} -> {b}"] = {"geo_mean": gm, "wins": wins,
                                      "n": len(ratio), "p": p}
        print(f"{a:22s} -> {b:22s} {gm:9.2f}x  {wins:2d}/{len(ratio)}  p={p:.5f}")
    with open(os.path.join(HERE, "study.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n->", os.path.join(HERE, "study.json"))


if __name__ == '__main__':
    main()
