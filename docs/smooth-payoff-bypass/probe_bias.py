"""Why the high-degree control variate fails, measured.

`probe_smooth.py` finds that the polynomial control variate's gain peaks at a low
degree and then collapses -- on V1's hinge, degree 5 is worth 20.9x over conditional
Monte Carlo and degree 20 is worth 1.1x -- while the DETERMINISTIC projection says
degree 20 should be worth 2546x. The deterministic figure assumes the coefficients
are known. This script measures what goes wrong when they are estimated.

The answer is a BIAS, not a variance. The control variate
`mean(g) - beta_hat . (mean(B) - mu_exact)` is unbiased only for a fixed `beta`;
estimating `beta_hat` on the same sample correlates it with `mean(B) - mu_exact`,
and against a compound-Poisson latent whose basis takes very large values on rare
large jump sums, that correlation does not stay small. The signed errors below
settle it: at degree 12 the MEAN signed error is far from zero and most seeds share
its sign, which a variance effect cannot produce.

That matters for the entry, not just for the probe: a bias is invisible to any
sample-based selection rule built on residual variance, which is why
`probe_smooth.py`'s out-of-sample `cv auto` rule walks straight into it.

$0, no model calls. Run after `probe_smooth.py`; writes `probe_bias.json`.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_smooth as P  # noqa: E402

SEEDS = range(1000, 1048)
SHOW = (3, 5, 8, 12, 20)


def main():
    dmax = max(P.DEGREES)
    _, per = P.S_moments_exact(dmax)
    mu = P.basis_means_exact(P.legendre_in_S(dmax, P.S_HI), per)
    out = {}
    for name, _raw, g in P.PAYOFFS:
        if name not in ("hinge (V1 itself)", "digital (b=inf)"):
            continue
        Q = P.truth(g)
        sgn = {d: [] for d in SHOW}
        corr = {d: [] for d in SHOW}
        for sd in SEEDS:
            s = P.sample_S(np.random.default_rng(sd), P.NPATH)
            B = P.basis_matrix(s, dmax, P.S_HI)
            gv = np.asarray(g(s))
            Bbar, Qm, R, _f = P.cv_prepare(B)
            qg = Qm.T @ (gv - gv.mean())
            for d in SHOW:
                beta = np.linalg.solve(R[:d, :d], qg[:d])
                c = float(beta @ (Bbar[1:d + 1] - mu[1:d + 1]))
                sgn[d].append((float(gv.mean()) - c - Q) / Q)
                corr[d].append(c / Q)
        print(f"\n{name}   truth {Q:.6e}   {len(list(SEEDS))} seeds")
        print(f"    {'d':>3}{'mean signed':>14}{'median signed':>15}{'sd signed':>12}"
              f"{'sigma(mean)':>13}{'t':>7}{'one sign':>10}")
        rows = {}
        for d in SHOW:
            e = np.array(sgn[d])
            se = e.std(ddof=1) / math.sqrt(e.size)
            t = abs(e.mean()) / se if se > 0 else float("inf")
            frac = max(float((e > 0).mean()), float((e < 0).mean()))
            rows[str(d)] = {"mean": float(e.mean()), "median": float(np.median(e)),
                            "sd": float(e.std(ddof=1)), "se_of_mean": float(se),
                            "t": float(t), "one_sign_fraction": frac,
                            "median_correction": float(np.median(corr[d]))}
            print(f"    {d:>3}{e.mean():14.3e}{np.median(e):15.3e}"
                  f"{e.std(ddof=1):12.3e}{se:13.3e}{t:7.1f}{frac:10.2f}")
        out[name] = rows
    print("\n`t` is the mean signed error in units of its own standard error. A pure")
    print("variance effect keeps it near zero at every degree; a bias does not. The")
    print("`one sign` column is the same statement without a normality assumption.")
    with open(os.path.join(HERE, "probe_bias.json"), "w") as f:
        json.dump({"seeds": list(SEEDS), "paths": P.NPATH, "degrees": list(SHOW),
                   "signed_error": out}, f, indent=1)
    print(f"\nwrote {os.path.join(HERE, 'probe_bias.json')}")


if __name__ == "__main__":
    main()
