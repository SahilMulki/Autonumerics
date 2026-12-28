"""Gate calibration for the probit entry: measure the WORST naive solver over 24
seeds, which is the rule batch 7 established and every entry since has followed.

Two naive routes, because the entry has to survive both:
  * `direct`  -- sample the terminal law exactly (the process is exactly samplable)
                 and average the probit;
  * `euler`   -- Euler-Maruyama on X at the graded step dt = 0.04 with jumps applied
                 per step, then the same average. This is the discretisation-bias
                 route; on an exactly-samplable process it is a legitimate choice a
                 solver may still make, and its bias has to sit INSIDE the gate or
                 the gate becomes a scheme test instead of an estimator test.
"""

import json
import math
import os

import numpy as np
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))

MU, SIGMA, X0 = 0.03, 0.20, 1.0
LO, SCALE, A_SH, B_SH = 0.15, 0.65, 2.0, 5.0
T, K_STRIKE, LAM, SHARP = 1.0, 2.2, 1.50, 2.0
NPATH, DT = 400_000, 0.04
TRUTH = 0.3323249142176504          # wincand.jump_beta_probit, agrees with the
                                    # inversion route to 3.04e-14
M0 = (MU - 0.5 * SIGMA ** 2) * T
KLOG = math.log(K_STRIKE)


def payoff(logx):
    return ndtr(SHARP * (np.asarray(logx, dtype=float) - KLOG))


def draw_jumpsum(rng, n_paths):
    cnt = rng.poisson(LAM * T, size=n_paths)
    tot = np.zeros(n_paths)
    mx = int(cnt.max())
    for n in range(1, mx + 1):
        m = cnt == n
        k = int(m.sum())
        if k:
            tot[m] = (LO + SCALE * rng.beta(A_SH, B_SH, size=(k, n))).sum(axis=1)
    return tot


def direct(seed):
    rng = np.random.default_rng(seed)
    s = draw_jumpsum(rng, NPATH)
    z = rng.standard_normal(NPATH)
    return float(payoff(math.log(X0) + M0 + s + SIGMA * math.sqrt(T) * z).mean())


def euler(seed):
    rng = np.random.default_rng(seed)
    nstep = int(round(T / DT))
    x = np.full(NPATH, X0)
    sdt = math.sqrt(DT)
    for _ in range(nstep):
        dw = rng.standard_normal(NPATH) * sdt
        x = x + MU * x * DT + SIGMA * x * dw
        cnt = rng.poisson(LAM * DT, size=NPATH)
        mx = int(cnt.max())
        for n in range(1, mx + 1):
            m = cnt == n
            k = int(m.sum())
            if k:
                j = (LO + SCALE * rng.beta(A_SH, B_SH, size=(k, n))).sum(axis=1)
                x[m] = x[m] * np.exp(j)
        x = np.maximum(x, 1e-300)
    return float(payoff(np.log(x)).mean())


def main():
    seeds = list(range(1000, 1024))
    out = {"truth": TRUTH, "seeds": seeds, "num_paths": NPATH, "dt": DT,
           "sharp": SHARP, "lam_T": LAM * T, "K": K_STRIKE}
    for label, fn in (("direct", direct), ("euler", euler)):
        errs = []
        for s in seeds:
            v = fn(s)
            errs.append(abs(v - TRUTH) / TRUTH)
        errs_sorted = sorted(errs)
        out[label] = {
            "errs": errs,
            "median": float(np.median(errs)),
            "worst": float(max(errs)),
            "best": float(min(errs)),
            "p90": float(errs_sorted[int(0.9 * (len(errs) - 1))]),
        }
        print(f"{label:8s} median {out[label]['median']:.4e}  worst "
              f"{out[label]['worst']:.4e}  best {out[label]['best']:.4e}")
    # The Euler bias, separated from its sampling noise: the mean SIGNED error.
    rng_free = [euler(s) for s in seeds[:8]]
    bias = float(np.mean(rng_free) - TRUTH) / TRUTH
    out["euler_signed_bias_8seeds"] = bias
    print(f"euler signed bias over 8 seeds: {bias:+.4e}")
    for mult in (1.5, 2.0, 2.5, 3.0):
        g = mult * max(out["direct"]["worst"], out["euler"]["worst"])
        print(f"  gate at {mult}x worst-of-both = {g:.4%}")
    out["worst_of_both"] = max(out["direct"]["worst"], out["euler"]["worst"])
    with open(os.path.join(HERE, "gate.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("wrote gate.json")


if __name__ == "__main__":
    main()
