"""Lever 2: a tail-dominated smooth payoff, with exponential tilting as the estimator.

wc4's pre-check killed P3 ("tail-dominated functional") on the grounds that estimator
variance is brute-forceable: "a scalar 400k-path solve costs milliseconds, so 100x
inflation is free". That argument is measured here against the inflation a tail gate
actually demands, which is quadratic in the error ratio.

Base: lognormal terminal law (exactly samplable), so the probe isolates the estimator
and carries no discretisation error.  Target: E[(X_T - L)+] with L deep in the tail.
"""
import time
import numpy as np
from scipy.stats import norm

S0, mu, sig, T = 1.0, 0.0, 0.45, 1.0
N, SEEDS = 200_000, 16
m_, s_ = np.log(S0) + (mu - 0.5 * sig**2) * T, sig * np.sqrt(T)

for n_sd, label in ((2.5, "moderate tail (control)"), (4.0, "deep tail"), (5.0, "deeper")):
    L = float(np.exp(m_ + n_sd * s_))
    # truth: Black-Scholes-style closed form for the probe only (the real entry uses a
    # non-affine diffusion with no closed form and a Kolmogorov truth)
    d1 = (m_ + s_**2 - np.log(L)) / s_
    d2 = (m_ - np.log(L)) / s_
    truth = np.exp(m_ + 0.5 * s_**2) * norm.cdf(d1) - L * norm.cdf(d2)
    p_exc = float(norm.sf(-d2))

    def payoff(z):
        return np.maximum(np.exp(m_ + s_ * z) - L, 0.0)

    iid, ist, wrong = [], [], []
    theta = (np.log(L) - m_) / s_ + 0.6          # tilt: shift the Gaussian mean
    for sd in range(SEEDS):
        rng = np.random.default_rng(500 + sd)
        z = rng.standard_normal(N)
        iid.append(abs(payoff(z).mean() - truth) / truth)
        # importance sampling under z ~ N(theta, 1), exact likelihood ratio
        zt = z + theta
        lr = np.exp(-theta * zt + 0.5 * theta**2)
        ist.append(abs((payoff(zt) * lr).mean() - truth) / truth)
        # the trap: the -1/2 theta^2 term dropped from the likelihood ratio
        wrong.append(abs((payoff(zt) * np.exp(-theta * zt)).mean() - truth) / truth)
    r_iid, r_is, r_wrong = np.median(iid), np.median(ist), np.median(wrong)
    print(f"\n{label}: L = {L:.4f} ({n_sd} sd), P(X>L) = {p_exc:.3e}, truth = {truth:.6e}")
    print(f"  i.i.d.  ({N:,} paths)   median rel err {r_iid:.3e}")
    print(f"  tilted IS, same paths   median rel err {r_is:.3e}   -> headroom {r_iid/r_is:6.1f}x")
    print(f"  IS with -1/2 th^2 dropped            {r_wrong:.3e}  (the trap, confidently wrong)")
    print(f"  paths i.i.d. needs to match IS: {N * (r_iid/r_is)**2:,.0f}")

t0 = time.time(); _ = np.random.default_rng(0).standard_normal(100_000_000); t1 = time.time()
print(f"\nbrute-force wall: 1e8 standard normals, one draw, no stepping: {t1-t0:.1f} s "
      f"({8*100e6/1e9:.1f} GB) against DEFAULT_SOLVER_TIMEOUT_S = 300")
