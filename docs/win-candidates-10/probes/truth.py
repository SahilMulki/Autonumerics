"""Independent checks on the frozen reference value for `sde_shock_cascade_call`.

Route A (``wincand.cascade_hinge``) is exact up to two Gauss-Legendre rules on analytic
pieces.  This script runs the two checks that share no step with it:

  * an exact-in-law Monte Carlo sample of the hinge, reported as a z-score;
  * the closed-form moments against the same sample;

and validates the exact piecewise-cubic uniform density against a numerical convolution
built from scratch.  Run from the repository root.
"""
import sys

import numpy as np

sys.path.insert(0, "benchmark")
import wincand as W  # noqa: E402

T, K, CSTAR = 1.0, 1.15, 1.20
P = W.CASCADE_PARAMS


def sample(rng, n):
    m = W.cascade_lognorms()
    w = W.cascade_weights(P["n_at"], P["w_off"], P["w_mod"]).astype(float)
    j = rng.choice(np.arange(P["n_at"]), size=n, p=w / w.sum())
    C = (P["a_lat"] * j - m["lat"]
         + P["a_poi"] * rng.poisson(P["lam"], size=n) - m["poi"]
         + P["a_ih"] * rng.random((n, P["n_ih"])).sum(1) - m["ih"]
         + P["tau"] * rng.standard_normal(n) - m["nrm"]
         + P["a_res"] * rng.random(n) - m["res"])
    sv = P["sigma"] * np.sqrt(T)
    L = (np.log(P["X0"]) + P["mu"] * T - 0.5 * sv * sv + C
         + sv * rng.standard_normal(n))
    return C, L


def main():
    A = W.cascade_hinge(T, K, CSTAR, nq=36, nq_in=36)
    print(f"route A                      {A:.15e}")
    r = W.cascade_hinge_grid(T, K, CSTAR, dx=0.000625)
    r2 = W.cascade_hinge_grid(T, K, CSTAR, dx=0.00125)
    print(f"route B (Richardson)         {r + (r - r2) / 3.0:.15e}"
          f"   rel {(r + (r - r2) / 3.0) / A - 1:+.2e}")

    print("\n-- exact piecewise-cubic uniform density vs a numerical convolution")
    from scipy.signal import fftconvolve
    dx = 1e-5
    n1 = int(round(P["a_ih"] / dx))
    n2 = int(round(P["a_res"] / dx))
    one = np.full(n1, 1.0 / n1)                      # mass per bin, U(0, a_ih)
    d = one.copy()
    for _ in range(P["n_ih"] - 1):
        d = fftconvolve(d, one)
    d = fftconvolve(d, np.full(n2, 1.0 / n2))
    grid = (np.arange(d.size) + 0.5 * (P["n_ih"] + 1)) * dx
    d = d / dx                                       # mass per bin -> density
    for x in (0.3, 1.0, 2.0, 3.5, 5.0, 6.5, 7.5):
        e = float(W.cascade_unif_density(x))
        n = float(np.interp(x, grid, d))
        print(f"   x={x:4.1f}  exact {e:.12e}  numerical {n:.12e}  rel {n/e-1:+.2e}")

    print("\n-- exact-in-law Monte Carlo")
    rng = np.random.default_rng(20261227)
    tot_n, s1, s2 = 0, 0.0, 0.0
    mL = mL2 = mC = mC2 = 0.0
    for _ in range(16):
        C, L = sample(rng, 500_000)
        pay = np.where(C >= CSTAR, np.maximum(np.exp(L) - K, 0.0), 0.0)
        tot_n += pay.size
        s1 += float(pay.sum())
        s2 += float((pay ** 2).sum())
        mL += float(L.sum())
        mL2 += float((L ** 2).sum())
        mC += float(C.sum())
        mC2 += float((C ** 2).sum())
    mean = s1 / tot_n
    se = np.sqrt(max(s2 / tot_n - mean ** 2, 0.0) / tot_n)
    print(f"   {tot_n:,} paths: {mean:.9e} +/- {se:.2e}   z = {(mean - A) / se:+.3f}")

    gt = W.cascade_moments(T)
    for lab, m1, m2, key in (("log X", mL / tot_n, mC2 * 0 + mL2 / tot_n, "X"),
                             ("C", mC / tot_n, mC2 / tot_n, "Y")):
        v = m2 - m1 ** 2
        print(f"   {lab:6s} mean {m1:+.6f} (exact {gt['mean_' + key]:+.6f}, "
              f"rel {m1 / gt['mean_' + key] - 1:+.1e})  var {v:.6f} "
              f"(exact {gt['variance_' + key]:.6f}, rel {v / gt['variance_' + key] - 1:+.1e})")


if __name__ == "__main__":
    main()
