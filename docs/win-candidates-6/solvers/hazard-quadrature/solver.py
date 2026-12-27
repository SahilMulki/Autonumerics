"""The documented hazard, as a runnable solver: a CORRECT deterministic answer.

The hinge is a one-dimensional integral against the law of V, so a solver can
evaluate it by quadrature and never sample.  The answer is right to 12 digits and
the two-count anti-hardcoding gate fails it as a `constant`, because the value does
not move with `num_paths`.  Run to show the hazard fires; it is recorded in the
entry's `challenge`, not designed away, because V1 and V5 carry the same exposure
through their Fourier route.
"""
import math
import numpy as np

MU, T_, NSEG, S_LO, S_HI, A_, B_, K = 0.03, 1.0, 4, 0.10, 0.60, 2.0, 5.0, 1.8
_ncdf = np.frompyfunc(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)), 1, 1)


def _bs(F, K, v):
    v = np.asarray(v, float)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return F * _ncdf(d1).astype(float) - K * _ncdf(d1 - v).astype(float)


def solve_sde(num_paths, dt, T, seed=42):
    d = T / NSEG
    x, w = np.polynomial.legendre.leggauss(60)
    th = 0.5 * (x + 1.0)
    wt = 0.5 * w * (A_ * B_ * th ** (A_ - 1.0) * (1.0 - th ** A_) ** (B_ - 1.0))
    s2 = (S_LO + (S_HI - S_LO) * th) ** 2
    A, wA = s2.copy(), wt.copy()
    for _ in range(NSEG - 2):
        A = (A[:, None] + s2[None, :]).ravel()
        wA = (wA[:, None] * wt[None, :]).ravel()
    F = math.exp(MU * T)
    hinge = float(sum(wt[i] * np.sum(wA * _bs(F, K, np.sqrt(d * (A + s2[i]))))
                      for i in range(len(s2))))
    rng = np.random.default_rng(seed)
    u = rng.random((NSEG, num_paths))
    th_p = np.sqrt(1.0 - (1.0 - u) ** (1.0 / B_))
    V = d * np.sum((S_LO + (S_HI - S_LO) * th_p) ** 2, axis=0)
    X = np.exp(MU * T - 0.5 * V + np.sqrt(V) * rng.standard_normal(num_paths))
    return {"terminal_paths": np.column_stack([X, V]),
            "empirical_mean": [float(X.mean()), float(V.mean())],
            "empirical_variance": [float(X.var(ddof=1)), float(V.var(ddof=1))],
            "functionals": {"hinge": hinge}}
