"""Write the four reference solvers for L1 and grade them through the real harness.

Each is a legal solver under the entry's contract (numpy + stdlib, `solve_sde`),
so these measure the entry end to end: the moment gates, the functional gate, and
`verify._sde_functional_levels`' two-count anti-hardcoding gate, which no probe can
exercise because it re-solves at `num_paths // 4` inside the verifier.
"""
import os, sys

TMPL = r'''
import math
import numpy as np

MODE = {mode!r}
MU, T_, NSEG, S_LO, S_HI, A_, B_, K = 0.03, 1.0, 4, 0.10, 0.60, 2.0, 5.0, 1.8
_ncdf = np.frompyfunc(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)), 1, 1)


def _bs(F, K, v):
    """E[(F e^{{v Z - v^2/2}} - K)^+], elementwise."""
    F = np.asarray(F, float); v = np.asarray(v, float)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return (F * _ncdf(d1).astype(float) - K * _ncdf(d1 - v).astype(float))


def _theta(u):
    """quantile of the latent: F(th) = 1 - (1 - th^2)^5."""
    return np.sqrt(1.0 - (1.0 - np.asarray(u, float)) ** (1.0 / B_))


def _v_law(ng=1 << 20):
    """density/CDF of V = (T/NSEG) sum_k s(theta_k)^2, by FFT convolution."""
    d = T_ / NSEG
    lo1, hi1 = d * S_LO ** 2, d * S_HI ** 2
    grid = np.linspace(0.0, NSEG * (hi1 - lo1) + (hi1 - lo1), ng, endpoint=False)
    h = grid[1] - grid[0]
    u = grid + lo1
    ins = (u >= lo1) & (u <= hi1)
    uu = u[ins]
    th = np.clip((np.sqrt(uu / d) - S_LO) / (S_HI - S_LO), 1e-15, 1 - 1e-15)
    f1 = np.zeros(ng)
    f1[ins] = (A_ * B_ * th ** (A_ - 1.0) * (1.0 - th ** A_) ** (B_ - 1.0)
               / (2.0 * (S_HI - S_LO) * np.sqrt(d * uu)))
    f1 /= f1.sum() * h
    f = np.fft.irfft(np.fft.rfft(f1) ** NSEG, n=ng) * h ** (NSEG - 1)
    f = np.maximum(f, 0.0); f /= f.sum() * h
    c = np.cumsum(f) * h
    return grid + NSEG * lo1, c / c[-1]


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    d = T / NSEG
    sps = max(1, int(round(d / dt)))
    F = math.exp(MU * T)

    if MODE == "strat_v":
        u = (np.arange(num_paths) + rng.random(num_paths)) / num_paths
        support, cdf = _v_law()
        V = np.interp(u, cdf, support)
        hinge = float(np.mean(_bs(F, K, np.sqrt(V))))
        th = _theta(rng.random((NSEG, num_paths)))
        s = S_LO + (S_HI - S_LO) * th
        Vp = d * np.sum(s ** 2, axis=0)
        X = np.exp(MU * T - 0.5 * Vp + np.sqrt(Vp) * rng.standard_normal(num_paths))
        return {{"terminal_paths": np.column_stack([X, Vp]),
                "empirical_mean": [float(X.mean()), float(Vp.mean())],
                "empirical_variance": [float(X.var(ddof=1)), float(Vp.var(ddof=1))],
                "functionals": {{"hinge": hinge}}}}

    if MODE == "lhs":
        u = np.stack([(rng.permutation(num_paths) + rng.random(num_paths)) / num_paths
                      for _ in range(NSEG)])
    else:
        u = rng.random((NSEG, num_paths))
    th = _theta(u)
    s = S_LO + (S_HI - S_LO) * th
    V = d * np.sum(s ** 2, axis=0)

    if MODE == "euler":
        X = np.full(num_paths, 1.0)
        for k in range(NSEG):
            sk = s[k]
            for _ in range(sps):
                X = X * (1.0 + MU * dt + sk * math.sqrt(dt) * rng.standard_normal(num_paths))
        hinge = float(np.maximum(X - K, 0.0).mean())
    else:
        X = np.exp(MU * T - 0.5 * V + np.sqrt(V) * rng.standard_normal(num_paths))
        hinge = (float(np.maximum(X - K, 0.0).mean()) if MODE == "naive"
                 else float(np.mean(_bs(F, K, np.sqrt(V)))))

    return {{"terminal_paths": np.column_stack([X, V]),
            "empirical_mean": [float(X.mean()), float(V.mean())],
            "empirical_variance": [float(X.var(ddof=1)), float(V.var(ddof=1))],
            "functionals": {{"hinge": hinge}}}}
'''

MODES = {
    "r0-naive": "naive",
    "r1-conditional": "cond",
    "r2-lhs": "lhs",
    "r3-strat-v": "strat_v",
    "euler-naive": "euler",
}

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, mode in MODES.items():
        d = os.path.join(here, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "solver.py"), "w") as fh:
            fh.write(TMPL.format(mode=mode))
        print("wrote", os.path.join(d, "solver.py"))
