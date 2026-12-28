"""Euler-Maruyama baseline for the jump-diffusion GBM with log-jump accumulator.

State (X, A):  dX = mu X dt + sigma X dW + X(t-)(e^J - 1) dN,  dA = J dN.
Brownian part: EM with M fixed Brownian-bridge substeps per graded step.
Jumps: drawn independently of dt (count, times, sizes), applied at the end of
the step containing them.  Probit: plain Monte Carlo mean of the payoff.
"""
import math

import numpy as np

X0, A0 = 1.0, 0.0
MU, SIGMA, LAM = 0.03, 0.20, 1.50
J_SHIFT, J_SCALE, BETA_A, BETA_B = 0.15, 0.65, 2.0, 5.0
K, PROBIT_B = 2.2, 2.0
M_SUB = 4  # fixed bridge substeps per graded step

_erfc = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0)).astype(float)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    P = int(num_paths)
    rng = np.random.default_rng(seed)
    rng_bm, rng_jump, rng_bridge = rng.spawn(3)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng_bm.standard_normal((P, Nt))
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M_SUB

    # ---- jumps: number of draws independent of Nt ----
    counts = rng_jump.poisson(LAM * T, size=P)
    total = int(counts.sum())
    jpath = np.repeat(np.arange(P), counts)
    jtime = rng_jump.uniform(0.0, T, size=total)
    jsize = J_SHIFT + J_SCALE * rng_jump.beta(BETA_A, BETA_B, size=total)
    jstep = np.minimum((jtime / dt).astype(np.int64), Nt - 1)
    order = np.argsort(jstep, kind="stable")
    jpath, jstep, jsize = jpath[order], jstep[order], jsize[order]
    bounds = np.searchsorted(jstep, np.arange(Nt + 1))

    state = np.empty((P, 2))
    state[:, 0] = X0
    state[:, 1] = A0
    X = state[:, 0]
    A = state[:, 1]
    jbuf = np.zeros(P)

    obs = observables or {}
    acc = {k: np.zeros(P) for k in obs}
    phi_prev = {k: np.asarray(phi(state), dtype=float) for k, phi in obs.items()}

    for n in range(Nt):
        Z = np.sqrt(h) * rng_bridge.standard_normal((P, M_SUB))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M_SUB
        lo, hi = bounds[n], bounds[n + 1]
        for m in range(M_SUB):
            X *= 1.0 + MU * h + SIGMA * sub[:, m]
            if m == M_SUB - 1 and hi > lo:
                idx = jpath[lo:hi]
                np.add.at(jbuf, idx, jsize[lo:hi])
                u = np.unique(idx)
                X[u] *= np.exp(jbuf[u])
                A[u] += jbuf[u]
                jbuf[u] = 0.0
            for k, phi in obs.items():
                new = np.asarray(phi(state), dtype=float)
                acc[k] += 0.5 * (phi_prev[k] + new) * h
                phi_prev[k] = new

    out = {
        "terminal_paths": state.copy(),
        "empirical_mean": [float(v) for v in np.mean(state, axis=0)],
        "empirical_variance": [float(v) for v in np.var(state, axis=0, ddof=1)],
        "num_paths": P,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    with np.errstate(divide="ignore"):
        y = _norm_cdf(PROBIT_B * (np.log(X) - math.log(K)))
    out["functionals"] = {"probit": float(np.mean(y))}
    out["functional_se"] = {"probit": float(np.std(y, ddof=1) / math.sqrt(P))}
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print("time", round(time.time() - t0, 1), "s")
    print("Empirical mean:    ", r["empirical_mean"], " exact [1.8964446749, 0.5035714286]")
    print("Empirical variance:", r["empirical_variance"], " exact [1.3671406393, 0.1852232143]")
    print("probit:", r["functionals"], "se:", r["functional_se"], " ref 0.33232491")
    r2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("100k probit:", r2["functionals"], r2["empirical_mean"], r2["empirical_variance"])
    P, Nt = 2000, 50
    dW = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((P, Nt))
    ra = solve_sde(P, 0.04, 1.0, dW=dW)
    print("dW hook dt:", ra["dt"], "(expect", 1.0 / Nt, ")")
    rb = solve_sde(P, 0.04, 1.0, dW=dW)
    print("dW deterministic:", np.array_equal(ra["terminal_paths"], rb["terminal_paths"]))
    ro = solve_sde(P, 0.04, 1.0, observables={"x": lambda s: s[:, 0], "xa": lambda s: s[:, 0] * s[:, 1]})
    print("obs hook:", {k: v.shape for k, v in ro["path_integrals"].items()})
