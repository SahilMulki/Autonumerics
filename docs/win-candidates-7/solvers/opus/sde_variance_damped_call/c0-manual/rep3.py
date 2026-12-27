import math

import numpy as np

MU = 0.03
X0 = 1.0
K = 1.45
A0 = 0.05
QUARTER_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc_vec(-x / math.sqrt(2.0)).astype(float)


def _sample_theta(rng, shape):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-U)^(1/5)); 1-U ~ U
    u = rng.random(shape)
    u = np.clip(u, 1e-300, 1.0)
    return np.sqrt(np.clip(1.0 - u ** 0.2, 0.0, 1.0))


def _overlaps(Nt, T):
    """(Nt, 4) matrix: length of overlap of step n with quarter k (time scaled to T)."""
    edges = QUARTER_EDGES * T
    t = np.linspace(0.0, T, Nt + 1)
    lo = np.maximum(t[:-1, None], edges[None, :-1])
    hi = np.minimum(t[1:, None], edges[None, 1:])
    return np.maximum(hi - lo, 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    T = float(T)
    rng = np.random.default_rng(seed)

    # Per-path volatility draws (independent of the Brownian motion), drawn first.
    theta = _sample_theta(rng, (num_paths, 4))
    sig = 0.10 + 0.50 * theta
    sig2 = sig * sig                                   # (P, 4)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        external = False
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        external = True

    ov = _overlaps(Nt, T)                              # (Nt, 4)
    sqdt = math.sqrt(dt)

    logX = np.full(num_paths, math.log(X0))
    V = np.zeros(num_paths)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    def _state(lx, v):
        return np.column_stack([np.exp(lx), v])

    S_prev = _state(logX, V) if observables else None
    for n in range(Nt):
        v_step = sig2 @ ov[n]                          # integrated variance on the step
        if external:
            z = dW[:, n] / sqdt
        else:
            z = rng.standard_normal(num_paths)
        # exact log-normal transition with the step's integrated variance
        logX = logX + MU * dt - 0.5 * v_step + np.sqrt(v_step) * z
        V = V + v_step
        if observables:
            S_new = _state(logX, V)
            for k, phi in observables.items():
                acc[k] += 0.5 * (np.asarray(phi(S_prev)) + np.asarray(phi(S_new))) * dt
            S_prev = S_new

    X = np.exp(logX)
    paths = np.column_stack([X, V])

    # Hinge by conditional Monte Carlo: given the volatility draws, X(T) is lognormal
    # with total variance V, so E[(X-K)^+ | theta] is the undiscounted Black-Scholes
    # value. The damping exp(-A/a0) is theta-measurable, so the Brownian leg is
    # integrated out exactly and only the volatility draws are sampled.
    Vtot = sig2 @ ov.sum(axis=0)                       # exact V(T) per path
    A = sig2 @ np.maximum(
        np.minimum(QUARTER_EDGES[1:] * T, 0.5) - QUARTER_EDGES[:-1] * T, 0.0)
    sV = np.sqrt(np.maximum(Vtot, 1e-300))
    fwd = X0 * math.exp(MU * T)
    d1 = (math.log(fwd / K) + 0.5 * Vtot) / sV
    d2 = d1 - sV
    call = fwd * _norm_cdf(d1) - K * _norm_cdf(d2)
    h = np.exp(-A / A0) * call
    hinge = float(np.mean(h))
    hinge_se = float(np.std(h, ddof=1) / math.sqrt(num_paths)) if num_paths > 1 else 0.0

    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(paths[:, 0])), float(np.mean(paths[:, 1]))],
        "empirical_variance": [float(np.var(paths[:, 0], ddof=1)),
                               float(np.var(paths[:, 1], ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var :", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("hinge (100k):", r2["functionals"]["hinge"])
