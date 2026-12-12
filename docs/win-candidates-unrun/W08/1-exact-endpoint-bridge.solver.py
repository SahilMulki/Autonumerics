"""Doubly barriered Brownian motion with drift: survival probability P(tau > T).

Plan 1 (exact-endpoint-bridge): step X with its exact Gaussian transition on the
supplied outer grid, then condition on the endpoint X(T) and average the exact
double-barrier Brownian-bridge non-exit probability over [0, T] (conditional
Monte Carlo; no discretization or monitoring bias at any dt).
"""
import numpy as np

X_0 = 0.0
MU = 0.1
SIGMA = 0.3
BARRIER_LO = -0.25
BARRIER_HI = 0.25


def _bridge_survival(x, y, s2, a=BARRIER_LO, b=BARRIER_HI, K=6):
    """P(bridge from x to y over a time with variance s2 stays inside (a, b)).

    Exact image series. x, y arrays (or scalars); returns array clipped to [0, 1],
    zero where an endpoint is outside the open interval.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    L = b - a
    inside = (x > a) & (x < b) & (y > a) & (y < b)
    xs = np.where(inside, x, 0.5 * (a + b))
    ys = np.where(inside, y, 0.5 * (a + b))
    q = np.zeros(np.broadcast(xs, ys).shape)
    for k in range(-K, K + 1):
        q += np.exp(-2.0 * k * L * (k * L + ys - xs) / s2)
        q -= np.exp(-2.0 * (b - xs + k * L) * (b - ys + k * L) / s2)
    q = np.clip(q, 0.0, 1.0)
    return np.where(inside, q, 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    # Exact transition on the outer grid (additive noise: coincides with EM / Milstein).
    for n in range(Nt):
        X_prev = X
        X = X_prev + MU * dt + SIGMA * dW[:, n]
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    # Conditional MC: integrate the path out given the endpoint (unkilled state X(T)).
    Q = _bridge_survival(np.full(num_paths, X_0), X, SIGMA ** 2 * T)
    surv = float(np.mean(Q))
    surv_se = float(np.std(Q, ddof=1) / np.sqrt(num_paths)) if num_paths > 1 else float("nan")

    out = {
        "terminal_paths": X,                     # UNKILLED X(T), every path
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"survival": surv},
        "functional_se": {"survival": surv_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    REF = 0.2053131327
    for npaths in (500000, 125000):
        res = solve_sde(num_paths=npaths, dt=0.04, T=1.0, seed=42)
        s, se = res["functionals"]["survival"], res["functional_se"]["survival"]
        print(f"num_paths={npaths}  dt={res['dt']:.4f}")
        print(f"  Empirical mean:     {res['empirical_mean']:.6f}   (exact 0.1)")
        print(f"  Empirical variance: {res['empirical_variance']:.6f}   (exact 0.09)")
        print(f"  survival = {s:.6f}  se = {se:.6f}  rel err vs ref = {(s - REF) / REF:+.4%}")

    # Diagnostic: per-step product of bridge non-exit probabilities (same expectation).
    M, dt0, T0 = 200000, 0.04, 1.0
    Nt0 = round(T0 / dt0)
    dWd = np.sqrt(T0 / Nt0) * np.random.default_rng(7).standard_normal((M, Nt0))
    Xp = np.concatenate([np.full((M, 1), X_0),
                         X_0 + np.cumsum(MU * (T0 / Nt0) + SIGMA * dWd, axis=1)], axis=1)
    w = np.ones(M)
    for n in range(Nt0):
        w *= _bridge_survival(Xp[:, n], Xp[:, n + 1], SIGMA ** 2 * (T0 / Nt0), K=3)
    print(f"diagnostic per-step product: {w.mean():.6f} +/- {w.std(ddof=1) / np.sqrt(M):.6f}")

    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    r1 = solve_sde(1000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r1["dt"], " survival =", r1["functionals"]["survival"])
    r2 = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", r2["path_integrals"]["x"].shape)
