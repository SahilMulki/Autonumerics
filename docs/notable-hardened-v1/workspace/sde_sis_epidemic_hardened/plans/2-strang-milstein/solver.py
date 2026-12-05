"""Strang splitting in I: exact logistic half-flow / logit-coordinate Heun noise step / exact logistic half-flow.

dI = I (a - beta I) dt + sigma I (N - I) dW,  a = beta N - mu - gamma,  state in (0, N).
"""
import numpy as np

N_POP = 100.0
BETA = 0.5
MU = 20.0
GAMMA = 25.0
SIGMA = 0.03
X0 = 90.0
A_RATE = BETA * N_POP - MU - GAMMA  # = 5


def _logistic_flow(x, h):
    """Exact flow of dI/dt = I (a - beta I) over time h (maps (0, N) into (0, N))."""
    e = np.exp(A_RATE * h)
    return A_RATE * x * e / (A_RATE + BETA * x * np.expm1(A_RATE * h))


def _logit_heun_noise(x, dw, dt):
    """Noise sub-step for dI = g(I) dW, g = sigma I (N - I), in the logit coordinate.

    y = log(I / (N - I)) turns the pure-noise Ito SDE into the additive-noise SDE
        dy = sigma N dW + 0.5 sigma^2 N^2 tanh(y / 2) dt,
    stepped with stochastic Heun (trapezoid drift, exact noise increment), which is
    weak order 2 for additive noise.  I = N / (1 + exp(-y)) stays in [0, N] by construction.
    """
    sn = SIGMA * N_POP
    y = np.log(x) - np.log(N_POP - x)
    b0 = 0.5 * sn * sn * np.tanh(0.5 * y)
    yp = y + b0 * dt + sn * dw
    b1 = 0.5 * sn * sn * np.tanh(0.5 * yp)
    y1 = y + 0.5 * (b0 + b1) * dt + sn * dw
    e = np.exp(-np.abs(y1))
    return np.where(y1 >= 0.0, N_POP / (1.0 + e), N_POP * e / (1.0 + e))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    X = np.full(num_paths, X0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}
    ever_out = np.zeros(num_paths, dtype=bool)
    n_escape = 0  # out-of-[0, N] or non-finite states after any noise sub-step

    for n in range(Nt):
        X_prev = X
        Y = _logistic_flow(X_prev, 0.5 * dt)
        Y = _logit_heun_noise(Y, dW[:, n], dt)
        bad = ~((Y >= 0.0) & (Y <= N_POP))
        n_escape += int(np.count_nonzero(bad))
        ever_out |= bad
        X = _logistic_flow(Y, 0.5 * dt)
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "out_of_domain_count": n_escape,
        "out_of_domain_paths": int(np.count_nonzero(ever_out)),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    X = res["terminal_paths"]
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"dt used: {res['dt']}, min/max terminal: {X.min():.4g} / {X.max():.4g}")
    print(f"out-of-[0,N] / non-finite states after noise sub-steps: {res['out_of_domain_count']} (distinct paths: {res['out_of_domain_paths']})")
    print(f"terminal out-of-[0,N]: {int(np.count_nonzero((X < 0) | (X > N_POP)))}")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 50))
    r = solve_sde(1000, 0.02, 0.5, dW=dW)
    print("dW hook: dt =", r["dt"], "mean =", r["empirical_mean"])
    o = solve_sde(1000, 0.02, 0.5,
                  observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook:", o.shape, float(o.mean()))
