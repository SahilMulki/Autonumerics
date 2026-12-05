"""Strang splitting in I: exact logistic half-flow / Milstein noise step / exact logistic half-flow.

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


def _milstein_noise(x, dw, dt):
    """Milstein step for dI = g(I) dW, g = sigma I (N - I), g' = sigma (N - 2 I)."""
    g = SIGMA * x * (N_POP - x)
    dg = SIGMA * (N_POP - 2.0 * x)
    return x + g * dw + 0.5 * g * dg * (dw * dw - dt)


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
    n_escape = 0  # out-of-[0, N] or non-finite states after any Milstein sub-step

    for n in range(Nt):
        X_prev = X
        Y = _logistic_flow(X_prev, 0.5 * dt)
        Y = _milstein_noise(Y, dW[:, n], dt)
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
    print(f"out-of-[0,N] / non-finite states after Milstein sub-steps: {res['out_of_domain_count']} (distinct paths: {res['out_of_domain_paths']})")
    print(f"terminal out-of-[0,N]: {int(np.count_nonzero((X < 0) | (X > N_POP)))}")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 50))
    r = solve_sde(1000, 0.02, 0.5, dW=dW)
    print("dW hook: dt =", r["dt"], "mean =", r["empirical_mean"])
    o = solve_sde(1000, 0.02, 0.5,
                  observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook:", o.shape, float(o.mean()))
