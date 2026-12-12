"""Stochastic Gompertz  dX = X (a - b ln X) dt + sigma X dW,  X(0) = X_0.

Scheme: Lamperti transform Y = ln X (additive noise, linear drift)
    dY = (a - sigma^2/2 - b Y) dt + sigma dW
stepped with drift-implicit (backward) Euler on M deterministic substeps per
supplied increment (dw = dW[:, n] / M), then X = exp(Y).  Positivity is automatic.
"""
import numpy as np

X_0 = 0.5
A = 1.0
B = 50.0
SIGMA = 1.0
M_SUB = 16  # deterministic substeps per supplied step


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
        num_paths = dW.shape[0]

    h = dt / M_SUB
    c = A - 0.5 * SIGMA ** 2
    inv = 1.0 / (1.0 + B * h)

    Y = np.full(num_paths, np.log(X_0), dtype=float)
    X = np.exp(Y)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dw = dW[:, n] / M_SUB
        for _ in range(M_SUB):
            Y = (Y + c * h + SIGMA * dw) * inv
        X = np.exp(Y)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((20000, 25))
    r2 = solve_sde(20000, 0.04, 1.0, dW=dW)
    print("dW hook: dt =", r2["dt"], "mean =", r2["empirical_mean"],
          "var =", r2["empirical_variance"])
    r3 = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape)
