"""Drift-implicit Euler-Maruyama for the Ait-Sahalia short-rate SDE.

dX = (a_m1/X - a_0 + a_1 X - a_2 X^2) dt + sigma X^1.5 dW,  X(0) = X_0.
Step: X_{n+1} - dt f(X_{n+1}) = X_n + g(X_n) dW_n, solved per path for its
unique positive root by safeguarded Newton (bisection fallback).
"""
import numpy as np

A_M1, A_0, A_1, A_2 = 2.0, 3.0, 4.0, 7.0
SIGMA = float(np.sqrt(2.0))
X_0 = 1.0


def _solve_implicit(c, x_init, dt):
    """Root of psi(x) = x - dt f(x) = c on (0, inf); psi is increasing."""
    def psi(x):
        return x - dt * (A_M1 / x - A_0 + A_1 * x - A_2 * x * x)

    def dpsi(x):
        return 1.0 - A_1 * dt + dt * A_M1 / (x * x) + 2.0 * dt * A_2 * x

    lo = np.full_like(c, 1e-12)
    hi = np.maximum(1e3, 2.0 * np.abs(c) + 1.0)
    x = np.clip(x_init, lo, hi)
    for _ in range(100):
        r = psi(x) - c
        lo = np.where(r < 0, x, lo)
        hi = np.where(r > 0, x, hi)
        xn = x - r / dpsi(x)
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        done = np.abs(xn - x) <= 1e-13 * np.abs(xn)
        x = xn
        if np.all(done | (r == 0)):
            break
    else:
        raise RuntimeError("implicit solve did not converge")
    return x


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

    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        X_prev = X
        c = X_prev + SIGMA * X_prev ** 1.5 * dW[:, n]
        X = _solve_implicit(c, X_prev, dt)
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)
    X = r["terminal_paths"]
    assert np.all(np.isfinite(X)) and np.all(X > 0)
    print(f"Empirical mean:     {r['empirical_mean']:.6f}")
    print(f"Empirical variance: {r['empirical_variance']:.6f}")
    print(f"min X: {X.min():.4f}, dt: {r['dt']}")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 10))
    print("dW hook:", solve_sde(1000, 0.02, 0.1, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.02, 0.1,
          observables={"x": lambda a: a})["path_integrals"]["x"].shape)
