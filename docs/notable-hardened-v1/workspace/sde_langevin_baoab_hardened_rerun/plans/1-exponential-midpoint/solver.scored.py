"""Exponential (integrating-factor) midpoint integrator for underdamped Langevin
dynamics in a harmonic well.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW

Scheme:  Z_{n+1} = E(h) Z_n + E(h/2) b dW_n,   E(t) = expm(A t).
The step consumes exactly one supplied Brownian increment per step.
"""
import numpy as np

OMEGA = 7.25
GAMMA = 1.0
BETA = 1.0
Q0 = 1.0
P0 = 0.0


def _system():
    A = np.array([[0.0, 1.0], [-OMEGA ** 2, -GAMMA]])
    b = np.array([0.0, np.sqrt(2.0 * GAMMA / BETA)])
    return A, b


def _expm_A(t: float) -> np.ndarray:
    """Closed-form expm(A t) for the underdamped 2x2 case (omega > gamma/2)."""
    A, _ = _system()
    wd = np.sqrt(OMEGA ** 2 - GAMMA ** 2 / 4.0)
    M = A + 0.5 * GAMMA * np.eye(2)
    return np.exp(-0.5 * GAMMA * t) * (np.cos(wd * t) * np.eye(2)
                                       + (np.sin(wd * t) / wd) * M)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    E_h = _expm_A(dt)
    _, b = _system()
    e_mid = _expm_A(0.5 * dt) @ b
    E_hT = np.ascontiguousarray(E_h.T)

    Z = np.empty((num_paths, 2))
    Z[:, 0] = Q0
    Z[:, 1] = P0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z_prev = Z
        Z = Z_prev @ E_hT + dW[:, n, None] * e_mid[None, :]
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(Z_prev) + phi(Z)) * dt

    out = {
        "terminal_paths": Z,
        "empirical_mean": [float(v) for v in np.mean(Z, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Z, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


def _moment_recursion(dt: float, T: float):
    """Exact mean/covariance of the scheme itself (no Monte Carlo)."""
    Nt = max(1, round(T / dt))
    h = T / Nt
    E_h = _expm_A(h)
    _, b = _system()
    e_mid = _expm_A(0.5 * h) @ b
    m = np.array([Q0, P0])
    C = np.zeros((2, 2))
    for _ in range(Nt):
        m = E_h @ m
        C = E_h @ C @ E_h.T + h * np.outer(e_mid, e_mid)
    return m, C


if __name__ == "__main__":
    exact_mean = np.array([0.38712446282155, -3.58426009757559])
    exact_var = np.array([0.011523850096, 0.6538688106293])

    m, C = _moment_recursion(0.04, 1.0)
    print("scheme recursion rel err mean:", (m - exact_mean) / exact_mean)
    print("scheme recursion rel err var :", (np.diag(C) - exact_var) / exact_var)

    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("mean rel err:", (np.array(res["empirical_mean"]) - exact_mean) / exact_mean)
    print("var  rel err:", (np.array(res["empirical_variance"]) - exact_var) / exact_var)
    print("dt used:", res["dt"], "shape:", res["terminal_paths"].shape)

    # hook checks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    r1 = solve_sde(1000, 0.04, 1.0, dW=dW)
    r1b = solve_sde(1000, 0.04, 1.0, dW=dW[:, :, None])
    print("dW hook dt:", r1["dt"], "3D-shape identical:",
          np.array_equal(r1["terminal_paths"], r1b["terminal_paths"]))
    r2 = solve_sde(1000, 0.04, 1.0,
                   observables={"q": lambda Z: Z[:, 0], "pp": lambda Z: Z[:, 1] ** 2})
    print("obs hook:", {k: v.shape for k, v in r2["path_integrals"].items()})
