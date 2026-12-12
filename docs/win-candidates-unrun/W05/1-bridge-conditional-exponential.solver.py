"""Exponential integrator with Brownian-bridge conditional quadrature.

SDE:  dX = (a + mu X) dt + sigma X dW,  X(0) = X_0.

Per step (h = dt, d = supplied increment, nu = mu - sigma^2/2):
    P_n     = exp(nu h + sigma d)
    I_n     = int_0^h exp(nu (h-u) + sigma d (1-u/h) + 0.5 sigma^2 u (h-u)/h) du
    X_{n+1} = P_n X_n + a I_n
I_n = E[ int Phi_{t+h} Phi_{t+u}^{-1} du | d ] (Brownian bridge given the increment),
evaluated by fixed Gauss-Legendre quadrature.  No randomness is drawn when dW is given.
"""
import numpy as np

A = 1.0
MU = 1.0
SIGMA = 1.2
X0 = 1.0
NQ = 4


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    h = dt
    nu = MU - 0.5 * SIGMA ** 2

    # Gauss-Legendre nodes/weights mapped from [-1, 1] to [0, h]
    xg, wg = np.polynomial.legendre.leggauss(NQ)
    u = 0.5 * h * (xg + 1.0)          # (nq,)
    w = 0.5 * h * wg                  # (nq,)
    # step-independent part of the exponent, and the bridge coefficient on d
    base = nu * (h - u) + 0.5 * SIGMA ** 2 * u * (h - u) / h      # (nq,)
    coef = SIGMA * (1.0 - u / h)                                  # (nq,)

    X = np.full(num_paths, X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        d = dW[:, n]
        X_prev = X
        P = np.exp(nu * h + SIGMA * d)
        I = np.exp(base[None, :] + d[:, None] * coef[None, :]) @ w
        X = P * X_prev + A * I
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
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (exact 4.436564)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (exact 40.623265)")
    print(f"min X_T: {res['terminal_paths'].min():.4f}, finite: {np.isfinite(res['terminal_paths']).all()}")
    # hooks
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
    # strong-error check against a fine exact-factor reference on one Brownian path
    M, N0 = 20000, 25
    fine = 16
    dWf = np.sqrt(1.0 / (N0 * fine)) * np.random.default_rng(42).standard_normal((M, N0 * fine))
    ref = solve_sde(M, 1.0, 1.0, dW=dWf)["terminal_paths"]
    for lev in (1, 2, 4):
        agg = fine // lev
        dWc = dWf.reshape(M, -1, agg).sum(axis=2)
        xc = solve_sde(M, 1.0, 1.0, dW=dWc)["terminal_paths"]
        print(f"Nt={dWc.shape[1]:4d}  rel strong err vs finest = "
              f"{np.sqrt(np.mean((xc - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)):.4%}")
