"""Near-critical exponential-kernel Hawkes process, state (N, lambda).

Exact event-time simulation (Dassios-Zhao closed-form inversion of the
compensator) with the compensated counting martingale N(1) - int_0^1 lambda ds
as a control variate for both graded functionals.

There is no Brownian motion: `dW` is accepted for the contract and only its
shape is read.  All randomness comes from np.random.default_rng(seed) and is
independent of dt.
"""
import numpy as np

BETA = 2.0
A = 1.8
LAM_INF = 1.0
LAM_0 = 1.0
N_0 = 0.0

_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
_GL_X = 0.5 * (_GL_X + 1.0)      # nodes on [0, 1]
_GL_W = 0.5 * _GL_W              # weights summing to 1


def _cv_estimate(y, m):
    """Control-variate mean of y using the exact zero-mean control m."""
    mc = m - m.mean()
    var_m = float(np.dot(mc, mc)) / (len(m) - 1)
    c = float(np.dot(y - y.mean(), mc)) / (len(m) - 1) / var_m if var_m > 0 else 0.0
    z = y - c * m
    return float(z.mean()), float(z.std(ddof=1) / np.sqrt(len(z)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # The outer grid is not used by the dynamics (event times are exact).
    if dW is None:
        Nt = max(1, round(T / dt))
    else:
        Nt = dW.shape[1]
    dt = T / Nt

    rng = np.random.default_rng(seed)
    P = int(num_paths)
    obs = observables or {}
    acc = {k: np.zeros(P) for k in obs}

    t = np.zeros(P)
    e = np.full(P, LAM_0 - LAM_INF)       # lambda(t+) - lambda_inf
    N = np.full(P, N_0)
    Lam = np.zeros(P)                     # compensator int_0^T lambda ds
    idx = np.arange(P)

    while idx.size:
        m = idx.size
        e_i = e[idx]
        t_i = t[idx]
        u1 = 1.0 - rng.random(m)          # (0, 1]
        u2 = 1.0 - rng.random(m)

        pos = e_i > 0.0
        e_safe = np.where(pos, e_i, 1.0)
        D = 1.0 + BETA * np.log(u1) / e_safe
        ok = pos & (D > 0.0)
        S1 = np.where(ok, -np.log(np.where(ok, D, 1.0)) / BETA, np.inf)
        S2 = -np.log(u2) / LAM_INF
        w = np.minimum(S1, S2)

        fires = (t_i + w) < T
        h = np.where(fires, w, T - t_i)
        decay = np.exp(-BETA * h)

        Lam[idx] += LAM_INF * h + e_i * (1.0 - decay) / BETA

        if obs:
            N_i = N[idx]
            for xj, wj in zip(_GL_X, _GL_W):
                lam_j = LAM_INF + e_i * np.exp(-BETA * h * xj)
                X = np.column_stack((N_i, lam_j))
                for k, phi in obs.items():
                    acc[k][idx] += h * wj * np.asarray(phi(X), dtype=float)

        e_new = e_i * decay
        e_new = np.where(fires, e_new + A, e_new)
        e[idx] = e_new
        t[idx] = np.where(fires, t_i + w, T)
        N[idx] += fires
        idx = idx[fires]

    X_T = np.column_stack((N, LAM_INF + e))

    # control variate: M = N(T) - int lambda ds has mean exactly zero, and the
    # intensity identity makes lambda(T)'s martingale part equal to A * M.
    M = N - Lam
    E_N, se_N = _cv_estimate(N, M)
    E_L, se_L = _cv_estimate(X_T[:, 1], M)

    out = {
        "terminal_paths": X_T,
        "empirical_mean": [float(v) for v in X_T.mean(axis=0)],
        "empirical_variance": [float(v) for v in X_T.var(axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"E_N": E_N, "E_lambda": E_L},
        "functional_se": {"E_N": se_N, "E_lambda": se_L},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print("num_paths:", res["num_paths"], "dt:", res["dt"], "T:", res["T"])
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("functionals:", res["functionals"])
    print("functional_se:", res["functional_se"])
    ref = {"E_N": 1.842883888509185, "E_lambda": 2.631423222298163}
    for k, v in ref.items():
        print(f"  {k}: rel err vs closed form {abs(res['functionals'][k] / v - 1):.2e}")

    res2 = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("50000-path functionals:", res2["functionals"])

    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    r = solve_sde(200000, 0.04, 1.0, observables={
        "N": lambda X: X[:, 0],
        "lam2": lambda X: X[:, 1] ** 2,
        "Nlam": lambda X: X[:, 0] * X[:, 1]})
    print("obs hook shapes:", {k: v.shape for k, v in r["path_integrals"].items()})
    # Dynkin sanity with the exact generator on degree<=2 polynomials
    P = r["terminal_paths"]
    pi = r["path_integrals"]
    gens = {
        "N": lambda X: X[:, 1],
        "lam2": lambda X: 2 * X[:, 1] * (-BETA * (X[:, 1] - LAM_INF) + A * X[:, 1]) + A**2 * X[:, 1],
        "Nlam": lambda X: X[:, 0] * (-BETA * (X[:, 1] - LAM_INF) + A * X[:, 1]) + X[:, 1]**2 + A * X[:, 1],
    }
    rg = solve_sde(200000, 0.04, 1.0, observables=gens)
    lhs = {"N": rg["terminal_paths"][:, 0].mean(),
           "lam2": (rg["terminal_paths"][:, 1] ** 2).mean(),
           "Nlam": (rg["terminal_paths"][:, 0] * rg["terminal_paths"][:, 1]).mean()}
    x0 = {"N": 0.0, "lam2": 1.0, "Nlam": 0.0}
    for k in gens:
        print(f"  Dynkin {k}: lhs {lhs[k]:.5f}  rhs {x0[k] + rg['path_integrals'][k].mean():.5f}")
