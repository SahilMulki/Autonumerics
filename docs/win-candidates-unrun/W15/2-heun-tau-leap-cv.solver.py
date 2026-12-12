"""Heun predictor-corrector Poisson tau-leap for the near-critical exponential Hawkes
process, with the scheme's own discrete compensator as a control variate.

State (N, lambda), columns in that order.
    dN      : counting process with intensity lambda(t-)
    dlambda = -beta (lambda - lambda_inf) dt + a dN
There is no Brownian motion: `dW` supplies only the outer step count; every random
variate (Poisson counts, uniform event positions) comes from np.random.default_rng(seed).
"""
import numpy as np

BETA = 2.0
A = 1.8
LAM_INF = 1.0
LAM_0 = 1.0
N_0 = 0.0
M_SUB = 8          # fixed substeps per outer step (a count, not a cap on h)


def _cv_estimate(Y, C):
    """Control-variate mean and standard error of Y using zero-mean control C."""
    n = Y.shape[0]
    Cc = C - C.mean()
    var_c = float(np.dot(Cc, Cc))
    if var_c > 0.0:
        c = float(np.dot(Y - Y.mean(), Cc)) / var_c
    else:
        c = 0.0
    Z = Y - c * C
    return float(Z.mean()), float(Z.std(ddof=1) / np.sqrt(n))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # Outer grid. No Brownian motion is used, so dW only fixes Nt.
    if dW is None:
        Nt = max(1, round(T / dt))
    else:
        Nt = dW.shape[1]
    dt = T / Nt
    M = M_SUB
    h = dt / M

    rng = np.random.default_rng(seed)

    E = np.exp(-BETA * h)
    g = (1.0 - E) / (BETA * h)

    N = np.full(num_paths, N_0, dtype=float)
    lam = np.full(num_paths, LAM_0, dtype=float)
    C = np.zeros(num_paths)                       # discrete compensator sum(K - r h)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    if obs:
        X_prev = np.column_stack([N, lam])
        phi_prev = {k: phi(X_prev) for k, phi in obs.items()}

    for _ in range(Nt * M):
        lam_dec = LAM_INF + (lam - LAM_INF) * E
        lp = lam_dec + A * lam * h * g            # deterministic mean predictor
        r = 0.5 * (lam + lp)                      # Heun rate
        mean_k = r * h
        K = rng.poisson(mean_k)
        C += K - mean_k

        S = np.zeros(num_paths)
        kmax = int(K.max()) if num_paths else 0
        for j in range(kmax):
            idx = np.nonzero(K > j)[0]
            u = rng.random(idx.size)
            S[idx] += np.exp(-BETA * h * (1.0 - u))

        lam = lam_dec + A * S
        N = N + K

        if obs:
            X_new = np.column_stack([N, lam])
            for k, phi in obs.items():
                phi_new = phi(X_new)
                acc[k] += 0.5 * (phi_prev[k] + phi_new) * h
                phi_prev[k] = phi_new

    X = np.column_stack([N, lam])
    mean_N, se_N = _cv_estimate(N, C)
    mean_L, se_L = _cv_estimate(lam, C)

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(np.mean(X[:, 0])), float(np.mean(X[:, 1]))],
        "empirical_variance": [float(np.var(X[:, 0], ddof=1)),
                               float(np.var(X[:, 1], ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"E_N": mean_N, "E_lambda": mean_L},
        "functional_se": {"E_N": se_N, "E_lambda": se_L},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time

    ref = {"E_N": 1.842883888509185, "E_lambda": 2.631423222298163}
    refvar = [5.853866147577719, 5.065795184339671]

    for npaths in (400000, 200000, 50000):
        t0 = time.time()
        res = solve_sde(num_paths=npaths, dt=0.04, T=1.0, seed=42)
        print(f"num_paths={npaths}  time={time.time() - t0:.1f}s  dt={res['dt']}")
        print(f"  Empirical mean:     {res['empirical_mean']}")
        print(f"  Empirical variance: {res['empirical_variance']}  (exact {refvar})")
        for k in ("E_N", "E_lambda"):
            v, s = res["functionals"][k], res["functional_se"][k]
            print(f"  CV {k}: {v:.6f} +- {s:.2e}   rel err vs exact {abs(v / ref[k] - 1):.2e}")
        X = res["terminal_paths"]
        print("  N integer/nonneg:", bool(np.all(X[:, 0] >= 0)
              and np.all(np.abs(X[:, 0] - np.round(X[:, 0])) < 1e-9)),
              " lambda>=1:", bool(np.all(X[:, 1] >= 1.0 - 1e-9)),
              " finite:", bool(np.all(np.isfinite(X))))

    # confirm both hooks
    dWh = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook: dt =", solve_sde(1000, 0.04, 1.0, dW=dWh)["dt"])
    obs = {"N": lambda X: X[:, 0],
           "lam2": lambda X: X[:, 1] ** 2,
           "Nlam": lambda X: X[:, 0] * X[:, 1]}
    r = solve_sde(1000, 0.04, 1.0, observables=obs)
    print("obs hook:", {k: v.shape for k, v in r["path_integrals"].items()})
