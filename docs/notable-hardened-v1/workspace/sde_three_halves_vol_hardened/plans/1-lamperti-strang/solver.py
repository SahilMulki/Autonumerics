"""3/2-model volatility: dV = kappa V (theta - V) dt + epsilon V^1.5 dW, V(0) = 0.15.

Scheme: Lamperti coordinate Y = 1/sqrt(V) (constant additive noise), Strang splitting of
the drift into exact half-flows around an additive noise shift that consumes the supplied
Brownian increments.  Written on U = Y**2 = 1/V:

    1. half drift flow  U <- U*eh + K*(1 - eh)
    2. noise shift      U <- (sqrt(U) - 0.5*epsilon*dW_n)**2
    3. half drift flow  U <- U*eh + K*(1 - eh)

Positivity of V = 1/U is structural (U >= K*(1 - eh) > 0 after step 3).
"""
import numpy as np

KAPPA = 22.84
THETA = 0.218
EPSILON = 8.56
X_0 = 0.15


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

    kappa, theta, eps = KAPPA, THETA, EPSILON
    a = kappa * theta
    K = (kappa + 0.75 * eps ** 2) / a            # = 2c/a = b - eps^2/(4a)
    eh = np.exp(-0.5 * a * dt)
    Kh = K * (1.0 - eh)

    U = np.full(num_paths, 1.0 / X_0, dtype=float)
    V = 1.0 / U
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        V_prev = V
        U = U * eh + Kh                                    # half drift flow (exact)
        U = (np.sqrt(U) - 0.5 * eps * dW[:, n]) ** 2       # additive noise shift in Y
        U = U * eh + Kh                                    # half drift flow (exact)
        V = 1.0 / U
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt    # trapezoid path integral

    assert np.all(U > 0.0) and np.all(np.isfinite(U))

    M = num_paths
    ubar = float(np.mean(U))
    s2 = float(np.var(U, ddof=1))
    m4 = float(np.mean((U - ubar) ** 4))
    se_mean = float(np.sqrt(s2 / M))
    se_var = float(np.sqrt(max(m4 - s2 ** 2, 0.0) / M))

    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {"inv_var_mean": ubar, "inv_var_variance": s2},
        "functional_se": {"inv_var_mean": se_mean, "inv_var_variance": se_var},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        print(f"M={M}  dt={r['dt']}")
        print(f"Empirical mean (V):     {r['empirical_mean']:.6f}")
        print(f"Empirical variance (V): {r['empirical_variance']:.6f}")
        f, se = r["functionals"], r["functional_se"]
        print(f"inv_var_mean     = {f['inv_var_mean']:.5f} +/- {se['inv_var_mean']:.5f}  "
              f"(documented ref 11.622786, rel {f['inv_var_mean']/11.622786285052442-1:+.3%})")
        print(f"inv_var_variance = {f['inv_var_variance']:.5f} +/- {se['inv_var_variance']:.5f}  "
              f"(documented ref 45.235106, rel {f['inv_var_variance']/45.23510647598556-1:+.3%})")
    # confirm both hooks work
    dWt = np.sqrt(0.1 / 8) * np.random.default_rng(0).standard_normal((1000, 8))
    print("dW hook dt:", solve_sde(1000, 0.025, 0.1, dW=dWt)["dt"])
    ob = solve_sde(1000, 0.025, 0.1,
                   observables={"invV": lambda x: 1.0 / x})["path_integrals"]["invV"]
    print("obs hook shape:", ob.shape)
