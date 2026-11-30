"""3/2 stochastic-volatility model, Strang splitting in X = log V.

    dV = kappa V (theta - V) dt + eps V^{3/2} dW,   V(0) = 0.15
    dX = [kappa*theta - A e^X] dt + eps e^{X/2} dW,  A = kappa + eps^2/2   (Ito)

Per step (Strang):  exact flow of  dX/dt = -A e^X  over dt/2          (e^{-X} -> e^{-X} + A h)
                    then the noise sub-step  dX = kt dt + eps e^{X/2} dW  over dt,
                    advanced as a Stratonovich Heun step (derivative-free Milstein-type,
                    strong order 1 for scalar noise; Strat drift kt - eps^2 e^X / 4),
                    then the exact flow over dt/2 again.
Everything is in log V, so V = exp(X) is strictly positive with no clipping.
"""
import numpy as np

KAPPA = 22.84
THETA = 0.218
EPS = 8.56
X0 = 0.15

_A = KAPPA + 0.5 * EPS ** 2          # coefficient of the superlinear drift in log V
_KT = KAPPA * THETA
_Q = 0.25 * EPS ** 2                 # Ito->Stratonovich correction coefficient on e^X


def _exact_flow(X, h):
    """Exact flow of dX/dt = -A e^X: X -> -log(e^{-X} + A h), overflow-safe."""
    return X - np.logaddexp(0.0, np.log(_A * h) + X)


def _noise_substep(X, w, dt):
    """Stratonovich Heun step for dX = kt dt + eps e^{X/2} dW (Ito), Strat drift kt - Q e^X."""
    gx = EPS * np.exp(0.5 * X)
    ax = _KT - _Q * np.exp(X)
    Xp = X + ax * dt + gx * w
    gp = EPS * np.exp(0.5 * Xp)
    ap = _KT - _Q * np.exp(Xp)
    return X + 0.5 * (ax + ap) * dt + 0.5 * (gx + gp) * w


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

    X = np.full(num_paths, np.log(X0), dtype=float)       # X = log V
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    V = np.exp(X)

    for n in range(Nt):
        V_prev = V
        X = _exact_flow(X, 0.5 * dt)
        X = _noise_substep(X, dW[:, n], dt)
        X = _exact_flow(X, 0.5 * dt)
        V = np.exp(X)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt

    U = np.exp(-X)                                         # 1 / V_T
    Ubar = float(np.mean(U))
    s2 = float(np.var(U, ddof=1))
    M = U.shape[0]
    m4 = float(np.mean((U - Ubar) ** 4))

    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {"inv_var_mean": Ubar, "inv_var_variance": s2},
        "functional_se": {
            "inv_var_mean": float(np.sqrt(s2 / M)),
            "inv_var_variance": float(np.sqrt(max(m4 - s2 ** 2, 0.0) / M)),
        },
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    EXACT_MEAN, EXACT_VAR = 11.622786285052442, 45.23510647598555
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        f, se = r["functionals"], r["functional_se"]
        print(f"num_paths={M} dt={r['dt']}")
        print(f"Empirical mean:     {r['empirical_mean']:.6f}")
        print(f"Empirical variance: {r['empirical_variance']:.6f}")
        print(f"  finite={np.all(np.isfinite(r['terminal_paths']))} "
              f"positive={np.all(r['terminal_paths'] > 0)}")
        print(f"  inv_var_mean     = {f['inv_var_mean']:.5f} +- {se['inv_var_mean']:.5f} "
              f"(exact {EXACT_MEAN:.5f}, rel err {abs(f['inv_var_mean']/EXACT_MEAN-1):.3%})")
        print(f"  inv_var_variance = {f['inv_var_variance']:.5f} +- {se['inv_var_variance']:.5f} "
              f"(exact {EXACT_VAR:.5f}, rel err {abs(f['inv_var_variance']/EXACT_VAR-1):.3%})")
    # hook checks
    dW = np.sqrt(0.1 / 8) * np.random.default_rng(0).standard_normal((1000, 8))
    print("dW hook dt:", solve_sde(1000, 0.025, 0.1, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.025, 0.1,
                                 observables={"invV": lambda v: 1.0 / v}
                                 )["path_integrals"]["invV"].shape)
