"""3/2 stochastic volatility, dV = kappa V (theta - V) dt + eps V^1.5 dW.

Scheme: Strang splitting in the Lamperti coordinate Z = V^(-1/2),
    dZ = [c/Z - (a/2) Z] dt - (eps/2) dW,
with the drift sub-flow taken exactly (q = Z^2 obeys dq/dt = 2c - a q) and the
noise sub-step an additive shift Z -> Z - (eps/2) dW.  Each step is
half drift flow, noise shift, half drift flow.
"""
import numpy as np

X_0 = 0.15
KAPPA = 22.84
THETA = 0.218
EPS = 8.56

_A = KAPPA * THETA                      # a = kappa*theta
_BETA = KAPPA + EPS ** 2                # beta = kappa + eps^2
_C = (4.0 * _BETA - EPS ** 2) / 8.0     # c = (4 beta - eps^2)/8
_M = 2.0 * _C / _A                      # fixed point of q = Z^2 under the drift flow


def _drift_half_flow(Z, h):
    """Exact flow of dZ/dt = c/Z - (a/2) Z over time h; q = Z^2 is affine."""
    q = _M + (Z * Z - _M) * np.exp(-_A * h)
    sgn = np.where(Z < 0.0, -1.0, 1.0)
    return sgn * np.sqrt(q)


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

    h = 0.5 * dt
    Z = np.full(num_paths, 1.0 / np.sqrt(X_0), dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    V = np.full(num_paths, X_0, dtype=float) if obs else None

    for n in range(Nt):
        Z = _drift_half_flow(Z, h)
        Z = Z - 0.5 * EPS * dW[:, n]
        Z = _drift_half_flow(Z, h)
        if obs:
            V_prev = V
            V = 1.0 / (Z * Z)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt

    U = Z * Z                           # U = 1/V, strictly positive by construction
    V = 1.0 / U

    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc

    M = num_paths
    Ubar = float(np.mean(U))
    s2 = float(np.var(U, ddof=1))
    m4 = float(np.mean((U - Ubar) ** 4))
    out["functionals"] = {"inv_var_mean": Ubar, "inv_var_variance": s2}
    out["functional_se"] = {
        "inv_var_mean": float(np.std(U, ddof=1) / np.sqrt(M)),
        "inv_var_variance": float(np.sqrt(max(m4 - s2 ** 2, 0.0) / M)),
    }
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        print(f"M={M} dt={r['dt']}: mean V={r['empirical_mean']:.6f} "
              f"var V={r['empirical_variance']:.6f}")
        print(f"   functionals={r['functionals']}  se={r['functional_se']}")
        print(f"   finite={bool(np.all(np.isfinite(r['terminal_paths'])))} "
              f"min V={r['terminal_paths'].min():.4g}")
    print("exact: inv_var_mean=11.622786, inv_var_variance=45.235106")

    dW = np.sqrt(0.0125) * np.random.default_rng(0).standard_normal((2000, 8))
    print("dW hook dt:", solve_sde(2000, 0.025, 0.1, dW=dW)["dt"])
    po = solve_sde(2000, 0.025, 0.1, observables={"invV": lambda x: 1.0 / x})
    print("obs hook:", po["path_integrals"]["invV"].shape)
