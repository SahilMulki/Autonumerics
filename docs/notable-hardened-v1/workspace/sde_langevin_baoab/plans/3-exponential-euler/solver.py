"""Stochastic exponential Euler for underdamped Langevin dynamics in a harmonic well.

    dq = p dt
    dp = (-omega**2 q - gamma p) dt + sqrt(2 gamma / beta) dW

Written as dZ = A Z dt + B dW with Z = (q, p).  Each step is the left-point rule for the
variation-of-constants integral,

    Z_{n+1} = E (Z_n + B dW_n),      E = expm(A h),

which consumes exactly one supplied Brownian increment per step.  numpy only.

Refined noise factor.  The left-point rule above freezes the integrand e^{A(h-s)} B at s=0,
which makes the one-step noise covariance h E B B^T E^T and the variance of p first-order
biased (-5.5% at dt=0.04).  The step used here replaces E B by the average of the integrand
over the step,

    v = (1/h) int_0^h e^{As} B ds = A^{-1} (E - I) B / h,

i.e. the orthogonal projection of the stochastic integral onto the supplied increment dW.
The drift flow E is untouched (the mean stays exact) and the step still consumes dW:

    Z_{n+1} = E Z_n + v dW_n.

Exact moment recursion at dt=0.04: var q -0.75%, var p -0.67%, both second order in dt.
"""
import numpy as np

OMEGA = 7.25
GAMMA = 1.0
BETA = 1.0
Q0 = 1.0
P0 = 0.0


def _expm_A(h: float, omega: float = OMEGA, gamma: float = GAMMA) -> np.ndarray:
    """Closed-form expm(A h) for A = [[0, 1], [-omega^2, -gamma]] (underdamped).

    (A + gamma/2 I)^2 = -omega_d^2 I, hence
    E = exp(-gamma h/2) (cos(omega_d h) I + sin(omega_d h)/omega_d (A + gamma/2 I)).
    """
    wd = np.sqrt(omega**2 - gamma**2 / 4.0)
    A = np.array([[0.0, 1.0], [-omega**2, -gamma]])
    S = A + 0.5 * gamma * np.eye(2)
    return np.exp(-0.5 * gamma * h) * (
        np.cos(wd * h) * np.eye(2) + (np.sin(wd * h) / wd) * S
    )


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    sig = np.sqrt(2.0 * GAMMA / BETA)
    E = _expm_A(dt)
    e00, e01, e10, e11 = E[0, 0], E[0, 1], E[1, 0], E[1, 1]
    # Noise factor: step-averaged integrand (1/h) int_0^h e^{As} B ds = A^{-1}(E - I) B / h.
    A = np.array([[0.0, 1.0], [-OMEGA**2, -GAMMA]])
    v = np.linalg.solve(A, (E - np.eye(2)) @ np.array([0.0, sig])) / dt
    v0, v1 = v[0], v[1]

    X = np.empty((num_paths, 2), dtype=float)
    X[:, 0] = Q0
    X[:, 1] = P0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        q = X_prev[:, 0]
        p = X_prev[:, 1]
        X = np.empty_like(X_prev)
        X[:, 0] = e00 * q + e01 * p + v0 * dW[:, n]
        X[:, 1] = e10 * q + e11 * p + v1 * dW[:, n]
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean    (q, p):", res["empirical_mean"])
    print("Empirical variance(q, p):", res["empirical_variance"])
    cov = float(np.cov(res["terminal_paths"].T)[0, 1])
    print("Empirical cov(q, p):", cov)
    print("dt used:", res["dt"])
    exact = {"mean": [0.3871244628215, -3.584260097576],
             "var": [0.01152385009605, 0.6538688106293]}
    for i, nm in enumerate("qp"):
        me = abs(res["empirical_mean"][i] - exact["mean"][i]) / abs(exact["mean"][i])
        ve = abs(res["empirical_variance"][i] - exact["var"][i]) / exact["var"][i]
        print(f"  {nm}: mean_rel_err={me:.4%}  var_rel_err={ve:.4%}")

    # Self-check of the closed-form exponential against scipy (main only).
    try:
        from scipy.linalg import expm
        A = np.array([[0.0, 1.0], [-OMEGA**2, -GAMMA]])
        print("expm check max abs diff:", np.max(np.abs(expm(A * 0.04) - _expm_A(0.04))))
    except Exception as exc:  # scipy optional
        print("scipy expm check skipped:", exc)

    # Hook checks.
    dW_test = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW_test)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"q": lambda a: a[:, 0]})
    print("obs hook shape:", r["path_integrals"]["q"].shape)
