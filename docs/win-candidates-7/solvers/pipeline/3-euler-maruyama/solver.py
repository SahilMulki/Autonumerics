"""Euler-Maruyama (M Brownian-bridge substeps) for GBM with random piecewise-constant volatility.

State (X, V):  dX = mu X dt + sigma(t) X dW,   dV = sigma(t)^2 dt.
sigma(t) = sigma_lo + sigma_amp * theta_k on quarter k; theta_k i.i.d. per path, drawn first.
X is stepped with Euler-Maruyama on M substeps per outer step, driven by Brownian-bridge
splits of the supplied increments; V is integrated exactly.
"""
import numpy as np

MU = 0.03
SIGMA_LO = 0.10
SIGMA_AMP = 0.50
N_Q = 4
K_STRIKE = 1.45
A0 = 0.05
X0 = 1.0
V0 = 0.0
M_SUB = 8


def _overlaps(t_a, t_b):
    """Length of [t_a, t_b] inside each quarter [k/4, (k+1)/4], shape (len(t_a), 4)."""
    t_a = np.asarray(t_a, dtype=float)[:, None]
    t_b = np.asarray(t_b, dtype=float)[:, None]
    lo = np.arange(N_Q)[None, :] / N_Q
    hi = (np.arange(N_Q)[None, :] + 1) / N_Q
    return np.maximum(0.0, np.minimum(t_b, hi) - np.maximum(t_a, lo))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    # theta FIRST, always: identical whether or not dW is supplied and for any Nt.
    theta = np.sqrt(1.0 - (1.0 - rng.random((num_paths, N_Q))) ** 0.2)
    sig = SIGMA_LO + SIGMA_AMP * theta
    sig2 = sig * sig

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    M = M_SUB
    h = dt / M
    sqrt_h = np.sqrt(h)

    # exact integral of sigma^2 over every substep, per path: (num_paths, 4) @ (4, M)
    edges = np.arange(Nt * M + 1) * h
    lens_all = _overlaps(edges[:-1], edges[1:])            # (Nt*M, 4)

    X = np.full(num_paths, X0, dtype=float)
    V = np.full(num_paths, V0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        if obs:
            state_prev = np.column_stack([X, V])
        lens = lens_all[n * M:(n + 1) * M]                 # (M, 4)
        I2 = sig2 @ lens.T                                 # (num_paths, M)
        s = np.sqrt(I2 / h)
        Z = sqrt_h * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M   # rows sum to dW[:, n]
        # Euler-Maruyama factors; sequential product over the M substeps
        X = X * np.prod(1.0 + MU * h + s * sub, axis=1)
        V = V + I2.sum(axis=1)
        if obs:
            state = np.column_stack([X, V])
            for k, phi in obs.items():
                acc[k] += 0.5 * (np.asarray(phi(state_prev)) + np.asarray(phi(state))) * dt

    state_T = np.column_stack([X, V])
    # hinge: A = integral_0^{1/2} sigma^2 dt from the draws
    lens_half = _overlaps([0.0], [0.5])[0]                 # (4,)
    A = sig2 @ lens_half
    y = np.exp(-A / A0) * np.maximum(X - K_STRIKE, 0.0)

    out = {
        "terminal_paths": state_T,
        "empirical_mean": [float(v) for v in np.mean(state_T, axis=0)],
        "empirical_variance": [float(v) for v in np.var(state_T, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": float(np.mean(y))},
        "functional_se": {"hinge": float(np.std(y, ddof=1) / np.sqrt(num_paths))},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.01, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']}")
    print(f"Empirical variance: {res['empirical_variance']}")
    print(f"hinge: {res['functionals']['hinge']:.8f} +- {res['functional_se']['hinge']:.2e}")
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1.0, seed=42)
    print(f"100k: mean {r2['empirical_mean']} var {r2['empirical_variance']}")
    print(f"100k hinge: {r2['functionals']['hinge']:.8f} +- {r2['functional_se']['hinge']:.2e}")
    print("exact mean     [1.030454533953517, 0.08860750360750361]")
    print("exact variance [0.0987779221583569, 0.000681530445464428]; hinge ref 0.008930359185239")

    # dW hook
    Nt = 100
    dWt = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((20000, Nt))
    r = solve_sde(20000, 0.01, 1.0, dW=dWt)
    print("dW hook dt:", r["dt"])
    # non-aligned level (Nt=50 -> boundary mid-step) still consistent
    dW50 = dWt.reshape(20000, 50, 2).sum(axis=2)
    r = solve_sde(20000, 0.02, 1.0, dW=dW50)
    print("Nt=50 V range:", r["terminal_paths"][:, 1].min(), r["terminal_paths"][:, 1].max())
    # observables hook
    r = solve_sde(20000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", r["path_integrals"]["x"].shape)
    # theta invariance across Nt
    a = solve_sde(1000, 0.01, 1.0, dW=dWt[:1000])
    b = solve_sde(1000, 0.02, 1.0, dW=dW50[:1000])
    print("max |V_100 - V_50|:", np.abs(a["terminal_paths"][:, 1] - b["terminal_paths"][:, 1]).max())
