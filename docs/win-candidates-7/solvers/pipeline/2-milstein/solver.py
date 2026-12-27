"""Milstein solver for the variance-damped call on a quarterly volatility mixture.

    dX = mu X dt + sigma(t) X dW,   X(0) = 1
    dV = sigma(t)^2 dt,             V(0) = 0

sigma(t) = sigma_lo + sigma_amp * theta_k on quarter k, theta_k i.i.d. per path.

Scheme: scalar Milstein on X with M = 2 Brownian-bridge substeps inside every
supplied outer increment (the substeps sum back to dW exactly), V integrated
exactly from the per-path volatility draws, hinge estimated from the paths.
"""
import numpy as np

MU = 0.03
SIGMA_LO = 0.10
SIGMA_AMP = 0.50
N_Q = 4
K_STRIKE = 1.45
A0 = 0.05
X0 = 1.0
M_SUB = 2  # fixed substep count per outer step (not a cap on h)


def _overlaps(t_a: float, t_b: float, T: float) -> np.ndarray:
    """Length of [t_a, t_b] inside each of the four quarters of [0, T]."""
    q = T / N_Q
    k = np.arange(N_Q)
    return np.maximum(0.0, np.minimum(t_b, (k + 1) * q) - np.maximum(t_a, k * q))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)

    # Volatility draws FIRST, always, so they are identical whether or not dW is
    # supplied and for any Nt (the CRN ladder depends on this).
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

    X = np.full(num_paths, X0, dtype=float)
    V = np.zeros(num_paths)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        if obs:
            S_prev = np.column_stack([X, V])
        if M == 1:
            sub = dW[:, n:n + 1]
        else:
            Z = np.sqrt(h) * rng.standard_normal((num_paths, M))
            sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        for j in range(M):
            t_a = n * dt + j * h
            ov = _overlaps(t_a, t_a + h, T)
            I2 = sig2 @ ov                      # exact integral of sigma^2 on the substep
            s2 = I2 / h                         # s^2, sigma^2 consistent with V
            s = np.sqrt(s2)
            w = sub[:, j]
            # Milstein, uses X_n (pre-step) throughout
            X = X * (1.0 + MU * h + s * w + 0.5 * s2 * (w * w - h))
            V = V + I2
        if obs:
            S_new = np.column_stack([X, V])
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(S_prev) + phi(S_new)) * dt

    terminal = np.column_stack([X, V])

    # Hinge: A = int_0^{T/2} sigma^2 dt = (sigma_1^2 + sigma_2^2)/4 exactly.
    A = (sig2[:, 0] + sig2[:, 1]) * (T / N_Q)
    y = np.exp(-A / A0) * np.maximum(X - K_STRIKE, 0.0)

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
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
    for npaths in (400000, 100000):
        res = solve_sde(num_paths=npaths, dt=0.01, T=1.0, seed=42)
        print(f"num_paths={npaths}")
        print(f"  Empirical mean:     {res['empirical_mean']}")
        print(f"  Empirical variance: {res['empirical_variance']}")
        print(f"  hinge = {res['functionals']['hinge']:.6e} +- {res['functional_se']['hinge']:.2e}")
        print(f"  min X = {res['terminal_paths'][:, 0].min():.4f}, "
              f"V range = [{res['terminal_paths'][:, 1].min():.5f}, {res['terminal_paths'][:, 1].max():.5f}]")
    print("exact: mean [1.030454533953517, 0.08860750360750361]  "
          "var [0.0987779221583569, 0.000681530445464428]  hinge 0.008930359185239")

    # hook checks
    Nt = 100
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, Nt))
    r = solve_sde(1000, 0.01, 1.0, dW=dW)
    print("dW hook dt:", r["dt"])
    dW2 = np.sqrt(1.0 / 40) * np.random.default_rng(1).standard_normal((1000, 40))
    print("dW hook (unaligned-ish Nt=40) dt:", solve_sde(1000, 0.01, 1.0, dW=dW2)["dt"])
    dW3 = np.sqrt(1.0 / 30) * np.random.default_rng(1).standard_normal((1000, 30))
    r3 = solve_sde(1000, 0.01, 1.0, dW=dW3)
    print("Nt=30 V range:", r3["terminal_paths"][:, 1].min(), r3["terminal_paths"][:, 1].max())
    o = solve_sde(1000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", o["path_integrals"]["x"].shape)
