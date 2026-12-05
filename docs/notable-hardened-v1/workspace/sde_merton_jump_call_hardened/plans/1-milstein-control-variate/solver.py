"""Merton jump-diffusion call price: Milstein on the continuous part, CRN-coupled
continuous-time compound-Poisson jumps, and a control variate on the terminal state.

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,   X(0) = X_0
"""
import numpy as np

# ---- problem parameters (problem_spec.json) ---------------------------------
X_0 = 100.0
R = 0.05
SIGMA = 0.15
LAM = 0.1
MU_J = -0.90
DELTA_J = 0.45
K_STRIKE = 100.0
KAPPA = float(np.exp(MU_J + 0.5 * DELTA_J ** 2) - 1.0)
MU = R - LAM * KAPPA            # continuous (compensated) drift coefficient


def _draw_jumps(num_paths, T, seed):
    """Continuous-time jump data from a stream independent of Nt and of dW.

    Returns flat arrays (path_idx, time, logsize) of the realised jumps. The
    shapes of all draws depend only on num_paths and seed.
    """
    rng_j = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    n_jumps = rng_j.poisson(LAM * T, size=num_paths)
    M = int(n_jumps.max()) if num_paths > 0 else 0
    if M == 0:
        return (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0))
    times = rng_j.uniform(0.0, T, size=(num_paths, M))
    Z = rng_j.normal(MU_J, DELTA_J, size=(num_paths, M))
    mask = np.arange(M)[None, :] < n_jumps[:, None]
    idx = np.nonzero(mask)
    return idx[0], times[idx], Z[idx]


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

    # --- jumps: continuous time, bucketed into the step containing each one ---
    j_path, j_time, j_logz = _draw_jumps(num_paths, T, seed)
    j_step = np.minimum((j_time / dt).astype(np.int64), Nt - 1)
    order = np.argsort(j_step, kind="stable")
    j_path, j_step, j_mult = j_path[order], j_step[order], np.exp(j_logz[order])
    bounds = np.searchsorted(j_step, np.arange(Nt + 1))

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dw = dW[:, n]
        # Milstein step for the continuous part (correction uses X_n)
        X = X_prev * (1.0 + MU * dt + SIGMA * dw + 0.5 * SIGMA ** 2 * (dw ** 2 - dt))
        # multiplicative jumps falling in this step
        lo, hi = bounds[n], bounds[n + 1]
        if hi > lo:
            np.multiply.at(X, j_path[lo:hi], j_mult[lo:hi])
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    disc = np.exp(-R * T)
    payoff = disc * np.maximum(X - K_STRIKE, 0.0)

    # --- control variate on the terminal state, discrete-scheme exact mean ---
    ctrl_mean = X_0 * (1.0 + MU * dt) ** Nt * np.exp(LAM * KAPPA * T)
    cov = np.cov(payoff, X, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    price = float(np.mean(payoff) - beta * (np.mean(X) - ctrl_mean))
    se = float(np.std(payoff - beta * X, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"call_price": price},
        "functional_se": {"call_price": se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.01, T=0.25, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}  (exact 101.257845)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}  (exact 147.946718)")
    raw = float(np.mean(np.exp(-R * 0.25) * np.maximum(res['terminal_paths'] - K_STRIKE, 0)))
    raw_se = float(np.std(np.exp(-R * 0.25) * np.maximum(res['terminal_paths'] - K_STRIKE, 0), ddof=1) / np.sqrt(400000))
    print(f"call_price (CV): {res['functionals']['call_price']:.6f} +- {res['functional_se']['call_price']:.6f}")
    print(f"call_price (raw): {raw:.6f} +- {raw_se:.6f}   (reference 4.391246, tol 0.043912)")
    r1 = solve_sde(num_paths=100000, dt=0.01, T=0.25, seed=42)
    print(f"100k paths: call_price {r1['functionals']['call_price']:.6f} +- {r1['functional_se']['call_price']:.6f}")
    # hooks
    dW = np.sqrt(0.0025) * np.random.default_rng(0).standard_normal((2000, 100))
    print("dW hook dt:", solve_sde(2000, 0.01, 0.25, dW=dW)["dt"])
    o = solve_sde(2000, 0.01, 0.25, observables={"x": lambda a: a})
    print("obs hook shape:", o["path_integrals"]["x"].shape)
