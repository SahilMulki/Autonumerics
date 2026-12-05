"""Merton jump-diffusion, plain Euler-Maruyama on the continuous part.

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,   X(0) = X_0
    J compound Poisson (rate lam); at a jump X -> X * exp(Z), Z ~ N(mu_J, delta_J^2)

Continuous part: Euler-Maruyama driven by the supplied Brownian increments.
Jumps: drawn in continuous time from a SEPARATE stream whose array shapes depend
only on (num_paths, seed), then bucketed into the step containing each jump time and
applied multiplicatively at the end of that step.  Hence every level of a dt ladder
sees the same jumps (common random numbers).
"""
import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.15
LAM = 0.1
MU_J = -0.90
DELTA_J = 0.45
K_STRIKE = 100.0


def _draw_jumps(num_paths, T, seed):
    """Continuous-time jumps. Shapes depend only on num_paths and seed, never on Nt."""
    rng_j = np.random.default_rng([seed, 1])
    n_jumps = rng_j.poisson(LAM * T, size=num_paths)
    M = int(n_jumps.max()) if num_paths > 0 else 0
    times = rng_j.uniform(0.0, T, size=(num_paths, M))
    Z = rng_j.normal(MU_J, DELTA_J, size=(num_paths, M))
    mask = np.arange(M)[None, :] < n_jumps[:, None]
    Z = np.where(mask, Z, 0.0)          # masked entries contribute log-jump 0
    return times, Z, M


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

    kappa = np.exp(MU_J + 0.5 * DELTA_J ** 2) - 1.0
    mu = R - LAM * kappa

    # --- jumps, bucketed into steps ---
    times, Z, M = _draw_jumps(num_paths, T, seed)
    bucket = np.minimum((times / dt).astype(np.int64), Nt - 1)

    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        X_prev = X
        # Euler-Maruyama on the continuous part
        X = X_prev * (1.0 + mu * dt + SIGMA * dW[:, n])
        # jumps whose time falls in step n, applied at the end of the step
        if M > 0:
            logJ = np.where(bucket == n, Z, 0.0).sum(axis=1)
            X = X * np.exp(logJ)
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc

    payoff = np.exp(-R * T) * np.maximum(X - K_STRIKE, 0.0)
    out["functionals"] = {"call_price": float(np.mean(payoff))}
    out["functional_se"] = {
        "call_price": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))}
    return out


if __name__ == "__main__":
    for n_paths in (400000, 100000):
        res = solve_sde(num_paths=n_paths, dt=0.01, T=0.25, seed=42)
        print(f"num_paths={n_paths}")
        print(f"  Empirical mean:     {res['empirical_mean']:.6f}   (exact 101.257845)")
        print(f"  Empirical variance: {res['empirical_variance']:.6f}   (exact 147.946718)")
        print(f"  call_price:         {res['functionals']['call_price']:.6f} "
              f"+- {res['functional_se']['call_price']:.6f}   (ref 4.391246)")
        print(f"  min X: {res['terminal_paths'].min():.4f}, dt used: {res['dt']}")
    # confirm both hooks work
    dW = np.sqrt(0.0025) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 0.25, dW=dW)["dt"])
    po = solve_sde(1000, 0.01, 0.25, observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook shape:", po.shape)
    # CRN check: jumps identical across ladder levels
    d4 = np.sqrt(0.25 / 100) * np.random.default_rng(1).standard_normal((20000, 100))
    d1 = d4.reshape(20000, 25, 4).sum(axis=2)
    a = solve_sde(20000, 0.01, 0.25, dW=d1)["terminal_paths"]
    b = solve_sde(20000, 0.0025, 0.25, dW=d4)["terminal_paths"]
    print("CRN strong diff (rel rms):", float(np.sqrt(np.mean((a - b) ** 2)) / np.mean(b)))
