"""Merton jump-diffusion call: simplified order-2.0 weak Ito-Taylor step + antithetic pairs.

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,   X(0) = X_0

Continuous part is stepped at the given dt with the Milstein step plus the dW*dt and dt^2
terms (double integral dZ replaced by dW*dt/2).  Jumps are drawn in continuous time from a
separate stream whose shapes depend only on (num_paths, seed), then bucketed into steps, so
that every level of a dt ladder sees the same jumps (CRN).
"""
import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.15
LAM = 0.1
MU_J = -0.90
DELTA_J = 0.45
K_STRIKE = 100.0

KAPPA = float(np.exp(MU_J + 0.5 * DELTA_J ** 2) - 1.0)
MU = R - LAM * KAPPA


def _jump_log_increments(num_paths, T, dt, Nt, seed):
    """Per-step log jump accumulator, shape (num_paths, Nt).

    Draws depend only on (num_paths, seed, T): never on Nt or on whether dW was supplied.
    """
    rng_j = np.random.default_rng([seed, 1])
    n_jumps = rng_j.poisson(LAM * T, size=num_paths)
    M = int(n_jumps.max()) if num_paths > 0 else 0
    logJ = np.zeros((num_paths, Nt))
    if M == 0:
        return logJ
    times = rng_j.uniform(0.0, T, size=(num_paths, M))
    Z = rng_j.normal(MU_J, DELTA_J, size=(num_paths, M))
    mask = np.arange(M)[None, :] < n_jumps[:, None]
    k = np.minimum((times / dt).astype(np.int64), Nt - 1)
    rows = np.broadcast_to(np.arange(num_paths)[:, None], (num_paths, M))
    flat = (rows * Nt + k)[mask]
    logJ = np.bincount(flat, weights=Z[mask], minlength=num_paths * Nt).reshape(num_paths, Nt)
    return logJ


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    antithetic = dW is None
    half = num_paths // 2 + num_paths % 2
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        G = rng.standard_normal((half, Nt))
        dW = np.sqrt(dt) * np.concatenate([G, -G])[:num_paths]
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    jump_factor = np.exp(_jump_log_increments(num_paths, T, dt, Nt, seed))

    c0 = 1.0 + MU * dt + 0.5 * MU ** 2 * dt ** 2 - 0.5 * SIGMA ** 2 * dt
    c1 = SIGMA + MU * SIGMA * dt
    c2 = 0.5 * SIGMA ** 2

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        w = dW[:, n]
        X = X_prev * (c0 + c1 * w + c2 * w * w)
        X = X * jump_factor[:, n]
        for name, phi in obs.items():
            acc[name] += 0.5 * (phi(X_prev) + phi(X)) * dt

    payoff = np.exp(-R * T) * np.maximum(X - K_STRIKE, 0.0)
    price = float(np.mean(payoff))
    if antithetic and num_paths >= 2:
        npair = num_paths - half            # rows i and i+half both exist
        S = payoff[:npair] + payoff[half:half + npair]
        var_sum = npair * np.var(S, ddof=1) if npair > 1 else 0.0
        if npair < half:                    # one unpaired row when num_paths is odd
            var_sum += np.var(payoff, ddof=1)
        se = float(np.sqrt(var_sum) / num_paths)
    else:
        se = float(np.std(payoff, ddof=1) / np.sqrt(num_paths))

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
    REF = 4.3912456892
    for npaths in (400000, 100000):
        res = solve_sde(num_paths=npaths, dt=0.01, T=0.25, seed=42)
        cp = res["functionals"]["call_price"]
        se = res["functional_se"]["call_price"]
        print(f"num_paths={npaths}")
        print(f"  Empirical mean:     {res['empirical_mean']:.6f}   (exact 101.257845)")
        print(f"  Empirical variance: {res['empirical_variance']:.6f}   (exact 147.946718)")
        print(f"  call_price: {cp:.6f} +- {se:.6f}   ref {REF}  rel err {(cp - REF) / REF:+.4%}")
    # iid s.e. for comparison with the antithetic s.e.
    res = solve_sde(400000, 0.01, 0.25, seed=42)
    pay = np.exp(-R * 0.25) * np.maximum(res["terminal_paths"] - K_STRIKE, 0.0)
    print(f"  iid s.e. on same paths: {np.std(pay, ddof=1) / np.sqrt(len(pay)):.6f}")
    # confirm both hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.01, 0.25, dW=dW)["dt"])
    r = solve_sde(1000, 0.01, 0.25, observables={"x": lambda a: a})
    print("obs hook shape:", r["path_integrals"]["x"].shape)
    # CRN check: jumps identical across Nt
    a = _jump_log_increments(1000, 0.25, 0.01, 25, 42).reshape(1000, 5, 5).sum(axis=2).sum(axis=1)
    b = _jump_log_increments(1000, 0.25, 0.005, 50, 42).sum(axis=1)
    print("jump CRN max diff:", float(np.abs(a - b).max()))
