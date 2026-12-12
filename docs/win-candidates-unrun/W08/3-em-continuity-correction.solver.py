"""Plan 3: Euler-Maruyama with M Brownian-bridge substeps per supplied increment and
discrete monitoring of barriers shifted inward by the Broadie-Glasserman-Kou
continuity correction beta*sigma*sqrt(h).  No bridge crossing formula is used.

    dX = mu dt + sigma dW,  X(0) = X_0,  killed on leaving (barrier_lo, barrier_hi)
    graded functional: survival = P(tau > T)
"""
import numpy as np

X_0 = 0.0
MU = 0.1
SIGMA = 0.3
BARRIER_LO = -0.25
BARRIER_HI = 0.25
M_SUB = 16                                   # fixed substeps per graded step
BETA = 0.5825971579390106                    # -zeta(1/2) / sqrt(2*pi)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    M = M_SUB
    h = dt / M
    shift = BETA * SIGMA * np.sqrt(h)
    lo = BARRIER_LO + shift
    hi = BARRIER_HI - shift

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    X = np.full(num_paths, X_0, dtype=float)
    alive = (X > lo) & (X < hi)

    sqrt_h = np.sqrt(h)
    for n in range(Nt):
        X_prev = X
        # Brownian-bridge sub-increments: auxiliary noise only, sums exactly to dW[:, n]
        Z = sqrt_h * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        path = X_prev[:, None] + np.cumsum(MU * h + SIGMA * sub, axis=1)   # (num_paths, M)
        alive &= np.all((path > lo) & (path < hi), axis=1)
        X = path[:, -1]
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    p = float(np.mean(alive))
    out = {
        "terminal_paths": X,                       # UNKILLED X(T)
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"survival": p},
        "functional_se": {"survival": float(np.sqrt(p * (1.0 - p) / num_paths))},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    res = solve_sde(num_paths=500000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"survival: {res['functionals']['survival']:.6f} +/- "
          f"{res['functional_se']['survival']:.6f}  (reference 0.2053131327, "
          f"rel err {res['functionals']['survival'] / 0.2053131327 - 1:+.4%})  "
          f"[{time.time() - t0:.1f}s]")
    res2 = solve_sde(num_paths=125000, dt=0.04, T=1.0, seed=42)
    print(f"survival (125000): {res2['functionals']['survival']:.6f} +/- "
          f"{res2['functional_se']['survival']:.6f}")
    # confirm both hooks work
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    r = solve_sde(1000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r["dt"], " X_T exact check:",
          float(np.max(np.abs(r["terminal_paths"] - (MU * 1.0 + SIGMA * dWt.sum(axis=1))))))
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
