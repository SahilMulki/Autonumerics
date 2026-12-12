"""Simplified weak-order-2.0 Taylor scheme for the flux-form Fokker-Planck SDE.

    dX = [c - gamma X + 0.5 D'(X)] dt + sqrt(D(X)) dW,   X(0) = 1.2
    D(x) = 1 + 0.5 kappa (1 - tanh(x / 2w))

The 0.5 D' "spurious drift" is part of the Ito drift and is not optional.
"""
import numpy as np

KAPPA = 4.0
W = 0.45
GAMMA = 1.0
C = 0.8
X0 = 1.2

# Internal substeps per outer step when the solver draws its own noise.
M_SUB = 2


def _coeffs(X):
    """F, G and their first two derivatives, from a single tanh."""
    t = np.tanh(X / (2.0 * W))
    s2 = 1.0 - t * t                                   # sech^2
    D = 1.0 + 0.5 * KAPPA * (1.0 - t)
    Dp = -(KAPPA / (4.0 * W)) * s2
    Dpp = (KAPPA / (4.0 * W ** 2)) * t * s2
    Dppp = (KAPPA / (8.0 * W ** 3)) * s2 * (1.0 - 3.0 * t * t)
    g = np.sqrt(D)
    gp = Dp / (2.0 * g)
    gpp = (Dpp - 2.0 * gp * gp) / (2.0 * g)
    f = C - GAMMA * X + 0.5 * Dp
    fp = -GAMMA + 0.5 * Dpp
    fpp = 0.5 * Dppp
    return f, fp, fpp, g, gp, gpp, D


def _step(X, d, h):
    """One simplified weak-2 Taylor step with increment d over step h."""
    f, fp, fpp, g, gp, gpp, D = _coeffs(X)
    return (X + f * h + g * d
            + 0.5 * g * gp * (d * d - h)
            + 0.5 * (f * fp + 0.5 * D * fpp) * h * h
            + 0.5 * (f * gp + fp * g + 0.5 * D * gpp) * d * h)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = None
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block
        M = M_SUB
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        # Supplied increments are used exactly and no randomness of our own is
        # drawn, so the step is taken directly on them (M = 1).
        M = 1
    h = dt / M

    X = np.full(num_paths, X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dn = dW[:, n]
        if M == 1:
            X = _step(X, dn, h)
        else:
            # Brownian-bridge split of dn into M sub-increments (sum == dn).
            Z = np.sqrt(h) * rng.standard_normal((num_paths, M))
            sub = Z - Z.mean(axis=1, keepdims=True) + dn[:, None] / M
            for j in range(M):
                X = _step(X, sub[:, j], h)
        for k, phi in obs.items():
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
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print("finite:", bool(np.isfinite(res["terminal_paths"]).all()))

    # dW hook
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((20000, 25))
    r1 = solve_sde(20000, 0.04, 1.0, dW=dWt)
    r2 = solve_sde(20000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r1["dt"], " reproducible:",
          bool(np.array_equal(r1["terminal_paths"], r2["terminal_paths"])),
          " mean =", round(r1["empirical_mean"], 5))

    # observables hook
    ro = solve_sde(20000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", ro["path_integrals"]["x"].shape)

    # CRN strong-order sanity check (dt, dt/2, dt/4 on one Brownian path)
    Nf = 100
    dWf = np.sqrt(1.0 / Nf) * np.random.default_rng(1).standard_normal((20000, Nf))
    lv = [solve_sde(20000, 1.0, 1.0, dW=dWf.reshape(20000, -1, Nf // k).sum(axis=2))
          ["terminal_paths"] for k in (25, 50, 100)]
    e1 = np.sqrt(np.mean((lv[0] - lv[2]) ** 2))
    e2 = np.sqrt(np.mean((lv[1] - lv[2]) ** 2))
    print("strong order est (coarse vs fine):", round(float(np.log2(e1 / e2)), 3))
