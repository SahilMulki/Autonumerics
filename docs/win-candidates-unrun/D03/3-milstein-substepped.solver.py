"""Plan 3: scalar Milstein with M fixed Brownian-bridge substeps per graded step.

SDE (Ito), law of the flux-form Fokker-Planck equation
    dp/dt = d/dx[(gamma x - c) p + (1/2) D(x) p_x]:

    dX = [c - gamma X + (1/2) D'(X)] dt + sqrt(D(X)) dW,   X(0) = 1.2
    D(x)  = 1 + 0.5 kappa (1 - tanh(x/(2w)))
    D'(x) = -(kappa/(4w)) (1 - tanh(x/(2w))^2)

Milstein step with sub-increment d over substep h (all coefficients at X_k):
    X += f h + g d + 0.25 D'(X_k) (d^2 - h)          [0.5 g g' = 0.25 D']
"""
import numpy as np

KAPPA = 4.0
W = 0.45
GAMMA = 1.0
C = 0.8
X0 = 1.2

M_SUB = 16  # fixed substeps per graded (outer) step; never capped by h


def _coeffs(x):
    t = np.tanh(x / (2.0 * W))
    one_m_t2 = 1.0 - t * t
    D = 1.0 + 0.5 * KAPPA * (1.0 - t)
    Dp = -(KAPPA / (4.0 * W)) * one_m_t2
    f = C - GAMMA * x + 0.5 * Dp
    g = np.sqrt(D)
    return f, g, Dp


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    num_paths = dW.shape[0]

    M = M_SUB
    h = dt / M

    X = np.full(num_paths, X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dWn = dW[:, n]
        # Brownian-bridge split of dW_n into M sub-increments that sum exactly to it.
        # Auxiliary normals come from a separate seeded stream, not from dW.
        Z = np.sqrt(h) * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dWn[:, None] / M
        sub = np.ascontiguousarray(sub.T)  # (M, num_paths)
        x = X
        for j in range(M):
            d = sub[j]
            f, g, Dp = _coeffs(x)
            x = x + f * h + g * d + 0.25 * Dp * (d * d - h)
        X = x
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (Kolmogorov ref 0.653095)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (Kolmogorov ref 0.971583)")
    print(f"all finite: {bool(np.all(np.isfinite(res['terminal_paths'])))}  dt={res['dt']}")

    # dW hook: explicit increments at dt=0.04, Nt=25
    dWx = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((20000, 25))
    r = solve_sde(20000, 0.04, 1.0, dW=dWx)
    print("dW hook: dt =", r["dt"], " mean =", round(r["empirical_mean"], 4))

    # observables hook (Dynkin)
    ro = solve_sde(20000, 0.04, 1.0, observables={"X": lambda a: a})
    print("obs hook:", ro["path_integrals"]["X"].shape)
