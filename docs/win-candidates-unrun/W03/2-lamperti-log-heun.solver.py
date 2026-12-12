"""Stochastic Verhulst equation  dX = (a X - b X^2) dt + sigma X dW,  X(0) = X_0.

Plan 2: Lamperti transform L = log X (additive unit-scaled noise)
    dL = (mu - b exp(L)) dt + sigma dW,   mu = a - sigma^2/2,
stepped with a stochastic Heun predictor-corrector on the drift, consuming exactly the
supplied Brownian increments (M = 1, no substeps, no fresh randomness).
Positivity is structural: X = exp(L).
"""
import numpy as np

X_0 = 0.1
A = 2.0
B = 1.0
SIGMA = 1.5


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    mu = A - 0.5 * SIGMA ** 2
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    L = np.full(num_paths, np.log(X_0), dtype=float)
    X = np.exp(L)

    for n in range(Nt):
        d = dW[:, n]
        X_prev = X
        noise = SIGMA * d
        F0 = mu - B * X_prev                      # F(L) = mu - b exp(L), exp(L) = X_prev
        Lp = L + F0 * dt + noise                  # predictor
        F1 = mu - B * np.exp(Lp)
        L = L + 0.5 * (F0 + F1) * dt + noise      # corrector
        X = np.exp(L)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    if not np.all(np.isfinite(X)):
        raise FloatingPointError("non-finite terminal state in Lamperti-Heun step")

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
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min terminal: {res['terminal_paths'].min():.3e}  dt={res['dt']}")

    # dW hook
    Nt = 25
    dWt = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((20000, Nt))
    r = solve_sde(20000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r["dt"], "mean =", round(r["empirical_mean"], 6),
          "var =", round(r["empirical_variance"], 6))

    # observables hook
    r = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", r["path_integrals"]["x"].shape)

    # self-check: strong error vs. fine-grid exact pathwise solution on shared path
    P, Nf = 20000, 1600
    dWf = np.sqrt(1.0 / Nf) * np.random.default_rng(1).standard_normal((P, Nf))
    hf = 1.0 / Nf
    W = np.cumsum(dWf, axis=1)
    W = np.concatenate([np.zeros((P, 1)), W], axis=1)
    t = np.linspace(0, 1, Nf + 1)
    Y = np.exp((A - 0.5 * SIGMA ** 2) * t + SIGMA * W)
    I = np.sum(0.5 * (Y[:, 1:] + Y[:, :-1]) * hf, axis=1)
    Xref = X_0 * Y[:, -1] / (1 + B * X_0 * I)
    for agg in (64, 32, 16):  # dt = 0.04, 0.02, 0.01
        d = dWf.reshape(P, -1, agg).sum(axis=2)
        Xn = solve_sde(P, 1.0, 1.0, dW=d)["terminal_paths"]
        err = np.sqrt(np.mean((Xn - Xref) ** 2)) / np.sqrt(np.mean(Xref ** 2))
        print(f"strong rel err at dt={agg/Nf:.4f}: {err:.3e}")
