"""Projected Euler-Maruyama for Brownian motion on S^2 (Stratonovich).

Stratonovich SDE  dX = sigma (I - X X^T) o dW,  X(0) = (0, 0, 1),  W in R^3.
Ito-converted form (exact in R^3):
    dX = -sigma^2 (2 - |X|^2) X dt + sigma (I - X X^T) dW
Each step is an Euler-Maruyama step on the Ito form followed by the radial
projection X <- X / |X|.
"""
import numpy as np

SIGMA = 0.7
X0 = (0.0, 0.0, 1.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    d = 3
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, d))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    sigma2 = SIGMA ** 2
    X = np.empty((num_paths, d), dtype=float)
    X[:] = np.asarray(X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dWn = dW[:, n, :]
        r2 = np.sum(X_prev * X_prev, axis=1, keepdims=True)
        xdw = np.sum(X_prev * dWn, axis=1, keepdims=True)
        # Ito-form EM step: drift -sigma^2 (2 - |X|^2) X, diffusion sigma (dW - X (X . dW))
        Xt = X_prev - sigma2 * (2.0 - r2) * X_prev * dt + SIGMA * (dWn - X_prev * xdw)
        # radial projection back onto the sphere
        X = Xt / np.sqrt(np.sum(Xt * Xt, axis=1, keepdims=True))
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)
    exact_m = [0.0, 0.0, 0.6126263941844161]
    exact_v = [0.2566915049377587, 0.2566915049377587, 0.11130589127308299]
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("Exact mean:        ", exact_m)
    print("Exact variance:    ", exact_v)
    print("var rel err:       ", [(a - b) / b for a, b in
                                  zip(res["empirical_variance"], exact_v)])
    print("mean X3 rel err:   ", (res["empirical_mean"][2] - exact_m[2]) / exact_m[2])
    print("max ||X|-1|:       ", float(np.max(np.abs(np.linalg.norm(res["terminal_paths"], axis=1) - 1))))
    # confirm both hooks work
    Nt = 50
    dW = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt, 3))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    r = solve_sde(1000, 0.04, 1.0,
                  observables={"x3": lambda a: a[:, 2]})
    print("obs hook shape:", r["path_integrals"]["x3"].shape)
