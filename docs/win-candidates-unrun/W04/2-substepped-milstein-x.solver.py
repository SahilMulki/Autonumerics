"""Stochastic Gompertz  dX = X (a - b ln X) dt + sigma X dW,  X(0) = 0.5.

Plan 2: Milstein in the original coordinate X with M = 32 deterministic substeps per
supplied step.  Each graded increment dW[:, n] is split equally (dw = dW[:, n] / M, the
conditional mean of the Brownian bridge), so no randomness beyond the supplied path is used.
"""
import numpy as np

X_0 = 0.5
A = 1.0
B = 50.0
SIGMA = 1.0

M_SUB = 32          # fixed substeps per graded step (h = dt / M_SUB)
M_SUB_MAX = 1024    # only used if a non-positive state appears: refine, never clip


def _integrate(dW, dt, M, observables):
    num_paths, Nt = dW.shape
    h = dt / M
    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}
    for n in range(Nt):
        X_prev = X
        dw = dW[:, n] / M
        Xs = X
        for _ in range(M):
            # Milstein in X; correction uses the pre-substep state Xs
            Xs = (Xs + Xs * (A - B * np.log(Xs)) * h + SIGMA * Xs * dw
                  + 0.5 * SIGMA ** 2 * Xs * (dw ** 2 - h))
            if not (Xs > 0.0).all():          # also catches NaN
                return None, None
        X = Xs
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt
    return X, acc


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    M = M_SUB
    with np.errstate(all="ignore"):
        while True:
            X, acc = _integrate(dW, dt, M, observables)
            if X is not None:
                break
            if M >= M_SUB_MAX:
                raise FloatingPointError(
                    "non-positive/non-finite state even at M=%d substeps" % M)
            M *= 2                            # resolve the stiff drift further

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
    T = 1.0
    res = solve_sde(num_paths=50000, dt=0.04, T=T, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min X_T: {res['terminal_paths'].min():.4f}  dt: {res['dt']}")

    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((20000, 25))
    r2 = solve_sde(20000, 0.04, T, dW=dW)
    print("dW hook: dt =", r2["dt"], " mean =", round(r2["empirical_mean"], 6),
          " var =", round(r2["empirical_variance"], 6))
    r3 = solve_sde(2000, 0.04, T, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape,
          " mean int X ds =", round(float(r3["path_integrals"]["x"].mean()), 6))
