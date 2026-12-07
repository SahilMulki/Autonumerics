"""Arrhenius stiff SDE:  dX = -L (exp(X) - K) dt + sigma dW,  X(0) = X_0.

Scheme: every supplied outer increment dW[:, n] is refined into M Brownian-bridge
sub-increments (which sum exactly to dW[:, n]); each substep h = dt/M is advanced by
Strang splitting -- exact flow of the drift ODE for h/2, additive noise kick, exact
flow for h/2.  Adjacent half-flows are fused into one full flow.

Exact drift flow: with y = exp(-x), dy/dt = L (1 - K y) is linear, so
    Phi_t(x) = -log( (1 - e)/K + exp(-x) * e ),   e = exp(-L K t).
Both terms inside the log are positive, which is evaluated with logaddexp so the flow is
unconditionally stable and cannot overflow.
"""
import math

import numpy as np

X_0 = 0.0
L = 50.0
K = 2.0
SIGMA = 1.0
H_MAX = 1.0e-4          # tightened from 1e-3: lam*h = 0.01 instead of 0.1


def _flow(x, t):
    """Exact flow of dx/dt = -L (e^x - K) over time t."""
    lk_t = L * K * t
    c1 = math.log(-math.expm1(-lk_t)) - math.log(K)      # log((1 - e)/K)
    return -np.logaddexp(c1, -x - lk_t)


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

    M = max(1, math.ceil(dt / H_MAX - 1e-9))
    h = dt / M
    sqh = math.sqrt(h)
    obs = observables or {}

    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in obs}
    phi_prev = {k: phi(X) for k, phi in obs.items()}

    # Y = state after the leading half-flow of the current substep (fused form)
    Y = _flow(X, 0.5 * h)
    for n in range(Nt):
        # Brownian bridge refinement of dW[:, n] into M sub-increments summing to it
        Z = sqh * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        sub *= SIGMA
        for k in range(M):
            Y = Y + sub[:, k]                      # noise kick
            if obs:
                X = _flow(Y, 0.5 * h)              # state on the substep grid
                for name, phi in obs.items():
                    cur = phi(X)
                    acc[name] += 0.5 * (phi_prev[name] + cur) * h
                    phi_prev[name] = cur
                Y = _flow(X, 0.5 * h)
            else:
                last = (n == Nt - 1 and k == M - 1)
                Y = _flow(Y, 0.5 * h if last else h)   # fused half-flows
    if not obs:
        X = Y        # the final (unfused) half-flow already produced the terminal state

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
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (ref 0.690645)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (ref 0.005013)")
    # hook checks
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((2000, 25))
    r = solve_sde(2000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r["dt"], "mean =", r["empirical_mean"])
    r = solve_sde(2000, 0.04, 1.0,
                  observables={"x": lambda a: a},
                  dW=dWt)
    print("obs hook:", r["path_integrals"]["x"].shape, "mean =", r["empirical_mean"])
