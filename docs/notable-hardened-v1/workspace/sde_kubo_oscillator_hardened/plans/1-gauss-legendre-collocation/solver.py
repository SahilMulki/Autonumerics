"""Kubo oscillator (Stratonovich), two-stage Gauss-Legendre collocation step.

    dX = -a Y dt - sigma Y o dW,   dY = a X dt + sigma X o dW,   (X, Y)(0) = (1, 0)

Both vector fields are multiples of A Z (A = [[0,-1],[1,0]], A^2 = -I), so they commute and the
Stratonovich step is the flow of dZ/ds = theta A Z over s in [0,1] with theta = a dt + sigma dW_n.
The 2-stage Gauss-Legendre method on that linear ODE is the diagonal (2,2) Pade approximant of
exp(theta A), which is an exact rotation by 2*atan(q/p), p = 1 - theta^2/12, q = theta/2.
It is NOT cos/sin of theta: the rotation angle carries an O(theta^5) error per step.
"""
import numpy as np

A_PARAM = 1.0
SIGMA = 1.0
X_0 = 1.0
Y_0 = 0.0

_S3 = np.sqrt(3.0)


def _gl2_step(Z, theta):
    """One Gauss-Legendre-2 step for dZ/ds = theta*A*Z, Z of shape (M, 2), theta of shape (M,).

    Solves the stage system of the Butcher tableau in closed form; because A^2 = -I the
    result collapses to the Pade(2,2) rotation (see module docstring).
    """
    p = 1.0 - theta * theta / 12.0
    q = 0.5 * theta
    den = p * p + q * q
    c = (p * p - q * q) / den
    s = 2.0 * p * q / den
    x = Z[:, 0]
    y = Z[:, 1]
    out = np.empty_like(Z)
    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y
    return out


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

    Z = np.empty((num_paths, 2), dtype=float)
    Z[:, 0] = X_0
    Z[:, 1] = Y_0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z_prev = Z
        theta = A_PARAM * dt + SIGMA * dW[:, n]
        Z = _gl2_step(Z_prev, theta)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(Z_prev) + phi(Z)) * dt

    out = {
        "terminal_paths": Z,
        "empirical_mean": [float(m) for m in np.mean(Z, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Z, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:     ", res["empirical_mean"])
    print("Empirical variance: ", res["empirical_variance"])
    amp = np.abs(np.sqrt(np.sum(res["terminal_paths"] ** 2, axis=1)) - 1.0)
    print("max | |Z|-1 |:      ", float(amp.max()))
    print("exact mean/var:      [0.32771, 0.510378] / [0.364447, 0.267674]")

    # dW hook (graded contract call: 2000 paths, 25 steps)
    dt0 = 0.04
    dWg = np.sqrt(dt0) * np.random.default_rng(42).standard_normal((2000, 25))
    r = solve_sde(2000, dt0, 1.0, dW=dWg)
    print("dW hook: dt =", r["dt"], "shape", r["terminal_paths"].shape)

    # strong error against exact rotation on the same increments, at dt, dt/2, dt/4 (CRN)
    Nf = 100
    dWf = np.sqrt(1.0 / Nf) * np.random.default_rng(1).standard_normal((2000, Nf))
    for agg in (4, 2, 1):
        d = dWf.reshape(2000, -1, agg).sum(axis=2)
        zz = solve_sde(2000, 1.0, 1.0, dW=d)["terminal_paths"]
        th = 1.0 + dWf.sum(axis=1)
        ex = np.stack([np.cos(th), np.sin(th)], axis=1)
        err = np.sqrt(np.mean((zz - ex) ** 2, axis=0)) / np.sqrt(np.mean(ex ** 2, axis=0))
        print(f"  Nt={d.shape[1]:3d} strong rel err (X, Y) = {err}")

    # observables hook
    o = solve_sde(1000, 0.04, 1.0, observables={"x": lambda Z: Z[:, 0]})
    print("obs hook:", o["path_integrals"]["x"].shape)
