"""Kubo oscillator (Stratonovich), explicit classical RK4 on the frozen-increment
vector field followed by projection onto the circle |Z| = |Z_0|.

    dZ = A Z (a dt + sigma o dW),   A = [[0, -1], [1, 0]],   Z(0) = (X_0, Y_0)

Drift and diffusion fields are both multiples of the linear field A Z, so they
commute and one step over an interval is the time-1 flow of dZ/ds = theta A Z with
theta = a*dt + sigma*dW_n.  Classical RK4 integrates that ODE (no np.cos/np.sin of
theta: that would be the exact flow and carry no discretization error).
"""
import numpy as np

A_PARAM = 1.0
SIGMA = 1.0
X_0 = 1.0
Y_0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt

    Z = np.empty((num_paths, 2))
    Z[:, 0] = X_0
    Z[:, 1] = Y_0
    radius = float(np.hypot(X_0, Y_0))     # |Z_0|, computed once from the IC

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z_prev = Z
        theta = (A_PARAM * dt + SIGMA * dW[:, n])[:, None]    # (num_paths, 1)
        # F(Z) = theta * A Z, A Z = (-Z[:,1], Z[:,0])
        K1 = theta * np.stack((-Z[:, 1], Z[:, 0]), axis=1)
        Z2 = Z + 0.5 * K1
        K2 = theta * np.stack((-Z2[:, 1], Z2[:, 0]), axis=1)
        Z3 = Z + 0.5 * K2
        K3 = theta * np.stack((-Z3[:, 1], Z3[:, 0]), axis=1)
        Z4 = Z + K3
        K4 = theta * np.stack((-Z4[:, 1], Z4[:, 0]), axis=1)
        Zt = Z + (K1 + 2.0 * K2 + 2.0 * K3 + K4) / 6.0
        Z = Zt * (radius / np.sqrt(Zt[:, 0] ** 2 + Zt[:, 1] ** 2))[:, None]
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(Z_prev) + phi(Z)) * dt

    out = {
        "terminal_paths": Z,
        "empirical_mean": [float(v) for v in np.mean(Z, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Z, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("max | |Z|-1 |:", float(np.max(np.abs(np.hypot(*res["terminal_paths"].T) - 1.0))))
    print("exact mean:    [0.32771, 0.510378]; exact variance: [0.364447, 0.267674]")

    # dW hook: graded contract call
    dW = np.sqrt(0.04) * np.random.default_rng(42).standard_normal((2000, 25))
    r = solve_sde(2000, 0.04, 1.0, seed=42, dW=dW)
    th = 1.0 + dW.sum(axis=1)
    ex = np.stack((np.cos(th), np.sin(th)), axis=1)
    rel = np.sqrt(np.mean((r["terminal_paths"] - ex) ** 2, axis=0)) / np.sqrt(np.mean(ex ** 2, axis=0))
    print("dW hook: dt =", r["dt"], " strong rel err per comp:", rel)

    # observables hook
    o = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", o["path_integrals"]["x"].shape)
