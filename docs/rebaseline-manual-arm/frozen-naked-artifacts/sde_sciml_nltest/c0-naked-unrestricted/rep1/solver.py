import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    # Exact solution: with Y = X^(1/3), Ito's formula gives dY = 2 dt + (1/3) dW,
    # so X(t) = (X0^(1/3) + 2 t + W(t)/3)^3 with X0 = 1.
    rng = np.random.default_rng(seed)
    T = float(T)
    if dW is None:
        Nt = max(1, int(round(T / dt)))
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
    num_paths = dW.shape[0]

    x0 = 1.0
    y0 = np.cbrt(x0)

    W = np.cumsum(dW, axis=1)  # W at t_1..t_Nt
    t = dt * np.arange(1, Nt + 1)
    Y = y0 + 2.0 * t[None, :] + W / 3.0
    X = Y ** 3

    terminal = X[:, -1].copy()

    nsave = 25
    path_values = np.empty((num_paths, nsave))
    for k in range(1, nsave + 1):
        tk = k * T / nsave
        idx = int(round(tk / dt))
        if idx >= 1 and abs(idx * dt - tk) < 1e-9 * max(1.0, T):
            path_values[:, k - 1] = X[:, idx - 1]
        else:
            # interpolate W linearly at tk (fallback when grid doesn't align)
            Wfull = np.concatenate([np.zeros((num_paths, 1)), W], axis=1)
            s = tk / dt
            i0 = int(np.floor(s))
            i0 = min(max(i0, 0), Nt - 1)
            frac = s - i0
            Wk = (1 - frac) * Wfull[:, i0] + frac * Wfull[:, i0 + 1]
            path_values[:, k - 1] = (y0 + 2.0 * tk + Wk / 3.0) ** 3

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=1000, dt=0.004, T=10, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 2500)) * np.sqrt(0.004))
    print(out["empirical_mean"], out["empirical_variance"])
