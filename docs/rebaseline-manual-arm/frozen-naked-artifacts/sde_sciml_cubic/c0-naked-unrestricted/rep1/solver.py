import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    # dX = -0.25 X (1 - X^2) dt + 0.5 (1 - X^2) dW, X(0) = 0.5
    # Lamperti transform Y = artanh(X)/0.5 gives dY = dW exactly
    # (Ito correction 0.5*X cancels drift -0.5*X), so
    # X(t) = tanh(artanh(X0) + 0.5 W(t)).
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    if dW is None:
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    dW = np.asarray(dW, dtype=float)
    num_paths, Nt = dW.shape
    dt = T / Nt

    X0 = 0.5
    beta = 0.5
    W = np.cumsum(dW, axis=1)
    X = np.tanh(np.arctanh(X0) + beta * W)

    terminal = X[:, -1].copy()

    n_save = 25
    idx = np.array([int(round((k + 1) * Nt / n_save)) - 1 for k in range(n_save)])
    idx = np.clip(idx, 0, Nt - 1)
    path_values = X[:, idx]

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, 625)) * np.sqrt(0.0016)
    out = solve_sde(1000, 0.0016, 1, 42, dW)
    print(out["empirical_mean"], out["empirical_variance"])
