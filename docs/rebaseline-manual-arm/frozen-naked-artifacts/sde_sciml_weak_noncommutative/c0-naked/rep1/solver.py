import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    h = T / Nt

    s2 = np.sqrt(2.0)
    A = np.array([[-273.0 / 512.0, 0.0],
                  [-1.0 / 160.0, 785.0 / 512.0 - s2 / 8.0]])
    B1 = np.array([[0.25, 0.0],
                   [(1.0 - 2.0 * s2) / 4.0, 0.0]])
    B2 = np.array([[1.0 / 16.0, 0.0],
                   [0.1, 1.0 / 16.0]])
    Bs = [B1, B2]
    I2 = np.eye(2)

    # Simplified weak order-2 Ito-Taylor scheme for linear SDE with
    # non-commutative noise (Kloeden-Platen 14.2.7 style).
    C0 = I2 + A * h + 0.5 * (A @ A) * h * h
    D = [B + 0.5 * (A @ B + B @ A) * h for B in Bs]
    E = [[Bs[k] @ Bs[j] for k in range(2)] for j in range(2)]  # E[j][k] = B_k B_j

    C0T = C0.T
    DT = [d.T for d in D]
    ET = [[E[j][k].T for k in range(2)] for j in range(2)]

    X = np.ones((num_paths, 2))
    sqh = np.sqrt(h)

    for _ in range(Nt):
        dW = rng.standard_normal((num_paths, 2)) * sqh
        sgn = rng.integers(0, 2, size=num_paths) * 2.0 - 1.0
        V12 = sgn * h
        dW1 = dW[:, 0]
        dW2 = dW[:, 1]

        Xn = X @ C0T
        Xn += dW1[:, None] * (X @ DT[0])
        Xn += dW2[:, None] * (X @ DT[1])

        I11 = 0.5 * (dW1 * dW1 - h)
        I22 = 0.5 * (dW2 * dW2 - h)
        I12 = 0.5 * (dW1 * dW2 + V12)
        I21 = 0.5 * (dW1 * dW2 - V12)

        Xn += I11[:, None] * (X @ ET[0][0])
        Xn += I12[:, None] * (X @ ET[0][1])
        Xn += I21[:, None] * (X @ ET[1][0])
        Xn += I22[:, None] * (X @ ET[1][1])
        X = Xn

    x1 = X[:, 0]
    x2 = X[:, 1]

    return {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in X.mean(axis=0)],
        "empirical_variance": [float(v) for v in X.var(axis=0, ddof=1)],
        "functionals": {
            "second_moment_x1": float(np.mean(x1 * x1)),
            "cross_moment_x1x2": float(np.mean(x1 * x2)),
            "second_moment_x2": float(np.mean(x2 * x2)),
        },
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.0025, T=3, seed=42)
    print(r["functionals"])
