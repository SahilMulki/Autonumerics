import numpy as np


def _coeffs():
    s2 = np.sqrt(2.0)
    A = np.array([[-273.0 / 512.0, 0.0],
                  [-1.0 / 160.0, 785.0 / 512.0 - s2 / 8.0]])
    B1 = np.array([[0.25, 0.0],
                   [(1.0 - 2.0 * s2) / 4.0, 0.0]])
    B2 = np.array([[1.0 / 16.0, 0.0],
                   [0.1, 1.0 / 16.0]])
    return A, [B1, B2]


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    A, Bs = _coeffs()
    AA = A @ A
    # mixed terms: L^0 b^j + L^j a = (B_j A + A B_j) x
    ABs = [A @ B + B @ A for B in Bs]
    # L^{j1} b^{j2} = B_{j2} B_{j1} x
    C = [[Bs[j2] @ Bs[j1] for j2 in range(2)] for j1 in range(2)]

    # Deterministic part as a single matrix
    Mdet = np.eye(2) + dt * A + 0.5 * dt * dt * AA
    MdetT = Mdet.T
    BsT = [B.T for B in Bs]
    ABsT = [M.T for M in ABs]
    CT = [[C[j1][j2].T for j2 in range(2)] for j1 in range(2)]

    X = np.ones((n, 2))
    sq = np.sqrt(dt)

    for _ in range(Nt):
        dW = rng.standard_normal((n, 2)) * sq
        V12 = np.where(rng.random(n) < 0.5, dt, -dt)
        w1 = dW[:, 0:1]
        w2 = dW[:, 1:2]
        v12 = V12[:, None]

        Y = X @ MdetT
        Y += (X @ BsT[0]) * w1
        Y += (X @ BsT[1]) * w2
        Y += 0.5 * dt * ((X @ ABsT[0]) * w1 + (X @ ABsT[1]) * w2)
        # double-integral terms (simplified weak order 2.0 scheme)
        Y += 0.5 * (X @ CT[0][0]) * (w1 * w1 - dt)
        Y += 0.5 * (X @ CT[1][1]) * (w2 * w2 - dt)
        Y += 0.5 * (X @ CT[0][1]) * (w1 * w2 + v12)
        Y += 0.5 * (X @ CT[1][0]) * (w1 * w2 - v12)
        X = Y

    x1 = X[:, 0]
    x2 = X[:, 1]
    functionals = {
        "second_moment_x1": float(np.mean(x1 * x1)),
        "cross_moment_x1x2": float(np.mean(x1 * x2)),
        "second_moment_x2": float(np.mean(x2 * x2)),
    }
    return {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in X.mean(axis=0)],
        "empirical_variance": [float(v) for v in X.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    r = solve_sde(100000, 0.0025, 3, 42)
    print(r["functionals"])
