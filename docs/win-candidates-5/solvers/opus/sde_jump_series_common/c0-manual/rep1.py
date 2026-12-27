import numpy as np

MU = 0.03
SIGMA = 0.20
LAM = 1.50
X0 = 1.0
K_STRIKE = 2.2
J_LO = 0.15
J_SCALE = 0.65
BETA_A = 2.0
BETA_B = 5.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Exact log-space stepping: between jumps X is GBM, which is lognormal
    # in closed form, and each jump adds J to log X. So every step is drawn
    # from its exact transition law and the step size adds no
    # discretization error.
    logX = np.full(num_paths, np.log(X0), dtype=float)
    A = np.zeros(num_paths, dtype=float)
    drift = (MU - 0.5 * SIGMA ** 2) * dt
    sq = np.sqrt(dt)
    path_idx = np.arange(num_paths)

    for _ in range(Nt):
        Z = rng.standard_normal(num_paths)
        n = rng.poisson(LAM * dt, num_paths)
        Ktot = int(n.sum())
        if Ktot > 0:
            J = J_LO + J_SCALE * rng.beta(BETA_A, BETA_B, Ktot)
            idx = np.repeat(path_idx, n)
            jsum = np.bincount(idx, weights=J, minlength=num_paths)
        else:
            jsum = np.zeros(num_paths)
        logX = logX + drift + SIGMA * sq * Z + jsum
        A = A + jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    payoff = np.maximum(X - K_STRIKE, 0.0)
    hinge = float(np.mean(payoff))
    hinge_se = float(np.std(payoff, ddof=1) / np.sqrt(num_paths))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
