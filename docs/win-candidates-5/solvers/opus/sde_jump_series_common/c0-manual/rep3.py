import math

import numpy as np

MU = 0.03
SIGMA = 0.20
LAM = 1.50
K_STRIKE = 2.2
X0 = 1.0


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Continuous part: exact lognormal stepping (GBM transition is exact at any dt)
    logX = np.full(num_paths, math.log(X0), dtype=float)
    A = np.zeros(num_paths, dtype=float)
    drift = (MU - 0.5 * SIGMA ** 2) * dt
    sqdt = math.sqrt(dt)
    path_idx = np.arange(num_paths)

    for n in range(Nt):
        Z = rng.standard_normal(num_paths)
        # Jumps in (t_n, t_{n+1}]: Poisson count, i.i.d. log-jumps J = 0.15 + 0.65*Beta(2,5)
        cnt = rng.poisson(LAM * dt, size=num_paths)
        tot = int(cnt.sum())
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=tot)
            owners = np.repeat(path_idx, cnt)
            jsum = np.bincount(owners, weights=J, minlength=num_paths)
        else:
            jsum = np.zeros(num_paths)
        logX = logX + drift + SIGMA * sqdt * Z + jsum
        A = A + jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge by conditional Monte Carlo: given the jump total A, log X(T) is Gaussian
    # with mean m + A and std s, so E[(X-K)^+ | A] is a Black-Scholes-type formula.
    m = math.log(X0) + (MU - 0.5 * SIGMA ** 2) * T
    s = SIGMA * math.sqrt(T)
    mA = m + A
    d1 = (mA + s * s - math.log(K_STRIKE)) / s
    d2 = d1 - s
    cond = np.exp(mA + 0.5 * s * s) * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(cond))
    hinge_se = float(np.std(cond, ddof=1) / math.sqrt(num_paths))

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
