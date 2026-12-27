import math
import numpy as np

MU = 0.03
SIGMA = 0.20
LAM = 0.30
X0 = 1.0
K = 2.2


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    T = float(T)
    rng = np.random.default_rng(seed)

    # Continuous part: GBM sampled exactly per step in log space
    logX = np.full(num_paths, math.log(X0))
    A = np.zeros(num_paths)
    drift = (MU - 0.5 * SIGMA**2) * dt
    sq = SIGMA * math.sqrt(dt)

    for n in range(Nt):
        Z = rng.standard_normal(num_paths)
        logX += drift + sq * Z
        # jumps in this step: Poisson(lambda dt) count, Beta-distributed log-sizes
        cnt = rng.poisson(LAM * dt, num_paths)
        tot = int(cnt.sum())
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, tot)
            idx = np.repeat(np.arange(num_paths), cnt)
            jsum = np.bincount(idx, weights=J, minlength=num_paths)
            logX += jsum
            A += jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge: conditional Monte Carlo over the Brownian part (Rao-Blackwellised):
    # given A, X(T) = X0 e^A * lognormal, so E[(X-K)^+ | A] is Black-Scholes form.
    sT = SIGMA * math.sqrt(T)
    lnS = math.log(X0) + A
    d2 = (lnS + (MU - 0.5 * SIGMA**2) * T - math.log(K)) / sT
    d1 = d2 + sT
    cond = np.exp(lnS + MU * T) * _norm_cdf(d1) - K * _norm_cdf(d2)
    cond = np.maximum(cond, 0.0)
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
