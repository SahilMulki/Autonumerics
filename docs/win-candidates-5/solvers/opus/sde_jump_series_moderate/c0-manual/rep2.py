import math
import numpy as np

MU = 0.03
SIGMA = 0.20
LAM = 0.30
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

    logX = np.full(num_paths, math.log(X0), dtype=float)
    A = np.zeros(num_paths, dtype=float)
    drift = (MU - 0.5 * SIGMA ** 2) * dt
    sq = math.sqrt(dt)

    for n in range(Nt):
        # exact GBM step for the continuous part
        Z = rng.standard_normal(num_paths)
        logX += drift + SIGMA * sq * Z
        # exact compound Poisson jumps over the step
        cnt = rng.poisson(LAM * dt, num_paths)
        tot = int(cnt.sum())
        if tot > 0:
            B = rng.beta(2.0, 5.0, tot)
            J = 0.15 + 0.65 * B
            idx = np.repeat(np.arange(num_paths), cnt)
            jsum = np.bincount(idx, weights=J, minlength=num_paths)
            logX += jsum
            A += jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Conditional (Rao-Blackwellised) hinge estimate: given A, X(T) = e^A * GBM(T),
    # so E[(X-K)^+ | A] is a Black-Scholes-type formula.
    sT = SIGMA * math.sqrt(T)
    S0 = X0 * np.exp(A)
    d1 = (np.log(S0 / K_STRIKE) + (MU + 0.5 * SIGMA ** 2) * T) / sT
    d2 = d1 - sT
    cond = S0 * math.exp(MU * T) * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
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
