import math
import numpy as np

MU = 0.03
K_STRIKE = 1.8
X0 = 1.0

_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def _sample_theta(rng, size):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-U)^(1/5)); 1-U ~ U
    U = rng.random(size)
    return np.sqrt(np.clip(1.0 - U ** 0.2, 0.0, 1.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Per-path quarter volatilities (drawn before the path starts, independent of W)
    theta = _sample_theta(rng, (num_paths, 4))
    sig = 0.10 + 0.50 * theta            # (num_paths, 4)
    sig2 = sig * sig

    # Quarter boundaries on [0, T]
    qb = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * T

    logX = np.full(num_paths, math.log(X0), dtype=float)
    V = np.zeros(num_paths, dtype=float)

    for n in range(Nt):
        t0 = n * dt
        t1 = (n + 1) * dt if n < Nt - 1 else T
        # exact integrated variance over [t0, t1] for piecewise-constant sigma
        overlaps = np.maximum(0.0, np.minimum(t1, qb[1:]) - np.maximum(t0, qb[:-1]))
        v = sig2 @ overlaps                 # (num_paths,)
        Z = rng.standard_normal(num_paths)
        # exact lognormal transition over the step
        logX += MU * (t1 - t0) - 0.5 * v + np.sqrt(v) * Z
        V += v

    X = np.exp(logX)
    paths = np.column_stack([X, V])

    # Hinge by conditional Monte Carlo: given the volatility path, X(T) is lognormal
    # with forward X0*exp(mu T) and total variance V -> Black-Scholes formula,
    # averaged over the simulated volatility draws.
    F = X0 * math.exp(MU * T)
    sV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / K_STRIKE) + 0.5 * V) / sV
    d2 = d1 - sV
    cond_price = F * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(cond_price))
    hinge_se = float(np.std(cond_price, ddof=1) / math.sqrt(num_paths))

    # Direct pathwise estimate as a cross-check
    direct = np.maximum(X - K_STRIKE, 0.0)

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "diagnostics": {
            "hinge_direct": float(np.mean(direct)),
            "hinge_direct_se": float(np.std(direct, ddof=1) / math.sqrt(num_paths)),
        },
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var:", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    print("direct:", r["diagnostics"]["hinge_direct"])
