import math
import numpy as np


_MU = 0.03
_K = 1.8
_X0 = 1.0
_QUARTER_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def _sample_theta(rng, size):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-u)^(1/5)); 1-u ~ U(0,1)
    u = rng.random(size)
    u = np.clip(u, 1e-300, 1.0)
    return np.sqrt(np.clip(1.0 - u ** 0.2, 0.0, 1.0))


def _quarter_overlaps(a, b):
    """Length of overlap of [a, b] with each of the four quarters."""
    lo = np.maximum(_QUARTER_EDGES[:-1], a)
    hi = np.minimum(_QUARTER_EDGES[1:], b)
    return np.maximum(hi - lo, 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    T = float(T)
    rng = np.random.default_rng(seed)

    # Per-path volatilities, drawn once before the path starts.
    theta = _sample_theta(rng, (num_paths, 4))
    sig = 0.10 + 0.50 * theta                  # (num_paths, 4)
    sig2 = sig * sig

    # Exact step: given sigma(t), log X has Gaussian increments with
    # mean mu*h - v/2 and variance v = int sigma^2 over the step (exact on any grid).
    logX = np.full(num_paths, math.log(_X0), dtype=float)
    V = np.zeros(num_paths, dtype=float)
    for n in range(Nt):
        a = n * dt
        b = (n + 1) * dt
        w = _quarter_overlaps(a, b)            # (4,)
        v = sig2 @ w                           # integrated variance over the step
        Z = rng.standard_normal(num_paths)
        logX += _MU * dt - 0.5 * v + np.sqrt(v) * Z
        V += v
    X = np.exp(logX)

    paths = np.column_stack([X, V])

    # Hinge by conditional Monte Carlo: given the volatility path, X(T) is
    # lognormal with forward X0*exp(mu T) and total variance V(T).
    F = _X0 * math.exp(_MU * T)
    sV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (math.log(F / _K) + 0.5 * V) / sV
    d2 = d1 - sV
    cond = F * _norm_cdf(d1) - _K * _norm_cdf(d2)
    hinge = float(np.mean(cond))
    hinge_se = float(np.std(cond, ddof=1) / math.sqrt(num_paths))

    raw = np.maximum(X - _K, 0.0)

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "raw_hinge_check": float(np.mean(raw)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"], r["raw_hinge_check"])
