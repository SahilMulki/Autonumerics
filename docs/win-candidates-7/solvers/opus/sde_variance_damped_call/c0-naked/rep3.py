import math
import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def _quarter_overlap(a, b):
    """Length of overlap of [a, b] with each quarter [k/4, (k+1)/4); last quarter extends to infinity."""
    edges = [0.0, 0.25, 0.5, 0.75, float("inf")]
    out = np.zeros(4)
    for k in range(4):
        lo = max(a, edges[k])
        hi = min(b, edges[k + 1])
        out[k] = max(0.0, hi - lo)
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    K = 1.45
    a0 = 0.05
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    rng = np.random.default_rng(seed)

    # Draw the four quarterly volatilities per path by inversion of F
    u = rng.random((num_paths, 4))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    sig = 0.10 + 0.50 * theta  # (num_paths, 4)
    sig2 = sig * sig

    # Time-stepping: exact log-normal step per dt (sigma constant within each step)
    logX = np.zeros(num_paths)
    V = np.zeros(num_paths)
    sqdt = math.sqrt(dt)
    for n in range(Nt):
        t0 = n * dt
        # quarter of the step's start, using integer arithmetic where possible
        q = int(math.floor(t0 * 4.0 + 1e-12))
        q = min(max(q, 0), 3)
        s = sig[:, q]
        s2 = sig2[:, q]
        z = rng.standard_normal(num_paths)
        logX += (mu - 0.5 * s2) * dt + s * sqdt * z
        V += s2 * dt

    X = np.exp(logX)
    terminal = np.column_stack([X, V])

    # Hinge via conditional Monte Carlo on the simulated volatility draws:
    # given the thetas, X(T) is lognormal with total log-variance Vt (exact),
    # and A is a deterministic function of the thetas.
    wA = _quarter_overlap(0.0, min(T, 0.5))
    wV = _quarter_overlap(0.0, T)
    A = sig2 @ wA
    Vt = sig2 @ wV
    sv = np.sqrt(Vt)
    fwd = math.exp(mu * T)
    d1 = (mu * T - math.log(K) + 0.5 * Vt) / sv
    d2 = d1 - sv
    call = fwd * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(np.exp(-A / a0) * call))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
