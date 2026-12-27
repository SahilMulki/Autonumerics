import math
import numpy as np

_MU = 0.03
_LAMBDA = 0.80
_K = 2.1
_A0 = 0.05
_X0 = 1.0

_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def _overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    T = float(T)
    rng = np.random.default_rng(seed)
    n = int(num_paths)

    # --- volatility draws: theta = F^{-1}(u) = sqrt(1 - (1-u)^{1/5}) ---
    u = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    sig = 0.10 + 0.50 * theta                      # (n, 4)
    sig2 = sig * sig

    # quarter boundaries on [0, 1]
    qb = [0.0, 0.25, 0.5, 0.75, 1.0]

    # --- exact stepping of the diffusive log-part on the dt grid ---
    logX = np.full(n, math.log(_X0))
    V = np.zeros(n)
    for k in range(Nt):
        t0 = k * dt
        t1 = (k + 1) * dt
        var_n = np.zeros(n)
        for q in range(4):
            ov = _overlap(t0, t1, qb[q], qb[q + 1] if q < 3 else max(1.0, t1))
            if ov > 0.0:
                var_n += sig2[:, q] * ov
        Z = rng.standard_normal(n)
        logX += _MU * dt - 0.5 * var_n + np.sqrt(var_n) * Z
        V += var_n

    # --- jumps: Poisson count per path, J = 0.15 + 0.65 * Beta(2,5) ---
    N = rng.poisson(_LAMBDA * T, size=n)
    M = int(N.sum())
    if M > 0:
        B = rng.beta(2.0, 5.0, size=M)
        idx = np.repeat(np.arange(n), N)
        Bsum = np.bincount(idx, weights=B, minlength=n)
    else:
        Bsum = np.zeros(n)
    S = 0.15 * N + 0.65 * Bsum

    X = np.exp(logX + S)
    paths = np.column_stack([X, V])

    # --- hinge via conditional MC: given vols and jumps, X(T) is lognormal ---
    A = np.zeros(n)
    half = min(0.5, T)
    for q in range(4):
        ov = _overlap(0.0, half, qb[q], qb[q + 1])
        if ov > 0.0:
            A += sig2[:, q] * ov
    F = _X0 * np.exp(_MU * T + S)
    sv = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / _K) + 0.5 * V) / sv
    d2 = d1 - sv
    call = F * _norm_cdf(d1) - _K * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    integrand = np.exp(-A / _A0) * call
    hinge = float(np.mean(integrand))
    hinge_se = float(np.std(integrand, ddof=1) / math.sqrt(n))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": n,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"], r["functional_se"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"], r2["functional_se"])
