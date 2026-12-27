import numpy as np


def _erf(x):
    # Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7), vectorised
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
                + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-a * a))


def _ncdf(x):
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    mu = 0.03
    lam = 0.80
    K = 2.1
    a0 = 0.05

    # Volatility mixture: four quarterly thetas per path, inverse-CDF sampling
    u = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    sig = 0.10 + 0.50 * theta  # (n, 4)

    # Jumps: Poisson count per path, Beta(2,5)-driven log-jump sizes
    Nj = rng.poisson(lam * T, size=n)
    tot = int(Nj.sum())
    S = np.zeros(n)
    if tot > 0:
        B = rng.beta(2.0, 5.0, size=tot)
        J = 0.15 + 0.65 * B
        idx = np.repeat(np.arange(n), Nj)
        S = np.bincount(idx, weights=J, minlength=n)

    # Time stepping (exact log-step for piecewise-constant volatility)
    logX = np.zeros(n)
    V = np.zeros(n)
    A = np.zeros(n)
    sqdt = np.sqrt(dt)
    for i in range(Nt):
        tm = (i + 0.5) * dt
        k = min(3, int(np.floor(tm * 4.0)))
        s = sig[:, k]
        z = rng.standard_normal(n)
        logX += (mu - 0.5 * s * s) * dt + s * sqdt * z
        inc = s * s * dt
        V += inc
        if tm < 0.5:
            A += inc
    logX += S
    X = np.exp(logX)

    terminal = np.column_stack([X, V])
    emp_mean = [float(np.mean(X)), float(np.mean(V))]
    emp_var = [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))]

    # Hinge: conditional Monte Carlo — given the vols and jumps, the Brownian
    # part is integrated out exactly via Black-Scholes.
    F = np.exp(mu * T + S)
    sv = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / K) + 0.5 * V) / sv
    d2 = d1 - sv
    call = F * _ncdf(d1) - K * _ncdf(d2)
    call = np.maximum(call, 0.0)
    hinge = float(np.mean(np.exp(-A / a0) * call))

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(400000, 0.01, 1, 42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
