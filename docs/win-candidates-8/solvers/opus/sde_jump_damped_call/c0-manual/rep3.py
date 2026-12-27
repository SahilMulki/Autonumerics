import math
import numpy as np


def _erfc(z):
    # Numerical Recipes erfcc: fractional error < 1.2e-7 for every real z.
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-az * az + poly)
    return np.where(z >= 0.0, ans, 2.0 - ans)


def _Phi(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    mu = 0.03
    lam = 0.80
    K = 2.1
    a0 = 0.05
    Nmax = 12  # P(N > 12) ~ 1e-11 at lambda*T = 0.8

    # Quarter lengths measured on the dt grid (exactly 0.25 each at dt = 0.01, T = 1);
    # the variance is piecewise constant, so summing sigma^2 dt over steps is exact.
    L = np.zeros(4)
    first_half = 0.0
    for n in range(Nt):
        tn = n * T / Nt
        q = min(int(math.floor(tn / 0.25 + 1e-9)), 3)
        L[q] += dt
        if tn < 0.5 - 1e-12:
            first_half += dt
    # Variance over the first half: the quarters that lie in [0, 1/2)
    L_half = np.array([L[0], L[1], 0.0, 0.0])

    # Volatility draws: theta^2 ~ Beta(1, 5), i.e. theta = sqrt(1 - U^(1/5))
    U = rng.random((num_paths, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    sig = 0.10 + 0.50 * theta
    sig2 = sig * sig
    V = sig2 @ L
    A = sig2 @ L_half

    # Diffusive part, sampled exactly (lognormal given the volatilities)
    Z = rng.standard_normal((num_paths, 4))
    logdiff = mu * T - 0.5 * V + (sig * np.sqrt(L)[None, :] * Z).sum(axis=1)

    # Jumps
    N = rng.poisson(lam * T, num_paths)
    N = np.minimum(N, Nmax)
    J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=(num_paths, Nmax))
    cum = np.zeros((num_paths, Nmax + 1))
    np.cumsum(J, axis=1, out=cum[:, 1:])
    SJ = cum[np.arange(num_paths), N]

    X = np.exp(logdiff + SJ)
    terminal = np.column_stack([X, V])

    # Hinge by conditional Monte Carlo: with the volatilities and jump sizes fixed,
    # X(T) is lognormal (forward exp(mu T + S_n), total variance V), so the call is
    # an undiscounted Black-Scholes formula. The Poisson count is summed out
    # analytically with its weights.
    sqrtV = np.sqrt(V)
    D = np.exp(-A / a0)
    acc = np.zeros(num_paths)
    lt = lam * T
    for n in range(Nmax + 1):
        pn = math.exp(-lt + n * math.log(lt) - math.lgamma(n + 1)) if lt > 0 else (1.0 if n == 0 else 0.0)
        if pn == 0.0:
            continue
        F = np.exp(mu * T + cum[:, n])
        d1 = (np.log(F / K) + 0.5 * V) / sqrtV
        d2 = d1 - sqrtV
        C = F * _Phi(d1) - K * _Phi(d2)
        acc += pn * C
    h = D * acc
    hinge = float(np.mean(h))
    hinge_se = float(np.std(h, ddof=1) / math.sqrt(num_paths))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"], r["functional_se"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"], r2["functional_se"])
