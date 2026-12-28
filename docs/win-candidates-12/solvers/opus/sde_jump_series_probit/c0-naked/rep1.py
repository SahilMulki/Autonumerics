import math
import numpy as np


def _phi_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 1.50
    K = 2.2
    b = 2.0

    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    logX = np.zeros(n)
    A = np.zeros(n)
    Ncount = np.zeros(n, dtype=np.int64)
    W = np.zeros(n)

    drift = (mu - 0.5 * sigma * sigma) * dt
    sqdt = math.sqrt(dt)

    for _ in range(Nt):
        dW = rng.standard_normal(n) * sqdt
        W += dW
        k = rng.poisson(lam * dt, n)
        tot = int(k.sum())
        jsum = np.zeros(n)
        if tot > 0:
            Bv = rng.beta(2.0, 5.0, size=tot)
            Jv = 0.15 + 0.65 * Bv
            idx = np.repeat(np.arange(n), k)
            jsum = np.bincount(idx, weights=Jv, minlength=n)
            Ncount += k
        logX += drift + sigma * dW + jsum
        A += jsum

    X = np.exp(logX)
    terminal = np.column_stack([X, A])

    # Conditional (Rao-Blackwellised) probit: given the jump part A,
    # log X(T) ~ N((mu - sigma^2/2)T + A, sigma^2 T) exactly, and
    # E[Phi(b(Y - c))] = Phi(b(m - c)/sqrt(1 + b^2 s^2)).
    m0 = (mu - 0.5 * sigma * sigma) * T
    s2 = sigma * sigma * T
    c = math.log(K)
    scale = b / math.sqrt(1.0 + b * b * s2)
    g = _phi_cdf(scale * (m0 + A - c))

    # Post-stratify on the jump count with exact Poisson weights.
    LT = lam * T
    Kmax = 8
    probs = [math.exp(-LT) * LT ** j / math.factorial(j) for j in range(Kmax)]
    tail_p = max(0.0, 1.0 - sum(probs))
    est = 0.0
    ok = True
    for j in range(Kmax):
        mask = Ncount == j
        if not np.any(mask):
            ok = False
            break
        est += probs[j] * float(g[mask].mean())
    if ok:
        mask = Ncount >= Kmax
        if np.any(mask):
            est += tail_p * float(g[mask].mean())
        else:
            # fallback: use the last non-empty stratum's conditional mean
            est += tail_p * float(g[Ncount == Kmax - 1].mean())
    else:
        est = float(g.mean())

    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(mean[0]), float(mean[1])],
        "empirical_variance": [float(var[0]), float(var[1])],
        "functionals": {"probit": float(est)},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
    r2 = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"])
