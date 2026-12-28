import math

import numpy as np

# ----------------------------------------------------------------------------
# Problem constants
# ----------------------------------------------------------------------------
MU = 0.03
SIGMA = 0.20
X0 = 1.0
K_STRIKE = 1.15
CSTAR = 1.20

A1, A2, A3, A4, A5 = 0.25, 0.50, 2.40, 1.05, 0.49
LAM = 2.6
SHOCK_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
N_POISSON_MAX = 30          # truncation of the Poisson support in the lattice sum


def _regime_probs():
    w = np.array([3 + ((j * j * j) % 29) for j in range(24)], dtype=float)
    return w / w.sum()


def _poisson_pmf(lam, nmax):
    p = np.empty(nmax + 1)
    p[0] = math.exp(-lam)
    for n in range(1, nmax + 1):
        p[n] = p[n - 1] * lam / n
    return p


def _log_normalizers(p1):
    j = np.arange(24, dtype=float)
    logE1 = math.log(float(np.sum(p1 * np.exp(A1 * j))))
    logE2 = LAM * (math.exp(A2) - 1.0)
    logE3 = 3.0 * math.log((math.exp(A3) - 1.0) / A3)
    logE4 = 0.5 * A4 * A4
    logE5 = math.log((math.exp(A5) - 1.0) / A5)
    return logE1, logE2, logE3, logE4, logE5


def _ncdf(x):
    """Standard normal CDF, vectorised (Numerical Recipes erfc, rel. err < 1.2e-7)."""
    z = np.abs(x) * (1.0 / math.sqrt(2.0))
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ec = t * np.exp(-z * z + poly)          # erfc(|x|/sqrt2)
    return np.where(x >= 0.0, 1.0 - 0.5 * ec, 0.5 * ec)


def _lattice(p1):
    """Joint law of m = Z1 + 2*Z2 (log contribution A1*m = 0.25*Z1 + 0.5*Z2)."""
    p2 = _poisson_pmf(LAM, N_POISSON_MAX)
    mmax = 23 + 2 * N_POISSON_MAX
    pm = np.zeros(mmax + 1)
    for n in range(N_POISSON_MAX + 1):
        pm[2 * n: 2 * n + 24] += p2[n] * p1
    keep = pm > 1e-300
    m_vals = np.arange(mmax + 1, dtype=float)[keep]
    return A1 * m_vals, pm[keep]


def _hinge_conditional(r, lat_logs, lat_p, chunk=8000):
    """Per-path E[1{C>=c*}(X1-K)^+ | Z3,Z4,Z5], with W integrated out in closed
    form (Black-Scholes given C) and (Z1, Z2) summed exactly over their lattice."""
    n = r.shape[0]
    out = np.empty(n)
    lnK = math.log(K_STRIKE)
    for s in range(0, n, chunk):
        rc = r[s:s + chunk]
        Cfull = rc[:, None] + lat_logs[None, :]
        ind = Cfull >= CSTAR
        logF = MU + Cfull
        d1 = (logF - lnK) / SIGMA + 0.5 * SIGMA
        d2 = d1 - SIGMA
        val = np.exp(logF) * _ncdf(d1) - K_STRIKE * _ncdf(d2)
        val = np.where(ind, val, 0.0)
        out[s:s + chunk] = val @ lat_p
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    p1 = _regime_probs()
    logE1, logE2, logE3, logE4, logE5 = _log_normalizers(p1)

    # --- shocks, drawn once per path before the path starts ---
    Z1 = rng.choice(24, size=num_paths, p=p1).astype(float)
    Z2 = rng.poisson(LAM, size=num_paths).astype(float)
    Z3 = rng.random(num_paths) + rng.random(num_paths) + rng.random(num_paths)
    Z4 = rng.standard_normal(num_paths)
    Z5 = rng.random(num_paths)

    logY = [
        A1 * Z1 - logE1,
        A2 * Z2 - logE2,
        A3 * Z3 - logE3,
        A4 * Z4 - logE4,
        A5 * Z5 - logE5,
    ]

    # step index after which each shock lands
    shock_steps = []
    for tk in SHOCK_TIMES:
        if tk <= T + 1e-12:
            shock_steps.append(min(Nt, max(1, int(round(tk / dt)))))
        else:
            shock_steps.append(None)

    # --- time stepping: exact log-GBM step (constant coefficients) ---
    L = np.full(num_paths, math.log(X0))
    C = np.zeros(num_paths)
    drift = (MU - 0.5 * SIGMA * SIGMA) * dt
    sq = SIGMA * math.sqrt(dt)
    for n in range(1, Nt + 1):
        L += drift + sq * rng.standard_normal(num_paths)
        for k, nk in enumerate(shock_steps):
            if nk == n:
                L += logY[k]
                C += logY[k]

    terminal = np.column_stack([L, C])

    # --- hinge: conditional Monte Carlo over (Z3, Z4, Z5) of the same paths ---
    r = logY[2] + logY[3] + logY[4] - logE1 - logE2
    lat_logs, lat_p = _lattice(p1)
    h = _hinge_conditional(r, lat_logs, lat_p)
    hinge = float(np.mean(h))
    hinge_se = float(np.std(h, ddof=1) / math.sqrt(num_paths)) if num_paths > 1 else 0.0

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("means:", res["empirical_mean"])
    print("vars: ", res["empirical_variance"])
    print("hinge:", res["functionals"]["hinge"], "+/-", res["functional_se"]["hinge"])
