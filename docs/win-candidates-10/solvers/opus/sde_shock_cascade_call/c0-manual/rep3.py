import math

import numpy as np

# ---------------------------------------------------------------------------
# Problem constants
# ---------------------------------------------------------------------------
MU = 0.03
SIGMA = 0.20
X0 = 1.0
STRIKE = 1.15
CSTAR = 1.20

A1, A2, A3, A4, A5 = 0.25, 0.50, 2.40, 1.05, 0.49
LAM = 2.6
N_REGIME = 24
SHOCK_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)

KMAX = 40          # Poisson truncation (weighted by e^{0.5 k}, tail ~1e-20)
H_GRID = 0.0025    # tabulation step in the cascade level
STRIDE = 100       # 0.25 / H_GRID: Z1 and Z2 offsets are multiples of 0.25


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ncdf(x):
    """Standard normal CDF, vectorised (erfc rational approx, rel err < 1.2e-7)."""
    z = -np.asarray(x, dtype=float) / math.sqrt(2.0)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-az * az + poly)
    erfc = np.where(z >= 0.0, ans, 2.0 - ans)
    return 0.5 * erfc


def _mgf_unif(x):
    """E[exp(x U)], U ~ U(0,1)."""
    if abs(x) < 1e-14:
        return 1.0
    return math.expm1(x) / x


def _regime_probs():
    w = np.array([3 + ((j * j * j) % 29) for j in range(N_REGIME)], dtype=float)
    return w / w.sum()


def _poisson_pmf(lam, kmax):
    q = np.empty(kmax + 1)
    q[0] = math.exp(-lam)
    for k in range(1, kmax + 1):
        q[k] = q[k - 1] * lam / k
    return q


def _normalisers():
    p = _regime_probs()
    L1 = math.log(float(np.sum(p * np.exp(A1 * np.arange(N_REGIME)))))
    L2 = LAM * math.expm1(A2)
    L3 = 3.0 * math.log(_mgf_unif(A3))
    L4 = 0.5 * A4 * A4
    L5 = math.log(_mgf_unif(A5))
    return p, L1, L2, L3, L4, L5


def _bs_call_fwd(u):
    """E[(e^u S_1 - K)^+] with S_1 = exp(mu - sigma^2/2 + sigma W_1)."""
    s = SIGMA  # sqrt(T) = 1
    logF = MU + u
    d1 = (logF - math.log(STRIKE) + 0.5 * s * s) / s
    d2 = d1 - s
    return np.exp(logF) * _ncdf(d1) - STRIKE * _ncdf(d2)


def _hinge_table(p, L1, L2, L3, L4, L5):
    """
    D(s) = E[ 1{C >= c*} (X(1) - K)^+ | c3 + c5 = s ], with W integrated out
    (Black-Scholes), Z4 integrated out (Gaussian convolution, Gauss-Legendre),
    and Z1, Z2 summed out exactly (discrete convolution on an aligned grid).
    """
    h = H_GRID
    s_lo = -L3 - L5
    s_hi = 3.0 * A3 - L3 + A5 - L5
    s0 = s_lo - 4.0 * h
    Ms = int(math.ceil((s_hi - s_lo) / h)) + 9
    s_grid = s0 + h * np.arange(Ms)

    nmax = (N_REGIME - 1) + 2 * KMAX
    Mc = Ms + STRIDE * nmax
    c_grid = s0 - L1 - L2 + h * np.arange(Mc)

    # G(c) = int_{c*}^inf g(u) phi((u - c + L4)/a4)/a4 du, g = BS value
    u_lo = CSTAR
    u_hi = max(c_grid[-1] - L4 + 14.0 * A4, CSTAR + 1.0)
    P = int(math.ceil((u_hi - u_lo) / 0.5))
    width = (u_hi - u_lo) / P
    xg, wg = np.polynomial.legendre.leggauss(10)
    nodes = (u_lo + width * (np.arange(P)[:, None] + 0.5 * (xg[None, :] + 1.0))).ravel()
    weights = np.tile(0.5 * width * wg, P)
    gw = weights * _bs_call_fwd(nodes)

    norm = 1.0 / (A4 * math.sqrt(2.0 * math.pi))
    G = np.empty(Mc)
    chunk = 512
    for i0 in range(0, Mc, chunk):
        cc = c_grid[i0:i0 + chunk]
        z = (nodes[None, :] - (cc[:, None] - L4)) / A4
        G[i0:i0 + chunk] = (np.exp(-0.5 * z * z) * norm) @ gw

    # combined Z1/Z2 weights on offsets 0.25 * (j + 2k)
    q = _poisson_pmf(LAM, KMAX)
    r = np.zeros(nmax + 1)
    for j in range(N_REGIME):
        for k in range(KMAX + 1):
            r[j + 2 * k] += p[j] * q[k]

    D = np.zeros(Ms)
    for n in range(nmax + 1):
        if r[n] == 0.0:
            continue
        D += r[n] * G[STRIDE * n:STRIDE * n + Ms]
    return s_grid, D


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    N = int(num_paths)
    rng = np.random.default_rng(seed)

    p, L1, L2, L3, L4, L5 = _normalisers()

    # --- shocks, drawn once per path before the path starts ---
    Z1 = rng.choice(N_REGIME, size=N, p=p).astype(float)
    Z2 = rng.poisson(LAM, size=N).astype(float)
    Z3 = rng.random((N, 3)).sum(axis=1)
    Z4 = rng.standard_normal(N)
    Z5 = rng.random(N)

    c1 = A1 * Z1 - L1
    c2 = A2 * Z2 - L2
    c3 = A3 * Z3 - L3
    c4 = A4 * Z4 - L4
    c5 = A5 * Z5 - L5
    log_shocks = (c1, c2, c3, c4, c5)

    shock_step = [min(Nt, max(1, int(round(tk / dt)))) for tk in SHOCK_TIMES]

    # --- exact log-GBM stepping with shocks at their dates ---
    logX = np.full(N, math.log(X0))
    C = np.zeros(N)
    drift = (MU - 0.5 * SIGMA * SIGMA) * dt
    vol = SIGMA * math.sqrt(dt)
    for n in range(Nt):
        logX += drift + vol * rng.standard_normal(N)
        for k in range(5):
            if shock_step[k] == n + 1:
                logX += log_shocks[k]
                C += log_shocks[k]

    terminal = np.column_stack([logX, C])

    # --- hinge: conditional MC over (Z3, Z5); W, Z4, Z1, Z2 integrated out ---
    s_grid, D = _hinge_table(p, L1, L2, L3, L4, L5)
    s = c3 + c5
    Y = np.interp(s, s_grid, D)

    thetas = (0.5, 1.0, 1.5)
    Xb = np.column_stack([np.exp(th * s) for th in thetas])
    EX = np.array([
        _mgf_unif(th * A3) ** 3 * math.exp(-th * L3)
        * _mgf_unif(th * A5) * math.exp(-th * L5)
        for th in thetas
    ])
    Xm = Xb.mean(axis=0)
    Ym = Y.mean()
    if N > len(thetas) + 2:
        Xc = Xb - Xm
        Yc = Y - Ym
        beta = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
        hinge = float(Ym - (Xm - EX) @ beta)
        resid = Yc - Xc @ beta
        se = float(np.sqrt(np.sum(resid * resid) / (N - len(thetas) - 1)) / math.sqrt(N))
    else:
        hinge = float(Ym)
        se = float(np.std(Y, ddof=1) / math.sqrt(N)) if N > 1 else float("nan")

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, i])) for i in range(2)],
        "empirical_variance": [float(np.var(terminal[:, i], ddof=1)) for i in range(2)],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": se},
        "num_paths": N,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)
    print("mean:", res["empirical_mean"])
    print("var: ", res["empirical_variance"])
    print("hinge:", res["functionals"]["hinge"], "+/-", res["functional_se"]["hinge"])
    res2 = solve_sde(num_paths=250000, dt=0.01, T=1, seed=42)
    print("hinge (250k):", res2["functionals"]["hinge"], "+/-", res2["functional_se"]["hinge"])
