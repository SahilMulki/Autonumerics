import numpy as np

MU = 0.03
K_STRIKE = 1.45
A0 = 0.05
X0 = 1.0
QUARTER_EDGES = np.array([0.0, 0.25, 0.5, 0.75, np.inf])


def _erfc(x):
    # Numerical Recipes erfcc: fractional error < 1.2e-7 everywhere
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    r = t * np.exp(-z * z + poly)
    return np.where(x >= 0.0, r, 2.0 - r)


def _norm_cdf(x):
    return 0.5 * _erfc(-x / np.sqrt(2.0))


def _theta_from_u(u):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-u)^(1/5))
    u = np.clip(u, 0.0, 1.0)
    return np.sqrt(np.maximum(1.0 - (1.0 - u) ** 0.2, 0.0))


def _overlap(a, b, lo, hi):
    return max(0.0, min(b, hi) - max(a, lo))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)
    N = int(num_paths)

    # --- volatility draws: Latin-hypercube stratified inverse-CDF sampling ---
    U = np.empty((N, 4))
    for k in range(4):
        perm = rng.permutation(N)
        U[:, k] = (perm + rng.random(N)) / N
    theta = _theta_from_u(U)
    sig = 0.10 + 0.50 * theta            # (N, 4)
    sig2 = sig * sig

    # --- per-step quarter overlaps (exact integrated variance per step) ---
    W = np.zeros((Nt, 4))
    for n in range(Nt):
        t0, t1 = n * dt, (n + 1) * dt
        for k in range(4):
            W[n, k] = _overlap(QUARTER_EDGES[k], QUARTER_EDGES[k + 1], t0, t1)

    # --- exact GBM step with piecewise-constant volatility ---
    X = np.full(N, X0, dtype=float)
    V = np.zeros(N)
    for n in range(Nt):
        v = sig2 @ W[n]
        Z = rng.standard_normal(N)
        X = X * np.exp(MU * dt - 0.5 * v + np.sqrt(v) * Z)
        V = V + v

    paths = np.column_stack([X, V])

    # --- hinge: conditional MC (Rao-Blackwellised) ---
    # Given the thetas, X(T) is lognormal with total variance V, so the call
    # is a Black-Scholes formula. The second-half variance B (quarters 3,4) is
    # integrated out by Gauss-Legendre quadrature on theta (density is a
    # polynomial), leaving MC only over the first-half variance A.
    L = np.array([_overlap(QUARTER_EDGES[k], QUARTER_EDGES[k + 1], 0.0, T)
                  for k in range(4)])
    LA = np.array([_overlap(QUARTER_EDGES[k], QUARTER_EDGES[k + 1], 0.0, min(T, 0.5))
                   for k in range(4)])
    A = sig2 @ LA                         # first-half variance (exact)

    nq = 12
    xg, wg = np.polynomial.legendre.leggauss(nq)
    th = 0.5 * (xg + 1.0)
    q = 0.5 * wg * 10.0 * th * (1.0 - th * th) ** 4
    q = q / q.sum()
    sq = (0.10 + 0.50 * th) ** 2
    Bnodes = (sq[:, None] * L[2] + sq[None, :] * L[3]).ravel()
    Bw = (q[:, None] * q[None, :]).ravel()
    # quarters 1,2 contribution to total variance over [0,T]
    Afull = sig2[:, 0] * L[0] + sig2[:, 1] * L[1]

    lnm = MU * T - np.log(K_STRIKE / X0)
    fwd = X0 * np.exp(MU * T)
    g = np.empty(N)
    chunk = 20000
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Vt = Afull[s0:s1, None] + Bnodes[None, :]
        Vt = np.maximum(Vt, 1e-300)
        sv = np.sqrt(Vt)
        d1 = lnm / sv + 0.5 * sv
        d2 = d1 - sv
        C = fwd * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
        h = C @ Bw
        g[s0:s1] = np.exp(-A[s0:s1] / A0) * h

    hinge = float(np.mean(g))
    hinge_se = float(np.std(g, ddof=1) / np.sqrt(N)) if N > 1 else 0.0

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(paths[:, 0])), float(np.mean(paths[:, 1]))],
        "empirical_variance": [float(np.var(paths[:, 0], ddof=1)),
                               float(np.var(paths[:, 1], ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": N,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var :", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("hinge (100k):", r2["functionals"]["hinge"])
