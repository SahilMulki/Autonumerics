"""Exact-transition solver for the jump-diffusion (X, A) with a conditional /
stratified / control-variate estimator of the probit functional.

Terminal paths : exact lognormal step for the Brownian leg (consumes dW when supplied),
                 compound-Poisson jumps drawn once, independently of dt.
Probit         : E[Phi(b(log X - log K))] = sum_n p_n E[g(S_n)],
                 g(s) = Phi((m + s - log K)/s_eff), S_n = n-fold sum of J.
                 Brownian leg integrated out in closed form, Poisson count enumerated with
                 exact weights over an optimally allocated stratified sample, and a per-count
                 polynomial control variate on S_n with exact moments (coefficients from an
                 independent pilot, with intercept).
"""
import math
from fractions import Fraction

import numpy as np

# ---- problem parameters ---------------------------------------------------------------
X_0, A_0 = 1.0, 0.0
MU, SIGMA, LAM = 0.03, 0.20, 1.50
J_SHIFT, J_SCALE = 0.15, 0.65
BETA_A, BETA_B = 2, 5
K, PROBIT_SLOPE = 2.2, 2.0

N_MAX = 20            # Poisson tail mass beyond this is ~1e-16
D_MAX = 7             # highest control-variate degree
DEGREES = (3, 5, 7)   # candidates, chosen on held-out pilot residual variance
PILOT_PER_STRATUM = 4000
MIN_MAIN = D_MAX + 3

_erfc = np.frompyfunc(math.erfc, 1, 1)


def _Phi(x):
    """Standard normal CDF via erfc (accurate in the lower tail)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * np.asarray(_erfc(-x / math.sqrt(2.0)), dtype=float)


# ---- exact moments of S_n --------------------------------------------------------------
def _central_moments_J(kmax):
    """Exact central moments c_k = E[(J - EJ)^k], k = 0..kmax (Fractions)."""
    a, b = BETA_A, BETA_B
    rawB = [Fraction(1)]
    for j in range(1, kmax + 1):
        rawB.append(rawB[-1] * Fraction(a + j - 1, a + b + j - 1))
    meanB = Fraction(a, a + b)
    scale = Fraction(J_SCALE).limit_denominator(1000)       # 13/20
    out = []
    for k in range(kmax + 1):
        cB = sum(math.comb(k, j) * rawB[j] * (-meanB) ** (k - j) for j in range(k + 1))
        out.append(cB * scale ** k)
    return out


def _sum_central_moments(kmax, nmax):
    """mu[n][k] = E[(S_n - n EJ)^k], exact, by repeated binomial convolution."""
    c = _central_moments_J(kmax)
    mu = [[Fraction(1)] + [Fraction(0)] * kmax]
    for _ in range(nmax):
        prev = mu[-1]
        mu.append([sum(math.comb(k, j) * prev[j] * c[k - j] for j in range(k + 1))
                   for k in range(kmax + 1)])
    return mu, c


def _z_moments(kmax, nmax):
    """E[z_n^k] for z_n = (S_n - n EJ)/(sdJ sqrt n); returns array [n, k] (n>=1)."""
    mu, c = _sum_central_moments(kmax, nmax)
    sdJ = math.sqrt(float(c[2]))
    out = np.zeros((nmax + 1, kmax + 1))
    for n in range(1, nmax + 1):
        for k in range(kmax + 1):
            out[n, k] = float(mu[n][k]) / (sdJ * math.sqrt(n)) ** k
    return out, sdJ


# ---- the probit estimator --------------------------------------------------------------
def _probit_estimate(num_paths, rng_pilot, rng_main):
    T = 1.0
    m = (MU - 0.5 * SIGMA ** 2) * T
    s_eff = math.sqrt(SIGMA ** 2 * T + 1.0 / PROBIT_SLOPE ** 2)
    logK = math.log(K)
    EJ = J_SHIFT + J_SCALE * BETA_A / (BETA_A + BETA_B)
    Ez, sdJ = _z_moments(D_MAX, N_MAX)

    lt = LAM * T
    p = np.zeros(N_MAX + 1)
    p[0] = math.exp(-lt)
    for n in range(1, N_MAX + 1):
        p[n] = p[n - 1] * lt / n

    def g(s):
        return _Phi((m + s - logK) / s_eff)

    def draw_S(rng, N, n):
        return n * J_SHIFT + J_SCALE * rng.beta(BETA_A, BETA_B, size=(N, n)).sum(axis=1)

    def design(S, n, D):
        z = (S - n * EJ) / (sdJ * math.sqrt(n))
        # centred controls z^k - E[z^k], k = 1..D
        return np.stack([z ** k - Ez[n, k] for k in range(1, D + 1)], axis=1)

    def fit(C, Y, D):
        """Least squares with intercept, columns scaled by their rms."""
        scale = np.sqrt(np.mean(C[:, :D] ** 2, axis=0))
        A = np.column_stack([np.ones(len(Y)), C[:, :D] / scale])
        coef = np.linalg.lstsq(A, Y, rcond=None)[0]
        return coef[1:] / scale

    # pilot: choose degree on held-out residual variance, then refit on the full pilot
    beta, sd_pilot, deg = {}, np.zeros(N_MAX + 1), {}
    half = PILOT_PER_STRATUM // 2
    for n in range(1, N_MAX + 1):
        S = draw_S(rng_pilot, PILOT_PER_STRATUM, n)
        Y = g(S)
        C = design(S, n, D_MAX)
        best, bestD = np.inf, DEGREES[0]
        for D in DEGREES:
            b = fit(C[:half], Y[:half], D)
            r = Y[half:] - C[half:, :D] @ b
            v = np.var(r - r.mean(), ddof=1)
            if v < best:
                best, bestD = v, D
        deg[n] = bestD
        beta[n] = fit(C, Y, bestD)
        r = Y - C[:, :bestD] @ beta[n]
        sd_pilot[n] = math.sqrt(np.var(r, ddof=1) * len(Y) / max(1, len(Y) - bestD - 1))

    # optimal allocation N_n ~ p_n sd_n, floored
    w = p * sd_pilot
    w[0] = 0.0
    alloc = np.maximum(MIN_MAIN, np.rint(num_paths * w / w.sum())).astype(int)
    alloc[0] = 0

    est, var = 0.0, 0.0
    est += p[0] * float(g(np.array(0.0)))
    for n in range(1, N_MAX + 1):
        N = int(alloc[n])
        S = draw_S(rng_main, N, n)
        Y = g(S) - design(S, n, deg[n]) @ beta[n]
        est += p[n] * float(np.mean(Y))
        var += p[n] ** 2 * float(np.var(Y, ddof=1)) / N
    return est, math.sqrt(var)


# ---- the SDE solver --------------------------------------------------------------------
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    # independent streams; none except the first depends on Nt or dW
    s_bm, s_jump, s_pilot, s_main = np.random.default_rng(seed).spawn(4)
    if dW is None:
        dW = np.sqrt(dt) * s_bm.standard_normal((num_paths, Nt))

    # ---- jumps: counts, times, sizes, drawn once, independent of dt -------------------
    N = s_jump.poisson(LAM * T, size=num_paths)
    total = int(N.sum())
    jp = np.repeat(np.arange(num_paths), N)
    jt = s_jump.uniform(0.0, T, size=total)
    jJ = J_SHIFT + J_SCALE * s_jump.beta(BETA_A, BETA_B, size=total)
    jstep = np.minimum((jt / dt).astype(np.int64), Nt - 1)
    order = np.argsort(jstep, kind="stable")
    bounds = np.searchsorted(jstep[order], np.arange(Nt + 1))

    # ---- exact lognormal step per outer step, jumps applied at the step's end ---------
    drift = (MU - 0.5 * SIGMA ** 2) * dt
    X = np.full(num_paths, X_0, dtype=float)
    A = np.full(num_paths, A_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    prev_state = np.column_stack([X, A]) if obs else None
    for n in range(Nt):
        idx = order[bounds[n]:bounds[n + 1]]
        add = (np.bincount(jp[idx], weights=jJ[idx], minlength=num_paths)
               if idx.size else 0.0)
        X = X * np.exp(drift + SIGMA * dW[:, n] + add)
        A = A + add
        if obs:
            state = np.column_stack([X, A])
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(prev_state) + phi(state)) * dt
            prev_state = state

    paths = np.column_stack([X, A])
    probit, probit_se = _probit_estimate(num_paths, s_pilot, s_main)

    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in np.mean(paths, axis=0)],
        "empirical_variance": [float(v) for v in np.var(paths, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"probit": float(probit)},
        "functional_se": {"probit": float(probit_se)},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    REF = 0.33232491421766
    EXACT = dict(mean=[1.8964446749185475, 0.5035714285714286],
                 var=[1.3671406392736518, 0.1852232142857143])
    for M in (400000, 100000):
        t0 = time.time()
        r = solve_sde(M, 0.04, 1.0, seed=42)
        print(f"M={M}: mean={r['empirical_mean']} var={r['empirical_variance']}")
        print(f"   rel err mean={[abs(a/b-1) for a,b in zip(r['empirical_mean'],EXACT['mean'])]}"
              f" var={[abs(a/b-1) for a,b in zip(r['empirical_variance'],EXACT['var'])]}")
        pr = r["functionals"]["probit"]
        print(f"   probit={pr:.12f} se={r['functional_se']['probit']:.3e} "
              f"rel err vs documented ref={abs(pr/REF-1):.3e}  time={time.time()-t0:.1f}s")

    # dW hook
    Nt = 50
    dWx = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((2000, Nt))
    r = solve_sde(2000, 0.04, 1.0, dW=dWx)
    print("dW hook: dt =", r["dt"], " shape", r["terminal_paths"].shape)
    # observables hook
    obs = {"X": lambda s: s[:, 0], "XA": lambda s: s[:, 0] * s[:, 1], "A2": lambda s: s[:, 1] ** 2}
    r = solve_sde(100000, 0.04, 1.0, observables=obs)
    print("obs hook:", {k: v.shape for k, v in r["path_integrals"].items()})
