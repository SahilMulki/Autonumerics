import math

import numpy as np

# ---------------------------------------------------------------------------
# Problem constants
# ---------------------------------------------------------------------------
MU = 0.03
SIGMA = 0.20
LAM = 0.30
X0 = 1.0
J_SHIFT = 0.15
J_SCALE = 0.65
BETA_A = 2.0
BETA_B = 5.0
K_STRIKE = 16.0

_SQRT2 = math.sqrt(2.0)
_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _Phi(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.zeros_like(x)
    return 0.5 * _erfc_vec(-x / _SQRT2).astype(float)


def _cond_hinge(a, T, K):
    """E[(X_T - K)^+ | A_T = a]: given the log-jump total, X_T is lognormal
    with log-mean (mu - sigma^2/2) T + a and log-sd sigma sqrt(T)."""
    a = np.asarray(a, dtype=float)
    s = SIGMA * math.sqrt(T)
    logF = MU * T + a                      # F = E[X_T | A_T = a]
    d1 = (logF - math.log(K)) / s + 0.5 * s
    out = np.zeros_like(a)
    mask = d1 > -38.0
    if np.any(mask):
        d1m = d1[mask]
        d2m = d1m - s
        v = np.exp(logF[mask]) * _Phi(d1m) - K * _Phi(d2m)
        out[mask] = np.maximum(v, 0.0)
    return out


def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_sf(x):
    return 0.5 * math.erfc(x / _SQRT2)


def _is_shape(n, T, K):
    """Choose the proposal Beta(2, b') for the jump fractions in stratum n
    (importance sampling toward the region that drives the hinge)."""
    bm = BETA_A / (BETA_A + BETA_B)
    bv = BETA_A * BETA_B / ((BETA_A + BETA_B) ** 2 * (BETA_A + BETA_B + 1.0))
    mJ = J_SHIFT + J_SCALE * bm
    vJ = J_SCALE ** 2 * bv
    mA = n * mJ
    vA = n * vJ
    v = vA + SIGMA ** 2 * T
    s = math.sqrt(v)
    c = math.log(K) - (MU - 0.5 * SIGMA ** 2) * T   # threshold on Y = A + sigma W
    mY = mA + v                                     # payoff (e^Y) tilt
    alpha = (c - mY) / s
    sf = _norm_sf(alpha)
    if sf > 1e-300:
        haz = _norm_pdf(alpha) / sf
    else:
        haz = alpha + 1.0 / max(alpha, 1e-12)
    y_star = mY + s * haz
    a_star = mA + (vA / v) * (y_star - mA)
    b_star = (a_star / n - J_SHIFT) / J_SCALE
    b_star = min(max(b_star, bm), 0.8)
    bprime = BETA_A / b_star - BETA_A
    return float(min(max(bprime, 0.5), BETA_B))


def _hinge_estimate(rng, M, T, K):
    """Stratify on the jump count N, integrate the Brownian part out in
    closed form, and importance-sample the Beta log-jump sum within each stratum."""
    lt = LAM * T
    nmax = int(lt + 8.0 * math.sqrt(lt) + 10.0)
    total = 0.0
    var_total = 0.0
    for n in range(0, nmax + 1):
        logp = -lt + n * math.log(lt) - math.lgamma(n + 1.0) if lt > 0 else (0.0 if n == 0 else -np.inf)
        if not np.isfinite(logp) or logp < -700.0:
            continue
        p_n = math.exp(logp)
        if n == 0:
            total += p_n * float(_cond_hinge(np.array([0.0]), T, K)[0])
            continue
        bprime = _is_shape(n, T, K)
        # weight per jump: f(x)/q(x) = B(2,b')/B(2,5) * (1-x)^(5-b')
        log_const = (math.lgamma(BETA_A) + math.lgamma(bprime) - math.lgamma(BETA_A + bprime)) \
            - (math.lgamma(BETA_A) + math.lgamma(BETA_B) - math.lgamma(BETA_A + BETA_B))
        S = np.zeros(M)
        logw = np.full(M, n * log_const)
        expo = BETA_B - bprime
        with np.errstate(divide="ignore", invalid="ignore"):
            for _ in range(n):
                x = rng.beta(BETA_A, bprime, M)
                S += x
                if expo != 0.0:
                    logw += expo * np.log1p(-x)
        w = np.exp(logw)
        w[~np.isfinite(w)] = 0.0
        A = n * J_SHIFT + J_SCALE * S
        vals = _cond_hinge(A, T, K) * w
        mean_n = float(np.mean(vals))
        se_n = float(np.std(vals, ddof=1) / math.sqrt(M)) if M > 1 else 0.0
        total += p_n * mean_n
        var_total += (p_n * se_n) ** 2
    return total, math.sqrt(var_total)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)
    P = int(num_paths)

    logX = np.full(P, math.log(X0))
    A = np.zeros(P)
    drift = (MU - 0.5 * SIGMA ** 2) * dt
    sq = math.sqrt(dt)
    lam_dt = LAM * dt
    idx_all = np.arange(P)

    # Exact stepping in log space: GBM part is exact at any dt, and jumps
    # are drawn exactly (Poisson count per step, Beta-distributed log-jumps).
    for _ in range(Nt):
        dW = sq * rng.standard_normal(P)
        counts = rng.poisson(lam_dt, P)
        tot = int(counts.sum())
        if tot > 0:
            J = J_SHIFT + J_SCALE * rng.beta(BETA_A, BETA_B, tot)
            owner = np.repeat(idx_all, counts)
            jsum = np.bincount(owner, weights=J, minlength=P)
        else:
            jsum = np.zeros(P)
        logX += drift + SIGMA * dW + jsum
        A += jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    hinge, hinge_se = _hinge_estimate(rng, P, T, K_STRIKE)

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(paths[:, 0])), float(np.mean(paths[:, 1]))],
        "empirical_variance": [float(np.var(paths[:, 0], ddof=1)),
                               float(np.var(paths[:, 1], ddof=1))],
        "functionals": {"hinge": float(hinge)},
        "functional_se": {"hinge": float(hinge_se)},
        "num_paths": P,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
    print(r["functionals"], r["functional_se"])
