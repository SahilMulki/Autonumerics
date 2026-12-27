import math
import numpy as np


_MU = 0.03
_SIGMA = 0.20
_LAM = 0.30
_K = 16.0
_X0 = 1.0


def _draw_J(rng, size):
    return 0.15 + 0.65 * rng.beta(2.0, 5.0, size=size)


_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = x > -38.0
    if np.any(m):
        out[m] = 0.5 * _erfc_vec(-x[m] / math.sqrt(2.0)).astype(float)
    return out


def _bs_call_given_S(S, T):
    # X(T) = X0 exp((mu - s^2/2)T + s W_T + S); E[(X-K)^+ | S]
    sig = _SIGMA * math.sqrt(T)
    fwd = _X0 * np.exp(_MU * T + S)
    d1 = (np.log(fwd / _K) + 0.5 * sig * sig) / sig
    d2 = d1 - sig
    val = np.zeros_like(S, dtype=float)
    m = d1 > -12.0
    if np.any(m):
        v = fwd[m] * _norm_cdf(d1[m]) - _K * _norm_cdf(d2[m])
        val[m] = np.maximum(v, 0.0)
    return val


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    num_paths = int(num_paths)
    T = float(T)
    Nt = max(1, int(round(T / dt)))
    h = T / Nt

    # ---- Path simulation (exact in distribution on the dt grid) ----
    logX = np.full(num_paths, math.log(_X0))
    A = np.zeros(num_paths)
    drift = (_MU - 0.5 * _SIGMA ** 2) * h
    sq = math.sqrt(h)
    for _ in range(Nt):
        dW = rng.standard_normal(num_paths) * sq
        logX += drift + _SIGMA * dW
        cnt = rng.poisson(_LAM * h, size=num_paths)
        tot = int(cnt.sum())
        if tot > 0:
            J = _draw_J(rng, tot)
            idx = np.repeat(np.arange(num_paths), cnt)
            jsum = np.bincount(idx, weights=J, minlength=num_paths)
            logX += jsum
            A += jsum
    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # ---- Hinge: stratified on the jump count, conditional on the jump sum ----
    # E[(X_T-K)^+] = sum_n P(N_T=n) E[ BS(S_n) ], S_n = sum of n log-jumps,
    # with the Brownian part integrated exactly (conditional Monte Carlo).
    lamT = _LAM * T
    nmax = 12
    M = num_paths
    hinge = 0.0
    for n in range(0, nmax + 1):
        pn = math.exp(-lamT) * lamT ** n / math.factorial(n)
        if n == 0:
            S = np.zeros(1)
        else:
            S = np.zeros(M)
            for _ in range(n):
                S += _draw_J(rng, M)
        hinge += pn * float(np.mean(_bs_call_given_S(S, T)))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"hinge": float(hinge)},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
