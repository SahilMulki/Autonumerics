import math
import numpy as np

# Model parameters
KAPPA = 0.5
THETA = 0.04
SIGMA_V = 1.0
V0 = 0.04
RHO = -0.9

A_HW = 0.08
THETA_R = 0.10
SIGMA_R = 0.09
R0 = 0.10

STRIKE = 100.0
SPOTS = (75.0, 100.0, 125.0)

_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _ncdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc_vec(-x / math.sqrt(2.0)).astype(float)


def _hw_moments(T):
    a, th, s, r0 = A_HW, THETA_R, SIGMA_R, R0
    e1 = math.exp(-a * T)
    e2 = math.exp(-2.0 * a * T)
    mR = th + (r0 - th) * e1
    vR = s * s / (2.0 * a) * (1.0 - e2)
    mI = th * T + (r0 - th) * (1.0 - e1) / a
    vI = s * s / (a * a) * (T - 2.0 * (1.0 - e1) / a + (1.0 - e2) / (2.0 * a))
    cRI = s * s / (2.0 * a * a) * (1.0 - e1) ** 2
    return mR, vR, mI, vI, cRI


def _simulate_variance(rng, n, Nt, dt):
    """Andersen QE scheme for the CIR variance; returns V_T and trapezoidal int V dt."""
    E = math.exp(-KAPPA * dt)
    c1 = SIGMA_V ** 2 * E * (1.0 - E) / KAPPA
    c2 = THETA * SIGMA_V ** 2 * (1.0 - E) ** 2 / (2.0 * KAPPA)
    psic = 1.5
    V = np.full(n, V0)
    IV = np.zeros(n)
    for _ in range(Nt):
        m = THETA + (V - THETA) * E
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        z = rng.standard_normal(n)
        u = rng.random(n)
        # quadratic branch
        pq = np.minimum(psi, psic)
        inv = 2.0 / pq
        b2 = inv - 1.0 + np.sqrt(inv * (inv - 1.0))
        aq = m / (1.0 + b2)
        Vq = aq * (np.sqrt(b2) + z) ** 2
        # exponential branch
        pe = np.maximum(psi, psic)
        p = (pe - 1.0) / (pe + 1.0)
        beta = (1.0 - p) / m
        q = np.maximum(1.0 - u, 1e-300)
        Ve = np.maximum(np.log((1.0 - p) / q), 0.0) / beta
        Vn = np.where(psi <= psic, Vq, Ve)
        IV += 0.5 * (V + Vn) * dt
        V = Vn
    return V, IV


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n_total = int(num_paths)

    VT = np.empty(n_total)
    IV = np.empty(n_total)
    chunk = 131072
    start = 0
    while start < n_total:
        n = min(chunk, n_total - start)
        v, iv = _simulate_variance(rng, n, Nt, dt)
        VT[start:start + n] = v
        IV[start:start + n] = iv
        start += n

    # Conditional (on variance path) log-asset structure
    M = (VT - V0 - KAPPA * THETA * T + KAPPA * IV) / SIGMA_V  # = int sqrt(V) dW2
    base = np.exp(RHO * M - 0.5 * RHO * RHO * IV)  # a / S0
    var_perp = (1.0 - RHO * RHO) * IV

    # Hull-White: (R_T, int R) jointly Gaussian, independent of (S, V)
    mR, vR, mI, vI, cRI = _hw_moments(T)
    bond = math.exp(-mI + 0.5 * vI)  # P(0,T) = E[exp(-I)]
    b = STRIKE * bond
    Sig = np.sqrt(var_perp + vI)

    functionals = {}
    for S0 in SPOTS:
        a = S0 * base
        d1 = (np.log(a / b) + 0.5 * Sig * Sig) / Sig
        d2 = d1 - Sig
        Y = a * _ncdf(d1) - b * _ncdf(d2)
        # control variate: E[a] = S0 (discounted asset is a martingale)
        Xc = a
        xm = Xc.mean()
        ym = Y.mean()
        vx = np.mean((Xc - xm) ** 2)
        beta_cv = np.mean((Xc - xm) * (Y - ym)) / vx if vx > 0 else 0.0
        price = ym - beta_cv * (xm - S0)
        functionals["price_S%d" % int(S0)] = float(price)

    # Terminal states for S0 = 100
    zx = rng.standard_normal(n_total)
    g1 = rng.standard_normal(n_total)
    g2 = rng.standard_normal(n_total)
    RT = mR + math.sqrt(vR) * g1
    I = mI + (cRI / math.sqrt(vR)) * g1 + math.sqrt(max(vI - cRI * cRI / vR, 0.0)) * g2
    ST = 100.0 * base * np.exp(-0.5 * var_perp + np.sqrt(var_perp) * zx) * np.exp(I)

    terminal = np.column_stack([ST, VT, RT])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in terminal.mean(axis=0)],
        "empirical_variance": [float(x) for x in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["functionals"])
    print(out["empirical_mean"])
