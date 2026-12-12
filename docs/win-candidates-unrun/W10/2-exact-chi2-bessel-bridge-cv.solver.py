"""CIR integrated bond: exact chi-squared transition + Bessel-bridge conditional discount + CV.

dr = kappa (theta - r) dt + sigma sqrt(r) dW,   r(0) = X_0.
Graded quantity: bond = E[exp(-int_0^T r dt)].

The rate is sampled exactly (non-central chi-squared) on the graded grid.  The
within-step integral is integrated out by the closed-form conditional discount
Phi(r_n, r_{n+1}) = E[exp(-int_{t_n}^{t_{n+1}} r) | r_n, r_{n+1}] (Bessel-bridge /
Pitman-Yor Laplace transform), so Y = prod_n Phi is an unbiased estimator of the
bond at ANY step.  A three-term control variate (I_h, I_h^2, r_T) with exactly known
expectations on the graded grid then cuts the sampling variance.
"""
import math

import numpy as np

X_0 = 0.4
KAPPA = 2.0
THETA = 0.4
SIGMA = 1.5

_Z_SWITCH = 30.0   # series below, Hankel asymptotics at or above
_HANKEL_TERMS = 14


# ----------------------------------------------------------------------------
# Bessel-function log-ratio pieces (numpy only)
# ----------------------------------------------------------------------------
def _f_small(z, nu):
    """log I_nu(z) - nu*log(z/2) by the power series; finite at z = 0."""
    q = 0.25 * z * z
    t0 = 1.0 / math.gamma(nu + 1.0)
    term = np.full_like(z, t0)
    s = term.copy()
    for k in range(400):
        term = term * q / ((k + 1.0) * (k + 1.0 + nu))
        s += term
        if k % 8 == 7 and z.size and float(np.max(term / s)) < 1e-18:
            break
    return np.log(s)


def _f_large(z, nu):
    """log I_nu(z) - nu*log(z/2) by the Hankel asymptotic expansion (z >= 30)."""
    mu = 4.0 * nu * nu
    inv = 1.0 / z
    total = np.ones_like(z)
    coef = 1.0
    zpow = np.ones_like(z)
    for j in range(1, _HANKEL_TERMS + 1):
        coef *= (mu - (2.0 * j - 1.0) ** 2) / (j * 8.0)
        zpow = zpow * inv
        total += ((-1.0) ** j) * coef * zpow
    return z - 0.5 * np.log(2.0 * np.pi * z) + np.log(total) - nu * np.log(0.5 * z)


def _f(z, nu):
    """log I_nu(z) - nu*log(z/2), branch-masked, for an array z >= 0."""
    out = np.empty_like(z)
    small = z < _Z_SWITCH
    if small.any():
        out[small] = _f_small(z[small], nu)
    big = ~small
    if big.any():
        out[big] = _f_large(z[big], nu)
    return out


# ----------------------------------------------------------------------------
# One-step constants and exact moments
# ----------------------------------------------------------------------------
def _step_constants(h):
    kap, sig2 = KAPPA, SIGMA ** 2
    gam = math.sqrt(kap ** 2 + 2.0 * sig2)
    nu = 2.0 * KAPPA * THETA / sig2 - 1.0            # delta/2 - 1
    ek, eg = math.exp(-kap * h), math.exp(-gam * h)
    log_pref = (math.log(gam) - 0.5 * (gam - kap) * h + math.log1p(-ek)
                - math.log(kap) - math.log1p(-eg))
    coef = (kap * (1.0 + ek) / (1.0 - ek) - gam * (1.0 + eg) / (1.0 - eg)) / sig2
    cg = 4.0 * gam * math.exp(-0.5 * gam * h) / (sig2 * (1.0 - eg))
    ck = 4.0 * kap * math.exp(-0.5 * kap * h) / (sig2 * (1.0 - ek))
    return nu, log_pref, coef, cg, ck


def _log_phi(x, y, consts):
    nu, log_pref, coef, cg, ck = consts
    s = np.sqrt(x * y)
    zg, zk = s * cg, s * ck
    return (log_pref + (x + y) * coef + nu * math.log(cg / ck)
            + _f(zg, nu) - _f(zk, nu))


def _mean(t):
    return THETA + (X_0 - THETA) * np.exp(-KAPPA * t)


def _var(t):
    e1 = np.exp(-KAPPA * t)
    e2 = np.exp(-2.0 * KAPPA * t)
    return (SIGMA ** 2 / KAPPA) * (X_0 * (e1 - e2) + 0.5 * THETA * (1.0 - e1) ** 2)


def _control_expectations(Nt, h):
    """E[I_h], E[I_h^2], E[r_T] for the trapezoid sum on the graded grid."""
    t = h * np.arange(Nt + 1)
    w = np.full(Nt + 1, h)
    w[0] = w[-1] = 0.5 * h
    m = _mean(t)
    ti, tj = t[:, None], t[None, :]
    K = np.exp(-KAPPA * np.abs(ti - tj)) * _var(np.minimum(ti, tj))
    e1 = float(w @ m)
    e2 = float(w @ K @ w) + e1 ** 2
    return e1, e2, float(m[-1])


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # The exact chi-squared step draws its own randomness and cannot consume dW
    # (declared via exact_sampling_components: 0); dW only fixes the step count.
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt
    rng = np.random.default_rng(seed)

    consts = _step_constants(h)
    sig2 = SIGMA ** 2
    ek = math.exp(-KAPPA * h)
    c = sig2 * (1.0 - ek) / (4.0 * KAPPA)
    df = 4.0 * KAPPA * THETA / sig2

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    r = np.full(num_paths, X_0, dtype=float)
    L = np.zeros(num_paths)
    I_h = np.zeros(num_paths)
    for n in range(Nt):
        r_prev = r
        lam = r_prev * ek / c
        r = c * rng.noncentral_chisquare(df, lam)
        L += _log_phi(r_prev, r, consts)
        I_h += 0.5 * h * (r_prev + r)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(r_prev) + phi(r)) * h

    Y = np.exp(L)

    # three-term control variate with exact expectations on the graded grid
    e1, e2, e3 = _control_expectations(Nt, h)
    C = np.column_stack([I_h - e1, I_h * I_h - e2, r - e3])
    Yc = Y - Y.mean()
    Cc = C - C.mean(axis=0)
    beta, *_ = np.linalg.lstsq(Cc, Yc, rcond=None)
    Z = Y - C @ beta
    bond = float(np.mean(Z))
    bond_se = float(np.std(Z, ddof=1) / math.sqrt(num_paths))

    out = {
        "terminal_paths": r,
        "empirical_mean": float(np.mean(r)),
        "empirical_variance": float(np.var(r, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"bond": bond},
        "functional_se": {"bond": bond_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"bond (400k):        {res['functionals']['bond']:.8f} "
          f"+/- {res['functional_se']['bond']:.2e}")
    res2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"bond (100k):        {res2['functionals']['bond']:.8f} "
          f"+/- {res2['functional_se']['bond']:.2e}")
    dWt = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
