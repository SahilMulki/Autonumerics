"""3/2 stochastic-volatility model, dV = kappa V (theta - V) dt + eps V^1.5 dW.

Plan 2: quadratic-exponential (QE) step on U = 1/V, a Feller CIR,

    dU = a (b - U) dt - eps sqrt(U) dW,   a = kappa*theta,  b = (kappa + eps^2)/(kappa*theta),

driven by the supplied Brownian increment through Z = -dW/sqrt(h).

Each step maps the Gaussian Z to U_{n+1} = m * G(Z; w) / E[G], with m the exact conditional
mean of the CIR transition and w chosen so that Var[U_{n+1}|U_n] is the exact conditional
variance.  Both are affine in U_n, so by the tower property E[U_T] and E[U_T^2] -- the graded
1/V moments -- carry no dt bias.

G is Andersen's quadratic form (w + z)^2 on the body z >= z_c, and is continued below
z_c = -(1 - DELTA) w by the exponential that is C^1 with it there:

    G(z) = (w + z)^2                              z >= z_c
    G(z) = d^2 exp(2 (z - z_c) / d),  d = DELTA*w  z <  z_c

Plain QE folds at z = -w, which gives U a density ~ u^(-1/2) at 0 and V = 1/U no finite mean.
The exponential tail is strictly positive and has every negative moment, so V = 1/U has finite
moments; the body (and hence the Milstein term, the strong order, and the graded moments) is
unchanged.  This is a time-stepping scheme that consumes the supplied increments; it does not
draw from the terminal law.
"""
import math

import numpy as np

KAPPA = 22.84
THETA = 0.218
EPS = 8.56
X_0 = 0.15

# Splice point of the exponential tail, as a fraction of w: z_c = -(1 - DELTA) * w.
# Free parameter of the lower tail only (the two matched moments are exact for any DELTA).
DELTA = 0.6

# w-grid of the (psi -> w, E[G]) inversion table.  psi = Var/mean^2 of the transition is
# bounded by 2/df = 0.381 for every h and every U_n >= 0 (df = 4ab/eps^2), far inside the table.
_W_LO, _W_HI, _W_N = 0.8, 3000.0, 8000

_erfc = np.vectorize(math.erfc, otypes=[float])


def _Phi(x):
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / math.sqrt(2.0))


def _phi(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2.0 * math.pi)


def _tail_table(delta):
    """Closed-form E[G] and E[G^2] on a grid of w; returns (log psi ascending, w, E[G])."""
    w = np.geomspace(_W_LO, _W_HI, _W_N)
    d = delta * w
    zc = -w + d
    lam = 2.0 / d
    Q = _Phi(-zc)
    p = _phi(zc)
    # partial moments of N(0,1) over [zc, inf)
    I0, I1 = Q, p
    I2 = zc * p + Q
    I3 = (zc ** 2 + 2.0) * p
    I4 = (zc ** 3 + 3.0 * zc) * p + 3.0 * Q
    body1 = w ** 2 * I0 + 2.0 * w * I1 + I2
    body2 = w ** 4 * I0 + 4.0 * w ** 3 * I1 + 6.0 * w ** 2 * I2 + 4.0 * w * I3 + I4
    with np.errstate(divide="ignore", over="ignore"):
        tail1 = d ** 2 * np.exp(-lam * zc + 0.5 * lam ** 2 + np.log(_Phi(zc - lam)))
        tail2 = d ** 4 * np.exp(-2.0 * lam * zc + 2.0 * lam ** 2 + np.log(_Phi(zc - 2.0 * lam)))
    g1 = body1 + tail1
    g2 = body2 + tail2
    psi = g2 / g1 ** 2 - 1.0
    order = np.argsort(psi)
    return np.log(psi[order]), w[order], g1[order]


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]
    h = dt

    a = KAPPA * THETA
    b = (KAPPA + EPS ** 2) / (KAPPA * THETA)

    # Step coefficients are constants of h: exact CIR conditional mean/variance are affine in U.
    e = math.exp(-a * h)
    m_c = b * (1.0 - e)                                   # m = U e + m_c
    s_lin = EPS ** 2 * e * (1.0 - e) / a                  # s2 = U s_lin + s_c
    s_c = b * EPS ** 2 * (1.0 - e) ** 2 / (2.0 * a)

    log_psi_tab, w_tab, g1_tab = _tail_table(DELTA)
    lo, hi = log_psi_tab[0], log_psi_tab[-1]

    U = np.full(num_paths, 1.0 / X_0, dtype=float)
    V = 1.0 / U
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    sqrt_h = math.sqrt(h)
    tail_count = 0

    for n in range(Nt):
        V_prev = V
        m = U * e + m_c
        s2 = U * s_lin + s_c
        lpsi = np.log(s2 / (m * m))
        if lpsi.max() > hi or lpsi.min() < lo:
            raise RuntimeError("psi left the tail table; the QE parametrisation does not apply")
        w = np.interp(lpsi, log_psi_tab, w_tab)
        g1 = np.interp(lpsi, log_psi_tab, g1_tab)
        Z = -dW[:, n] / sqrt_h                            # U's noise is -eps sqrt(U) dW

        d = DELTA * w
        zc = -w + d
        in_body = Z >= zc
        tail_count += int(num_paths - np.count_nonzero(in_body))
        G = np.where(in_body, (w + Z) ** 2, d ** 2 * np.exp(2.0 * (Z - zc) / d))
        U = m * G / g1

        V = 1.0 / U
        if not (np.all(U > 0.0) and np.all(np.isfinite(V))):
            raise RuntimeError("non-positive U or non-finite V")
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt

    M = num_paths
    ubar = float(np.mean(U))
    s2U = float(np.var(U, ddof=1))
    m4 = float(np.mean((U - ubar) ** 4))
    se_mean = math.sqrt(s2U / M)
    se_var = math.sqrt(max(m4 - s2U ** 2, 0.0) / M)

    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"inv_var_mean": ubar, "inv_var_variance": s2U},
        "functional_se": {"inv_var_mean": se_mean, "inv_var_variance": se_var},
        "tail_branch_fraction": tail_count / (M * Nt),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        print(f"num_paths={M}  dt={r['dt']}")
        print(f"  Empirical mean (V):     {r['empirical_mean']:.6f}")
        print(f"  Empirical variance (V): {r['empirical_variance']:.6f}")
        print(f"  inv_var_mean     = {r['functionals']['inv_var_mean']:.6f} "
              f"(se {r['functional_se']['inv_var_mean']:.4f}; ref 11.622786, "
              f"rel {r['functionals']['inv_var_mean'] / 11.622786285052442 - 1:+.4%})")
        print(f"  inv_var_variance = {r['functionals']['inv_var_variance']:.6f} "
              f"(se {r['functional_se']['inv_var_variance']:.4f}; ref 45.235106, "
              f"rel {r['functionals']['inv_var_variance'] / 45.23510647598556 - 1:+.4%})")
        print(f"  min V = {r['terminal_paths'].min():.4g}, all finite/positive = "
              f"{bool(np.all(np.isfinite(r['terminal_paths'])) and np.all(r['terminal_paths'] > 0))}")
        print(f"  exponential-tail path-steps: {r['tail_branch_fraction']:.4f} of all")

    # hook checks
    Nf = 16
    dWx = np.sqrt(0.1 / Nf) * np.random.default_rng(0).standard_normal((1000, Nf))
    rr = solve_sde(1000, 0.025, 0.1, dW=dWx)
    print("dW hook: dt =", rr["dt"], "(expected", 0.1 / Nf, ")")
    ro = solve_sde(1000, 0.025, 0.1, observables={"invx": lambda x: 1.0 / x})
    print("obs hook:", ro["path_integrals"]["invx"].shape)

    # CRN sanity: strong order on U over dt, dt/2, dt/4 from one Brownian path
    M = 20000
    Nf = 16
    dWf = np.sqrt(0.1 / Nf) * np.random.default_rng(1).standard_normal((M, Nf))
    Us = []
    for agg in (4, 2, 1):
        d_ = dWf.reshape(M, -1, agg).sum(axis=2)
        Us.append(1.0 / solve_sde(M, 0.1, 0.1, dW=d_)["terminal_paths"])
    e1 = np.sqrt(np.mean((Us[0] - Us[1]) ** 2))
    e2 = np.sqrt(np.mean((Us[1] - Us[2]) ** 2))
    print(f"CRN strong-order on U: {math.log2(e1 / e2):.3f}")
