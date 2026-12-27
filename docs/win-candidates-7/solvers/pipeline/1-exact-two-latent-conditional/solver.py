"""Exact-transition solver with a two-latent conditional Monte Carlo hinge.

dX = mu X dt + sigma(t) X dW,  dV = sigma(t)^2 dt,  sigma piecewise constant on quarters,
sigma_k = sigma_lo + sigma_amp * theta_k, theta_k i.i.d. with density 10 t (1 - t^2)^4.

Terminal paths: exact log-step for X (consumes the supplied dW), exact running integral for V.
Hinge: E[exp(-A/a0) (X(1)-K)^+] = E[exp(-A/a0) G(A)], where G integrates out X and the
second-half volatilities (theta_3, theta_4); Monte Carlo remains over (theta_1, theta_2).
"""
import math

import numpy as np

MU = 0.03
SIG_LO = 0.10
SIG_AMP = 0.50
K_STRIKE = 1.45
A0 = 0.05
X0 = 1.0
NQ = 4

_A_LO, _A_HI = 0.005, 0.18          # exact range of A = (sigma_1^2 + sigma_2^2)/4
_G_CACHE = {}


def _phi(z):
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)).astype(float))


def _call_given_v(v):
    """E[(X(1)-K)^+ | V=v] with log X ~ N(mu - v/2, v)."""
    sv = np.sqrt(v)
    d1 = (MU - math.log(K_STRIKE) + 0.5 * v) / sv
    return math.exp(MU) * _phi(d1) - K_STRIKE * _phi(d1 - sv)


def _gauss_theta(n=32):
    x, W = np.polynomial.legendre.leggauss(n)
    th = 0.5 * (x + 1.0)
    w = 0.5 * W * 10.0 * th * (1.0 - th ** 2) ** 4
    s = (SIG_LO + SIG_AMP * th) ** 2
    return w, s


def _build_G(n_nodes=48):
    """Chebyshev interpolant of G(a) = E_B[C(a + B)], B = (sigma_3^2 + sigma_4^2)/4."""
    if "G" in _G_CACHE:
        return _G_CACHE["G"]
    w, s = _gauss_theta(32)
    wij = (w[:, None] * w[None, :]).ravel()
    bij = ((s[:, None] + s[None, :]) / 4.0).ravel()
    k = np.arange(n_nodes)
    xk = np.cos(np.pi * (2 * k + 1) / (2 * n_nodes))
    ak = 0.5 * (_A_HI + _A_LO) + 0.5 * (_A_HI - _A_LO) * xk
    yk = np.empty(n_nodes)
    for i, a in enumerate(ak):
        yk[i] = float(np.dot(wij, _call_given_v(a + bij)))
    coef = np.polynomial.chebyshev.chebfit(xk, yk, n_nodes - 1)
    _G_CACHE["G"] = coef
    return coef


def _eval_G(a, coef):
    x = (2.0 * a - (_A_HI + _A_LO)) / (_A_HI - _A_LO)
    return np.polynomial.chebyshev.chebval(x, coef)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    # Volatility block FIRST, always, so theta is identical for every Nt / with or without dW.
    u = rng.random((num_paths, NQ))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    sig = SIG_LO + SIG_AMP * theta                  # (N, 4)
    sig2 = sig ** 2

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    qlen = T / NQ
    X = np.full(num_paths, X0, dtype=float)
    V = np.zeros(num_paths)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    if obs:
        S = np.column_stack([X, V])
        prev_phi = {k: phi(S) for k, phi in obs.items()}

    for n in range(Nt):
        t0, t1 = n * dt, (n + 1) * dt
        I2 = np.zeros(num_paths)
        for q in range(NQ):
            ov = max(0.0, min(t1, (q + 1) * qlen) - max(t0, q * qlen))
            if ov > 0.0:
                I2 += ov * sig2[:, q]
        s_eff = np.sqrt(I2 / dt)
        X = X * np.exp(MU * dt - 0.5 * I2 + s_eff * dW[:, n])
        V = V + I2
        if obs:
            S = np.column_stack([X, V])
            for k, phi in obs.items():
                cur = phi(S)
                acc[k] += 0.5 * (prev_phi[k] + cur) * dt
                prev_phi[k] = cur

    terminal = np.column_stack([X, V])

    # Hinge: conditional on (theta_1, theta_2); X and (theta_3, theta_4) integrated out.
    A = 0.25 * (sig2[:, 0] + sig2[:, 1])
    g = np.exp(-A / A0) * _eval_G(A, _build_G())
    hinge = float(np.mean(g))
    hinge_se = float(np.std(g, ddof=1) / math.sqrt(num_paths))

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = dict(mX=1.030454533953517, vX=0.0987779221583569,
               mV=0.08860750360750361, vV=0.000681530445464428, hinge=0.008930359185239)
    for N in (400000, 100000):
        r = solve_sde(num_paths=N, dt=0.01, T=1.0, seed=42)
        m, v = r["empirical_mean"], r["empirical_variance"]
        print(f"N={N}: mean X,V = {m[0]:.6f}, {m[1]:.6f}   var X,V = {v[0]:.6f}, {v[1]:.6f}")
        print(f"   rel err mean X {m[0]/ref['mX']-1:+.2e} V {m[1]/ref['mV']-1:+.2e}; "
              f"var X {v[0]/ref['vX']-1:+.2e} V {v[1]/ref['vV']-1:+.2e}")
        h, se = r["functionals"]["hinge"], r["functional_se"]["hinge"]
        print(f"   hinge = {h:.10f}  se = {se:.3e} (rel {se/h:.2e})  vs ref {ref['hinge']:.10f} "
              f"(rel err {h/ref['hinge']-1:+.2e})")
        # sanity: plain path estimator and direct-quadrature check of G
        X1 = r["terminal_paths"][:, 0]
        th = np.sqrt(1 - (1 - np.random.default_rng(42).random((N, 4))) ** 0.2)
        A = 0.25 * ((SIG_LO + SIG_AMP * th[:, 0]) ** 2 + (SIG_LO + SIG_AMP * th[:, 1]) ** 2)
        plain = np.exp(-A / A0) * np.maximum(X1 - K_STRIKE, 0.0)
        print(f"   plain estimator {plain.mean():.6f} +- {plain.std(ddof=1)/math.sqrt(N):.2e}")
    w, s = _gauss_theta(32)
    wij = (w[:, None] * w[None, :]).ravel()
    bij = ((s[:, None] + s[None, :]) / 4.0).ravel()
    coef = _build_G()
    for a in (0.006, 0.05, 0.12, 0.17):
        direct = float(np.dot(wij, _call_given_v(a + bij)))
        print(f"   G({a}) cheb {_eval_G(np.array(a), coef):.12e} direct {direct:.12e}")

    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    rd = solve_sde(1000, 0.01, 1.0, dW=dWt)
    print("dW hook: dt =", rd["dt"], "hinge", rd["functionals"]["hinge"])
    ro = solve_sde(1000, 0.01, 1.0, observables={"x": lambda S: S[:, 0]})
    print("obs hook:", ro["path_integrals"]["x"].shape)
