"""Exact lognormal step + conditional Monte Carlo hinge with a polynomial control variate.

dX = mu X dt + sigma(t) X dW,  dV = sigma(t)^2 dt, sigma piecewise constant on four quarters
with sigma_k = sigma_base + sigma_amp * theta_k, theta_k i.i.d. per path (density 10 t (1-t^2)^4).

* X is stepped with the exact conditional law given the supplied increment (consumes dW).
* V is accumulated exactly (integrated variance over each step).
* hinge = E[(X(1)-K)^+] is estimated by averaging the Black-Scholes conditional expectation
  C(V) over the simulated V, with a degree-P polynomial-in-V control variate whose
  expectations are exact rationals in the theta moments.
"""
import math
from fractions import Fraction

import numpy as np

MU = 0.03
SIGMA_BASE = 0.10
SIGMA_AMP = 0.50
X0 = 1.0
V0 = 0.0
K_STRIKE = 1.8
NQ = 4
CV_DEGREE = 6
CV_SCALE = 0.1

_erfc = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(z):
    return _erfc(-z / math.sqrt(2.0)).astype(float) * 0.5


def _theta_moment(m):
    # E[theta^m] = 3840 / ((m+2)(m+4)(m+6)(m+8)(m+10))
    return Fraction(3840, (m + 2) * (m + 4) * (m + 6) * (m + 8) * (m + 10))


def _binom(n, k):
    return math.comb(n, k)


def _v_moments(T, P):
    """Exact E[V^p], p = 0..P, as Fractions (V = (T/4) * sum_k s_k^2, 4 i.i.d. quarters)."""
    h = Fraction(T) / NQ
    b = Fraction(SIGMA_BASE)
    a = Fraction(SIGMA_AMP)
    # moments of q = h * (b + a*theta)^2
    eq = []
    for j in range(P + 1):
        s = Fraction(0)
        for i in range(2 * j + 1):
            ti = Fraction(1) if i == 0 else _theta_moment(i)
            s += _binom(2 * j, i) * b ** (2 * j - i) * a ** i * ti
        eq.append(h ** j * s)
    # start from the moments of one quarter, convolve 3 more times
    cur = list(eq)
    for _ in range(NQ - 1):
        nxt = []
        for p in range(P + 1):
            nxt.append(sum(_binom(p, j) * cur[j] * eq[p - j] for j in range(p + 1)))
        cur = nxt
    return cur


def _u_moments(T, P):
    """E[u^p], u = (V - m)/scale, p = 0..P, exact then converted to float; also returns m."""
    ev = _v_moments(T, P)
    m = float(ev[1])
    mF = Fraction(m)
    sc = Fraction(CV_SCALE)
    out = []
    for p in range(P + 1):
        s = sum(_binom(p, j) * ev[j] * (-mF) ** (p - j) for j in range(p + 1))
        out.append(float(s / sc ** p))
    return m, out


def _cond_hinge(V, T):
    """E[(X(T)-K)^+ | V] with log X(T) | V ~ N(log X0 + mu T - V/2, V)."""
    sv = np.sqrt(V)
    d1 = (math.log(X0 / K_STRIKE) + MU * T + 0.5 * V) / sv
    d2 = d1 - sv
    return X0 * math.exp(MU * T) * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)


def _overlap_matrix(Nt, dt, T):
    """(Nt, 4) matrix: length of [t_n, t_{n+1}] inside quarter k."""
    t = np.arange(Nt + 1) * dt
    edges = np.linspace(0.0, T, NQ + 1)
    lo = np.maximum(t[:-1, None], edges[None, :-1])
    hi = np.minimum(t[1:, None], edges[None, 1:])
    return np.clip(hi - lo, 0.0, None)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    theta_rng, bm_rng = np.random.default_rng(seed).spawn(2)
    # theta is drawn first and unconditionally, so it never depends on dt or on dW.
    U = theta_rng.random((num_paths, NQ))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    s2 = (SIGMA_BASE + SIGMA_AMP * theta) ** 2          # (num_paths, 4)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = math.sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt

    ov = _overlap_matrix(Nt, dt, T)                      # (Nt, 4)

    X = np.full(num_paths, X0, dtype=float)
    V = np.full(num_paths, V0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        v_n = s2 @ ov[n]                                  # exact integrated variance on the step
        sig_eff = np.sqrt(v_n / dt)
        if obs:
            state_prev = np.column_stack((X, V))
        X = X * np.exp(MU * dt - 0.5 * v_n + sig_eff * dW[:, n])
        V = V + v_n
        if obs:
            state = np.column_stack((X, V))
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(state_prev) + phi(state)) * dt

    terminal = np.column_stack((X, V))

    # --- hinge: conditional MC on V + polynomial control variate ---------------------------
    c = _cond_hinge(V, T)
    P = CV_DEGREE
    m, eu = _u_moments(T, P)
    u = (V - m) / CV_SCALE
    Z = np.column_stack([u ** p - eu[p] for p in range(1, P + 1)])
    Zc = Z - Z.mean(axis=0)
    beta, *_ = np.linalg.lstsq(Zc, c - c.mean(), rcond=None)
    adj = c - Z @ beta
    hinge = float(np.mean(adj))
    se = float(np.std(adj, ddof=P + 1) / math.sqrt(num_paths))

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in np.mean(terminal, axis=0)],
        "empirical_variance": [float(x) for x in np.var(terminal, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time

    ref = 0.0054655075565672
    for npaths in (400000, 100000):
        t0 = time.time()
        r = solve_sde(num_paths=npaths, dt=0.01, T=1.0, seed=42)
        print(f"--- num_paths={npaths}  ({time.time() - t0:.1f}s)")
        print(f"Empirical mean:     {r['empirical_mean']}")
        print(f"Empirical variance: {r['empirical_variance']}")
        h, se = r["functionals"]["hinge"], r["functional_se"]["hinge"]
        print(f"hinge = {h:.10e}  se = {se:.3e}  rel_err = {(h - ref) / ref:+.3e}  z = {(h - ref) / se:+.2f}")
        crude = np.mean(np.maximum(r["terminal_paths"][:, 0] - K_STRIKE, 0.0))
        print(f"crude payoff average = {crude:.6e}")
    print("exact: mean 1.030454533953517, 0.08860750360750361; "
          "var 0.09877792215835589, 0.000681530445464428")

    # hook checks
    n, nt = 2000, 100
    dW = math.sqrt(1.0 / nt) * np.random.default_rng(0).standard_normal((n, nt))
    print("dW hook dt:", solve_sde(n, 0.01, 1.0, dW=dW)["dt"])
    r = solve_sde(n, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", r["path_integrals"]["x"].shape)
    # CRN consistency: same theta, coarse vs fine dW from one path
    nf = 400
    dWf = math.sqrt(1.0 / nf) * np.random.default_rng(1).standard_normal((n, nf))
    dWc = dWf.reshape(n, 100, 4).sum(axis=2)
    a = solve_sde(n, 0.01, 1.0, dW=dWc)["terminal_paths"]
    b = solve_sde(n, 0.0025, 1.0, dW=dWf)["terminal_paths"]
    print("CRN max |dX|, |dV|:", np.abs(a - b).max(axis=0))
    # P = 5, 6, 7 stability
    for P in (5, 6, 7):
        CV_DEGREE = P
        rr = solve_sde(400000, 0.01, 1.0, seed=7)
        print(f"P={P} seed=7 hinge={rr['functionals']['hinge']:.10e} se={rr['functional_se']['hinge']:.2e}")
