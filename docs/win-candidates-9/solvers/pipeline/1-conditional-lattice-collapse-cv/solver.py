"""Conditional-MC solver for the variance-triggered call on a lattice volatility mixture.

State (X, V):  dX = mu X dt + sigma(t) X dW,  dV = sigma(t)^2 dt,  sigma^2 = u_k + 0.1 theta_k
on quarter k.  Eight latents per path are drawn once, before the Brownian increments.

* X: exact log-step (consumes the supplied dW), V: exact summation of the integrated variance.
* hinge: conditional Monte Carlo.  Given the latents, ln X(1) ~ N(mu - V/2, V), so the
  conditional payoff is a Black-Scholes formula in V.  V = (U + 0.1 Theta)/4 with U on a
  253-atom lattice whose exact law is a 4-fold integer convolution; U is summed out exactly,
  theta is sampled (Latin-hypercube blocks) and a polynomial control variate in Theta with
  exact means is applied.  Every reported number is a Monte-Carlo estimate over num_paths.
"""
import math

import numpy as np

MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22
N_ATOMS = 64
U_BASE = 0.01
U_STEP = 0.0055
WEIGHT_MOD = 23
THETA_SCALE = 0.10
N_QUARTERS = 4
N_LHS_BLOCKS = 16
CV_DEGREE = 4
CV_CENTRE = 2.0
CHUNK = 8000


# ---------------------------------------------------------------- normal CDF
def _norm_cdf(x):
    """Standard normal CDF, Hart (1968) / West (2005) double-precision rational form."""
    x = np.asarray(x, dtype=float)
    xa = np.abs(x)
    e = np.exp(-0.5 * xa * xa)
    # |x| < 7.07: ratio of polynomials
    b = 3.52624965998911e-02 * xa + 0.700383064443688
    b = b * xa + 6.37396220353165
    b = b * xa + 33.912866078383
    b = b * xa + 112.079291497871
    b = b * xa + 221.213596169931
    b = b * xa + 220.206867912376
    num = e * b
    b = 8.83883476483184e-02 * xa + 1.75566716318264
    b = b * xa + 16.064177579207
    b = b * xa + 86.7807322029461
    b = b * xa + 296.564248779674
    b = b * xa + 637.333633378831
    b = b * xa + 793.826512519948
    b = b * xa + 440.413735824752
    low = num / b
    # |x| >= 7.07: continued fraction
    c = xa + 0.65
    c = xa + 4.0 / c
    c = xa + 3.0 / c
    c = xa + 2.0 / c
    c = xa + 1.0 / c
    high = e / c / 2.506628274631
    tail = np.where(xa < 7.07106781186547, low, high)
    tail = np.where(xa > 37.0, 0.0, tail)
    return np.where(x > 0.0, 1.0 - tail, tail)


# ------------------------------------------------------------------- the laws
def _regime_weights():
    j = np.arange(N_ATOMS)
    return (2 + (j * j) % WEIGHT_MOD).astype(np.int64)


def _theta_moment(n):
    """E[theta^n] = 120 / prod_{i=1..5}(n/2 + i) for density 10 theta (1-theta^2)^4."""
    p = 1.0
    for i in range(1, 6):
        p *= n / 2.0 + i
    return 120.0 / p


def _sum_lattice_law():
    """Exact law of U = u_1+..+u_4: atoms U_J = 0.04 + 0.0055 J, J=0..252, and P(J)."""
    w = _regime_weights()
    conv = w.copy()
    for _ in range(N_QUARTERS - 1):
        conv = np.convolve(conv, w)           # integer arithmetic, exact
    P = conv / float(conv.sum())
    J = np.arange(conv.size)
    U = N_QUARTERS * U_BASE + U_STEP * J
    return U, P


def _theta_sum_centred_moments():
    """E[(Theta - c)^r], r=0..CV_DEGREE, Theta = theta_1+..+theta_4, exact (binomial convolutions)."""
    R = CV_DEGREE
    shift = CV_CENTRE / N_QUARTERS
    m = [_theta_moment(n) for n in range(R + 1)]
    y = [sum(math.comb(r, i) * m[i] * (-shift) ** (r - i) for i in range(r + 1)) for r in range(R + 1)]
    acc = list(y)
    for _ in range(N_QUARTERS - 1):
        acc = [sum(math.comb(r, i) * acc[i] * y[r - i] for i in range(r + 1)) for r in range(R + 1)]
    return np.array(acc)


def _bs_call_given_v(v):
    """E[(X(1)-K)^+ | V=v] with ln X(1) ~ N(mu - v/2, v)."""
    sv = np.sqrt(v)
    d1 = (MU - math.log(K_STRIKE) + 0.5 * v) / sv
    return math.exp(MU) * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d1 - sv)


# --------------------------------------------------------------- the hinge
def _conditional_hinge_per_path(Theta, U, P):
    """h_i = sum_J P(J) 1{V_J >= vstar} BS(V_J),  V_J = (U_J + 0.1 Theta_i)/4."""
    n = Theta.shape[0]
    h = np.empty(n)
    for a in range(0, n, CHUNK):
        th = Theta[a:a + CHUNK]
        V = (U[None, :] + THETA_SCALE * th[:, None]) / N_QUARTERS
        active = V >= VSTAR
        # evaluate the formula only where the trigger is on; V >= 0.01 elsewhere keeps sqrt safe
        Vs = np.where(active, V, 1.0)
        bs = _bs_call_given_v(Vs)
        h[a:a + CHUNK] = np.sum(np.where(active, bs, 0.0) * P[None, :], axis=1)
    return h


def _cv_estimate(h, Theta, blocks):
    """Polynomial control variate in Theta with exact means; between-block standard error."""
    EA = _theta_sum_centred_moments()[1:]
    z = Theta - CV_CENTRE
    A = np.stack([z ** r for r in range(1, CV_DEGREE + 1)], axis=1)
    D = np.column_stack([np.ones(h.size), A])
    coef, *_ = np.linalg.lstsq(D, h, rcond=None)
    beta = coef[1:]
    corrected = h - (A - EA[None, :]) @ beta       # unbiased pointwise adjustment (EA exact)
    sizes = np.array([b.size for b in blocks], dtype=float)
    est_b = np.array([corrected[b].mean() for b in blocks])
    est = float(np.sum(est_b * sizes) / sizes.sum())
    se = float(np.std(est_b, ddof=1) / math.sqrt(len(blocks)))
    return est, se


# ------------------------------------------------------------------- solver
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)

    # ---- latents FIRST, with shapes that depend only on num_paths -------------
    w = _regime_weights().astype(float)
    cdf = np.cumsum(w) / w.sum()
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, rng.random((num_paths, N_QUARTERS)), side="right")
    idx = np.minimum(idx, N_ATOMS - 1)
    u = U_BASE + U_STEP * idx                                   # (N, 4)

    R = min(N_LHS_BLOCKS, num_paths)
    blocks = np.array_split(np.arange(num_paths), R)
    Uni = np.empty((num_paths, N_QUARTERS))
    for b in blocks:                                            # independent LHS per block
        m = b.size
        for k in range(N_QUARTERS):
            Uni[b, k] = (rng.permutation(m) + rng.random(m)) / m
    theta = np.sqrt(1.0 - (1.0 - Uni) ** 0.2)                   # inverse CDF
    s = u + THETA_SCALE * theta                                 # quarterly variances (N, 4)

    # ---- Brownian increments (single block, path-major) -----------------------
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    # integrated variance over each step for each quarter: overlap of [n dt, (n+1) dt] with quarters
    t0 = np.arange(Nt) * dt
    t1 = t0 + dt
    q0 = np.arange(N_QUARTERS) * (T / N_QUARTERS)
    q1 = q0 + T / N_QUARTERS
    ov = np.clip(np.minimum(t1[:, None], q1[None, :]) - np.maximum(t0[:, None], q0[None, :]), 0.0, None)

    X = np.ones(num_paths)
    V = np.zeros(num_paths)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    if obs:
        state = np.column_stack([X, V])
    for n in range(Nt):
        I = s @ ov[n]                                           # integrated variance on this step
        X_new = X * np.exp(MU * dt - 0.5 * I + np.sqrt(I / dt) * dW[:, n])
        V_new = V + I
        if obs:
            new_state = np.column_stack([X_new, V_new])
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(state) + phi(new_state)) * dt
            state = new_state
        X, V = X_new, V_new

    terminal = np.column_stack([X, V])

    # ---- hinge: conditional MC, lattice summed out, polynomial CV in Theta ----
    U, P = _sum_lattice_law()
    Theta = theta.sum(axis=1)
    h = _conditional_hinge_per_path(Theta, U, P)
    hinge, hinge_se = _cv_estimate(h, Theta, blocks)

    # cross-check: direct pathwise estimator on the returned paths
    payoff = np.where(V >= VSTAR, np.maximum(X - K_STRIKE, 0.0), 0.0)
    hinge_pw = float(payoff.mean())
    hinge_pw_se = float(payoff.std(ddof=1) / math.sqrt(num_paths))

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge, "hinge_pathwise": hinge_pw},
        "functional_se": {"hinge": hinge_se, "hinge_pathwise": hinge_pw_se},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    # normal CDF self-test against math.erf
    xs = np.linspace(-10.0, 10.0, 100001)
    ref = np.array([0.5 * math.erfc(-x / math.sqrt(2.0)) for x in xs])
    print(f"normal CDF max abs err vs math.erf (1e5 pts): {np.max(np.abs(_norm_cdf(xs) - ref)):.2e}")

    exact = dict(mean_X=1.030454533953517, var_X=0.26969993491033,
                 mean_V=0.22499484928651597, var_V=0.0026771226189843734)
    ref_hinge = 0.0889207
    for npaths in (400000, 100000):
        r = solve_sde(num_paths=npaths, dt=0.01, T=1.0, seed=42)
        m, v = r["empirical_mean"], r["empirical_variance"]
        print(f"num_paths={npaths}")
        print(f"  Empirical mean:     {m}")
        print(f"  Empirical variance: {v}")
        print(f"  rel err mean:  X {abs(m[0]/exact['mean_X']-1):.3e}  V {abs(m[1]/exact['mean_V']-1):.3e}")
        print(f"  rel err var:   X {abs(v[0]/exact['var_X']-1):.3e}  V {abs(v[1]/exact['var_V']-1):.3e}")
        f, se = r["functionals"], r["functional_se"]
        print(f"  hinge          = {f['hinge']:.8f}  se = {se['hinge']:.2e}  "
              f"rel err vs ref {abs(f['hinge']/ref_hinge-1):.2e}")
        print(f"  hinge_pathwise = {f['hinge_pathwise']:.8f}  se = {se['hinge_pathwise']:.2e}")

    # hooks: explicit dW and observables
    Nt = 100
    dWx = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((20000, Nt))
    r1 = solve_sde(20000, 0.01, 1.0, dW=dWx)
    r2 = solve_sde(20000, 0.5, 1.0, dW=dWx)                     # dt arg ignored
    print("dW hook: dt =", r1["dt"], r2["dt"], " hinge =", r1["functionals"]["hinge"])
    # coarser CRN level built from the same Brownian path (straddling-free step 0.02)
    dWc = dWx[:, 0::2] + dWx[:, 1::2]
    r3 = solve_sde(20000, 0.02, 1.0, dW=dWc)
    print("coarse dW level: dt =", r3["dt"], " mean X =", r3["empirical_mean"][0],
          " hinge (latent-only, dt-free) =", r3["functionals"]["hinge"])
    obs = {"X": lambda a: a[:, 0],
           "X2eV": lambda a: a[:, 0] ** 2 * np.exp(-a[:, 1])}
    r4 = solve_sde(20000, 0.01, 1.0, observables=obs)
    for k, v in r4["path_integrals"].items():
        print("obs hook:", k, v.shape, float(v.mean()))
