"""CV-TAU-D6: the moment-only BYPASS at degree 6. Conditional Monte Carlo plus a degree-6 polynomial control variate in tau, whose exact moments come from a 2x2 matrix exponential and need none of the law-building work above. The coefficients are estimated from the solver's own sample, which is what a solver can actually do -- probe B established that the degree cannot be chosen from data, so this rung is run at a fixed degree rather than an oracle one."""
import math

import numpy as np

# The statement's parameters, verbatim.
MU, X0 = 0.03, 1.0
R_HI, R_LO = 1.6, 2.4
SIG_LO, SIG_HI = 0.14, 0.46
A_RES = 0.08
KSTRIKE, TAU_LO, TAU_HI = 1.25, 0.50, 0.70

_P = (3.52624965998911e-02, 0.700383064443688, 6.37396220353165,
      33.912866078383, 112.079291497871, 221.213596169931, 220.206867912376)
_Q = (8.83883476483184e-02, 1.75566716318264, 16.064177579207,
      86.7807322029461, 296.564248779674, 637.333633378831,
      793.826512519948, 440.413735824752)


def _ncdf(z):
    """Standard normal CDF, vectorised (Hart). scipy is unavailable in the sandbox."""
    z = np.asarray(z, dtype=float)
    x = np.abs(z)
    e = np.exp(-0.5 * np.minimum(x, 40.0) ** 2)
    num = np.full_like(x, _P[0])
    for c in _P[1:]:
        num = num * x + c
    den = np.full_like(x, _Q[0])
    for c in _Q[1:]:
        den = den * x + c
    tail = np.where(x < 37.0, e * num / den, 0.0)
    return np.where(z >= 0.0, 1.0 - tail, tail)


def _res_norm():
    """``log E[e^{a U}]`` for U uniform on (0, 1)."""
    return math.log((math.exp(A_RES) - 1.0) / A_RES)


def _fwd(u, T):
    """The shocked forward ``X0 e^{mu T} Y(U)``; the shock is mean one."""
    return X0 * np.exp(MU * T + A_RES * np.asarray(u, dtype=float) - _res_norm())


def _sigma_total(tau, T):
    """``Sigma(tau)``: the integrated variance, affine in the occupation time."""
    return SIG_LO ** 2 * T + (SIG_HI ** 2 - SIG_LO ** 2) * np.asarray(tau, dtype=float)


def _bs(F, var):
    """``E[(X - K)^+]`` for a lognormal with forward F and total variance var."""
    F, var = np.broadcast_arrays(np.asarray(F, dtype=float),
                                 np.asarray(var, dtype=float))
    sd = np.sqrt(np.maximum(var, 0.0))
    out = np.maximum(F - KSTRIKE, 0.0).astype(float).copy()
    m = sd > 0.0
    if np.any(m):
        f_, s_ = F[m], sd[m]
        d1 = (np.log(f_ / KSTRIKE) + 0.5 * s_ * s_) / s_
        out[m] = f_ * _ncdf(d1) - KSTRIKE * _ncdf(d1 - s_)
    return out


def _sample_tau(n, T, rng):
    """Exact-in-law high-state occupation time: the sojourns, simulated exactly.

    No discretisation error at all -- the chain starts high, sojourns alternate
    Exp(R_HI) and Exp(R_LO), and the last one is truncated at T.
    """
    tau = np.zeros(n)
    t = np.zeros(n)
    hi = np.ones(n, dtype=bool)
    live = np.ones(n, dtype=bool)
    while np.any(live):
        i = np.nonzero(live)[0]
        rate = np.where(hi[i], R_HI, R_LO)
        end = np.minimum(t[i] + rng.exponential(1.0 / rate), T)
        tau[i] += np.where(hi[i], end - t[i], 0.0)
        t[i] = end
        hi[i] = ~hi[i]
        live[i] = t[i] < T
    return tau


def _occ_atom(T):
    """``P(tau = T)``: the chain never left the high state."""
    return math.exp(-R_HI * T)


def _occ_density(tau, T, nmax=400):
    """Density of the occupation time on ``(0, T)``, from the BARE DOUBLE SERIES.

    Condition on the number n of completed low-sojourns and on the state at T.  The two
    clocks run on disjoint wall time, so the contributions factor into a Gamma density in
    one variable times a Poisson probability in the other, and the sum over n is the
    series below.  Summed it is a modified Bessel expression, but numpy has no Bessel
    function and the sandbox has no scipy, so the series is what a solver here can write.
    """
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    s = float(T) - tau
    out = np.zeros_like(tau)
    m = (tau > 0.0) & (s > 0.0)
    if np.any(m):
        t_, s_ = tau[m], s[m]
        acc = np.zeros_like(t_)
        lg = [0.0, 0.0]                          # lg[k] = log k!
        for n in range(1, nmax + 1):
            while len(lg) <= n:
                lg.append(lg[-1] + math.log(len(lg)))
            la = (n * math.log(R_LO) + (n - 1) * np.log(s_) - R_LO * s_ - lg[n - 1]
                  + n * np.log(R_HI * t_) - R_HI * t_ - lg[n])
            lb = (n * math.log(R_HI) + (n - 1) * np.log(t_) - R_HI * t_ - lg[n - 1]
                  + (n - 1) * np.log(R_LO * s_) - R_LO * s_ - lg[n - 1])
            term = np.exp(la) + np.exp(lb)
            acc += term
            if n > 8 and np.all(term < 1e-18 * np.maximum(acc, 1e-300)):
                break
        out[m] = acc
    return out


def _gl(n, a, b):
    """Gauss-Legendre nodes and weights on [a, b]; 8 already reach 4e-16 here."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def _expm(A):
    """Matrix exponential by scaling and squaring with a Taylor series -- numpy only."""
    A = np.asarray(A, dtype=float)
    nrm = float(np.max(np.sum(np.abs(A), axis=1))) if A.size else 0.0
    s = max(0, int(np.ceil(np.log2(max(nrm, 1e-16)))) + 4)
    B = A / (2.0 ** s)
    E = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    for k in range(1, 32):
        term = term @ B / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def _occ_moments(T, kmax):
    """Exact ``E[tau^k]`` from the GENERATOR alone -- the law is never touched.

    `E[e^{th tau}] = e_hi^T exp(T(Q + th D)) 1`, and the k-th th-derivative at zero is the
    (0, k) block of the block-bidiagonal `exp(T B)`.  This is the bypass route.
    """
    Q = np.array([[-R_HI, R_HI], [R_LO, -R_LO]], dtype=float)
    D = np.array([[1.0, 0.0], [0.0, 0.0]])
    n = int(kmax) + 1
    B = np.zeros((2 * n, 2 * n))
    for k in range(n):
        B[2 * k:2 * k + 2, 2 * k:2 * k + 2] = Q
        if k + 1 < n:
            B[2 * k:2 * k + 2, 2 * k + 2:2 * k + 4] = D
    E = _expm(float(T) * B)
    one = np.ones(2)
    return [math.factorial(k) * float((E[0:2, 2 * k:2 * k + 2] @ one)[0]) for k in range(n)]


def _state(n, T, rng):
    """The two graded state components, exact in law: (X(T), tau(T))."""
    tau = _sample_tau(n, T, rng)
    S = _sigma_total(tau, T)
    logx = (math.log(X0) + MU * T - 0.5 * S + np.sqrt(S) * rng.standard_normal(n)
            + A_RES * rng.random(n) - _res_norm())
    return np.exp(logx), tau


def _pack(x, tau, hinge):
    tp = np.column_stack([x, tau])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0, ddof=1),
            "functionals": {"hinge": float(hinge)}}


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    deg = 6
    tau = _sample_tau(num_paths, T, rng)
    u = rng.random(num_paths)
    val = np.where((tau >= TAU_LO) & (tau <= TAU_HI),
                   _bs(_fwd(u, T), _sigma_total(tau, T)), 0.0)
    mom = _occ_moments(T, deg)
    B = np.column_stack([tau ** k - mom[k] for k in range(1, deg + 1)])
    # The variance-minimising coefficient is Cov(B, val) Var(B)^-1, which is the
    # regression WITH an intercept -- i.e. on sample-centred columns.  Regressing on the
    # uncentred columns instead (the first version here) is the no-intercept fit, and it
    # makes the bypass look weaker than it is.  Since this rung exists to put the entry's
    # central claim at risk, an error in that direction is the one that must not stand.
    Bc = B - B.mean(axis=0)
    beta, *_ = np.linalg.lstsq(Bc, val - val.mean(), rcond=None)
    x, tau2 = _state(num_paths, T, rng)
    return _pack(x, tau2, (val - B @ beta).mean())
