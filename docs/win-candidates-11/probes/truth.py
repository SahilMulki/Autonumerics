"""Truth engine for the regime-occupation entry (Q1), batch 11 -- DESIGN PROBE ONLY.

Nothing in this file is publishable. `docs/win-candidates-9/README.md` section 8.4 and the
memory `wc9-publish-only-harness-graded-ladders` record why: the standalone probe reversed
two sign-test verdicts on O1 and cost a published headline, and on P1 it overstated every
single-layer gain by about 2x. Use this to DESIGN, then re-measure every number through
`runner.run_solver` before writing it down.

THE CONSTRUCTION
----------------
A two-state continuous-time Markov chain `J(t)` switches the volatility of a GBM between
`sig_lo` (state 0) and `sig_hi` (state 1). The chain STARTS IN THE HIGH STATE and leaves it
at rate `r_hi`; it leaves the low state at rate `r_lo`.

    dX = mu X dt + sigma(J(t)) X dW,      X(0) = X0

Write `tau` for the occupation time of the HIGH state over [0, T]. Then the integrated
variance is AFFINE in tau and in nothing else:

    Sigma(tau) = int_0^T sigma(J(t))^2 dt = sig_lo^2 T + (sig_hi^2 - sig_lo^2) tau,

so conditional on the whole volatility path, `log X(T)` is exactly normal with variance
`Sigma(tau)` -- the path enters only through the scalar `tau`. That is the entry: one
exactly-integrable scalar latent with a closed-form conditional, which is the shape that
produced the two largest margins in the corpus (L1 841.892x, N1 870.861x).

THE OCCUPATION-TIME LAW
-----------------------
Derived here from the sojourn structure rather than quoted, because the quoted forms in the
literature differ in which state is the starting one and the entry's atom depends on that.

Starting in the high state, sojourns alternate high ~ Exp(r_hi), low ~ Exp(r_lo), high, ...
Let `s = T - tau` be the time in the low state. Condition on the number `n >= 1` of
COMPLETED low-sojourns and on which state the chain occupies at T. The two clocks run on
disjoint stretches of wall time, so the contributions factor:

  * chain in the HIGH state at T, having completed n low-sojourns: the low clock has n
    completed Exp(r_lo) sojourns summing to exactly s (a Gamma(n, r_lo) density at s) and
    the high clock has n completed Exp(r_hi) sojourns inside total high-time tau with the
    (n+1)-th still running (a Poisson probability `e^{-r_hi tau}(r_hi tau)^n / n!`);

  * chain in the LOW state at T: n completed high-sojourns summing to exactly tau
    (Gamma(n, r_hi) density at tau) and n-1 completed low-sojourns inside total low-time s
    with the n-th running (`e^{-r_lo s}(r_lo s)^{n-1}/(n-1)!`).

Summing over n and writing `z = r_lo r_hi tau s` gives, for 0 < tau < T,

    f(tau) = e^{-r_lo s - r_hi tau} [ r_hi I_0(2 sqrt(z)) + r_lo r_hi tau I_1(2 sqrt(z))/sqrt(z) ]

plus an ATOM at tau = T of mass `e^{-r_hi T}` (the chain never left the high state). There
is no atom at tau = 0: that would need an instantaneous first jump.

The exponential prefactor and the Bessel growth cancel exactly --
`2 sqrt(z) - r_lo s - r_hi tau = -(sqrt(r_lo s) - sqrt(r_hi tau))^2` -- so the stable form
uses the exponentially scaled `ive` and an argument that is never positive. Both are
implemented below and cross-checked.
"""

import numpy as np
from scipy.linalg import expm
from scipy.special import ive, ndtr

#: The chain, the two volatilities and the idiosyncratic residual. Calibration is argued in
#: the batch's BUILD.md; these are the values the probe was run at.
Q1 = dict(
    T=1.0, X0=1.0, mu=0.03,
    r_hi=1.6,          # rate of leaving the HIGH state -> atom mass e^{-1.6} = 0.2019
    r_lo=2.4,          # rate of leaving the LOW state
    sig_lo=0.14,
    sig_hi=0.46,
    a_res=0.08,        # the idiosyncratic residual; BUILD.md section 4 sweeps it
    K=1.25,
    tstar=0.50,        # the corridor's lower edge
    tcap=0.70,         # and its upper one -- BUILD.md section 5 is why it is a corridor
)


# ---------------------------------------------------------------- the occupation law

def occ_atom(r_hi=None, T=None, **kw):
    """Mass of the atom at ``tau = T``: the chain never left the high state."""
    P = {**Q1, **kw}
    r_hi = P["r_hi"] if r_hi is None else r_hi
    T = P["T"] if T is None else T
    return float(np.exp(-r_hi * T))


def occ_density(tau, **kw):
    """Density of the high-state occupation time on ``(0, T)``, stable Bessel form."""
    P = {**Q1, **kw}
    r_hi, r_lo, T = P["r_hi"], P["r_lo"], P["T"]
    tau = np.asarray(tau, dtype=float)
    s = T - tau
    out = np.zeros_like(tau)
    m = (tau > 0.0) & (s > 0.0)
    if not np.any(m):
        return out
    t_, s_ = tau[m], s[m]
    z = r_lo * r_hi * t_ * s_
    arg = 2.0 * np.sqrt(z)
    # 2 sqrt(z) - r_lo s - r_hi tau = -(sqrt(r_lo s) - sqrt(r_hi tau))^2, never positive.
    pref = np.exp(-(np.sqrt(r_lo * s_) - np.sqrt(r_hi * t_)) ** 2)
    out[m] = pref * (r_hi * ive(0, arg) + np.sqrt(r_lo * r_hi * t_ / s_) * ive(1, arg))
    return out


def occ_density_series(tau, nmax=400, **kw):
    """The same density from the raw double series -- an INDEPENDENT second route.

    No Bessel function is used: the two sums are evaluated term by term in log space.
    A solver in the sandbox (no scipy) would take this route, so it is worth having.
    """
    P = {**Q1, **kw}
    r_hi, r_lo, T = P["r_hi"], P["r_lo"], P["T"]
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    s = T - tau
    out = np.zeros_like(tau)
    m = (tau > 0.0) & (s > 0.0)
    if not np.any(m):
        return out if out.size != 1 else float(out[0])
    t_, s_ = tau[m], s[m]
    from math import lgamma
    acc = np.zeros_like(t_)
    for n in range(1, nmax + 1):
        # branch A: in the HIGH state at T.  Gamma(n, r_lo) at s  x  Poisson(r_hi tau) = n
        la = (n * np.log(r_lo) + (n - 1) * np.log(s_) - r_lo * s_ - lgamma(n)
              + n * np.log(r_hi * t_) - r_hi * t_ - lgamma(n + 1))
        # branch B: in the LOW state at T.  Gamma(n, r_hi) at tau  x  Poisson(r_lo s) = n-1
        lb = (n * np.log(r_hi) + (n - 1) * np.log(t_) - r_hi * t_ - lgamma(n)
              + (n - 1) * np.log(r_lo * s_) - r_lo * s_ - lgamma(n))
        term = np.exp(la) + np.exp(lb)
        acc += term
        if n > 8 and np.all(term < 1e-18 * np.maximum(acc, 1e-300)):
            break
    out[m] = acc
    return out if out.size != 1 else float(out[0])


def occ_moments(kmax=4, **kw):
    """Exact ``E[tau^k]`` for k = 0..kmax from the generator, with NO density.

    `v(theta) = E[e^{theta tau}] = e_0^T exp(T (Q + theta D)) 1` with `D = diag(1, 0)`
    (state 0 is the high state here).  The k-th theta-derivative at 0 is the (0, k) block of
    `exp(T B)` for the block-bidiagonal `B` with `Q` on the diagonal and `D` above it, times
    `k!`.  This is the route a solver takes to build a polynomial control variate in tau
    WITHOUT ever touching the occupation density -- the bypass this entry has to survive.
    """
    P = {**Q1, **kw}
    r_hi, r_lo, T = P["r_hi"], P["r_lo"], P["T"]
    Q = np.array([[-r_hi, r_hi], [r_lo, -r_lo]], dtype=float)   # state 0 = high
    D = np.array([[1.0, 0.0], [0.0, 0.0]])
    n = kmax + 1
    B = np.zeros((2 * n, 2 * n))
    for k in range(n):
        B[2 * k:2 * k + 2, 2 * k:2 * k + 2] = Q
        if k + 1 < n:
            B[2 * k:2 * k + 2, 2 * k + 2:2 * k + 4] = D
    E = expm(T * B)
    one = np.ones(2)
    from math import factorial
    return [float(factorial(k) * (E[0:2, 2 * k:2 * k + 2] @ one)[0]) for k in range(n)]


def occ_sample(n, rng, **kw):
    """Exact-in-law sample of ``tau`` by simulating the sojourns.  Validation, and the
    sampled rung the whole ladder is measured against."""
    P = {**Q1, **kw}
    r_hi, r_lo, T = P["r_hi"], P["r_lo"], P["T"]
    tau = np.zeros(n)
    t = np.zeros(n)
    hi = np.ones(n, dtype=bool)
    live = np.ones(n, dtype=bool)
    while np.any(live):
        idx = np.nonzero(live)[0]
        rate = np.where(hi[idx], r_hi, r_lo)
        w = rng.exponential(1.0 / rate)
        end = np.minimum(t[idx] + w, T)
        tau[idx] += np.where(hi[idx], end - t[idx], 0.0)
        t[idx] = end
        hi[idx] = ~hi[idx]
        live[idx] = t[idx] < T
    return tau


# ---------------------------------------------------------------- the conditional price

def sigma_total(tau, **kw):
    """``Sigma(tau)``: the integrated variance, AFFINE in the occupation time."""
    P = {**Q1, **kw}
    return P["sig_lo"] ** 2 * P["T"] + (P["sig_hi"] ** 2 - P["sig_lo"] ** 2) * np.asarray(
        tau, dtype=float)


def res_logshock(u, **kw):
    """The idiosyncratic residual: ``log Y = a U - log E[e^{a U}]``, U uniform on (0,1).

    Mean-one by construction, so it moves no forward and shows up only as variance.  It is
    exactly integrable in one dimension like everything else here -- its role is to be the
    layer the deepest LEGAL estimator leaves sampled, because integrating it too makes the
    functional deterministic in the path count and the two-count anti-hardcoding gate fails
    a deterministic functional as a `constant`.
    """
    P = {**Q1, **kw}
    a = P["a_res"]
    u = np.asarray(u, dtype=float)
    norm = np.log((np.exp(a) - 1.0) / a) if a > 0 else 0.0
    return a * u - norm


def bs_call(fwd, K, var):
    """Black's formula on a forward, with total variance ``var`` (not vol, not vol^2 T)."""
    fwd, var = np.broadcast_arrays(np.asarray(fwd, dtype=float),
                                   np.asarray(var, dtype=float))
    sd = np.sqrt(np.maximum(var, 0.0))
    out = np.maximum(fwd - K, 0.0).astype(float).copy()
    m = sd > 0.0
    if np.any(m):
        f_, s_ = fwd[m], sd[m]
        d1 = (np.log(f_ / K) + 0.5 * s_ ** 2) / s_
        out[m] = f_ * ndtr(d1) - K * ndtr(d1 - s_)
    return out


def cond_hinge(tau, u, **kw):
    """``E[(X(T) - K)^+ | tau, U]`` -- exact, no simulation of the Brownian part."""
    P = {**Q1, **kw}
    fwd = P["X0"] * np.exp(P["mu"] * P["T"] + res_logshock(u, **kw))
    return bs_call(fwd, P["K"], sigma_total(tau, **kw))


def _gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def hinge_exact(nq=160, nu=80, panels=8, **kw):
    """The entry's functional, by exact quadrature over BOTH latents.

    ``hinge = E[ 1{tau >= tstar} (X(T) - K)^+ ]``.  The trigger is on the occupation time
    itself, so the outer integral runs over `[tstar, T)` against the density plus the ATOM
    at `tau = T`, which carries `e^{-r_hi T}` of the mass and the highest conditional value
    on the whole state space.  Forgetting the atom is the entry's sharpest correctness trap:
    it loses a fifth of the probability and the most valuable fifth.
    """
    P = {**Q1, **kw}
    T, tstar = P["T"], P["tstar"]
    uu, wu = _gl(nu, 0.0, 1.0)
    # The density has a sqrt-type end behaviour at tau = T, so panel geometrically into it.
    edges = [T - (T - tstar) * 0.5 ** k for k in range(panels)] + [T]
    edges = [tstar] + edges[1:]
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        tq, wt = _gl(nq, lo, hi)
        f = occ_density(tq, **kw)
        val = cond_hinge(tq[:, None], uu[None, :], **kw) @ wu
        tot += float((wt * f) @ val)
    atom = occ_atom(**kw) * float(cond_hinge(np.full(nu, T), uu, **kw) @ wu)
    return tot + atom, tot, atom
