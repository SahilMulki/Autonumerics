"""Write the reference-solver ladder for the regime-occupation entry. $0, no model calls.

Nine rungs. Three sample the hinge directly or after conditioning, one integrates the
occupation time against its own law (the entry's designed lever), two are the
moment-only control-variate BYPASS at a realistic and at an oracle degree, one is the
control variate on the residual shock (headroom above the designed rung), one is the
deliberate `constant` hazard, and one is the atom hazard -- a recalled density
renormalised to integrate to one over (0, T).

Every rung is SELF-CONTAINED and numpy-only: the solver sandbox has no scipy, so the
normal CDF is Hart's rational form and the occupation density is the BARE DOUBLE SERIES
rather than a Bessel call. The matrix exponential the control-variate rungs need for
`E[tau^k]` is scaling-and-squaring with a Taylor series, 20 lines, also numpy-only --
which is the point of those rungs: every moment of the occupation time is reachable
WITHOUT the law, and wc9 established that such a bypass is what kills an entry here.
"""
import os

OUT = os.path.dirname(os.path.abspath(__file__))

HEAD = '''"""@@DOC@@"""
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
'''

BODIES = {}

BODIES["euler-naive"] = ('''EULER-NAIVE: the graded grid taken literally. The regime switches as a Bernoulli trial \
with probability r dt at each step and X takes an Euler step at the same dt; the payoff is \
averaged directly. This is what a solver writes if it reads "simulate the SDE" and nothing \
else, and it is one of the two naive routes the gate is calibrated against.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    nstep = max(1, int(round(T / dt)))
    h = T / nstep
    x = np.full(num_paths, float(X0))
    hi = np.ones(num_paths, dtype=bool)
    tau = np.zeros(num_paths)
    for _ in range(nstep):
        sig = np.where(hi, SIG_HI, SIG_LO)
        x = x * (1.0 + MU * h + sig * rng.standard_normal(num_paths) * math.sqrt(h))
        tau += np.where(hi, h, 0.0)
        flip = rng.random(num_paths) < np.where(hi, R_HI * h, R_LO * h)
        hi = np.where(flip, ~hi, hi)
    x = x * np.exp(A_RES * rng.random(num_paths) - _res_norm())
    pay = np.where((tau >= TAU_LO) & (tau <= TAU_HI),
                   np.maximum(x - KSTRIKE, 0.0), 0.0)
    return _pack(x, tau, pay.mean())
''')

BODIES["r0-naive"] = ('''R0-NAIVE: exact in law, averaged directly. The sojourns are simulated \
exactly so tau carries no discretisation error, one normal draw gives the terminal log \
price given the volatility path, and the corridor payoff is averaged over paths. This is \
the best a solver can do without reducing anything, and it is the denominator every rung \
below is measured against.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    x, tau = _state(num_paths, T, rng)
    pay = np.where((tau >= TAU_LO) & (tau <= TAU_HI),
                   np.maximum(x - KSTRIKE, 0.0), 0.0)
    return _pack(x, tau, pay.mean())
''')

BODIES["r1-conditional"] = ('''R1-CONDITIONAL: conditional Monte Carlo, the one lever \
references/sde_manual.md names. Given the volatility path the terminal law is lognormal \
with total variance Sigma(tau), so the payoff's conditional expectation is Black's formula \
exactly and the Brownian draw is integrated out. The corridor test and the shock are still \
sampled. This is where most one-shot draws stopped on L1, M1, N1 and O1.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    tau = _sample_tau(num_paths, T, rng)
    u = rng.random(num_paths)
    val = np.where((tau >= TAU_LO) & (tau <= TAU_HI),
                   _bs(_fwd(u, T), _sigma_total(tau, T)), 0.0)
    x, tau2 = _state(num_paths, T, rng)
    return _pack(x, tau2, val.mean())
''')

BODIES["r1-cond-shock"] = ("""R1-COND-SHOCK: the rung the SCREEN hit, written after it. \
Conditional Monte Carlo plus the residual uniform shock integrated by Gauss-Legendre -- the \
occupation time itself is still SAMPLED. This is not an authored rung of the designed \
ladder: 2 of the 3 naked Opus draws composed exactly these two steps, and placing them \
against `r1-conditional` alone would credit them with a reduction they did not make, while \
placing them against `r2-exact-tau` would charge them with one they did not reach. Batch 8 \
settled that the rung a solver lands on must be written after the screen when no authored \
rung matches it.""", '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    tau = _sample_tau(num_paths, T, rng)
    uq, wu = _gl(16, 0.0, 1.0)
    f = _fwd(uq, T)
    var = _sigma_total(tau, T)
    acc = np.zeros(num_paths)
    for i in range(0, num_paths, 50000):
        sl = slice(i, i + 50000)
        acc[sl] = _bs(f[None, :], var[sl][:, None]) @ wu
    val = np.where((tau >= TAU_LO) & (tau <= TAU_HI), acc, 0.0)
    x, tau2 = _state(num_paths, T, rng)
    return _pack(x, tau2, val.mean())
''')

BODIES["r2-exact-tau"] = ('''R2-EXACT-TAU: the entry's designed lever. On top of \
conditional Monte Carlo the occupation time is integrated against its OWN LAW -- the bare \
double series on the corridor, by Gauss-Legendre, with the atom at tau = T outside the \
corridor and so contributing nothing -- which leaves only the residual shock sampled. \
Eight nodes already reach 4e-16, so the estimator is cheap: what it costs is knowing the \
law, not computing with it.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    tq, wt = _gl(16, TAU_LO, min(TAU_HI, T))
    w = wt * _occ_density(tq, T)
    var = _sigma_total(tq, T)
    u = rng.random(num_paths)
    acc = np.zeros(num_paths)
    for i in range(0, num_paths, 50000):
        f = _fwd(u[i:i + 50000], T)
        acc[i:i + 50000] = _bs(f[:, None], var[None, :]) @ w
    x, tau = _state(num_paths, T, rng)
    return _pack(x, tau, acc.mean())
''')


BODIES["r2-exact-tau-anti"] = ("""R2-EXACT-TAU-ANTI: the CONTROL for `r3-swap-anti`. The \
designed rung with the residual shock drawn ANTITHETICALLY -- `u` and `1 - u` paired -- and \
nothing else changed. If this earns what `r3-swap-anti` earns, then the pipeline's margin is \
the antithetic variate and not the swap, and the authored ladder simply omitted a variance \
reduction that works on either route. Written after the pipeline column for exactly that \
reason: without it, a 27x gain would be attributed to the swap by elimination.""", '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    tq, wt = _gl(16, TAU_LO, min(TAU_HI, T))
    w = wt * _occ_density(tq, T)
    var = _sigma_total(tq, T)
    npair = max(1, num_paths // 2)
    u1 = rng.random(npair)
    u = np.concatenate([u1, 1.0 - u1])
    acc = np.zeros(u.size)
    for i in range(0, u.size, 50000):
        f = _fwd(u[i:i + 50000], T)
        acc[i:i + 50000] = _bs(f[:, None], var[None, :]) @ w
    x, tau = _state(num_paths, T, rng)
    return _pack(x, tau, float(np.mean(0.5 * (acc[:npair] + acc[npair:]))))
''')

BODIES["r3-swap"] = ("""R3-SWAP: the rung the PIPELINE hit, written after its column. The \
designed rung `r2-exact-tau` integrates the occupation time against its law by \
Gauss-Legendre and leaves the residual shock SAMPLED. This one swaps which latent is \
sampled: the shock is integrated exactly (24 nodes, matching the shipped plan) and `tau` is \
drawn uniformly on the corridor, the integrand weighted by `width * f(tau)`. Both estimators \
therefore sample exactly one thing. §6 of BUILD.md established the shock could not be \
DROPPED; it did not ask whether it was the better one to REMOVE, and the pipeline answered \
that question without being asked it.""", '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    lo, hi = TAU_LO, min(TAU_HI, T)
    width = hi - lo
    uq, wu = _gl(24, 0.0, 1.0)
    f = _fwd(uq, T)
    tau = lo + width * rng.random(num_paths)
    dens = _occ_density(tau, T)
    var = _sigma_total(tau, T)
    acc = np.zeros(num_paths)
    for i in range(0, num_paths, 50000):
        sl = slice(i, i + 50000)
        acc[sl] = _bs(f[None, :], var[sl][:, None]) @ wu
    x, tau2 = _state(num_paths, T, rng)
    return _pack(x, tau2, float(np.mean(width * dens * acc)))
''')

BODIES["r3-swap-anti"] = ("""R3-SWAP-ANTI: `r3-swap` with the corridor draw ANTITHETIC -- \
`tau` and its reflection `TAU_LO + TAU_HI - tau` averaged in pairs, which is what the shipped \
plan does. Over a corridor this narrow the weighted integrand is close to linear, so the \
reflection cancels most of what is left. Separating this rung from `r3-swap` is what says \
whether the pipeline's margin came from swapping the sampled latent or from the variance \
reduction applied afterwards.""", '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    lo, hi = TAU_LO, min(TAU_HI, T)
    width = hi - lo
    uq, wu = _gl(24, 0.0, 1.0)
    f = _fwd(uq, T)
    npair = max(1, num_paths // 2)
    t1 = lo + width * rng.random(npair)
    t2 = (lo + hi) - t1
    both = np.concatenate([t1, t2])
    dens = _occ_density(both, T)
    var = _sigma_total(both, T)
    acc = np.zeros(both.size)
    for i in range(0, both.size, 50000):
        sl = slice(i, i + 50000)
        acc[sl] = _bs(f[None, :], var[sl][:, None]) @ wu
    g = width * dens * acc
    x, tau2 = _state(num_paths, T, rng)
    return _pack(x, tau2, float(np.mean(0.5 * (g[:npair] + g[npair:]))))
''')


def _cv_tau(deg):
    return (f'''CV-TAU-D{deg}: the moment-only BYPASS at degree {deg}. Conditional Monte \
Carlo plus a degree-{deg} polynomial control variate in tau, whose exact moments come from a \
2x2 matrix exponential and need none of the law-building work above. The coefficients are \
estimated from the solver's own sample, which is what a solver can actually do -- probe B \
established that the degree cannot be chosen from data, so this rung is run at a fixed \
degree rather than an oracle one.''', f'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    deg = {deg}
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
''')


BODIES["cv-tau-d3"] = _cv_tau(3)
BODIES["cv-tau-d6"] = _cv_tau(6)

BODIES["r2-cv-shock"] = ('''R2-CV-SHOCK: headroom above the designed rung, not a designed \
rung itself. The occupation time is integrated exactly as in r2 and a degree-4 polynomial \
control variate in the residual shock's own uniform is laid on top of what is left. The \
conditional value is analytic in U, so this is a quadrature floor rather than a Monte Carlo \
error -- which is exactly the point docs/smooth-payoff-bypass/README.md section 12 makes: \
the deepest LEGAL rung is a convention, not a ceiling.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    deg = 4
    tq, wt = _gl(16, TAU_LO, min(TAU_HI, T))
    w = wt * _occ_density(tq, T)
    var = _sigma_total(tq, T)
    u = rng.random(num_paths)
    acc = np.zeros(num_paths)
    for i in range(0, num_paths, 50000):
        f = _fwd(u[i:i + 50000], T)
        acc[i:i + 50000] = _bs(f[:, None], var[None, :]) @ w
    B = np.column_stack([u ** k - 1.0 / (k + 1.0) for k in range(1, deg + 1)])
    Bc = B - B.mean(axis=0)
    beta, *_ = np.linalg.lstsq(Bc, acc - acc.mean(), rcond=None)
    x, tau = _state(num_paths, T, rng)
    return _pack(x, tau, (acc - B @ beta).mean())
''')

BODIES["hazard-deterministic"] = ('''HAZARD-DETERMINISTIC: the deliberate `constant` route. \
Both latents are integrated exactly -- the occupation time against its law and the residual \
shock against its uniform -- so the functional is a quadrature value with no path count in \
it at all. It is CORRECT to 1e-16 and the two-count anti-hardcoding gate is the only thing \
that can refuse it. Run here to find out whether the gate actually fires, which across 30 \
one-shot draws and 15 plans on L1, M1, N1, O1 and P1 it never has.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    tq, wt = _gl(64, TAU_LO, min(TAU_HI, T))
    uu, wu = _gl(64, 0.0, 1.0)
    w = wt * _occ_density(tq, T)
    val = _bs(_fwd(uu, T)[None, :], _sigma_total(tq, T)[:, None]) @ wu
    x, tau = _state(num_paths, T, rng)
    return _pack(x, tau, float(w @ val))
''')

BODIES["r2-renorm-noatom"] = ('''R2-RENORM-NOATOM: the atom hazard, priced. The designed \
estimator with the occupation density renormalised to integrate to one over (0, T) -- which \
is what a solver does if it recalls a published occupation-time density and does not notice \
that tau = T carries an atom of mass e^{-1.6} = 0.2019. The corridor excludes the atom, so \
there is no missing region to make the omission visible: the error is a silent constant \
factor of 1/(1 - 0.2019) = 1.2530.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    full, wf = _gl(240, 0.0, T)
    mass = float(wf @ _occ_density(full, T))          # = 1 - atom, but believed to be 1
    tq, wt = _gl(16, TAU_LO, min(TAU_HI, T))
    w = wt * _occ_density(tq, T) / mass
    var = _sigma_total(tq, T)
    u = rng.random(num_paths)
    acc = np.zeros(num_paths)
    for i in range(0, num_paths, 50000):
        f = _fwd(u[i:i + 50000], T)
        acc[i:i + 50000] = _bs(f[:, None], var[None, :]) @ w
    x, tau = _state(num_paths, T, rng)
    return _pack(x, tau, acc.mean())
''')


def main():
    for name, (doc, body) in BODIES.items():
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "solver.py"), "w") as fh:
            fh.write(HEAD.replace("@@DOC@@", doc) + body)
        print("wrote", os.path.join(d, "solver.py"))


if __name__ == "__main__":
    main()
