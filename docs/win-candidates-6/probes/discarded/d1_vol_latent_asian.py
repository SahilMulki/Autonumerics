"""Design probe: continuous-latent entry. Truth by two independent deterministic
routes + an estimator ladder.  numpy + stdlib only, like the solver contract."""
import numpy as np
from math import erf, sqrt, exp, log

SQ2PI = sqrt(2.0 * np.pi)

def Phi(x):
    return 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0))) if np.ndim(x) == 0 else 0.5 * (
        1.0 + np.array([erf(v) for v in np.ravel(x / sqrt(2.0))]).reshape(np.shape(x)))

def ncdf(x):
    # vectorised standard normal CDF via erf on arrays
    from numpy import vectorize
    return 0.5 * (1.0 + _erfv(x / sqrt(2.0)))

_erfv = np.vectorize(erf, otypes=[float])

def bs_call(F, Kc, v):
    """E[(F e^{vZ - v^2/2} - Kc)^+], elementwise; v>0, Kc may be <=0."""
    F = np.asarray(F, float); Kc = np.asarray(Kc, float); v = np.asarray(v, float)
    out = np.empty(np.broadcast(F, Kc, v).shape, float)
    pos = Kc > 0
    out[~pos] = (F - Kc)[~pos] if out.shape == F.shape else np.broadcast_to(F - Kc, out.shape)[~pos]
    if np.any(pos):
        Fp = np.broadcast_to(F, out.shape)[pos]
        Kp = np.broadcast_to(Kc, out.shape)[pos]
        vp = np.broadcast_to(v, out.shape)[pos]
        d1 = (np.log(Fp / Kp) + 0.5 * vp * vp) / vp
        d2 = d1 - vp
        out[pos] = Fp * ncdf(d1) - Kp * ncdf(d2)
    return out

# ---------------- the model ----------------
class Model:
    def __init__(self, X0=1.0, mu=0.03, T=1.0, dates=(0.2, 0.6, 1.0),
                 s_lo=0.12, s_hi=0.55, a=2.0, b=5.0, K=1.45):
        self.X0, self.mu, self.T = X0, mu, T
        self.dates = np.array(dates, float)
        self.s_lo, self.s_hi, self.a, self.b, self.K = s_lo, s_hi, a, b, K
    def sigma(self, th):
        return self.s_lo + (self.s_hi - self.s_lo) * th
    def dens(self, th):                      # Kumaraswamy(a,b) density
        a, b = self.a, self.b
        return a * b * th ** (a - 1.0) * (1.0 - th ** a) ** (b - 1.0)
    def inv_cdf(self, u):                    # closed form
        a, b = self.a, self.b
        return (1.0 - (1.0 - u) ** (1.0 / b)) ** (1.0 / a)

# ---------------- truth, route 1: condition on (z1,z2), analytic in z3 -------
def A_route1(m, sig, nz=60):
    z, w = np.polynomial.hermite_e.hermegauss(nz)
    w = w / SQ2PI
    t1, t2, t3 = m.dates
    d2, d3 = t2 - t1, t3 - t2
    sig = np.atleast_1d(np.asarray(sig, float))
    Z1 = z[:, None, None]; Z2 = z[None, :, None]; S = sig[None, None, :]
    X1 = m.X0 * np.exp((m.mu - 0.5 * S ** 2) * t1 + S * sqrt(t1) * Z1)
    X2 = X1 * np.exp((m.mu - 0.5 * S ** 2) * d2 + S * sqrt(d2) * Z2)
    F3 = X2 * exp(m.mu * d3)
    c = 3.0 * m.K - X1 - X2
    inner = bs_call(F3, c, S * sqrt(d3)) / 3.0
    return np.einsum('i,j,ijk->k', w, w, inner)

# ---------------- truth, route 2: condition on (z2,z3), analytic in z1 -------
def A_route2(m, sig, nz=60):
    z, w = np.polynomial.hermite_e.hermegauss(nz)
    w = w / SQ2PI
    t1, t2, t3 = m.dates
    d2, d3 = t2 - t1, t3 - t2
    sig = np.atleast_1d(np.asarray(sig, float))
    Z2 = z[:, None, None]; Z3 = z[None, :, None]; S = sig[None, None, :]
    b2 = (m.mu - 0.5 * S ** 2) * d2 + S * sqrt(d2) * Z2
    b3 = (m.mu - 0.5 * S ** 2) * d3 + S * sqrt(d3) * Z3
    c = (1.0 + np.exp(b2) + np.exp(b2 + b3)) / 3.0
    F1 = m.X0 * exp(m.mu * t1)
    inner = c * bs_call(F1, m.K / c, S * sqrt(t1))
    return np.einsum('i,j,ijk->k', w, w, inner)

def hinge_truth(m, route=1, nth=80, nz=60):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = 0.5 * (x + 1.0); wq = 0.5 * wq
    A = (A_route1 if route == 1 else A_route2)(m, m.sigma(th), nz=nz)
    return float(np.sum(wq * m.dens(th) * A))

# ---------------- deterministic moments -------------------------------------
def moments(m, nth=160):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = 0.5 * (x + 1.0); wq = 0.5 * wq * m.dens(th)
    S2 = m.sigma(th) ** 2
    t1, t2, t3 = m.dates
    EX = m.X0 * exp(m.mu * m.T)
    EX2 = m.X0 ** 2 * exp(2 * m.mu * m.T) * float(np.sum(wq * np.exp(S2 * m.T)))
    EA = m.X0 * float(np.mean([exp(m.mu * t) for t in m.dates]))
    tot = 0.0
    for ti in m.dates:
        for tj in m.dates:
            tot += m.X0 ** 2 * exp(m.mu * (ti + tj)) * float(np.sum(wq * np.exp(S2 * min(ti, tj))))
    EA2 = tot / 9.0
    return dict(mean_X=EX, var_X=EX2 - EX ** 2, mean_A=EA, var_A=EA2 - EA ** 2)

if __name__ == "__main__":
    m = Model()
    for nz in (40, 60, 80):
        for nth in (40, 80, 120):
            print(f"nz={nz:3d} nth={nth:3d}  r1={hinge_truth(m,1,nth,nz):.14e}  r2={hinge_truth(m,2,nth,nz):.14e}")
    print(moments(m))
