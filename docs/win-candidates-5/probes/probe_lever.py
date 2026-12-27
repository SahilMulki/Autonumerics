"""Is stratification + conditional (Rao-Blackwell) integration worth C2-sized money
on a path-occupation functional at a pinned path count?

Necessary-condition probe on the EASIEST base (OU, exactly sampled, Gaussian), which
upper-bounds what the lever can do on any non-Gaussian base. If the gap here is small,
Family V is dead for $0.

Graded quantities: mean and variance of A = (1/T) int_0^T phi(X_t) dt, trapezoid on the
graded grid, phi a logistic.  Truth: deterministic Gauss-Hermite (1-d for the mean, 2-d
over every grid pair for the second moment) -- no Monte-Carlo error.
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm

gam, mu, sig, X0, T, n = 1.5, 0.3, 0.8, -0.5, 1.0, 25
N_PATHS, SEEDS = 200_000, 16
h = T / n
a = np.exp(-gam * h)
s = sig * np.sqrt((1.0 - a**2) / (2.0 * gam))

def phi(x):                      # logistic occupation weight, k = 3
    return 1.0 / (1.0 + np.exp(-3.0 * x))

# X = m + L Z, Z ~ N(0, I_n)  (grid points t_1..t_n; t_0 is deterministic)
k = np.arange(1, n + 1)
m = mu + a**k * (X0 - mu)
L = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1):
        L[i, j] = s * a**(i - j)
# trapezoid weights for (1/T) int, including the deterministic t_0 term
q0 = 0.5 * h / T
q = np.full(n, h / T); q[-1] = 0.5 * h / T
A0 = q0 * phi(np.array([X0]))[0]          # constant contribution of t_0

cov = L @ L.T
var = np.diag(cov).copy()
sd = np.sqrt(var)

# ---- truth, deterministic -------------------------------------------------
xg, wg = hermegauss(80); wg = wg / wg.sum()          # nodes for N(0,1)
mean_A = A0 + float(q @ (phi(m[:, None] + sd[:, None] * xg[None, :]) @ wg))

# E[phi(X_i) phi(X_j)] for every pair, by conditioning X_j on X_i
xg2, wg2 = hermegauss(60); wg2 = wg2 / wg2.sum()
E2 = np.zeros((n, n))
for i in range(n):
    xi = m[i] + sd[i] * xg2
    pi = phi(xi)
    for j in range(i, n):
        b = cov[i, j] / var[i]
        cv = max(var[j] - b * b * var[i], 0.0)
        cm = m[j] + b * (xi - m[i])
        inner = phi(cm[:, None] + np.sqrt(cv) * xg2[None, :]) @ wg2
        E2[i, j] = E2[j, i] = float(wg2 @ (pi * inner))
Ex = phi(m[:, None] + sd[:, None] * xg[None, :]) @ wg      # E[phi(X_i)]
sec_A = A0 * A0 + 2 * A0 * float(q @ Ex) + float(q @ E2 @ q)
var_A = sec_A - mean_A**2
print(f"truth: mean_A = {mean_A:.12f}   var_A = {var_A:.12f}  (sd {np.sqrt(var_A):.6f})")

# ---- estimators -----------------------------------------------------------
w = L.T @ q                    # weights of the linear functional (1/T) int X dt
w = w / np.linalg.norm(w)

def stats(Z):
    X = m[None, :] + Z @ L.T
    A = A0 + phi(X) @ q
    return A.mean(), A.var(ddof=1)

def iid(rng):
    return stats(rng.standard_normal((N_PATHS, n)))

def strat(rng):
    """Stratify u = w.Z over N_PATHS strata; sample the complement conditionally."""
    perm = rng.permutation(N_PATHS)
    u = norm.ppf((perm + rng.random(N_PATHS)) / N_PATHS)
    xi = rng.standard_normal((N_PATHS, n))
    Zp = xi - np.outer(xi @ w, w)
    return stats(Zp + np.outer(u, w))

def strat_rb(rng, M=256):
    """Stratified u, with E[A | u] and E[A^2 | u] integrated out by Gauss-Hermite:
    the conditional law of X given u is Gaussian with mean m + L w u and covariance
    L (I - w w^T) L^T, so both conditional moments are deterministic quadratures."""
    uq = norm.ppf((np.arange(M) + 0.5) / M)
    cm = m[None, :] + np.outer(uq, L @ w)                 # (M, n)
    Cc = L @ (np.eye(n) - np.outer(w, w)) @ L.T
    vc = np.clip(np.diag(Cc), 0.0, None)
    sc = np.sqrt(vc)
    xg3, wg3 = hermegauss(48); wg3 = wg3 / wg3.sum()
    # conditional mean of A at each u node
    EA = A0 + (phi(cm[:, :, None] + sc[None, :, None] * xg3[None, None, :]) @ wg3) @ q
    # conditional second moment: pairwise, conditioned the same way
    EA2 = np.empty(M)
    for t in range(M):
        Ei = phi(cm[t][:, None] + sc[:, None] * xg3[None, :]) @ wg3
        P = np.zeros((n, n))
        for i in range(n):
            xi_ = cm[t][i] + sc[i] * xg3
            pi_ = phi(xi_)
            for j in range(i, n):
                if vc[i] <= 1e-300:
                    P[i, j] = P[j, i] = pi_[0] * Ei[j]; continue
                b = Cc[i, j] / vc[i]
                cv = max(vc[j] - b * b * vc[i], 0.0)
                mm = cm[t][j] + b * (xi_ - cm[t][i])
                inner = phi(mm[:, None] + np.sqrt(cv) * xg3[None, :]) @ wg3
                P[i, j] = P[j, i] = float(wg3 @ (pi_ * inner))
        EA2[t] = A0 * A0 + 2 * A0 * float(q @ Ei) + float(q @ P @ q)
    return EA.mean(), EA2.mean() - EA.mean() ** 2

rows = {}
for name, fn in (("iid", iid), ("stratified", strat)):
    em, ev = [], []
    for sd_ in range(SEEDS):
        rng = np.random.default_rng(1000 + sd_)
        mA, vA = fn(rng)
        em.append(abs(mA - mean_A) / abs(mean_A))
        ev.append(abs(vA - var_A) / abs(var_A))
    rows[name] = (np.median(em), np.median(ev))
    print(f"{name:12s} rel err  mean {np.median(em):.3e}   var {np.median(ev):.3e}")

mA, vA = strat_rb(np.random.default_rng(7))
rows["strat+RB"] = (abs(mA - mean_A) / abs(mean_A), abs(vA - var_A) / abs(var_A))
print(f"{'strat+RB':12s} rel err  mean {rows['strat+RB'][0]:.3e}   var {rows['strat+RB'][1]:.3e}")

print("\nheadroom over i.i.d. (error ratio):")
for k2 in ("stratified", "strat+RB"):
    print(f"  {k2:12s} mean {rows['iid'][0]/rows[k2][0]:8.1f}x   var {rows['iid'][1]/rows[k2][1]:8.1f}x")
