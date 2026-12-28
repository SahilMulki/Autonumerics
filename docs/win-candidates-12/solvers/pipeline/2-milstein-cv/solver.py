"""Plan 2: Milstein with Brownian-bridge substeps, dt-independent compound-Poisson
jumps, and a control-variate estimate of the probit functional.

State (X, A):  dX = mu X dt + sigma X dW + X(t-)(e^J - 1) dN,   dA = J dN.
Graded functional: probit = E[Phi(b (log X(1) - log K))].
"""
import math

import numpy as np

# ---- problem parameters (problem_spec.json) --------------------------------
X0, A0 = 1.0, 0.0
MU, SIGMA = 0.03, 0.20
LAM = 1.50
J_SHIFT, J_SCALE = 0.15, 0.65
BETA_A, BETA_B = 2.0, 5.0
K_STRIKE = 2.2
PROBIT_SLOPE = 2.0

M_SUB = 4          # fixed Brownian-bridge substeps per graded step
CV_DEGREE = 3      # polynomial degree of the exact-mean control variate

_erfc = np.frompyfunc(math.erfc, 1, 1)


def _Phi(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0)).astype(float)


def _beta_moment(k):
    """E[B^k] for B ~ Beta(a, b)."""
    m = 1.0
    for i in range(k):
        m *= (BETA_A + i) / (BETA_A + BETA_B + i)
    return m


def _J_moment(k):
    """E[J^k], J = J_SHIFT + J_SCALE * B (binomial expansion)."""
    return sum(math.comb(k, i) * J_SHIFT ** (k - i) * J_SCALE ** i * _beta_moment(i)
               for i in range(k + 1))


def _A_raw_moments(T, kmax):
    """Raw moments E[A^k], k = 0..kmax, of the compound Poisson sum, from cumulants."""
    kappa = [0.0] + [LAM * T * _J_moment(k) for k in range(1, kmax + 1)]
    m = [1.0]
    for n in range(1, kmax + 1):          # moment-cumulant recursion
        m.append(sum(math.comb(n - 1, j - 1) * kappa[j] * m[n - j] for j in range(1, n + 1)))
    return m


def _gauss_raw_moments(var, kmax):
    out = []
    for k in range(kmax + 1):
        out.append(0.0 if k % 2 else var ** (k // 2) * math.prod(range(1, k, 2)))
    return out


def _control_variates(W, A, T, degree):
    """Centered controls C (exact mean zero whatever the scheme does), (N, p)."""
    mA = _A_raw_moments(T, degree)
    mW = _gauss_raw_moments(T, degree)
    cols = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):       # W^i A^j with 1 <= i + j <= degree
            if i + j == 0:
                continue
            cols.append(W ** i * A ** j - mW[i] * mA[j])
    return np.column_stack(cols)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    P = int(num_paths)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M_SUB

    # independent child streams: Brownian increments, jumps, bridge noise
    rng_w, rng_j, rng_b = np.random.default_rng(seed).spawn(3)
    if dW is None:
        dW = np.sqrt(dt) * rng_w.standard_normal((P, Nt))

    # ---- jumps: counts, times, sizes drawn independent of dt ----------------
    counts = rng_j.poisson(LAM * T, P)
    n_jumps = int(counts.sum())
    jpath = np.repeat(np.arange(P), counts)
    jtime = rng_j.uniform(0.0, T, n_jumps)
    jsize = J_SHIFT + J_SCALE * rng_j.beta(BETA_A, BETA_B, n_jumps)
    jstep = np.minimum((jtime / dt).astype(np.int64), Nt - 1)
    order = np.argsort(jstep, kind="stable")
    jpath, jsize, jstep = jpath[order], jsize[order], jstep[order]
    bounds = np.searchsorted(jstep, np.arange(Nt + 1))

    X = np.full(P, X0, dtype=float)
    A = np.full(P, A0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(P) for k in obs}
    if obs:
        state = np.column_stack((X, A))
        phi_prev = {k: phi(state) for k, phi in obs.items()}

    c_drift = 1.0 + MU * h
    half_s2 = 0.5 * SIGMA ** 2
    sqh = math.sqrt(h)

    for n in range(Nt):
        # Brownian bridge: substeps that sum exactly to the supplied increment
        Z = sqh * rng_b.standard_normal((P, M_SUB))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M_SUB
        s, e = bounds[n], bounds[n + 1]
        if e > s:
            dJ = np.bincount(jpath[s:e], weights=jsize[s:e], minlength=P)
            eJ = np.exp(dJ)
        else:
            dJ = None
        for m in range(M_SUB):
            w = sub[:, m]
            # Milstein step, correction evaluated at the pre-step X
            X = X * (c_drift + SIGMA * w + half_s2 * (w * w - h))
            if m == M_SUB - 1 and dJ is not None:      # jumps at the end of their step
                X = X * eJ
                A = A + dJ
            if obs:
                state = np.column_stack((X, A))
                for k, phi in obs.items():
                    phi_new = phi(state)
                    acc[k] += 0.5 * (phi_prev[k] + phi_new) * h
                    phi_prev[k] = phi_new

    # ---- probit with exact-mean control variate -----------------------------
    Y = _Phi(PROBIT_SLOPE * (np.log(X) - math.log(K_STRIKE)))
    W_T = dW.sum(axis=1)
    C = _control_variates(W_T, A, Nt * dt, CV_DEGREE)
    design = np.column_stack((np.ones(P), C))
    coef, *_ = np.linalg.lstsq(design, Y, rcond=None)
    resid = Y - design @ coef
    p = design.shape[1]
    probit = float(coef[0])
    probit_se = float(np.std(resid, ddof=p) / math.sqrt(P))   # ddof = (#controls + 1)
    plain_se = float(np.std(Y, ddof=1) / math.sqrt(P))

    terminal = np.column_stack((X, A))
    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "num_paths": P,
        "dt": dt,
        "T": T,
        "functionals": {"probit": probit},
        "functional_se": {"probit": probit_se},
        "plain_probit": float(Y.mean()),
        "plain_probit_se": plain_se,
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']}   (exact [1.8964446749, 0.5035714286])")
    print(f"Empirical variance: {r['empirical_variance']}   (exact [1.3671406393, 0.1852232143])")
    print(f"probit (CV): {r['functionals']['probit']:.8f} +- {r['functional_se']['probit']:.2e}"
          f"   plain: {r['plain_probit']:.8f} +- {r['plain_probit_se']:.2e}   ref 0.33232491")
    print(f"time {time.time() - t0:.1f}s")
    r2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"100k: probit {r2['functionals']['probit']:.8f} +- {r2['functional_se']['probit']:.2e}, "
          f"mean {r2['empirical_mean']}, var {r2['empirical_variance']}")
    # hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, 100))
    print("dW hook: dt =", solve_sde(2000, 0.04, 1.0, dW=dW)["dt"])
    ob = solve_sde(2000, 0.04, 1.0, observables={"x": lambda s: s[:, 0]})
    print("obs hook:", ob["path_integrals"]["x"].shape, float(ob["path_integrals"]["x"].mean()))
