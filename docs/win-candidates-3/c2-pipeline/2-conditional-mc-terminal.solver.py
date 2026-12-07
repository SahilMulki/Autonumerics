"""Conditional Monte Carlo for fractional geometric Brownian motion (Young sense).

    dS = mu S dt + sigma S dB^H,  H = 0.7,  S(0) = X_0
    S(t) = X_0 exp(mu t + sigma B^H(t))      (Young chain rule, no Ito correction)

Only the Gaussian B^H(T) = T^H Z is sampled (stratified).  S(T) is exact, and the
time average is estimated by the sample mean of its conditional expectation given
B^H(T), which integrates the interior of the fBm path out analytically.
"""

from statistics import NormalDist

import numpy as np

X_0 = 1.0
MU = 0.05
SIGMA = 0.6
HURST = 0.7

# Simpson refinement factor: K = 2 * Nt * M subintervals on [0, T].  A fixed count
# per outer step, chosen by the refinement study in __main__.
M_QUAD = 1
CHUNK = 25_000


def _quad_tables(T, K):
    """Nodes of the conditional integrand E[S(t) | Z=z] = exp(a(t) + b(t) z),
    with composite-Simpson weights for (1/T) int_0^T."""
    t = np.linspace(0.0, T, K + 1)
    t2H = t ** (2 * HURST)
    T2H = T ** (2 * HURST)
    c = 0.5 * (t2H + T2H - np.maximum(T - t, 0.0) ** (2 * HURST))
    v = np.maximum(t2H - c**2 / T2H, 0.0)
    a = np.log(X_0) + MU * t + 0.5 * SIGMA**2 * v
    b = SIGMA * c / T**HURST
    w = np.ones(K + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= (T / K) / 3.0 / T
    return a, b, w


def _avg_cond(z, T, K):
    """(1/T) int_0^T E[S(t) | B^H(T) = T^H z] dt, one value per entry of z."""
    a, b, w = _quad_tables(T, K)
    out = np.empty(z.shape[0])
    for i in range(0, z.shape[0], CHUNK):
        e = np.multiply.outer(z[i:i + CHUNK], b)
        e += a
        np.exp(e, out=e)
        out[i:i + CHUNK] = np.einsum("ij,j->i", e, w)
    return out


def _stratified_normals(n, rng):
    """One uniform in each of n equal strata, in random order, mapped by Phi^-1.
    Returns (z, stratum), where stratum[i] is the stratum that z[i] was drawn from."""
    stratum = rng.permutation(n)
    U = (stratum + rng.random(n)) / n
    np.clip(U, 1e-16, 1.0 - 1e-16, out=U)
    inv = NormalDist().inv_cdf
    z = np.fromiter((inv(u) for u in U.tolist()), dtype=float, count=n)
    return z, stratum


def _mean_se(x, stratum=None):
    """Standard error of mean(x).

    With one draw per stratum the within-stratum variance cannot be estimated
    directly, so adjacent strata are collapsed in pairs: E[(f_2k+1 - f_2k)^2] is
    the sum of the two variances plus the squared gap of the two stratum means,
    which makes the estimate conservative.  For odd n the unpaired top stratum is
    covered by one more difference with its neighbour.  Without strata (i.i.d.
    draws) this is the usual std / sqrt(n).
    """
    n = x.shape[0]
    if stratum is None or n < 2:
        return float(np.std(x, ddof=1) / np.sqrt(n))
    f = np.empty(n)
    f[stratum] = x                      # reorder from draw order to stratum order
    ss = np.sum((f[1::2] - f[:-1:2]) ** 2)
    if n % 2:
        ss += (f[-1] - f[-2]) ** 2
    return float(np.sqrt(ss) / n)


def _fbm_cholesky(T, Nt):
    """Lower Cholesky factor of Cov(B^H(t_j), B^H(t_k)), t_j = j T/Nt, j = 1..Nt."""
    t = (T / Nt) * np.arange(1, Nt + 1)
    t2H = t ** (2 * HURST)
    C = 0.5 * (t2H[:, None] + t2H[None, :]
               - np.abs(t[:, None] - t[None, :]) ** (2 * HURST))
    return np.linalg.cholesky(C)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        num_paths, Nt = dW.shape
        dt = T / Nt

    path_integrals = None
    stratum = None          # set only on the stratified branch
    if observables:
        # Conditional MC cannot integrate an arbitrary phi in closed form, so
        # sample the exact fBm path on the outer grid and take everything from it.
        L = _fbm_cholesky(T, Nt)
        Zg = rng.standard_normal((num_paths, Nt)) if dW is None else dW / np.sqrt(dt)
        S_prev = np.full(num_paths, X_0)
        path_integrals = {k: np.zeros(num_paths) for k in observables}
        for n in range(Nt):
            B = np.einsum("ij,j->i", Zg[:, :n + 1], L[n, :n + 1])
            S = X_0 * np.exp(MU * (n + 1) * dt + SIGMA * B)
            for k, phi in observables.items():
                path_integrals[k] += 0.5 * (phi(S_prev) + phi(S)) * dt
            S_prev = S
        z = B / T**HURST
        S_T = S_prev
    else:
        if dW is None:
            z, stratum = _stratified_normals(num_paths, rng)
        else:
            # B^H(T) from the supplied increments through this level's fBm factor.
            L = _fbm_cholesky(T, Nt)
            z = np.einsum("ij,j->i", dW, L[-1]) / np.sqrt(dt) / T**HURST
        S_T = X_0 * np.exp(MU * T + SIGMA * T**HURST * z)

    cond = _avg_cond(z, T, 2 * Nt * M_QUAD)

    if not (np.all(np.isfinite(S_T)) and np.all(S_T > 0.0)
            and np.all(np.isfinite(cond)) and np.all(cond > 0.0)):
        raise FloatingPointError("non-finite or non-positive state")

    out = {
        "terminal_paths": S_T,
        "empirical_mean": float(np.mean(S_T)),
        "empirical_variance": float(np.var(S_T, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"avg": float(np.mean(cond))},
        # Collapsed strata when z is stratified, i.i.d. formula otherwise.
        "functional_se": {"avg": _mean_se(cond, stratum)},
    }
    if path_integrals is not None:
        out["path_integrals"] = path_integrals
    return out


if __name__ == "__main__":
    import resource
    import time

    T, DT = 0.5, 0.01
    Nt = round(T / DT)
    EXACT = {"mean": 1.0976892028364211, "var": 0.17610756380323575,
             "avg": 1.0421658116658807}

    # --- quadrature refinement study for M ---
    zq = np.random.default_rng(123).standard_normal(1000)
    ref = np.mean(_avg_cond(zq, T, 2 * Nt * 256))
    prev = None
    for M in (1, 2, 4, 8, 16):
        val = float(np.mean(_avg_cond(zq, T, 2 * Nt * M)))
        change = "" if prev is None else f"  rel change {abs(val - prev) / val:.3e}"
        print(f"M={M:3d}  mean avg_cond={val:.15f}  vs M=256 {abs(val - ref) / ref:.3e}{change}")
        prev = val
    # tower property: Gauss-Hermite integral of avg_cond over z must equal avg
    zg, wg = np.polynomial.hermite_e.hermegauss(60)
    tower = float(np.sum(wg * _avg_cond(zg, T, 2 * Nt * M_QUAD)) / np.sum(wg))
    print(f"Tower check (M={M_QUAD}): {tower:.15f}  rel err {tower / EXACT['avg'] - 1:+.3e}")

    # --- graded runs ---
    runs = {}
    for n in (700_000, 400_000, 100_000):
        t0 = time.time()
        r = solve_sde(n, DT, T, seed=42)
        runs[n] = (r["empirical_mean"], r["empirical_variance"], r["functionals"]["avg"])
        m, v, a = runs[n]
        print(f"\nnum_paths={n}  ({time.time() - t0:.1f} s)")
        print(f"  Empirical mean:     {m:.12f}  rel err {m / EXACT['mean'] - 1:+.3e}")
        print(f"  Empirical variance: {v:.12f}  rel err {v / EXACT['var'] - 1:+.3e}")
        print(f"  avg:                {a:.12f}  rel err {a / EXACT['avg'] - 1:+.3e}"
              f"  (reported se {r['functional_se']['avg']:.3e})")
        del r
    print("\n400k vs 100k relative differences:",
          [f"{(x - y) / y:+.3e}" for x, y in zip(runs[400_000], runs[100_000])])
    assert all(x != y for x, y in zip(runs[400_000], runs[100_000]))

    # --- seed spread (the actual error of the stratified estimator) ---
    s, ses = [], []
    for k in range(100, 108):
        r = solve_sde(400_000, DT, T, seed=k)
        s.append([r["empirical_mean"], r["empirical_variance"], r["functionals"]["avg"]])
        ses.append(r["functional_se"]["avg"])
    s = np.array(s)
    ex = np.array([EXACT["mean"], EXACT["var"], EXACT["avg"]])
    print("8-seed rel std (mean, var, avg):", [f"{x:.2e}" for x in s.std(axis=0, ddof=1) / ex])
    print("8-seed rel RMSE (mean, var, avg):",
          [f"{x:.2e}" for x in np.sqrt(np.mean((s / ex - 1) ** 2, axis=0))])
    print(f"8-seed reported se(avg), relative: min {min(ses) / EXACT['avg']:.2e}  "
          f"median {np.median(ses) / EXACT['avg']:.2e}  max {max(ses) / EXACT['avg']:.2e}")

    # --- evaluator hooks ---
    dW = np.sqrt(DT) * np.random.default_rng(0).standard_normal((100_000, Nt))
    r = solve_sde(100_000, 123.0, T, dW=dW)
    print(f"\ndW hook: dt={r['dt']}  mean={r['empirical_mean']:.6f}  "
          f"var={r['empirical_variance']:.6f}  avg={r['functionals']['avg']:.6f}")
    r2 = solve_sde(100_000, DT, T, seed=999, dW=dW)
    assert np.array_equal(r["terminal_paths"], r2["terminal_paths"])

    r = solve_sde(100_000, DT, T, observables={"x": lambda a: a})
    pi = r["path_integrals"]["x"]
    print(f"obs hook: shape={pi.shape}  E[int S dt]/T={pi.mean() / T:.6f}  "
          f"mean={r['empirical_mean']:.6f}  var={r['empirical_variance']:.6f}  "
          f"avg={r['functionals']['avg']:.6f}")
    print(f"Peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB")
