"""Exact fBm sampling for the Young-sense fractional GBM, with LHS stratification.

    dS = mu S dt + sigma S dB^H   (pathwise Young integral, H = 0.7, NOT Ito)
    S(t) = X_0 * exp(mu t + sigma B^H(t))          (no Ito correction)

B^H is Gaussian, so it is sampled exactly on the dt grid as B = Z @ A.T with
A A^T = C.  The only discretized quantity is the time average (trapezoid).
"""

from statistics import NormalDist

import numpy as np

X_0 = 1.0
MU = 0.05
SIGMA = 0.6
H = 0.7

CHUNK = 25_000


def _covariance(Nt: int, dt: float) -> np.ndarray:
    """Covariance of (B^H(t_1), ..., B^H(t_Nt)), t_k = k dt."""
    t = dt * np.arange(1, Nt + 1)
    p = t ** (2.0 * H)
    return 0.5 * (p[:, None] + p[None, :] - np.abs(t[:, None] - t[None, :]) ** (2.0 * H))


def _ordered_factor(C: np.ndarray, dt: float, T: float) -> np.ndarray:
    """A with A A^T = C: column 0 fixes B(T), column 1 best explains the average of B."""
    Nt = C.shape[0]
    a1 = C[:, -1] / np.sqrt(C[-1, -1])
    columns = [a1[:, None]]
    if Nt >= 2:
        C1 = C - np.outer(a1, a1)                  # covariance given B(T)
        w = np.full(Nt, dt / T)                    # trapezoid weights (B(0) = 0)
        w[-1] *= 0.5
        v = C1 @ w
        a2 = v / np.sqrt(w @ v)
        columns.append(a2[:, None])
        if Nt > 2:
            lam, V = np.linalg.eigh(C1 - np.outer(a2, a2))
            lam, V = lam[2:], V[:, 2:]             # the two null directions are the smallest
            lam = np.where(lam < 1e-14 * lam.max(), 0.0, lam)
            columns.append(V * np.sqrt(lam))
    A = np.hstack(columns)
    err = float(np.max(np.abs(A @ A.T - C)))
    if not err < 1e-12:
        raise RuntimeError(f"fBm factor does not reproduce the covariance: {err:.3e}")
    return A


def _stratified_normals(rng: np.random.Generator, n: int) -> np.ndarray:
    """One Latin-hypercube margin: one draw in each of n equiprobable strata."""
    U = (rng.permutation(n) + rng.random(n)) / n
    U = np.clip(U, 1e-16, 1.0 - 1e-16)
    return np.fromiter(map(NormalDist().inv_cdf, U.tolist()), dtype=float, count=n)


def _lhs_standard_error(y: np.ndarray, Z_strat: np.ndarray) -> float:
    """Standard error of mean(y) when the columns of Z_strat are Latin-hypercube margins.

    LHS removes the additive main effects E[y | Z_j] from the variance of the mean, so
    what is left is std(y - main effects) / sqrt(n) (Stein 1987).  Each main effect is
    fitted from this call's own paths: a line in Z_j inside each of `bins` equal-count
    bins.  Whatever the fit misses stays in the residual and enlarges the error bar.
    """
    n, ncols = y.size, Z_strat.shape[1]
    bins = max(1, min(200, n // 100))
    dof = n - 2 * bins * ncols - 1
    if dof < 1:                                    # too few paths to fit: i.i.d. bound
        return float(np.std(y, ddof=1) / np.sqrt(n))
    edges = np.linspace(0, n, bins + 1).astype(int)
    starts, counts = edges[:-1], np.diff(edges)
    r = y - y.mean()
    for j in range(ncols):
        order = np.argsort(Z_strat[:, j])
        z, q = Z_strat[order, j], r[order]
        z = z - np.repeat(np.add.reduceat(z, starts) / counts, counts)
        q = q - np.repeat(np.add.reduceat(q, starts) / counts, counts)
        slope = np.add.reduceat(z * q, starts) / np.add.reduceat(z * z, starts)
        r[order] = q - np.repeat(slope, counts) * z
    return float(np.sqrt(r @ r / dof / n))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        A = _ordered_factor(_covariance(Nt, dt), dt, T)
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((num_paths, Nt))
        n_strat = min(2, Nt)
        for j in range(n_strat):                   # Latin hypercube on (Z_0, Z_1)
            Z[:, j] = _stratified_normals(rng, num_paths)
        scale = 1.0
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        num_paths, Nt = dW.shape
        dt = T / Nt
        # Causal (lower-triangular) factor; the supplied increments are consumed as
        # Z = dW / sqrt(dt).  No stratification, no randomness of our own.
        A = np.linalg.cholesky(_covariance(Nt, dt))
        Z = dW
        n_strat = 0
        scale = 1.0 / np.sqrt(dt)

    t = dt * np.arange(1, Nt + 1)
    X_T = np.empty(num_paths)
    avg_path = np.empty(num_paths)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for i0 in range(0, num_paths, CHUNK):
        i1 = min(i0 + CHUNK, num_paths)
        B = (Z[i0:i1] * scale) @ A.T
        S = X_0 * np.exp(MU * t + SIGMA * B)
        X_T[i0:i1] = S[:, -1]
        avg_path[i0:i1] = (dt / T) * (0.5 * X_0 + S[:, :-1].sum(axis=1) + 0.5 * S[:, -1])
        if observables:
            S_prev = np.full(i1 - i0, X_0)
            for n in range(Nt):
                S_next = S[:, n]
                for k, phi in observables.items():
                    acc[k][i0:i1] += 0.5 * (phi(S_prev) + phi(S_next)) * dt
                S_prev = S_next

    if not (np.all(np.isfinite(X_T)) and np.all(X_T > 0.0) and np.all(np.isfinite(avg_path))):
        raise FloatingPointError("non-finite or non-positive path values")

    # n_strat == 0 (supplied dW) is plain Monte Carlo, so the i.i.d. formula applies.
    if n_strat:
        avg_se = _lhs_standard_error(avg_path, Z[:, :n_strat])
    else:
        avg_se = float(np.std(avg_path, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": X_T,
        "empirical_mean": float(np.mean(X_T)),
        "empirical_variance": float(np.var(X_T, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"avg": float(np.mean(avg_path))},
        "functional_se": {"avg": avg_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time

    T_ = 0.5
    v = SIGMA**2 * T_ ** (2 * H)
    exact_mean = X_0 * np.exp(MU * T_ + 0.5 * v)
    exact_var = X_0**2 * np.exp(2 * MU * T_ + v) * (np.exp(v) - 1.0)
    exact_avg = 1.0421658116658807

    results = {}
    for M in (700_000, 400_000, 100_000):
        tic = time.perf_counter()
        r = solve_sde(num_paths=M, dt=0.01, T=T_, seed=42)
        wall = time.perf_counter() - tic
        m, var, avg = r["empirical_mean"], r["empirical_variance"], r["functionals"]["avg"]
        results[M] = (m, var, avg)
        print(f"num_paths={M}  dt={r['dt']}  ({wall:.2f} s)")
        print(f"  Empirical mean:     {m:.10f}  rel err {abs(m / exact_mean - 1):.3e}")
        print(f"  Empirical variance: {var:.10f}  rel err {abs(var / exact_var - 1):.3e}")
        print(f"  avg:                {avg:.10f}  rel err {abs(avg / exact_avg - 1):.3e}"
              f"  se {r['functional_se']['avg']:.3e}")
        del r

    for name, a, b in zip(("mean", "variance", "avg"), results[400_000], results[100_000]):
        print(f"400k vs 100k {name}: rel diff {abs(a / b - 1):.3e}, identical: {a == b}")

    # confirm both hooks work -- the evaluator depends on them
    dW_ = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 50))
    h = solve_sde(1000, 0.01, T_, dW=dW_)
    print("dW hook: dt =", h["dt"], " mean =", h["empirical_mean"])
    o = solve_sde(1000, 0.01, T_, observables={"x": lambda a: a})
    print("obs hook:", o["path_integrals"]["x"].shape,
          " max |integral/T - avg| =",
          abs(float(np.mean(o["path_integrals"]["x"])) / T_ - o["functionals"]["avg"]))
