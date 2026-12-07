"""Fourth-order Young-Taylor scheme for fractional GBM on exactly sampled fBm.

    dS = mu S dt + sigma S dB^H,   H = 0.7,   pathwise Young integral

Step on the fine grid h = dt / SUBSTEPS, with y = mu h + sigma dB_n (no "- h"
compensator, no Ito correction):

    S_{n+1} = S_n * (1 + y + y^2/2 + y^3/6 + y^4/24)

These are the Young-Taylor terms of the linear equation up to order four: the
Young integral obeys the ordinary chain rule, so the iterated integrals of (t, B)
of total length k sum to y^k / k!. The step never calls the closed-form map.

The fine-grid fBm is sampled exactly by a Cholesky factor whose ordering puts the
outer (graded-dt) nodes first, so B at those nodes depends only on the supplied
increments `dW`; the in-between nodes are filled from a separate random stream.
Plain i.i.d. sampling, no variance reduction.
"""
import numpy as np

X0 = 1.0
MU = 0.05
SIGMA = 0.6
HURST = 0.7

SUBSTEPS = 2          # fine substeps per graded step; see refinement_study()
CHUNK = 20_000        # paths per chunk (bounds memory)
_FRESH_STREAM = 1     # sub-stream tag for the in-between normals (must be nonzero)


def _fbm_factor(Nt: int, M: int, T: float):
    """Cholesky factor of the fine-grid fBm covariance, outer nodes ordered first."""
    Nf = Nt * M
    t = (T / Nf) * np.arange(1, Nf + 1)
    outer = np.arange(M - 1, Nf, M)
    perm = np.concatenate([outer, np.setdiff1d(np.arange(Nf), outer)])
    s, u = t[perm][:, None], t[perm][None, :]
    cov = 0.5 * (s ** (2 * HURST) + u ** (2 * HURST) - np.abs(s - u) ** (2 * HURST))
    return np.linalg.cholesky(cov), perm


def _fine_increments(Z: np.ndarray, Lp: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Map normals (n, Nf) to fBm increments in time order, shape (Nf, n)."""
    # Accelerate's matmul can raise spurious FP flags; finiteness is checked below.
    with np.errstate(all="ignore"):
        B_perm = Lp @ Z.T
    if not np.all(np.isfinite(B_perm)):
        raise FloatingPointError("non-finite fBm sample")
    B = np.empty_like(B_perm)
    B[perm] = B_perm
    return np.diff(B, axis=0, prepend=0.0)


def _taylor4(dB: np.ndarray, h: float) -> np.ndarray:
    """Step factor of the scheme. Even truncation, so it is positive for every y."""
    y = MU * h + SIGMA * dB
    return 1.0 + y * (1.0 + y * (1.0 / 2.0 + y * (1.0 / 6.0 + y / 24.0)))


def _milstein(dB: np.ndarray, h: float) -> np.ndarray:
    """The previous second-order step; used only as the baseline in refinement_study()."""
    inc = SIGMA * dB
    return 1.0 + MU * h + inc + 0.5 * inc * inc


def _integrate(dB: np.ndarray, h: float, T: float, observables: dict, step=_taylor4):
    """Step the scheme over increments (Nf, n); return S_T, time average, integrals."""
    n = dB.shape[1]
    S = np.full(n, X0, dtype=float)
    area = np.zeros(n)
    phi_prev = {k: phi(S) for k, phi in observables.items()}
    acc = {k: np.zeros(n) for k in observables}
    for k_step in range(dB.shape[0]):
        S_new = S * step(dB[k_step], h)
        area += 0.5 * (S + S_new) * h
        S = S_new
        for k, phi in observables.items():
            val = phi(S)
            acc[k] += 0.5 * (phi_prev[k] + val) * h
            phi_prev[k] = val
    return S, area / T, acc


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 3 and dW.shape[2] == 1:
            dW = dW[:, :, 0]
        if dW.ndim != 2 or dW.shape[0] != num_paths:
            raise ValueError(f"dW must have shape (num_paths, Nt), got {dW.shape}")
        Nt = dW.shape[1]
    dt = T / Nt
    M = SUBSTEPS
    Nf = Nt * M
    h = dt / M
    obs = observables or {}

    Lp, perm = _fbm_factor(Nt, M, T)
    rng = np.random.default_rng(seed)
    # Separate stream: a caller may well have built dW from default_rng(seed) itself.
    rng_fresh = np.random.default_rng([seed, _FRESH_STREAM])

    S_T = np.empty(num_paths)
    avg_path = np.empty(num_paths)
    integrals = {k: np.empty(num_paths) for k in obs}

    for lo in range(0, num_paths, CHUNK):
        hi = min(lo + CHUNK, num_paths)
        n = hi - lo
        # Sequential path-major chunk draws equal one (num_paths, Nt) block.
        dW_c = (np.sqrt(dt) * rng.standard_normal((n, Nt))) if dW is None else dW[lo:hi]
        Z = dW_c / np.sqrt(dt)
        if M > 1:
            Z = np.concatenate([Z, rng_fresh.standard_normal((n, Nf - Nt))], axis=1)
        dB = _fine_increments(Z, Lp, perm)
        S_T[lo:hi], avg_path[lo:hi], acc = _integrate(dB, h, T, obs)
        for k in obs:
            integrals[k][lo:hi] = acc[k]

    if not (np.all(np.isfinite(S_T)) and np.all(S_T > 0.0)):
        raise FloatingPointError("terminal state not finite and positive")

    out = {
        "terminal_paths": S_T,
        "empirical_mean": float(np.mean(S_T)),
        "empirical_variance": float(np.var(S_T, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"avg": float(np.mean(avg_path))},
        "functional_se": {"avg": float(np.std(avg_path, ddof=1) / np.sqrt(num_paths))},
    }
    if observables:
        out["path_integrals"] = integrals
    return out


def refinement_study(num_paths: int = 200_000, dt: float = 0.01, T: float = 0.5,
                     seed: int = 42, levels=(1, 2, 4, 8)) -> dict:
    """Nested refinement: one fine fBm path, coarser levels by summing increments.

    Each step rule is compared with the closed-form map on the SAME paths, so
    sampling noise cancels and what is left is discretization bias. The map is a
    diagnostic here; solve_sde never uses it.
    """
    Nt = max(1, round(T / dt))
    dt = T / Nt
    M_max = max(levels)
    Nf = Nt * M_max
    Lp, perm = _fbm_factor(Nt, M_max, T)
    rng = np.random.default_rng(seed)
    steps = {"milstein": _milstein, "taylor4": _taylor4}
    S = {(r, M): np.empty(num_paths) for r in steps for M in levels}
    A = {(r, M): np.empty(num_paths) for r in steps for M in levels}
    S_map = np.empty(num_paths)

    for lo in range(0, num_paths, CHUNK):
        hi = min(lo + CHUNK, num_paths)
        dB = _fine_increments(rng.standard_normal((hi - lo, Nf)), Lp, perm)
        S_map[lo:hi] = X0 * np.exp(MU * T + SIGMA * dB.sum(axis=0))
        for M in levels:
            agg = M_max // M
            dB_M = dB.reshape(Nt * M, agg, hi - lo).sum(axis=1)
            for r, step in steps.items():
                S[r, M][lo:hi], A[r, M][lo:hi], _ = _integrate(dB_M, dt / M, T, {}, step)

    m_map, v_map = np.mean(S_map), np.var(S_map, ddof=1)
    out = {}
    print(f"Refinement study: {num_paths} paths, dt = {dt}, seed = {seed}")
    print("  bias is (scheme - closed form on the same paths) / closed form")
    for r in steps:
        print(f"  step = {r}")
        print("    M     h         mean        variance    avg         "
              "mean bias   var bias    RMS(S_T - closed form)")
        for M in levels:
            m, v = np.mean(S[r, M]), np.var(S[r, M], ddof=1)
            avg = np.mean(A[r, M])
            rms = np.sqrt(np.mean((S[r, M] - S_map) ** 2))
            out[r, M] = {"mean": m, "var": v, "avg": avg, "mean_bias": m / m_map - 1.0,
                         "var_bias": v / v_map - 1.0, "rms": rms}
            print(f"    {M:<4d}  {dt / M:<8.5f}  {m:.7f}   {v:.7f}   {avg:.7f}   "
                  f"{m / m_map - 1.0:+.2e}   {v / v_map - 1.0:+.2e}   {rms:.3e}")
        orders = [float(np.log2(out[r, c]["rms"] / out[r, f]["rms"]))
                  for c, f in zip(levels[:-1], levels[1:])]
        print("    order of RMS(S_T - closed form): "
              + ", ".join(f"{o:.3f}" for o in orders))
        for c, f in zip(levels[:-1], levels[1:]):
            move = [abs(out[r, c][k] / out[r, f][k] - 1.0) for k in ("mean", "var", "avg")]
            print(f"    M {c}->{f} movement: mean {move[0]:.2e}  var {move[1]:.2e}  "
                  f"avg {move[2]:.2e}   (limits 2.5e-4, 7.5e-4, 2.0e-4)")
    return out


if __name__ == "__main__":
    import time

    refinement_study()
    print(f"\nSUBSTEPS = {SUBSTEPS}")

    ref = (1.0976892028364211, 0.17610756380323575, 1.0421658116658807)
    for n_paths in (700_000, 400_000, 100_000):
        t0 = time.time()
        r = solve_sde(num_paths=n_paths, dt=0.01, T=0.5, seed=42)
        vals = (r["empirical_mean"], r["empirical_variance"], r["functionals"]["avg"])
        err = [abs(v - x) / x for v, x in zip(vals, ref)]
        print(f"num_paths={n_paths}  ({time.time() - t0:.1f} s)")
        print(f"  Empirical mean:     {vals[0]:.7f}  rel err {err[0]:.3%}")
        print(f"  Empirical variance: {vals[1]:.7f}  rel err {err[1]:.3%}")
        print(f"  avg:                {vals[2]:.7f}  rel err {err[2]:.3%}"
              f"  (se {r['functional_se']['avg']:.2e})")

    # dW hook: the default stream passed explicitly must reproduce the default run.
    dW = np.sqrt(0.01) * np.random.default_rng(42).standard_normal((50_000, 50))
    a = solve_sde(50_000, 0.01, 0.5, seed=42)
    b = solve_sde(50_000, 0.123, 0.5, seed=42, dW=dW)
    print("dW hook: dt =", b["dt"], " max |diff| vs default run =",
          float(np.max(np.abs(a["terminal_paths"] - b["terminal_paths"]))))
    o = solve_sde(1000, 0.01, 0.5, observables={"x": lambda s: s})
    print("obs hook:", o["path_integrals"]["x"].shape,
          " integral/T mean =", float(np.mean(o["path_integrals"]["x"]) / 0.5),
          " avg =", o["functionals"]["avg"])
