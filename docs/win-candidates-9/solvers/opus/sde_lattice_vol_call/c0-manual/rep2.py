import math
import numpy as np

MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22
N_LATTICE = 64
N_QUARTERS = 4

# Exact raw moments of theta ~ f(theta) = 10 theta (1 - theta^2)^4
_M1 = 256.0 / 693.0     # E[theta]   = int_0^1 (1-t^2)^5 dt
_M2 = 1.0 / 6.0         # E[theta^2] = int_0^1 (1-s)^5 ds
_M3 = 256.0 / 3003.0    # E[theta^3] = 3 int_0^1 t^2 (1-t^2)^5 dt


def _lattice():
    j = np.arange(N_LATTICE)
    w = 2 + (j * j) % 23
    p = w.astype(float) / float(w.sum())
    u = 0.0100 + 0.0055 * j
    return u, p


def _sample_theta(rng, shape):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - W^(1/5)), W ~ U(0,1)
    W = rng.random(shape)
    return np.sqrt(np.maximum(1.0 - W ** 0.2, 0.0))


def _call_table(F, K, vmax, M):
    """Undiscounted Black call E[(X-K)^+] for lognormal X with forward F and total variance V."""
    h = vmax / M
    tab = np.empty(M + 2)
    tab[0] = max(F - K, 0.0)
    lnFK = math.log(F / K)
    sq2 = math.sqrt(2.0)
    for i in range(1, M + 2):
        V = i * h
        s = math.sqrt(V)
        d1 = (lnFK + 0.5 * V) / s
        d2 = d1 - s
        N1 = 0.5 * (1.0 + math.erf(d1 / sq2))
        N2 = 0.5 * (1.0 + math.erf(d2 / sq2))
        tab[i] = F * N1 - K * N2
    return tab, h


def _hinge_conditional(Tsum, T, chunk=16384):
    """Per-path conditional expectation of 1{V>=vstar}(X-K)^+ given the theta draws,
    with the X leg integrated out (lognormal given V) and the four lattice draws summed out
    exactly (their sum lives on a 253-point lattice whose pmf is a 4-fold convolution)."""
    u, p = _lattice()
    pmf = np.array([1.0])
    for _ in range(N_QUARTERS):
        pmf = np.convolve(pmf, p)
    s = np.arange(pmf.size)
    Usum = N_QUARTERS * 0.0100 + 0.0055 * s
    q = T / N_QUARTERS   # each quarter's length (T = 1 -> 1/4)

    F = math.exp(MU * T)
    vmax = 0.47 * max(T, 1e-12) * 1.0
    vmax = max(vmax, q * (Usum[-1] + 0.10 * N_QUARTERS) * 1.001)
    M = 1 << 16
    tab, h = _call_table(F, K_STRIKE, vmax, M)
    dtab = np.diff(tab)
    inv_h = 1.0 / h

    Ub = q * Usum                      # (S,)
    n = Tsum.size
    g = np.empty(n)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        Vm = Ub[None, :] + (q * 0.10) * Tsum[a:b, None]
        pos = Vm * inv_h
        idx = pos.astype(np.int64)
        np.clip(idx, 0, M, out=idx)
        frac = pos - idx
        Cv = tab[idx] + frac * dtab[idx]
        Cv *= (Vm >= VSTAR)
        g[a:b] = Cv @ pmf
    return g


def _control_variate(g, Tsum):
    n = g.size
    raw = float(np.mean(g))
    se_raw = float(np.std(g, ddof=1) / math.sqrt(n))
    ET = 4.0 * _M1
    ET2 = 4.0 * _M2 + 12.0 * _M1 ** 2
    ET3 = 4.0 * _M3 + 36.0 * _M1 * _M2 + 24.0 * _M1 ** 3
    P = np.column_stack([Tsum, Tsum ** 2, Tsum ** 3])
    EP = np.array([ET, ET2, ET3])
    Pm = P.mean(axis=0)
    Pc = P - Pm
    gc = g - raw
    try:
        beta, *_ = np.linalg.lstsq(Pc, gc, rcond=None)
        est = raw - float((Pm - EP) @ beta)
        resid = gc - Pc @ beta
        se = float(np.std(resid, ddof=4) / math.sqrt(n))
        if (not np.isfinite(est)) or (not np.isfinite(se)) or abs(est - raw) > 6.0 * se_raw + 1e-15:
            return raw, se_raw
        return est, se
    except Exception:
        return raw, se_raw


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        dW = np.asarray(dW, dtype=float)
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
        dt = T / Nt

    n = int(num_paths)
    u, p = _lattice()

    # Per-path volatility draws, made once before the path starts
    jidx = rng.choice(N_LATTICE, size=(n, N_QUARTERS), p=p)
    theta = _sample_theta(rng, (n, N_QUARTERS))
    sig2 = u[jidx] + 0.10 * theta                       # (n, 4) quarterly variances

    q = T / N_QUARTERS
    if dW is None and not observables:
        # Exact: given the piecewise-constant volatility path, log X is Gaussian
        V = q * sig2.sum(axis=1)
        Z = rng.standard_normal(n)
        X = np.exp(MU * T - 0.5 * V + np.sqrt(V) * Z)
        acc = None
    else:
        # Step with the exact GBM transition on each grid step (consumes supplied increments)
        if dW is None:
            dW = math.sqrt(dt) * rng.standard_normal((n, Nt))
        X = np.ones(n)
        V = np.zeros(n)
        acc = {k: np.zeros(n) for k in (observables or {})}
        for m in range(Nt):
            tmid = (m + 0.5) * dt
            k = min(N_QUARTERS - 1, int(tmid / q))
            s2 = sig2[:, k]
            Xp, Vp = X, V
            X = X * np.exp((MU - 0.5 * s2) * dt + np.sqrt(s2) * dW[:, m])
            V = V + s2 * dt
            if acc:
                Sp = np.column_stack([Xp, Vp])
                Sn = np.column_stack([X, V])
                for name, phi in observables.items():
                    acc[name] += 0.5 * (np.asarray(phi(Sp)) + np.asarray(phi(Sn))) * dt

    paths = np.column_stack([X, V])

    # Hinge: conditional MC over the simulated theta draws; X leg and lattice leg integrated out
    Tsum = theta.sum(axis=1)
    g = _hinge_conditional(Tsum, T)
    hinge, hinge_se = _control_variate(g, Tsum)

    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(paths[:, 0])), float(np.mean(paths[:, 1]))],
        "empirical_variance": [float(np.var(paths[:, 0], ddof=1)),
                               float(np.var(paths[:, 1], ddof=1))],
        "functionals": {"hinge": float(hinge)},
        "functional_se": {"hinge": float(hinge_se)},
        "num_paths": n,
        "dt": dt,
        "T": T,
    }
    if acc:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r1 = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("mean:", r1["empirical_mean"], "var:", r1["empirical_variance"])
    print("hinge:", r1["functionals"]["hinge"], "+/-", r1["functional_se"]["hinge"])
    print("hinge (100k):", r2["functionals"]["hinge"], "+/-", r2["functional_se"]["hinge"])
