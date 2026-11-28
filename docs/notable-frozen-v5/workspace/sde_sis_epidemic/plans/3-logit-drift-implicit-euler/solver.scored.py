"""Stochastic SIS epidemic: drift-implicit Euler in the logit coordinate.

Y = log(I/(N-I)) satisfies dY = F(Y) dt + sigma*N dW with
    F(Y) = a - (mu+gamma) e^Y + 0.5 sigma^2 N^2 tanh(Y/2),   a = beta*N - mu - gamma
(equivalent to (a - beta I)(1+e^Y) + ..., since I (1+e^Y) = N e^Y).
Each step solves G(Y1) = Y1 - Y0 - h F(Y1) - sigma N dW = 0 (G strictly increasing)
by Newton with a per-path bracket and bisection fallback.
"""
import numpy as np

X_0, N_POP, BETA, MU, GAMMA, SIGMA = 90.0, 100.0, 0.5, 20.0, 25.0, 0.03
A = BETA * N_POP - MU - GAMMA
MG = MU + GAMMA
K2 = 0.5 * SIGMA**2 * N_POP**2        # 0.5 sigma^2 N^2
SN = SIGMA * N_POP
YMAX = 700.0


def _F(y):
    return A - MG * np.exp(y) + K2 * np.tanh(0.5 * y)


def _dF(y):
    return -MG * np.exp(y) + 0.5 * K2 / np.cosh(0.5 * y) ** 2


def _implicit_step(y0, noise, h, stats):
    """Solve y - y0 - h F(y) - noise = 0 for every path."""
    c = y0 + noise
    y = np.clip(c.copy(), -YMAX, YMAX)
    lo = np.full(y.shape, -np.inf)
    hi = np.full(y.shape, np.inf)
    active = np.ones(y.shape, dtype=bool)
    resid = 0.0
    for it in range(1, 51):
        ya = y[active]
        G = ya - c[active] - h * _F(ya)
        absG = np.abs(G)
        idx = np.flatnonzero(active)
        done = absG < 1e-12
        # update bracket from sign of G (G increasing: G>0 => root below y)
        pos = G > 0
        hi_a = hi[idx]; lo_a = lo[idx]
        hi_a = np.where(pos, np.minimum(hi_a, ya), hi_a)
        lo_a = np.where(~pos, np.maximum(lo_a, ya), lo_a)
        hi[idx] = hi_a; lo[idx] = lo_a
        dG = 1.0 - h * _dF(ya)
        yn = ya - G / dG
        bad = ~((yn > lo_a) & (yn < hi_a)) | ~np.isfinite(yn)
        if bad.any():
            both = np.isfinite(lo_a) & np.isfinite(hi_a)
            mid = 0.5 * (lo_a + hi_a)
            out = np.where(pos, ya - 1.0, ya + 1.0)   # bracket not closed: step outward
            yn = np.where(bad, np.where(both, mid, out), yn)
        yn = np.clip(yn, -YMAX, YMAX)
        y[idx] = np.where(done, ya, yn)
        active[idx[done]] = False
        stats["iters"] = max(stats["iters"], it)
        if not active.any():
            resid = 0.0
            break
    else:
        G = y - c - h * _F(y)
        resid = float(np.max(np.abs(G[active]))) if active.any() else 0.0
    # final residual for diagnostics
    Gf = y - c - h * _F(y)
    stats["resid"] = max(stats["resid"], float(np.max(np.abs(Gf))), resid)
    return y


def _to_I(y):
    return N_POP / (1.0 + np.exp(-y))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    y = np.full(num_paths, np.log(X_0 / (N_POP - X_0)))
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    I = _to_I(y)
    stats = {"iters": 0, "resid": 0.0}

    for n in range(Nt):
        I_prev = I
        y = _implicit_step(y, SN * dW[:, n], dt, stats)
        I = _to_I(y)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(I_prev) + phi(I)) * dt

    out = {
        "terminal_paths": I,
        "empirical_mean": float(np.mean(I)),
        "empirical_variance": float(np.var(I, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "newton_max_iter": stats["iters"],
        "newton_max_resid": stats["resid"],
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']:.6f}   (ref 6.60172)")
    print(f"Empirical variance: {r['empirical_variance']:.6f}   (ref 39.7989)")
    print(f"Newton max iters {r['newton_max_iter']}, max |G| {r['newton_max_resid']:.2e}")
    I = r["terminal_paths"]
    print("finite:", bool(np.all(np.isfinite(I))), " in [0,N]:", bool(I.min() >= 0 and I.max() <= N_POP))
    for d in (0.02, 0.01, 0.005):
        q = solve_sde(200000, d, 0.5, seed=42)
        print(f"dt={d}: mean {q['empirical_mean']:.5f} ({q['empirical_mean']/6.60172-1:+.3%}), "
              f"var {q['empirical_variance']:.4f} ({q['empirical_variance']/39.7989-1:+.3%}), "
              f"iters {q['newton_max_iter']}")
    dWt = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.5, 0.5, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.02, 0.5, observables={"x": lambda a: a})["path_integrals"]["x"].shape)
