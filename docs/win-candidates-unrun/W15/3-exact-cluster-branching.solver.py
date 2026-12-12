"""Exact simulation of a near-critical exponential-kernel Hawkes process via the
Hawkes-Oakes Poisson-cluster (immigrant / offspring) representation.

State (N, lambda), column order (0 = N, 1 = lambda).
    dN: counting process with intensity lambda(t-)
    dlambda = -beta (lambda - lambda_inf) dt + a dN

No time grid enters the dynamics; `dt` only fixes the outer grid on which the
`observables` path integrals are split (and are integrated exactly piece by piece).
"""
import numpy as np

BETA = 2.0
A = 1.8
LAM_INF = 1.0
LAM_0 = 1.0
N_0 = 0.0

_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)
_GL_X = 0.5 * (_GL_X + 1.0)   # nodes on [0, 1]
_GL_W = 0.5 * _GL_W           # weights summing to 1


def _simulate_events(num_paths, T, rng):
    """Return (path_id, time) of every event on [0, T] for all paths (unsorted)."""
    # --- immigrants -------------------------------------------------------
    # Homogeneous part: rate lambda_inf on [0, T].
    n_imm = rng.poisson(LAM_INF * T, size=num_paths)
    pid = np.repeat(np.arange(num_paths), n_imm)
    tim = rng.uniform(0.0, T, size=pid.size)
    # Excess of lambda_0 over lambda_inf decays as exp(-beta t): second stream.
    excess = (LAM_0 - LAM_INF)
    if excess > 0.0:
        mass = excess * (1.0 - np.exp(-BETA * T)) / BETA
        n_ex = rng.poisson(mass, size=num_paths)
        pid_e = np.repeat(np.arange(num_paths), n_ex)
        v = rng.uniform(size=pid_e.size)
        tim_e = -np.log(1.0 - v * (1.0 - np.exp(-BETA * T))) / BETA
        pid = np.concatenate([pid, pid_e])
        tim = np.concatenate([tim, tim_e])

    all_pid = [pid]
    all_tim = [tim]
    gen_pid, gen_tim = pid, tim
    # --- offspring, one generation at a time --------------------------------
    while gen_pid.size:
        room = 1.0 - np.exp(-BETA * (T - gen_tim))
        n_child = rng.poisson((A / BETA) * room)
        keep = n_child > 0
        if not keep.any():
            break
        n_child = n_child[keep]
        parent_t = np.repeat(gen_tim[keep], n_child)
        parent_room = np.repeat(room[keep], n_child)
        child_pid = np.repeat(gen_pid[keep], n_child)
        v = rng.uniform(size=child_pid.size)
        child_t = parent_t - np.log1p(-v * parent_room) / BETA
        child_t = np.minimum(child_t, T)
        all_pid.append(child_pid)
        all_tim.append(child_t)
        gen_pid, gen_tim = child_pid, child_t
    return np.concatenate(all_pid), np.concatenate(all_tim)


def _path_integrals(observables, ev_pid, ev_tim, num_paths, Nt, T, chunk=20000):
    """Exact integral of phi(X_s) over [0, T] for each path.

    Per path the breakpoints are the union of the outer grid {k T/Nt} and the
    event times; on each piece N is constant and lambda is a pure exponential
    decay towards lambda_inf, so 4-point Gauss-Legendre is essentially exact.
    """
    names = list(observables)
    acc = {k: np.zeros(num_paths) for k in names}
    order = np.lexsort((ev_tim, ev_pid))
    ev_pid, ev_tim = ev_pid[order], ev_tim[order]
    grid = np.linspace(0.0, T, Nt + 1)
    bounds = np.searchsorted(ev_pid, np.arange(0, num_paths + chunk, chunk))

    for ci, p0 in enumerate(range(0, num_paths, chunk)):
        p1 = min(p0 + chunk, num_paths)
        P = p1 - p0
        lo, hi = bounds[ci], bounds[min(ci + 1, len(bounds) - 1)]
        e_pid = ev_pid[lo:hi] - p0
        e_tim = ev_tim[lo:hi]
        # union of grid points and events
        g_pid = np.repeat(np.arange(P), Nt + 1)
        g_tim = np.tile(grid, P)
        u_pid = np.concatenate([g_pid, e_pid])
        u_tim = np.concatenate([g_tim, e_tim])
        u_ev = np.concatenate([np.zeros(g_pid.size), np.ones(e_pid.size)])
        # events sort before a coincident grid point (measure-zero tie)
        o = np.lexsort((-u_ev, u_tim, u_pid))
        u_pid, u_tim, u_ev = u_pid[o], u_tim[o], u_ev[o]

        # N and sum_{tau <= t_j} exp(beta tau) just after element j, per path
        cum_n = np.cumsum(u_ev)
        cum_s = np.cumsum(u_ev * np.exp(BETA * u_tim))
        first = np.searchsorted(u_pid, np.arange(P))        # first element of each path
        base_n = np.where(first > 0, cum_n[first - 1], 0.0)
        base_s = np.where(first > 0, cum_s[first - 1], 0.0)
        n_j = N_0 + cum_n - base_n[u_pid]
        s_j = cum_s - base_s[u_pid]

        same = u_pid[:-1] == u_pid[1:]
        j = np.nonzero(same)[0]
        t0 = u_tim[j]
        h = u_tim[j + 1] - t0
        nj = n_j[j]
        sj = s_j[j]
        pj = u_pid[j]
        for xq, wq in zip(_GL_X, _GL_W):
            s = t0 + h * xq
            lam = LAM_INF + (LAM_0 - LAM_INF) * np.exp(-BETA * s) \
                + A * np.exp(-BETA * s) * sj
            X = np.column_stack([nj, lam])
            for k in names:
                val = np.asarray(observables[k](X), dtype=float)
                acc[k][p0:p1] += np.bincount(pj, weights=wq * h * val, minlength=P)
    return acc


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # dW is accepted only for its shape: there is no Brownian motion here.
    if dW is not None:
        Nt = dW.shape[1]
        dt = T / Nt
    else:
        Nt = max(1, round(T / dt))
        dt = T / Nt

    rng = np.random.default_rng(seed)       # stream independent of dt
    ev_pid, ev_tim = _simulate_events(num_paths, T, rng)

    N_T = np.bincount(ev_pid, minlength=num_paths).astype(float) + N_0
    lam_T = (LAM_INF + (LAM_0 - LAM_INF) * np.exp(-BETA * T)
             + A * np.bincount(ev_pid, weights=np.exp(-BETA * (T - ev_tim)),
                               minlength=num_paths))
    X = np.column_stack([N_T, lam_T])

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(m) for m in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = _path_integrals(observables, ev_pid, ev_tim,
                                                num_paths, Nt, T)
    sd = np.std(X, axis=0, ddof=1) / np.sqrt(num_paths)
    out["functionals"] = {"E_N": float(np.mean(N_T)), "E_lambda": float(np.mean(lam_T))}
    out["functional_se"] = {"E_N": float(sd[0]), "E_lambda": float(sd[1])}
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:     ", r["empirical_mean"])
    print("Empirical variance: ", r["empirical_variance"])
    print("functionals:", r["functionals"], "se:", r["functional_se"])
    r2 = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("50k functionals:", r2["functionals"])

    # hook: explicit dW (values ignored, shape sets Nt)
    dW = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((2000, 50))
    print("dW hook dt:", solve_sde(2000, 0.04, 1.0, dW=dW)["dt"])

    # hook: observables = generator images of the declared Dynkin test functions
    obs = {
        "L0": lambda X: X[:, 1],
        "L1": lambda X: 2 * X[:, 1] * (-BETA * (X[:, 1] - LAM_INF) + A * X[:, 1]) + A**2 * X[:, 1],
    }
    big = solve_sde(200000, 0.04, 1.0, observables=obs)
    print("obs hook:", {k: v.shape for k, v in big["path_integrals"].items()})
    T_ = big["terminal_paths"]
    print("Dynkin E[N(1)] =", T_[:, 0].mean(), " vs  E[int lambda] =", big["path_integrals"]["L0"].mean())
    print("Dynkin E[lam^2]-lam0^2 =", (T_[:, 1] ** 2).mean() - LAM_0**2,
          " vs  E[int L1] =", big["path_integrals"]["L1"].mean())
    # grid independence of the exact integral
    big2 = solve_sde(200000, 0.01, 1.0, observables=obs)
    print("integral grid-independence:",
          abs(big["path_integrals"]["L1"].mean() - big2["path_integrals"]["L1"].mean()))
