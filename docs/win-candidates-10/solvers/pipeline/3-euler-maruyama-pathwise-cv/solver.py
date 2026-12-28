"""GBM with five fixed-date mean-one multiplicative shocks (graded coordinates (log X, C)).

Plan 3: Euler-Maruyama on the continuous leg, shocks drawn exactly once per path before the
path starts, and a pathwise hinge estimator (no conditional formula) under a linear control
variate on the independent drivers, every control having an exact mean.
"""
import numpy as np

# ---- problem constants -------------------------------------------------------------------
MU, SIGMA = 0.03, 0.20
X0 = 1.0
A = (0.25, 0.50, 2.40, 1.05, 0.49)
LAM = 2.6
KSTRIKE, CSTAR = 1.15, 1.20
T_SHOCK = (0.2, 0.4, 0.6, 0.8, 1.0)

_J = np.arange(24)
_W = 3 + (_J ** 3) % 29
_PW = _W / _W.sum()                                  # 384 total
_CDF1 = np.cumsum(_PW)
_Z1_MEAN = float(np.sum(_J * _PW))
_Z1_M2 = float(np.sum(_J ** 2 * _PW))

KAPPA = (
    float(np.log(np.sum(_PW * np.exp(A[0] * _J)))),
    float(LAM * (np.exp(A[1]) - 1.0)),
    float(3.0 * np.log((np.exp(A[2]) - 1.0) / A[2])),
    float(0.5 * A[3] ** 2),
    float(np.log((np.exp(A[4]) - 1.0) / A[4])),
)

# Fixed internal substep count per outer step (h = dt / M). Fixed, never pinned in h.
SUBSTEPS = 1


def _draw_shocks(rng, n):
    """Z_1..Z_5 in a fixed order, independent of dt, M and of whether dW is supplied."""
    u1 = rng.random(n)
    z1 = np.minimum(np.searchsorted(_CDF1, u1, side="right"), 23).astype(float)
    z2 = rng.poisson(LAM, n).astype(float)
    u3 = rng.random((n, 3))
    z3 = u3.sum(axis=1)
    z4 = rng.standard_normal(n)
    u4 = rng.random(n)
    return z1, z2, z3, z4, u4


def _control_matrix(z, logy, w1, T):
    """Controls centred by their exact means. Returns (N, p) array."""
    z1, z2, z3, z4, u4 = z
    cols = [
        w1, w1 ** 2 - T,
        z1 - _Z1_MEAN, z1 ** 2 - _Z1_M2,
        z2 - LAM, z2 ** 2 - (LAM + LAM ** 2),
        z3 - 1.5, (z3 - 1.5) ** 2 - 0.25,
        z4, z4 ** 2 - 1.0,
        u4 - 0.5, (u4 - 0.5) ** 2 - 1.0 / 12.0,
    ]
    for k in range(5):
        cols.append(np.exp(logy[k]) - 1.0)
    cols.append(np.exp(sum(logy) + SIGMA * w1 - 0.5 * SIGMA ** 2 * T) - 1.0)
    return np.column_stack(cols)


def _cv_estimate(payoff, ctrl):
    """Least-squares control variate. Returns (adjusted mean, standard error, raw SE)."""
    n = payoff.shape[0]
    cm = ctrl - ctrl.mean(axis=0)
    sd = cm.std(axis=0)
    sd[sd == 0.0] = 1.0
    cs = cm / sd
    pc = payoff - payoff.mean()
    G = cs.T @ cs
    b = np.linalg.solve(G + 1e-10 * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), cs.T @ pc)
    adj = payoff - (ctrl / sd) @ b                   # controls already have exact mean zero
    est = float(adj.mean())
    se = float(adj.std(ddof=1) / np.sqrt(n))
    raw_se = float(payoff.std(ddof=1) / np.sqrt(n))
    return est, se, raw_se


def _solve(num_paths, dt, T, seed, dW, observables, M):
    rng = np.random.default_rng(seed)
    N = num_paths
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M

    # shocks first, fixed order
    z = _draw_shocks(rng, N)
    z1, z2, z3, z4, u4 = z
    zs = (z1, z2, z3, z4, u4)
    logy = [A[k] * zs[k] - KAPPA[k] for k in range(5)]

    # outer step at whose end each shock lands
    landing = {}
    for k, tk in enumerate(T_SHOCK):
        n_k = 0
        while n_k < Nt - 1 and (n_k + 1) * dt < tk - 1e-12:
            n_k += 1
        landing.setdefault(n_k, []).append(k)

    logXt = np.zeros(N)           # continuous leg: log X without the accumulated shocks
    C = np.zeros(N)
    W1 = np.zeros(N)
    n_clip = 0
    obs = observables or {}
    acc = {k: np.zeros(N) for k in obs}
    if obs:
        prev = {k: phi(np.column_stack((logXt + C, C))) for k, phi in obs.items()}

    sh = np.sqrt(h)
    for n in range(Nt):
        if dW is not None:
            dn = dW[:, n]
            if M == 1:
                subs = [dn]
            else:
                Zs = sh * rng.standard_normal((N, M))
                sub = Zs - Zs.mean(axis=1, keepdims=True) + dn[:, None] / M
                subs = [sub[:, m] for m in range(M)]
        else:
            subs = [sh * rng.standard_normal(N) for _ in range(M)]
            dn = subs[0] if M == 1 else np.sum(subs, axis=0)
        W1 += dn
        for dw in subs:
            factor = 1.0 + MU * h + SIGMA * dw
            n_clip += int(np.count_nonzero(factor <= 1e-300))
            logXt += np.log(np.maximum(factor, 1e-300))
        for k in landing.get(n, ()):
            C += logy[k]
        if obs:
            state = np.column_stack((logXt + C, C))
            for k, phi in obs.items():
                cur = phi(state)
                acc[k] += 0.5 * (prev[k] + cur) * dt
                prev[k] = cur

    logX = logXt + C
    terminal = np.column_stack((logX, C))

    payoff = (C >= CSTAR) * np.maximum(np.exp(logX) - KSTRIKE, 0.0)
    ctrl = _control_matrix(z, logy, W1, T)
    hinge, hinge_se, hinge_se_raw = _cv_estimate(payoff, ctrl)

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "hinge_raw_mean": float(payoff.mean()),
        "hinge_raw_se": hinge_se_raw,
        "trigger_frac": float(np.mean(C >= CSTAR)),
        "n_clipped": n_clip,
    }
    if observables:
        out["path_integrals"] = acc
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    return _solve(num_paths, dt, T, seed, dW, observables, SUBSTEPS)


if __name__ == "__main__":
    exact = {"mean": [-2.693811548621, -2.703811548621],
             "var": [5.724021445719, 5.684021445719]}
    res = {}
    for N in (1_000_000, 250_000):
        r = solve_sde(N, 0.01, 1.0, seed=42)
        res[N] = r
        print(f"N={N}: mean={r['empirical_mean']} var={r['empirical_variance']}")
        print(f"   rel err mean={[abs(a/b-1) for a,b in zip(r['empirical_mean'], exact['mean'])]}"
              f" var={[abs(a/b-1) for a,b in zip(r['empirical_variance'], exact['var'])]}")
        print(f"   hinge={r['functionals']['hinge']:.6f} se={r['functional_se']['hinge']:.6f} "
              f"(raw {r['hinge_raw_mean']:.6f} se {r['hinge_raw_se']:.6f}) "
              f"trigger={r['trigger_frac']:.4f} clipped={r['n_clipped']}")
    a, b = res[1_000_000], res[250_000]
    dh = a["functionals"]["hinge"] - b["functionals"]["hinge"]
    cse = np.hypot(a["functional_se"]["hinge"], b["functional_se"]["hinge"])
    print(f"two-count: diff={dh:.6f} combined se={cse:.6f} ratio={dh/cse:.2f}")

    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dWt)["dt"])
    po = solve_sde(1000, 0.01, 1.0,
                   observables={"x": lambda s: s[:, 0] - s[:, 1]})["path_integrals"]["x"]
    print("obs hook:", po.shape)
