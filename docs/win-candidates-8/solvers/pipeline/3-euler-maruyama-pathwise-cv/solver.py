"""Euler-Maruyama on X with M Brownian-bridge substeps per graded step, V exact,
compound-Poisson jump factor applied once, hinge by a pathwise two-feature control variate.

State (X, V):  dX = mu X dt + sigma(t) X dW + X(t-) d(sum (e^J - 1)),  dV = sigma(t)^2 dt.
sigma(t) is piecewise constant on four quarters with i.i.d. per-path theta_k.
"""
import numpy as np

# ---- problem constants (problem_spec.json) ---------------------------------
MU = 0.03
SIG_BASE, SIG_SCALE = 0.10, 0.50
LAM = 0.80
J_SHIFT, J_SCALE = 0.15, 0.65
BETA_A, BETA_B = 2.0, 5.0
X0 = 1.0
K_STRIKE, A0 = 2.1, 0.05
E_EXPJ = 1.406653939679407          # E[e^J]   (spec derived constant)
E_EXP2J = 2.0014266372486285        # E[e^{2J}]
QUARTER = 0.25
NMAX = 18                           # marks drawn per path; P(N > 18) ~ 1e-19


def _theta_quadrature(n=80):
    """80-point Gauss-Legendre on (0,1) with weight 10 t (1 - t^2)^4."""
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (x + 1.0)
    w = 0.5 * w * 10.0 * t * (1.0 - t * t) ** 4
    return t, w


def _control_means():
    """Exact means of F1 = D X(1) and F2 = D X(1)^2, D = exp(-A/a0)."""
    t, w = _theta_quadrature()
    q = (SIG_BASE + SIG_SCALE * t) ** 2 / 4.0
    e_damp = np.sum(w * np.exp(-q / A0))
    e_damp_v = np.sum(w * np.exp(q * (1.0 - 1.0 / A0)))
    e_v = np.sum(w * np.exp(q))
    EF1 = np.exp(MU) * e_damp ** 2 * np.exp(LAM * (E_EXPJ - 1.0))
    EF2 = (np.exp(2.0 * MU) * e_damp_v ** 2 * e_v ** 2
           * np.exp(LAM * (E_EXP2J - 1.0)))
    return np.array([EF1, EF2])


def _draw_static(rng, P):
    """theta (P,4) and the compound-Poisson log-jump sum S (P,) -- dt independent."""
    u = rng.random((P, 4))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    N = rng.poisson(LAM, size=P)
    B = rng.beta(BETA_A, BETA_B, size=(P, NMAX))
    mask = np.arange(NMAX)[None, :] < N[:, None]
    S = J_SHIFT * N + J_SCALE * np.sum(np.where(mask, B, 0.0), axis=1)
    over = np.nonzero(N > NMAX)[0]                 # essentially never
    for i in over:
        extra = N[i] - NMAX
        S[i] += J_SCALE * np.sum(rng.beta(BETA_A, BETA_B, size=extra)) \
            + 0.0
    return theta, N, B, S


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None,
              n_sub: int = 4) -> dict:
    P = int(num_paths)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    M = int(n_sub)
    h = dt / M
    rng = np.random.default_rng(seed)

    # --- everything that is not a Brownian increment, first, dt-independent ---
    theta, N, B, S = _draw_static(rng, P)
    sig = SIG_BASE + SIG_SCALE * theta              # (P,4)
    sig2 = sig * sig
    A = 0.5 * (sig2[:, 0] + sig2[:, 1]) * 0.5       # (s1^2 + s2^2)/4
    D = np.exp(-A / A0)

    # jump times only when the path integrals need the state in time
    track = bool(observables)
    if track:
        U = rng.random((P, NMAX))
        mask = np.arange(NMAX)[None, :] < N[:, None]
        Jmark = J_SHIFT + J_SCALE * B                 # (P,NMAX)
        Jt = np.where(mask, U * T, np.inf)

    # overlap of each outer step with each quarter -> exact V, sigma_eff for X
    edges = np.array([0.0, QUARTER, 2 * QUARTER, 3 * QUARTER, max(T, 4 * QUARTER)])
    tn = np.arange(Nt + 1) * dt
    lo = np.maximum(tn[:-1, None], edges[None, :-1])
    hi = np.minimum(tn[1:, None], edges[None, 1:])
    wq = np.clip(hi - lo, 0.0, None)
    wq[wq < 1e-9 * dt] = 0.0
    wq *= (dt / wq.sum(axis=1, keepdims=True))          # (Nt,4), rows sum to dt

    X = np.full(P, X0, dtype=float)
    V = np.zeros(P)
    obs = observables or {}
    acc = {k: np.zeros(P) for k in obs}

    def _state(Xa, Va):
        return np.stack([Xa, Va], axis=1)

    sq_h = np.sqrt(h)
    for n in range(Nt):
        v_inc = sig2 @ wq[n]                        # int sigma^2 over this step
        s_eff = np.sqrt(v_inc / dt)                 # law-preserving sigma_eff
        if dW is None:
            sub = sq_h * rng.standard_normal((P, M))
        else:
            Z = rng.standard_normal((P, M))
            sub = sq_h * (Z - Z.mean(axis=1, keepdims=True)) + dW[:, n:n + 1] / M
        if track:
            prev = _state(X, V)
        for j in range(M):
            X = X * (1.0 + MU * h + s_eff * sub[:, j])      # EM, pre-step X
        V = V + v_inc
        if track:
            t0, t1 = n * dt, (n + 1) * dt
            hit = (Jt >= t0) & (Jt < t1) if n < Nt - 1 else (Jt >= t0)
            X = X * np.exp(np.sum(np.where(hit, Jmark, 0.0), axis=1))
            cur = _state(X, V)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(prev) + phi(cur)) * dt
    if not track:
        X = X * np.exp(S)

    # --- hinge: pathwise payoff + two-feature control variate with exact means ---
    y = D * np.maximum(X - K_STRIKE, 0.0)
    F = np.stack([D * X, D * X * X], axis=1)
    EF = _control_means()
    Fc = F - F.mean(axis=0)
    yc = y - y.mean()
    cov = Fc.T @ Fc
    beta = np.linalg.solve(cov, Fc.T @ yc)
    adj = y - (F - EF) @ beta
    hinge = float(np.mean(adj))
    hinge_se = float(np.std(adj, ddof=1) / np.sqrt(P))

    paths = np.stack([X, V], axis=1)
    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(m) for m in np.mean(paths, axis=0)],
        "empirical_variance": [float(v) for v in np.var(paths, axis=0, ddof=1)],
        "num_paths": P,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ex = {"mean": [1.4266416015204344, 0.08860750360750361],
          "var": [0.55063842354792, 6.81530445464428e-4]}
    for P in (400000, 100000):
        r = solve_sde(P, 0.01, 1.0, 42)
        print(f"P={P} dt={r['dt']}")
        print("  mean:", r["empirical_mean"], " exact:", ex["mean"])
        print("  var :", r["empirical_variance"], " exact:", ex["var"])
        print("  rel mean err:", [abs(a / b - 1) for a, b in zip(r["empirical_mean"], ex["mean"])])
        print("  rel var  err:", [abs(a / b - 1) for a, b in zip(r["empirical_variance"], ex["var"])])
        print(f"  hinge={r['functionals']['hinge']:.8f}  se={r['functional_se']['hinge']:.3e}"
              f"  rel se={r['functional_se']['hinge']/r['functionals']['hinge']:.3e}")
        X, V = r["terminal_paths"][:, 0], r["terminal_paths"][:, 1]
        print("  min X:", X.min(), " V range:", V.min(), V.max())
        print("  mean(logX+V/2):", np.mean(np.log(X) + 0.5 * V), "(0.29857)",
              " mean(X^2 e^-V):", np.mean(X ** 2 * np.exp(-V)), "(2.36586)",
              " martingale:", np.mean((np.log(X) + 0.5 * V) * (V - 0.08860750360750361)))
    # M = 4 vs 8
    for M in (4, 8):
        r = solve_sde(400000, 0.01, 1.0, 42, n_sub=M)
        print(f"n_sub={M}: hinge={r['functionals']['hinge']:.8f} se={r['functional_se']['hinge']:.2e} "
              f"var X={r['empirical_variance'][0]:.6f}")
    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dWt)["dt"])
    dWc = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook dt (coarse):", solve_sde(1000, 0.01, 1.0, dW=dWc)["dt"])
    po = solve_sde(1000, 0.01, 1.0, observables={"x": lambda s: s[:, 0]})
    print("obs hook:", po["path_integrals"]["x"].shape, float(po["path_integrals"]["x"].mean()))
