"""Drift-implicit Euler in the logit coordinate for the stochastic SIS epidemic model.

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,   I(0) = 90,  I in (0, N)

With Y = log(I / (N - I)) (I = N expit(Y)) the noise is additive:

    dY = h(Y) dt + sigma N dW,
    h(Y) = a + (a - beta N) e^Y + 0.5 sigma^2 N^2 tanh(Y/2)
         = 5 - 45 e^Y + 4.5 tanh(Y/2)   for the contract parameters,

Backward Euler step:  Y_{n+1} - dt h(Y_{n+1}) = Y_n + sigma N dW_n.
h' < 0 everywhere, so the left side is strictly increasing with slope >= 1 and the step has exactly one
root.  It is solved by a bracketed (safeguarded) vectorised Newton iteration.  No clipping anywhere:
the terminal map I = N expit(Y) lies in [0, N] by construction.
"""
import numpy as np

# --- problem parameters (problem_spec.json) ---
N_POP = 100.0
BETA = 0.5
MU = 20.0
GAMMA = 25.0
SIGMA = 0.03
X_0 = 90.0

A = BETA * N_POP - MU - GAMMA          # 5
# Logit-coordinate drift  h(Y) = A + (A - BETA*N) e^Y + 0.5 sigma^2 N^2 tanh(Y/2)
#   N (A - BETA I)/(N - I) with I = N e^Y/(1+e^Y)  =  A + (A - BETA N) e^Y
C_EXP = A - BETA * N_POP               # -45
C_TANH = 0.5 * SIGMA ** 2 * N_POP ** 2  # 4.5
G_Y = SIGMA * N_POP                    # 3  (additive noise amplitude in Y)

_EXP_CLAMP = 50.0
_TOL = 1e-12
_MAX_IT = 200


def _h(Y):
    return A + C_EXP * np.exp(np.minimum(Y, _EXP_CLAMP)) + C_TANH * np.tanh(0.5 * Y)


def _dh(Y):
    s = 1.0 / np.cosh(0.5 * Y)
    return C_EXP * np.exp(np.minimum(Y, _EXP_CLAMP)) + 0.5 * C_TANH * s * s


def _expit_scaled(Y):
    """N * expit(Y) without overflow."""
    out = np.empty_like(Y)
    pos = Y >= 0
    ez = np.exp(-Y[pos])
    out[pos] = N_POP / (1.0 + ez)
    ez = np.exp(Y[~pos])
    out[~pos] = N_POP * ez / (1.0 + ez)
    return out


def _implicit_step(rhs, dt, stats):
    """Solve F(Y) = Y - dt h(Y) - rhs = 0 per path.  F is strictly increasing, F' >= 1."""
    # Rigorous bracket from  -45 e^Y < 0  and  |tanh| <= 1 :
    #   if h(rhs) >= 0 the root is in [rhs, rhs + dt (A + C_TANH)]
    #   else              the root is in [rhs + dt (A - C_TANH - |C_EXP| e^rhs), rhs]
    h0 = _h(rhs)
    pos = h0 >= 0.0
    ex = np.exp(np.minimum(rhs, _EXP_CLAMP))
    hi = np.where(pos, rhs + dt * (A + C_TANH), rhs)
    lo = np.where(pos, rhs, rhs + dt * (A - C_TANH + C_EXP * ex))
    Y = hi.copy()                        # start right of the root: Newton is monotone where F is convex
    res = 0.0
    it = 0
    for it in range(1, _MAX_IT + 1):
        F = Y - dt * _h(Y) - rhs
        res = float(np.max(np.abs(F)))
        if res < _TOL:
            it -= 1
            break
        up = F > 0.0
        hi = np.where(up, Y, hi)
        lo = np.where(up, lo, Y)
        Yn = Y - F / (1.0 - dt * _dh(Y))
        bad = (Yn < lo) | (Yn > hi) | ~np.isfinite(Yn)
        Y = np.where(bad, 0.5 * (lo + hi), Yn)
    else:
        F = Y - dt * _h(Y) - rhs
        res = float(np.max(np.abs(F)))
    stats["max_iter"] = max(stats["max_iter"], it)
    stats["max_res"] = max(stats["max_res"], res)
    return Y


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    stats = {"max_iter": 0, "max_res": 0.0}

    Y = np.full(num_paths, np.log(X_0 / (N_POP - X_0)), dtype=float)
    I = np.full(num_paths, X_0, dtype=float)

    for n in range(Nt):
        I_prev = I
        Y = _implicit_step(Y + G_Y * dW[:, n], dt, stats)
        I = _expit_scaled(Y)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(I_prev) + phi(I)) * dt

    out = {
        "terminal_paths": I,
        "empirical_mean": float(np.mean(I)),
        "empirical_variance": float(np.var(I, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "newton_max_iter": stats["max_iter"],
        "newton_max_residual": stats["max_res"],
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']:.6f}")
    print(f"Empirical variance: {r['empirical_variance']:.6f}")
    print(f"min/max terminal:   {r['terminal_paths'].min():.4g} / {r['terminal_paths'].max():.4g}, "
          f"finite={bool(np.all(np.isfinite(r['terminal_paths'])))}")
    print(f"Newton: max iterations {r['newton_max_iter']}, max final residual {r['newton_max_residual']:.2e}")

    # dW hook + CRN ladder on shared increments (dt, dt/2, dt/4)
    M, dt0, T = 20000, 0.02, 0.5
    Nf = 4 * round(T / dt0)
    dWf = np.sqrt(T / Nf) * np.random.default_rng(0).standard_normal((M, Nf))
    xs = []
    for agg in (4, 2, 1):
        d = dWf.reshape(M, -1, agg).sum(axis=2)
        res = solve_sde(M, dt0, T, dW=d)
        xs.append(res["terminal_paths"])
        print(f"dW hook: dt={res['dt']:.5f}  mean={res['empirical_mean']:.5f}  var={res['empirical_variance']:.5f}"
              f"  newton_it={res['newton_max_iter']} res={res['newton_max_residual']:.1e}")
    s0, s1 = np.mean(np.abs(xs[0] - xs[1])), np.mean(np.abs(xs[1] - xs[2]))
    print(f"CRN strong order estimate: {np.log2(s0 / s1):.3f}")

    # observables hook (Dynkin): phi = X
    o = solve_sde(1000, 0.02, 1.0, observables={"x": lambda a: a})
    print("obs hook:", o["path_integrals"]["x"].shape)
