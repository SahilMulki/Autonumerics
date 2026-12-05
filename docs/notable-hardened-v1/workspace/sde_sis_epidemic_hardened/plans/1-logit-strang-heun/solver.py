"""Stochastic SIS epidemic, dI = I[(beta N - mu - gamma) - beta I] dt + sigma I (N - I) dW.

Scheme: logit (Lamperti-type) coordinate Y = log(I / (N - I)), under which the noise is
additive (sigma N dW) and the boundaries 0, N map to -/+ infinity, then Strang splitting:

    A(dt/2)  exact flow of dY/dt = a + (a - beta N) e^Y   (the logistic drift, closed form)
    B(dt)    stochastic Heun on dY = 0.5 sigma^2 N^2 tanh(Y/2) dt + sigma N dW
    A(dt/2)

No clipping of the state anywhere: I = N * expit(Y) lies in [0, N] by construction.
"""
import numpy as np

N_POP = 100.0
BETA = 0.5
MU = 20.0
GAMMA = 25.0
SIGMA = 0.03
X_0 = 90.0

_A = BETA * N_POP - MU - GAMMA          # 5
_C_NOISE = SIGMA * N_POP                # additive noise amplitude in Y
_C_DRIFT = 0.5 * SIGMA ** 2 * N_POP ** 2  # Ito-correction amplitude: 0.5 sigma^2 N^2 tanh(Y/2)
_EXP_CAP = 700.0                        # overflow guard on exp argument only (not a state clip)


def _I_from_Y(Y):
    # N * expit(Y) = 0.5 N (1 + tanh(Y/2)): stable, lies in [0, N]
    return N_POP * 0.5 * (1.0 + np.tanh(0.5 * Y))


def _flow_A(Y, h):
    """Exact flow of dY/dt = a - (beta N - a) e^Y over time h.
    u = e^{-Y} obeys du/dt = -a u + (beta N - a), so u(h) = u* + (u0 - u*) e^{-a h}."""
    u0 = np.exp(np.minimum(-Y, _EXP_CAP))
    u_star = (BETA * N_POP - _A) / _A
    u = u_star + (u0 - u_star) * np.exp(-_A * h)
    return -np.log(u)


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
        num_paths = dW.shape[0]

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    Y = np.full(num_paths, np.log(X_0 / (N_POP - X_0)), dtype=float)
    I = np.full(num_paths, X_0, dtype=float)
    half = 0.5 * dt

    for n in range(Nt):
        I_prev = I
        Y = _flow_A(Y, half)
        # B: stochastic Heun, additive noise
        dWn = dW[:, n]
        b0 = _C_DRIFT * np.tanh(0.5 * Y)
        Yt = Y + b0 * dt + _C_NOISE * dWn
        b1 = _C_DRIFT * np.tanh(0.5 * Yt)
        Y = Y + 0.5 * (b0 + b1) * dt + _C_NOISE * dWn
        Y = _flow_A(Y, half)
        I = _I_from_Y(Y)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(I_prev) + phi(I)) * dt

    out = {
        "terminal_paths": I,
        "empirical_mean": float(np.mean(I)),
        "empirical_variance": float(np.var(I, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min/max terminal:   {res['terminal_paths'].min():.4g} / {res['terminal_paths'].max():.4g}")
    # CRN levels: dt, dt/2, dt/4 on one Brownian path
    M, Nf = 200000, 100
    dWf = np.sqrt(0.5 / Nf) * np.random.default_rng(1).standard_normal((M, Nf))
    for agg in (4, 2, 1):
        d = dWf.reshape(M, -1, agg).sum(axis=2)
        r = solve_sde(M, 0.5 / d.shape[1], 0.5, dW=d)
        print(f"dW hook  dt={r['dt']:.4f}  mean={r['empirical_mean']:.5f}  var={r['empirical_variance']:.4f}")
    o = solve_sde(2000, 0.02, 0.5, observables={"x": lambda a: a})
    print("obs hook:", o["path_integrals"]["x"].shape)
