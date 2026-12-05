"""Stochastic SIS epidemic, explicit Milstein in the log coordinate Z = log I.

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,  I(0) = 90

Ito's formula with Z = log I (I = e^Z):

    dZ = a(Z) dt + b(Z) dW
    a(Z) = r - beta I - 0.5 sigma^2 (N - I)^2,   r = beta N - mu - gamma
    b(Z) = sigma (N - I),   b'(Z) = -sigma I

Milstein step (uses the pre-step state):

    Z+ = Z + a dt + b dW + 0.5 b b' (dW^2 - dt)
       = Z + a dt + sigma (N - I) dW - 0.5 sigma^2 I (N - I) (dW^2 - dt)

One explicit map per step: no splitting, no implicit solve, no clipping.
"""
import numpy as np

N_POP = 100.0
BETA = 0.5
MU = 20.0
GAMMA = 25.0
SIGMA = 0.03
X_0 = 90.0
R = BETA * N_POP - MU - GAMMA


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

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    Z = np.full(num_paths, np.log(X_0), dtype=float)
    I = np.exp(Z)
    n_over_step = 0       # per-step diagnostic: states with I >= N or non-finite
    sig2 = SIGMA * SIGMA

    for n in range(Nt):
        I_prev = I
        dw = dW[:, n]
        gap = N_POP - I_prev
        a = R - BETA * I_prev - 0.5 * sig2 * gap * gap
        Z = (Z + a * dt + SIGMA * gap * dw
             - 0.5 * sig2 * I_prev * gap * (dw * dw - dt))
        I = np.exp(Z)
        n_over_step += int(np.count_nonzero(~np.isfinite(I) | (I >= N_POP)))
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(I_prev) + phi(I)) * dt

    out = {
        "terminal_paths": I,
        "empirical_mean": float(np.mean(I)),
        "empirical_variance": float(np.var(I, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "diagnostics": {
            "terminal_count_ge_N_or_nonfinite": int(np.count_nonzero(~np.isfinite(I) | (I >= N_POP))),
            "per_step_count_ge_N_or_nonfinite": n_over_step,
            "max_I_terminal": float(np.max(I)),
        },
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"dt used: {res['dt']}")
    print("diagnostics:", res["diagnostics"])
    print(f"vs surrogate 6.60172 / 39.7989: mean rel err "
          f"{res['empirical_mean']/6.60172-1:+.4%}, var rel err "
          f"{res['empirical_variance']/39.7989-1:+.4%}")
    # confirm both hooks work
    dWt = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 25))
    r2 = solve_sde(1000, 0.02, 0.5, dW=dWt)
    print("dW hook: dt =", r2["dt"], " mean =", r2["empirical_mean"])
    r3 = solve_sde(1000, 0.02, 0.5, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape)
