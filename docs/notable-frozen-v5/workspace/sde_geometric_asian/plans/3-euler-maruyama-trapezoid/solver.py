"""Euler-Maruyama on S, trapezoid quadrature of ln S at grid nodes.

dS = r S dt + sigma S dW, S(0) = X_0.
Graded functionals: call_price = e^{-rT} E[(A-K)^+], geo_average_variance = Var[A],
A = exp((1/T) int_0^T ln S dt).  No randomness beyond dW.
"""
import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.2
K = 100.0


def _var_se(a: np.ndarray) -> float:
    """Delta-method standard error of the sample variance: sqrt((m4 - s^4)/n)."""
    n = a.size
    c = a - a.mean()
    s2 = float(np.mean(c * c))
    m4 = float(np.mean(c ** 4))
    return float(np.sqrt(max(m4 - s2 * s2, 0.0) / n))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    S = np.full(num_paths, X_0, dtype=float)
    # No clipping: a non-positive S propagates as NaN through log and is reported, not masked.
    with np.errstate(invalid="ignore", divide="ignore"):
        logS = np.log(S)
        integral = np.zeros(num_paths)
        phi_prev = {k: phi(S) for k, phi in obs.items()}

        for n in range(Nt):
            S_prev = S
            # Euler-Maruyama step (no Milstein correction)
            S = S_prev + R * S_prev * dt + SIGMA * S_prev * dW[:, n]
            logS_new = np.log(S)
            integral += 0.5 * (logS + logS_new) * dt        # trapezoid on nodes
            logS = logS_new
            for k, phi in obs.items():
                phi_new = phi(S)
                acc[k] += 0.5 * (phi_prev[k] + phi_new) * dt
                phi_prev[k] = phi_new

    A = np.exp(integral / T)
    payoff = np.exp(-R * T) * np.maximum(A - K, 0.0)

    out = {
        "terminal_paths": S,
        "empirical_mean": float(np.mean(S)),
        "empirical_variance": float(np.var(S, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {
            "call_price": float(np.mean(payoff)),
            "geo_average_variance": float(np.var(A, ddof=1)),
        },
        "functional_se": {
            "call_price": float(np.std(payoff, ddof=1) / np.sqrt(num_paths)),
            "geo_average_variance": _var_se(A),
        },
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"dt used: {res['dt']}")
    for k, v in res["functionals"].items():
        print(f"{k}: {v:.6f} +/- {res['functional_se'][k]:.6f}")
    r2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    for k, v in r2["functionals"].items():
        print(f"[100k] {k}: {v:.6f} +/- {r2['functional_se'][k]:.6f}")
    # hooks
    Nt = 50
    dWx = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWx)["dt"])
    po = solve_sde(1000, 0.04, 1.0,
                   observables={"logS": lambda a: np.log(a)})["path_integrals"]["logS"]
    print("obs hook shape:", po.shape)
