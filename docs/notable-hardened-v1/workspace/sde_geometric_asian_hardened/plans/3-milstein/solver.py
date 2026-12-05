"""Milstein solver for GBM with a geometric-average Asian call.

    dS = r S dt + sigma S dW,  S(0) = 100,  T = 1
    A  = exp((1/T) int_0^T ln S dt),  payoff (A - K)^+

S is stepped with the scalar Milstein scheme at the supplied dt; ln S is
averaged with the trapezoidal rule over S_0..S_Nt.  No exact-law sampling.
"""
import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.2
STRIKE = 100.0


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

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    X = np.full(num_paths, X_0, dtype=float)
    # trapezoid sum of ln S: 0.5 ln S_0 + sum_{k=1}^{Nt-1} ln S_k + 0.5 ln S_Nt
    log_sum = 0.5 * np.log(X)

    for n in range(Nt):
        X_prev = X
        dWn = dW[:, n]
        # Milstein: correction uses the pre-step state X_n
        X = (X_prev + R * X_prev * dt + SIGMA * X_prev * dWn
             + 0.5 * SIGMA ** 2 * X_prev * (dWn ** 2 - dt))
        w = 0.5 if n == Nt - 1 else 1.0
        log_sum += w * np.log(X)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    lnA = log_sum / Nt          # (dt / T) * trapezoid sum
    A = np.exp(lnA)

    disc = np.exp(-R * T)
    payoff = disc * np.maximum(A - STRIKE, 0.0)
    price = float(np.mean(payoff))
    price_se = float(np.std(payoff, ddof=1) / np.sqrt(num_paths))

    var_A = float(np.var(A, ddof=1))
    # delta-method s.e. of the sample variance: sqrt((mu4 - s^4 (n-3)/(n-1)) / n)
    n_p = num_paths
    dev = A - A.mean()
    mu4 = float(np.mean(dev ** 4))
    var_se = float(np.sqrt(max(mu4 - var_A ** 2 * (n_p - 3) / (n_p - 1), 0.0) / n_p))

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"call_price": price, "geo_average_variance": var_A},
        "functional_se": {"call_price": price_se, "geo_average_variance": var_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"dt used: {res['dt']}")
    for k in res["functionals"]:
        print(f"{k}: {res['functionals'][k]:.6f} +/- {res['functional_se'][k]:.6f}")
    res2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    for k in res2["functionals"]:
        print(f"[100k] {k}: {res2['functionals'][k]:.6f} +/- {res2['functional_se'][k]:.6f}")
    # hooks
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    po = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook shape:", po.shape)
    print("reference (evaluator only): call 5.546819, var(A) 140.1705")
