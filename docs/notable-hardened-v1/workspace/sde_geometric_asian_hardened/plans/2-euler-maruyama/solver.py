import numpy as np

# Problem constants (problem_spec.json)
X_0 = 100.0
R = 0.05
SIGMA = 0.2
K = 100.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Euler-Maruyama for dS = r S dt + sigma S dW, with the continuous
    geometric average A = exp((1/T) int ln S dt) approximated by the
    trapezoidal rule on ln S_k over the stepped grid.

    dW: pre-generated Brownian increments (already scaled by sqrt(dt)),
    shape (num_paths, Nt). When given they are used exactly and Nt is taken
    from dW.shape[1]; no randomness is drawn.
    """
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
    # trapezoid sum of ln S: 0.5*lnS_0 + sum_{k=1}^{Nt-1} lnS_k + 0.5*lnS_Nt
    ln_sum = 0.5 * np.log(S)

    for n in range(Nt):
        S_prev = S
        # --- Euler-Maruyama step (no clipping; S stays positive) ---
        S = S_prev + R * S_prev * dt + SIGMA * S_prev * dW[:, n]
        w = 0.5 if n == Nt - 1 else 1.0
        ln_sum += w * np.log(S)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(S_prev) + phi(S)) * dt

    ln_A = ln_sum / Nt
    A = np.exp(ln_A)

    payoff = np.exp(-R * T) * np.maximum(A - K, 0.0)
    call_price = float(np.mean(payoff))
    call_se = float(np.std(payoff, ddof=1) / np.sqrt(num_paths))

    var_A = float(np.var(A, ddof=1))
    # SE of the sample variance: sqrt((m4 - var^2) / n)
    d = A - np.mean(A)
    m4 = float(np.mean(d ** 4))
    var_se = float(np.sqrt(max(m4 - var_A ** 2, 0.0) / num_paths))

    out = {
        "terminal_paths": S,
        "empirical_mean": float(np.mean(S)),
        "empirical_variance": float(np.var(S, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {
            "call_price": call_price,
            "geo_average_variance": var_A,
        },
        "functional_se": {
            "call_price": call_se,
            "geo_average_variance": var_se,
        },
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"call_price:           {res['functionals']['call_price']:.6f} "
          f"+/- {res['functional_se']['call_price']:.6f}")
    print(f"geo_average_variance: {res['functionals']['geo_average_variance']:.6f} "
          f"+/- {res['functional_se']['geo_average_variance']:.6f}")
    res2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"[100k] call_price={res2['functionals']['call_price']:.6f} "
          f"geo_var={res2['functionals']['geo_average_variance']:.6f}")
    # confirm both hooks work
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    print("obs hook shape:", solve_sde(1000, 0.04, 1.0,
                                       observables={"x": lambda a: a})["path_integrals"]["x"].shape)
