import numpy as np

# Problem parameters (problem_spec.json)
X_0 = 100.0
R = 0.05
SIGMA = 0.2
K = 100.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Log-Euler (Euler-Maruyama on Y = ln S) stepped on the supplied grid.

    The step consumes the Brownian increments dW_n.  ln S is integrated along the
    path by the trapezoid rule plus (on a normal run only) the conditional
    Brownian-bridge term sigma*sqrt(dt^3/12)*xi_n, with xi_n fresh N(0,1) drawn from
    the same rng *after* the dW block.  When dW is supplied, no randomness is drawn,
    so the bridge term is omitted (it touches only the average A, never the state).
    """
    rng = None
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    drift_y = (R - 0.5 * SIGMA ** 2) * dt
    Y = np.full(num_paths, np.log(X_0), dtype=float)
    I = np.zeros(num_paths)                       # int_0^T ln S dt (trapezoid part)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}
    obs = observables or {}
    S = np.exp(Y) if obs else None

    for n in range(Nt):
        Y_prev = Y
        S_prev = S
        Y = Y_prev + drift_y + SIGMA * dW[:, n]   # log-Euler step (exact lognormal law)
        I += 0.5 * (Y_prev + Y) * dt
        if obs:
            S = np.exp(Y)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(S_prev) + phi(S)) * dt

    if rng is not None:
        # Conditional Brownian-bridge deviation of int sigma*W dt from its trapezoid
        # value, given the endpoints: N(0, sigma^2 dt^3/12) per step.  Fresh randomness.
        xi = rng.standard_normal((num_paths, Nt))
        I += SIGMA * np.sqrt(dt ** 3 / 12.0) * xi.sum(axis=1)
        del xi

    ST = np.exp(Y)
    A = np.exp(I / T)

    payoff = np.exp(-R * T) * np.maximum(A - K, 0.0)
    price = float(np.mean(payoff))
    price_se = float(np.std(payoff, ddof=1) / np.sqrt(num_paths))

    var_A = float(np.var(A, ddof=1))
    d = A - A.mean()
    m4 = float(np.mean(d ** 4))
    # SE of the sample variance: sqrt((m4 - var^2 (n-3)/(n-1)) / n)
    var_se = float(np.sqrt(max(m4 - var_A ** 2 * (num_paths - 3) / (num_paths - 1), 0.0)
                           / num_paths))

    out = {
        "terminal_paths": ST,
        "empirical_mean": float(np.mean(ST)),
        "empirical_variance": float(np.var(ST, ddof=1)),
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
    print(f"call_price:           {res['functionals']['call_price']:.6f} "
          f"+/- {res['functional_se']['call_price']:.6f}   (exact 5.5468)")
    print(f"geo_average_variance: {res['functionals']['geo_average_variance']:.4f} "
          f"+/- {res['functional_se']['geo_average_variance']:.4f}   (exact 140.17)")
    res2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"[100000 paths] call_price={res2['functionals']['call_price']:.6f} "
          f"var_A={res2['functionals']['geo_average_variance']:.4f}")
    # hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    print("obs hook shape:", solve_sde(1000, 0.04, 1.0,
                                       observables={"x": lambda a: a})["path_integrals"]["x"].shape)
