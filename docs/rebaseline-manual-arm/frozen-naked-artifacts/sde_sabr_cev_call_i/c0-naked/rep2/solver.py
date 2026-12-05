import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    S0 = 0.5
    sig0 = 0.5
    alpha = 0.4

    # Volatility: exact GBM steps; integrated variance via trapezoid rule.
    sig = np.full(num_paths, sig0, dtype=np.float64)
    tau = np.zeros(num_paths, dtype=np.float64)
    drift = -0.5 * alpha * alpha * dt
    vol = alpha * np.sqrt(dt)
    prev_sq = sig * sig
    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        sig *= np.exp(drift + vol * z)
        cur_sq = sig * sig
        tau += 0.5 * dt * (prev_sq + cur_sq)
        prev_sq = cur_sq

    # With zero correlation, conditional on the vol path, S(T) is the CEV-1/2
    # process run on clock tau: dS = sqrt(S) dB_tau. 4S is BESQ(0), sampled exactly:
    # N ~ Poisson(2 S0 / tau), S(T) = Gamma(N, scale tau/2), and S(T)=0 when N=0 (absorbed).
    tau = np.maximum(tau, 1e-300)
    lam = 2.0 * S0 / tau
    N = rng.poisson(lam)
    shape = np.maximum(N, 1).astype(np.float64)
    G = rng.gamma(shape, 1.0)
    S = np.where(N > 0, G * (0.5 * tau), 0.0)

    terminal = np.column_stack((S, sig))

    K1 = 0.434061722697
    K2 = 0.5
    K3 = 0.575954955084
    p1 = float(np.mean(np.maximum(S - K1, 0.0)))
    p2 = float(np.mean(np.maximum(S - K2, 0.0)))
    p3 = float(np.mean(np.maximum(S - K3, 0.0)))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S)), float(np.mean(sig))],
        "empirical_variance": [float(np.var(S, ddof=1)), float(np.var(sig, ddof=1))],
        "functionals": {"price_K1": p1, "price_K2": p2, "price_K3": p3},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=1000000, dt=0.005, T=2, seed=42)
    print(out["functionals"], out["empirical_mean"])
