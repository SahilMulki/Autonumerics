import numpy as np

S0, GAMMA, C = 1.0, 2.0, 1.2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    """Lamperti transform Y = asinh(X)/S0 WITHOUT the -(1/2) sigma'(x) term.

    The trap branch: the transformed equation is integrated accurately, so the
    answer is stable in dt and simply wrong.
    """
    rng = np.random.default_rng(seed)
    nt = max(1, int(round(T / dt)))
    h = T / nt
    y = np.zeros(num_paths, dtype=float)
    for _ in range(nt):
        x = np.sinh(S0 * y)
        sig = S0 * np.sqrt(1.0 + x ** 2)
        y = y + ((C - GAMMA * x) / sig) * h + np.sqrt(h) * rng.standard_normal(num_paths)
    x = np.sinh(S0 * y)
    return {"terminal_paths": x,
            "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1))}
