import numpy as np

# dX = (a + mu X) dt + sigma X dW,  X(0) = X_0   (inhomogeneous GBM)
A = 1.0
MU = 1.0
SIGMA = 1.2
X_0 = 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Milstein step plus weak-order-2 Ito-Taylor terms, original coordinate.

    When `dW` is supplied the increments are consumed exactly and Nt, dt are
    taken from its shape; no randomness is drawn.
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    obs = observables or {}
    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in obs}
    half_s2 = 0.5 * SIGMA ** 2
    s3_6 = SIGMA ** 3 / 6.0

    for n in range(Nt):
        X_prev = X
        d = dW[:, n]
        a = A + MU * X_prev                      # drift at X_n
        # Milstein step (EM + 0.5*g*g'*(dW^2 - dt)), all at X_n
        X = (X_prev + a * dt + SIGMA * X_prev * d
             + half_s2 * X_prev * (d * d - dt))
        # Weak-order-2 Ito-Taylor terms, with the iterated integral
        # dZ = int int dW ds replaced by its conditional mean 0.5*dt*dW (the
        # standard weak-2 substitution; uses only the supplied increment):
        #   a'(b) dZ + 0.5(a a' + 0.5 b^2 a'') dt^2 + (a b' + 0.5 b^2 b'')(dW dt - dZ)
        #   + b (b b')' * I_111,   I_111 = (dW^3 - 3 dt dW)/6
        X = (X + 0.5 * MU * a * dt * dt
             + 0.5 * a * SIGMA * dt * d
             + 0.5 * MU * SIGMA * X_prev * dt * d
             + s3_6 * X_prev * (d ** 3 - 3.0 * dt * d))
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min X: {res['terminal_paths'].min():.6f}, finite: {np.all(np.isfinite(res['terminal_paths']))}")
    # confirm both hooks work
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((2000, 25))
    r1 = solve_sde(2000, 0.04, 1.0, dW=dW)
    print("dW hook: dt =", r1["dt"], "shape", r1["terminal_paths"].shape)
    r2 = solve_sde(2000, 0.04, 1.0, dW=dW, observables={"x": lambda a: a})
    print("obs hook:", r2["path_integrals"]["x"].shape)
    print("dW deterministic:", np.array_equal(r1["terminal_paths"], r2["terminal_paths"]))
