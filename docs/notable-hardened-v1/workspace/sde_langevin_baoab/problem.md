# Underdamped Langevin dynamics

Simulate the two-dimensional Ito system for position q and momentum p

    dq = p dt
    dp = ( -omega^2 q - gamma p ) dt + sqrt(2 gamma / beta) dW,     (q, p)(0) = (1, 0)

with omega = 7.25, gamma = 1 and beta = 1, driven by a single Brownian motion, over the
time interval [0, 1]. The state is (q, p), in that order.

This is Langevin dynamics in a harmonic potential V(q) = omega^2 q^2 / 2 at
friction gamma and inverse temperature beta. The noise enters the momentum only.
Integrators for this equation are usually compared by how accurately they sample
the invariant (Gibbs) measure; the horizon here is short enough that the terminal
law is still far from it, so the terminal moments measure the scheme's bias along
the way rather than its stationary bias alone.

Compute the empirical means and variances of q(T) and p(T) at T = 1 by Monte Carlo
and compare to the known per-component moments. (The system is linear with
additive noise, so the terminal law is Gaussian with exactly known moments.)


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **once**, with these exact arguments:

    solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)

Use the `dt` you are given (do not hardcode a different step). It must return a dict with:

- `terminal_paths`: 2-D numpy array of shape `(num_paths, 2)` — the 2 state components (X, Y) at time T, in that column order
- `empirical_mean`: list of floats, one per component
- `empirical_variance`: list of floats, one per component (use `ddof=1`)

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

Scoring is independent of any self-report: the harness recomputes the terminal mean and variance at the arguments above and compares them to its own ground truth (variance relative error < 10%, and — unless the exact mean is within 0.01 of zero — mean relative error < 5%).

**A discretised time-stepping scheme is required.** Advance the state step by step at the `dt` you are given. Where this equation has an exactly samplable terminal law or an exact transformation that makes one available, sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.
