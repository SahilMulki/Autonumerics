# Three-dimensional Stratonovich system constrained to a sphere

Simulate the three-dimensional **Stratonovich** system on the unit sphere |X| = 1

    dX = sigma ( I - X X^T ) o dW,        X(0) = (0, 0, 1)

with sigma = 0.7, driven by **three independent** Brownian motions
W = (W1, W2, W3), over the time interval [0, 1]. The state is (X1, X2, X3), in
that order. Here `I` is the 3x3 identity, `X X^T` is the outer product of the
state with itself, and the symbol `o dW` denotes the Stratonovich integral: the
coefficient above is a Stratonovich coefficient, not an Ito one.

The exact process stays on the unit sphere for all time. The harness checks that
every returned terminal state satisfies |X| = 1.

Compute the empirical means and variances of X1(T), X2(T) and X3(T) at T = 1 by
Monte Carlo.


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **once**, with these exact arguments:

    solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)

Use the `dt` you are given (do not hardcode a different step). It must return a dict with:

- `terminal_paths`: 2-D numpy array of shape `(num_paths, 3)` — the 3 state components (X, Y, Z) at time T, in that column order
- `empirical_mean`: list of floats, one per component
- `empirical_variance`: list of floats, one per component (use `ddof=1`)

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

Scoring is independent of any self-report: the harness recomputes the terminal mean and variance at the arguments above and compares them to its own ground truth (variance relative error < 3%, and — unless the exact mean is within 0.01 of zero — mean relative error < 1%).

**A discretised time-stepping scheme is required.** Advance the state step by step at the `dt` you are given. Where this equation has an exactly samplable terminal law or an exact transformation that makes one available, sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.
