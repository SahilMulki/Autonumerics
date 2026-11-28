# Ait-Sahalia interest-rate model

Simulate the scalar Ito SDE on X > 0

    dX = ( a_{-1} / X - a_0 + a_1 X - a_2 X^2 ) dt + sigma X^{3/2} dW,     X(0) = 1

with a_{-1} = 2, a_0 = 3, a_1 = 4, a_2 = 7 and sigma = sqrt(2), over the time
interval [0, 0.1].

The drift blows up at the origin (the 1/X term repels it), the X^2 term is a
superlinear mean reversion, and the diffusion grows superlinearly too. The exact
process stays strictly positive for all time. A scheme must as well: a step that
lands at X <= 0 is outside the domain of the equation, and the harness checks that
every returned terminal state is finite and strictly positive.

There is no closed form for the terminal distribution or its moments; the
harness's ground truth is computed independently of any formula. Compute the
empirical mean E[X(T)] and variance Var[X(T)] at T = 0.1 by Monte Carlo and compare
to the reference moments.


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **once**, with these exact arguments:

    solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)

Use the `dt` you are given (do not hardcode a different step). It must return a dict with:

- `terminal_paths`: 1-D numpy array of shape `(num_paths,)` — the state at time T
- `empirical_mean`: float — mean of the state at T
- `empirical_variance`: float — variance of the state at T (use `ddof=1`)

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

Scoring is independent of any self-report: the harness recomputes the terminal mean and variance at the arguments above and compares them to its own ground truth (variance relative error < 10%, and — unless the exact mean is within 0.01 of zero — mean relative error < 5%).

**A discretised time-stepping scheme is required.** Advance the state step by step at the `dt` you are given. Where this equation has an exactly samplable terminal law or an exact transformation that makes one available, sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.
