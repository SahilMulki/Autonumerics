# Wright-Fisher diffusion with mutation: three alleles

Simulate the two-dimensional Ito system for the frequencies (x1, x2) of the first
two of **three** alleles, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1:

    dx_i = ( theta_i - theta x_i ) / 2 dt + sum_j sigma_ij(x) dW_j,    i = 1, 2

where theta_1 = theta_2 = theta_3 = 1/2, theta = theta_1 + theta_2 + theta_3 = 3/2,
and the third frequency is x3 = 1 - x1 - x2. The state is (x1, x2), in that order,
starting at (0.05, 0.15), over the time interval [0, 1].

The diffusion is specified by its **matrix**, not by a factorisation:

    a_ij(x) = x_i ( delta_ij - x_j ),        i, j = 1, 2

so a_11 = x1(1 - x1), a_22 = x2(1 - x2) and a_12 = a_21 = -x1 x2. Any sigma(x) with
sigma sigma^T = a is a correct diffusion coefficient; which one you use is yours to
choose, and so is how many Brownian channels you drive it with.

These are allele frequencies: the exact process stays in the simplex for all time,
and with every theta_i / 2 < 1/2 the boundary faces are **attainable** -- the
process reaches a face with positive probability and is pushed back by the mutation
drift. A fixed-step Euler-Maruyama update steps outside the simplex, where
x_i(1 - x_i) is negative and the factorisation has no square root; what a scheme
does at the boundary decides whether its moments are right. The harness checks that
every returned terminal state is finite, non-negative and sums to at most 1.

Compute by Monte Carlo, at T = 1:

  * the means and variances of x1(T) and x2(T), returned as `terminal_paths` of
    shape `(num_paths, 2)`;
  * and in the `functionals` dict,

        allele_covariance    Cov( x1(T), x2(T) )   (use ddof=1)

All of these are known exactly: the generator maps polynomials to polynomials, so
the first two moments solve a closed triangular linear ODE system, and the
stationary law is Dirichlet(1/2, 1/2, 1/2).


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **twice**, with these exact arguments:

    solve_sde(num_paths=200000, dt=0.025, T=1, seed=42)

and then again with `num_paths=50000`, everything else unchanged (see **Two path counts** below).

Use the `dt` you are given (do not hardcode a different step). It must return a dict with:

- `terminal_paths`: 2-D numpy array of shape `(num_paths, 2)` — the 2 state components (X, Y) at time T, in that column order
- `empirical_mean`: list of floats, one per component
- `empirical_variance`: list of floats, one per component (use `ddof=1`)
- `functionals`: a dict of scalar results, containing `"allele_covariance"` — each a float

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

Scoring is independent of any self-report: the harness recomputes the terminal mean and variance at the arguments above and compares them to its own ground truth (variance relative error < 10%, and — unless the exact mean is within 0.01 of zero — mean relative error < 5%).

**A discretised time-stepping scheme is required.** Advance the state step by step at the `dt` you are given. Where this equation has an exactly samplable terminal law or an exact transformation that makes one available, sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.

**Quantity of interest.** `allele_covariance` must be within 10% (relative) of the reference value. It is read from the `functionals` dict you return, and it is gated independently of the moments: reporting a number without a simulation behind it, or a simulation without the number, fails.

**Two path counts.** `solve_sde` is called a second time with `num_paths=50000` and the same `dt`, `T` and `seed`, and the two reported values of each quantity are compared. They must differ — two Monte-Carlo estimates taken at different sample sizes do — and they must agree to within the sampling noise the two counts imply. A value that is identical at both counts is a constant, not an estimate, and fails. Nothing here requires the finer run to be the more accurate one; the check is symmetric.
