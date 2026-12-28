"""Autonumerics benchmark problem set.

56 curated problems: 33 PDE (5 tier-1, 5 tier-2, 23 tier-3) + 23 SDE (5 tier-1,
5 tier-2, 13 tier-3). 49 carry a closed form and run as the main benchmark; the
other 7 have none and run as their own suite (``--no-closed-form``).
The SDE tier 3 is weighted toward hard cases from a numerical-SDE literature review
(Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and
blow-up/domain stability), on top of the five classical tier-3 stress regimes.

Each problem carries:
  - metadata (id, slug, type, tier, family, title, challenge)
  - the ``description`` that becomes ``workspace/{slug}/problem.md``
  - a *ground-truth* callable that the independent verifier uses to check the
    pipeline's final numerical output. This ground truth is authored and
    validated HERE, independently of the pipeline's own formulator, so a
    formulator mistake cannot corrupt the benchmark verdict.

Ground-truth conventions
-------------------------
Every problem carries a ``ground_truth_kind`` (default ``"exact"``) that tells the
verifier how to check it:

* ``exact`` -- an exact closed-form / machine-precision ground truth. SDE problems
  expose ``moments(T) -> dict`` returning the exact terminal moments (or omit it
  entirely and carry ``functional_truth`` instead); keys are
  ``mean``/``variance`` for scalar state, or ``mean_X``/``variance_X``/``mean_Y``/
  ``variance_Y`` (and ``_Z`` for 3-D) for vector state. PDE problems expose
  ``analytic(t, *coords) -> ndarray`` giving the exact solution at ``t_eval``.
* ``reference`` -- no elementary moment formula, but the *exact solution path* is
  known, so ``moments(T)`` returns ``{key: (value, standard_error)}`` from a
  discretization-error-free Monte-Carlo of that exact solution. The verifier
  compares within an SE-aware tolerance.
* ``pathwise`` -- the exact solution is a function of the **Brownian path**, so the
  problem is graded path by path rather than in distribution: the strong error. The
  problem exposes ``pathwise_exact(t, W) -> ndarray`` (parameters baked in by
  ``partial``, exactly as ``moments`` does), the harness hands the solver the
  increments the §18 contract extension specifies, and the gate is the relative
  terminal strong error over paths (``pathwise_tol``, default 5%).

  Two fields are optional and both exist because of what SciMLBenchmarks actually
  publishes. ``pathwise_save_points`` asks for a saved history and turns on the
  *absolute, timeseries* ``l2`` error that SciML plots -- recorded, never gated,
  because a comparator axis must not be able to fail an accurate solver.
  ``pathwise_fine_steps`` sets the one fine Brownian grid every level coarsens, so
  the graded step, the ladder and every work-precision point are driven by the same
  path; a declared level whose step does not divide it is reported as ``not_nested``
  rather than drawn fresh.

  The route carries its own exclusion. These problems can be answered by
  transcribing the closed form, which is exact at every ``dt`` and defeats both
  existing anti-hardcoding checks, so the harness reads the CRN ladder for a
  degenerate pathwise difference and reports ``ANALYTIC_TRANSCRIPTION`` -- neither a
  pass nor a failure, but an exclusion from the scheme comparison
  (plan-sciml-benchmark.md §0b, H1-H2).
* ``stability`` -- no ground truth at all; the independent check is only that a
  correct scheme stays finite / in its domain (a ``stability_check`` field says
  which). ``has_ground_truth`` is ``False`` but the problem is still independently
  checkable for blow-up.

An SDE problem may also declare ``noise_dimension`` -- how many independent Brownian
channels drive it. It defaults to ``state_dimension``, which is what every problem
written before the SciML suite assumed implicitly, and it is what decides the shape of
the increments the solver is promised: ``(num_paths, Nt)`` for one channel,
``(num_paths, Nt, m)`` for ``m``. A non-square diffusion (``m != d``) is the case no
problem in the first three suites exercises.

PDE ``coords`` is ``(x,)`` for 1-D or the meshgrid ``(X, Y)`` for 2-D; steady
problems ignore ``t``. A problem with no closed form *and* no stability check sets
``analytic=None``/``has_ground_truth=False`` with the default ``exact`` kind; the
verifier reports "pipeline self-score only" for those (e.g. Kuramoto-Sivashinsky).

Work-precision levels (optional)
--------------------------------
A problem may add ``work_precision_levels`` to have the verifier re-solve it at
other points on the cost axis and emit an error-vs-time series beside the verdict
(``verify.work_precision``). PDE: a list of resolutions, ``[32, 64, 128, 256]``.
SDE: a list of ``(num_paths, dt)`` pairs, ``[(20000, 0.02), (80000, 0.005)]``.

It is measurement, never grading. The levels do not enter the pass decision, a level
that crashes or times out is recorded as skipped rather than failing the problem, and
the seed is held fixed across an SDE sweep so only the work varies. Levels the graded
ladder already covers are reused rather than re-solved, so declaring the problem's own
``grid_N`` and ``2*grid_N`` costs nothing. Omitting the key costs nothing either: the
graded ladder's own points are recorded regardless, because they are already paid for.

Scalar quantities of interest (optional)
----------------------------------------
``functional_truth`` is ``{name: value}``: the truth is a *number* -- an eigenvalue, an
extremum, an option price -- rather than a field or a moment. It works on **either**
problem type and is orthogonal to ``ground_truth_kind``. A PDE problem adds it to its
field gate or stands on it alone (no ``analytic``, no ``reference``); an SDE problem
adds it to its terminal moments or, since ``moments`` is no longer required, stands on
it alone too. Where a problem declares both they are independent gates, and failing
either fails. The solver returns them in a ``functionals`` dict.

An SDE problem scored this way is solved **twice**: once at ``num_paths`` and once at
``functional_level_paths`` (default ``num_paths // 4``). The two reported values must
differ and must agree within ``tol_abs * (1 + sqrt(n_graded/n_coarse))``. That is the
anti-hardcoding defence the PDE side gets free from its 2-grid order check -- a
constant has zero observed order and fails there, while a price graded from a single
run would pass. The band is symmetric: nothing requires the finer run to be the better
one, because these curves were measured non-monotone at this suite's path counts.

Functional tolerance (optional)
-------------------------------
``functional_tol`` is the relative gate on every value in ``functional_truth``, and
defaults to the problem's own field gate -- 1% for a PDE field, 5% for a sampled SDE
moment. A problem whose reference values carry a known *absolute*
uncertainty -- a published figure rounded to a digit, a quadrature bound, a Monte-Carlo
standard error -- also declares ``reference_abs_err``: one number covering all of them,
or ``{name: abs_err}`` when they differ. The gate on each value then becomes
``max(functional_tol, 3 * abs_err_i / |ref_i|)`` -- still relative, but never asking for
a digit the answer key does not have. It only ever loosens, it is per value because a
fixed absolute uncertainty is a different relative one at every value, and the verifier
records the relative error, the absolute error and the tolerance it actually used.

Tiers
-----
1 = textbook, covered by the pipeline's reference manuals (expected to pass)
2 = moderate: correct but requires care (boundary layers, indefinite operators,
    multi-D, scale, positivity/log guards)
3 = hard: beyond the reference manuals (shocks, fractional operators, stiffness,
    heavy-tailed sampling, chaos) -- where the benchmark exposes limits
"""

from __future__ import annotations

import os
from functools import lru_cache, partial

import numpy as np
from scipy.linalg import eigh, expm
from scipy.optimize import brentq
from scipy.special import erf, erfcx, ndtr  # ndtr = standard-normal CDF

# =============================================================================
# SDE ground-truth moment formulas (validated in validate_ground_truth.py)
# =============================================================================


def gbm_moments(T, X0, mu, sigma):
    """Geometric Brownian motion / Black-Scholes asset (lognormal)."""
    mean = X0 * np.exp(mu * T)
    var = X0**2 * np.exp(2 * mu * T) * (np.exp(sigma**2 * T) - 1.0)
    return {"mean": mean, "variance": var}


def ou_moments(T, X0, theta, mu, sigma):
    """Ornstein-Uhlenbeck (Vasicek)."""
    mean = mu + (X0 - mu) * np.exp(-theta * T)
    var = sigma**2 / (2 * theta) * (1.0 - np.exp(-2 * theta * T))
    return {"mean": mean, "variance": var}


def bm_drift_moments(T, X0, mu, sigma):
    """Brownian motion with constant drift (additive noise)."""
    return {"mean": X0 + mu * T, "variance": sigma**2 * T}


def bm_standard_moments(T):
    """Standard Brownian motion started at 0."""
    return {"mean": 0.0, "variance": float(T)}


def linear_additive_moments(T, X0, a, b, c):
    """Linear SDE with additive noise: dX = (a + b X) dt + c dW."""
    mean = np.exp(b * T) * (X0 + a / b) - a / b
    var = c**2 / (2 * b) * (np.exp(2 * b * T) - 1.0)
    return {"mean": mean, "variance": var}


def cir_moments(T, X0, kappa, theta, sigma):
    """Cox-Ingersoll-Ross square-root process.

    Moment formulas hold regardless of the Feller condition 2*kappa*theta >= sigma**2;
    the Feller condition only governs whether the path can reach 0, not the moments.
    """
    mean = theta + (X0 - theta) * np.exp(-kappa * T)
    var = (sigma**2 / kappa) * (
        X0 * (np.exp(-kappa * T) - np.exp(-2 * kappa * T))
        + 0.5 * theta * (1.0 - np.exp(-kappa * T)) ** 2
    )
    return {"mean": mean, "variance": var}


def exp_ou_moments(T, X0, theta, sigma):
    """Exponential Ornstein-Uhlenbeck (lognormal, mean-reverting log)."""
    v = sigma**2 / (2 * theta) * (1.0 - np.exp(-2 * theta * T))
    mean = np.exp(v / 2)
    var = np.exp(v) * (np.exp(v) - 1.0)
    return {"mean": mean, "variance": var}


def gbm2d_moments(T, X0, Y0, mu1, s1, mu2, s2):
    """Two correlated GBMs. Correlation does not affect the marginal moments."""
    return {
        "mean_X": X0 * np.exp(mu1 * T),
        "variance_X": X0**2 * np.exp(2 * mu1 * T) * (np.exp(s1**2 * T) - 1.0),
        "mean_Y": Y0 * np.exp(mu2 * T),
        "variance_Y": Y0**2 * np.exp(2 * mu2 * T) * (np.exp(s2**2 * T) - 1.0),
    }


def oscillator_moments(T, X0, Y0, sigma):
    """Stochastic harmonic oscillator: dX = Y dt, dY = -X dt + sigma dW."""
    return {
        "mean_X": X0 * np.cos(T) + Y0 * np.sin(T),
        "variance_X": sigma**2 / 2 * (T - np.sin(T) * np.cos(T)),
        "mean_Y": -X0 * np.sin(T) + Y0 * np.cos(T),
        "variance_Y": sigma**2 / 2 * (T + np.sin(T) * np.cos(T)),
    }


# =============================================================================
# Tier-3 "hard SDE" ground truth (from benchmark/design/hard_sde_candidates_from_lit.md)
# =============================================================================


def log_heston_moments(T, r, a, b, sigma, rho, X0, Y0):
    """Log-Heston terminal moments of (X=log-price, Y=variance), exact.

        dX = (r - Y/2) dt + sqrt(Y) (rho dW1 + sqrt(1-rho^2) dW2)
        dY = (a - b Y) dt + sigma sqrt(Y) dW1          (CIR variance)

    (X, Y) is an affine process, so the moment system

        s = [E X, E Y, E X^2, E XY, E Y^2],   ds/dt = A s + c

    *closes* (all right-hand sides are linear in the moments). It is solved
    exactly by the matrix exponential of the 6x6 augmentation [[A, c], [0, 0]].
    Independent of the Feller condition; valid for any sigma^2 vs 2a (or 4a).
    """
    A = np.array([
        [0.0, -0.5,            0.0,  0.0,  0.0],   # d E[X]
        [0.0, -b,              0.0,  0.0,  0.0],   # d E[Y]
        [2 * r, 1.0,           0.0, -1.0,  0.0],   # d E[X^2]
        [a,   r + rho * sigma, 0.0, -b,  -0.5],    # d E[XY]
        [0.0, 2 * a + sigma**2, 0.0, 0.0, -2 * b],  # d E[Y^2]
    ])
    c = np.array([r, a, 0.0, 0.0, 0.0])
    s0 = np.array([X0, Y0, X0**2, X0 * Y0, Y0**2])
    aug = np.zeros((6, 6))
    aug[:5, :5] = A
    aug[:5, 5] = c
    sT = (expm(aug * T) @ np.concatenate([s0, [1.0]]))[:5]
    EX, EY, EX2, EXY, EY2 = sT
    return {
        "mean_X": float(EX), "variance_X": float(EX2 - EX**2),
        "mean_Y": float(EY), "variance_Y": float(EY2 - EY**2),
    }


# --- multi-channel stiff linear system --------------------------------------
# dX = F X dt + sum_{r=1}^m G_r X dW_r,  X in R^2, m non-commuting noise channels.
# Ground truth is exact:
#   mean     : E[X_T] = expm(F T) X0
#   2nd mom. : P = E[X X^T] solves dP/dt = F P + P F^T + sum_r G_r P G_r^T, i.e.
#              vec(P_T) = expm((I(x)F + F(x)I + sum_r G_r(x)G_r) T) vec(P0).
# The two shear generators do not commute ([M1, M2] = diag(1, -1) != 0). Explicit
# Euler-Maruyama is mean-square unstable as the channel count m grows; a split-step
# / drift-implicit scheme is required. Parameters chosen (and validated by direct
# simulation) so the terminal variance is O(0.1-1) -- comfortably MC-estimable --
# while the mean has decayed below the near-zero-mean skip threshold.
_MC_M1 = np.array([[0.0, 1.0], [0.0, 0.0]])
_MC_M2 = np.array([[0.0, 0.0], [1.0, 0.0]])
_MC_F = np.array([[-2.0, 3.0], [-3.0, -2.0]])   # spiral drift: Re(eig) = -2, Im = +-3
_MC_M = 13                                       # noise-channel count
_MC_GAMMA = 0.6                                  # per-channel noise scale
_MC_GS = [_MC_GAMMA * (_MC_M1 if r % 2 == 0 else _MC_M2) for r in range(_MC_M)]
_MC_X0 = np.array([1.0, 1.0])
# The parameters are chosen so the terminal moments are cleanly MC-estimable AND a
# competent Euler-Maruyama at the harness step resolves the variance within the pass
# gate (strong multiplicative noise makes the terminal variance step-size sensitive,
# so a runaway-stiff regime would false-fail a correct-but-explicit solver when the
# verifier re-runs it). The exact moments are cross-checked three ways in
# validate_ground_truth.py (matrix Lyapunov ODE, vec/expm, direct simulation);
# retune _MC_F / _MC_GAMMA there if any drifts.


def multichannel_stiff_moments(T, F=_MC_F, Gs=_MC_GS, X0=_MC_X0):
    """Exact terminal mean/variance of the multi-channel stiff linear system."""
    F = np.asarray(F, dtype=float)
    X0 = np.asarray(X0, dtype=float)
    d = F.shape[0]
    mean = expm(F * T) @ X0
    Ii = np.eye(d)
    M = np.kron(Ii, F) + np.kron(F, Ii) + sum(np.kron(G, G) for G in Gs)
    vecP0 = np.outer(X0, X0).reshape(-1, order="F")     # column-major vec
    PT = (expm(M * T) @ vecP0).reshape(d, d, order="F")
    var = np.diag(PT) - mean**2
    out = {}
    for i, lab in enumerate(["X", "Y", "Z"][:d]):
        out[f"mean_{lab}"] = float(mean[i])
        out[f"variance_{lab}"] = float(var[i])
    return out


def quintic_ic_moments(T, sigma_bar, n_gh=160):
    """Noise-free quintic dX = -X^5 dt with random IC X0 ~ N(0, sigma_bar^2).

    Exact per-sample solution X_t = xi / (1 + 4 t xi^4)^{1/4}; the terminal law is
    a deterministic transform of the Gaussian IC, so the moments are a 1-D Gaussian
    integral evaluated to machine precision by Gauss-Hermite quadrature. The mean is
    0 by symmetry (X_t is odd in xi); the variance is E[X_T^2].
    """
    u, w = np.polynomial.hermite.hermgauss(n_gh)        # weight exp(-u^2)
    xi = np.sqrt(2.0) * sigma_bar * u                   # xi ~ N(0, sigma_bar^2)
    second_moment = (w @ (xi**2 / np.sqrt(1.0 + 4.0 * T * xi**4))) / np.sqrt(np.pi)
    return {"mean": 0.0, "variance": float(second_moment)}


# --- stochastic Ginzburg-Landau: REFERENCE moments (MC of the exact solution) ---
# dX = ((sigma^2/2) X - X^3) dt + sigma X dW,  X0 = 1, T = 1.
# Exact solution: X_t = exp(sigma W_t) / sqrt(1 + 2 * int_0^t exp(2 sigma W_u) du).
# There is no elementary moment formula, but simulating the *exact solution* (only
# the inner integral is discretized, finely) gives a reference with zero scheme bias
# -- so it cleanly exposes a wrong (e.g. untamed-Euler) scheme. Anchored to the
# literature value E[X_1^2] = 0.8114 at sigma = 2 in validate_ground_truth.py.
_GL_REF_N = 400_000
_GL_REF_DT = 0.001
_GL_REF_SEED = 20260715


def _gl_exact_mc(sigma, T=1.0, n_paths=_GL_REF_N, dt_ref=_GL_REF_DT,
                 seed=_GL_REF_SEED, chunk=25_000):
    """MC of the exact GL solution. Returns (mean, se_mean, var, se_var, second_moment)."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(T / dt_ref))
    dt = T / n_steps
    xt = np.empty(n_paths)
    done = 0
    while done < n_paths:
        b = min(chunk, n_paths - done)
        dW = rng.standard_normal((b, n_steps)) * np.sqrt(dt)
        W = np.concatenate([np.zeros((b, 1)), np.cumsum(dW, axis=1)], axis=1)
        I_T = np.trapezoid(np.exp(2.0 * sigma * W), dx=dt, axis=1)
        xt[done:done + b] = np.exp(sigma * W[:, -1]) / np.sqrt(1.0 + 2.0 * I_T)
        done += b
    n = n_paths
    mean = float(xt.mean())
    var = float(xt.var(ddof=1))
    se_mean = float(xt.std(ddof=1) / np.sqrt(n))
    m4 = float(np.mean((xt - mean) ** 4))
    se_var = float(np.sqrt(max(m4 - (n - 3) / (n - 1) * var**2, 0.0) / n))
    return mean, se_mean, var, se_var, float(np.mean(xt**2))


@lru_cache(maxsize=None)
def _gl_ref_cached(sigma):
    mean, se_mean, var, se_var, _sm = _gl_exact_mc(sigma)
    return {"mean": (mean, se_mean), "variance": (var, se_var)}


def gl_reference_moments(T, sigma):
    """Reference terminal moments (value, standard_error) for Ginzburg-Landau."""
    if abs(T - 1.0) > 1e-12:
        raise ValueError("Ginzburg-Landau reference moments are frozen at T = 1")
    return _gl_ref_cached(float(sigma))


def _cheb(N):
    """Trefethen's Chebyshev differentiation matrix on [-1, 1] (N+1 Lobatto nodes)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


@lru_cache(maxsize=None)
def _kolmogorov_1d(drift_coeffs, sigma, x0, T, L=4.0, N=192):
    """E[X_T] and E[X_T^2] for ``dX = b(X) dt + sigma dW`` with polynomial drift
    ``b(x) = sum c_j x^j`` (``drift_coeffs`` lowest power first), by the backward
    Kolmogorov equation ``u_t + b u_x + sigma^2/2 u_xx = 0`` on [-L, L].

    The no-closed-form route S for a scalar diffusion: ``u(x, 0) = E[f(X_T) | X_0 = x]``
    is the solution of a *linear* PDE with smooth terminal data, so it is computed to
    machine precision by Chebyshev collocation and a dense matrix exponential, with
    homogeneous Neumann ends (eliminated) at a distance the process cannot reach. The
    two directions are validated in validate_ground_truth.py: a 4th-order finite
    difference discretization agrees to 1e-10, the t -> infinity limit reproduces the
    stationary quadrature of exp(-2V/sigma^2), and a weak-order-2 Monte Carlo agrees
    within its standard error."""
    D, xi = _cheb(N)
    x = L * xi
    D1 = D / L
    A = np.diag(np.polyval(drift_coeffs[::-1], x)) @ D1 + 0.5 * sigma ** 2 * (D1 @ D1)
    B = D1[[0, N], :]
    M = -np.linalg.solve(B[:, [0, N]], B[:, 1:N])        # boundary values from interior
    A_int = A[1:N, 1:N] + A[1:N, [0, N]] @ M
    E = expm(T * A_int)
    # Barycentric Chebyshev interpolation of the interior solution to x0.
    w = (-1.0) ** np.arange(N + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    out = []
    for f in (x[1:N], x[1:N] ** 2):
        u = np.empty(N + 1)
        u[1:N] = E @ f
        u[[0, N]] = M @ u[1:N]
        d = x0 / L - xi
        if np.any(np.abs(d) < 1e-14):
            out.append(float(u[np.argmin(np.abs(d))]))
        else:
            out.append(float(np.sum(w * u / d) / np.sum(w / d)))
    return out[0], out[1]


def double_well_moments(T, k, sigma, X0):
    """Terminal moments of ``dX = k (X - X^3) dt + sigma dW`` -- no closed form for
    the transient or its moments; route S via ``_kolmogorov_1d``."""
    m1, m2 = _kolmogorov_1d((0.0, float(k), 0.0, -float(k)), float(sigma), float(X0), float(T))
    return {"mean": m1, "variance": m2 - m1 ** 2}


# =============================================================================
# PDE ground-truth analytic solutions
# =============================================================================


def _heat_1d(t, x, *, alpha):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def _heat_2d(t, X, Y, *, alpha):
    return np.exp(-2.0 * alpha * np.pi**2 * t) * np.sin(np.pi * X) * np.sin(np.pi * Y)


def _wave_1d(t, x, *, c):
    return np.cos(np.pi * c * t) * np.sin(np.pi * x)


def _wave_2d(t, X, Y, *, c):
    return np.cos(np.sqrt(2.0) * np.pi * c * t) * np.sin(np.pi * X) * np.sin(np.pi * Y)


def _advection_1d(t, x, *, a):
    # Periodic transport on [0,1] of a narrow Gaussian initially centered at 0.3.
    # Signed periodic offset of x from the moving pulse center (0.3 + a t).
    center = (0.3 + a * t) % 1.0
    d = (x - center + 0.5) % 1.0 - 0.5  # nearest periodic image, in [-0.5, 0.5)
    return np.exp(-100.0 * d**2)


def _poisson_2d(_t, X, Y):
    return np.sin(np.pi * X) * np.sin(np.pi * Y)


def _laplace_2d(_t, X, Y):
    return np.sinh(np.pi * Y) * np.sin(np.pi * X) / np.sinh(np.pi)


def _helmholtz_2d(_t, X, Y):
    return np.sin(np.pi * X) * np.sin(np.pi * Y)


def _anisotropic_2d(_t, X, Y):
    return np.sin(np.pi * X) * np.sin(np.pi * Y)


def _convection_diffusion_bl(_t, x, *, eps):
    # -eps u'' + u' = 1, u(0)=u(1)=0. With eps=1e-3, exp(-1/eps) underflows to 0,
    # and every exponent below is <= 0, so there is no overflow.
    return x - (np.exp(-(1.0 - x) / eps) - np.exp(-1.0 / eps)) / (1.0 - np.exp(-1.0 / eps))


def _burgers_inviscid(t, x):
    # Riemann data u=1 (x<0), u=0 (x>0); entropy shock travels at speed 1/2.
    return np.where(x < 0.5 * t, 1.0, 0.0)


_BV_NU = 0.01                      # viscous Burgers: Re = 100
_BV_L = 2.0 * np.pi


def _burgers_viscous_1d(t, x, *, nu=_BV_NU, n_quad=8192, chunk=64):
    """u_t + u u_x = nu u_xx on the periodic interval [0, 2 pi], u(x,0) = sin x.

    **No closed form, and exact truth anyway** -- the Route-S pattern of
    NO_CLOSED_FORM_CANDIDATES.md. The Cole-Hopf transform linearizes the equation to
    the heat equation, which turns the solution into a ratio of two integrals

        u(x,t) = int (x-y)/t * exp(-G/2nu) dy  /  int exp(-G/2nu) dy,
        G(y) = (1 - cos y) + (x-y)^2 / (2t),

    with no elementary evaluation. Written naively it also does not survive float64:
    at nu = 0.01 the exponent spans e^{+-100}, and at the nu = 1e-3 that a genuinely
    thin layer would need it spans e^{+-1000}, past the overflow limit entirely. The
    fix is the standard one -- subtract the row maximum before exponentiating, which
    cancels identically in the ratio.

    What is left is a smooth, rapidly decaying integrand on a periodic base, where the
    trapezoid rule converges geometrically: measured, the value stops moving at
    ``n_quad = 2048`` (max change 1e-15 to 32768) and is insensitive to the
    integration span. So the ground truth here is machine-precision despite there
    being no formula to write down.

    The honest caveat, recorded rather than hidden: a *solver* could also evaluate
    this quadrature instead of discretizing the PDE, and would pass. That is a
    legitimate numerical solution of the stated problem rather than a hard-coded
    answer, and at this viscosity it is not the easy route -- but it is the reason
    this problem sits at the boundary of "no closed form" rather than inside it."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = np.linspace(-_BV_L, _BV_L, n_quad)
    out = np.empty(x.shape, dtype=float)
    flat, res = x.ravel(), out.ravel()
    for i in range(0, flat.size, chunk):
        xc = flat[i:i + chunk][:, None]
        y = xc + s[None, :]
        w = -((1.0 - np.cos(y)) + s[None, :] ** 2 / (2.0 * t)) / (2.0 * nu)
        w -= w.max(axis=1, keepdims=True)      # log-sum-exp; cancels in the ratio
        e = np.exp(w)
        res[i:i + chunk] = (np.trapezoid(e * (-s[None, :] / t), s, axis=1)
                            / np.trapezoid(e, s, axis=1))
    return out


def _fokker_planck_ou(t, x, *, mu0, var0):
    mu = mu0 * np.exp(-t)
    var = 1.0 + (var0 - 1.0) * np.exp(-2.0 * t)
    return np.exp(-((x - mu) ** 2) / (2.0 * var)) / np.sqrt(2.0 * np.pi * var)


def _fractional_diffusion(t, x, *, D, alpha):
    # d_t^alpha u = D u_xx, u(x,0)=sin(pi x), Dirichlet 0.
    # Mode solution u = E_alpha(-D pi^2 t^alpha) sin(pi x).
    # For alpha=1/2, E_{1/2}(-y) = exp(y^2) erfc(y) = erfcx(y), computed stably.
    y = D * np.pi**2 * t**alpha
    return erfcx(y) * np.sin(np.pi * x)


def _black_scholes_call(_t, S, *, K, r, sigma, T):
    # Present value V(S, t=0) of a European call; time-to-maturity tau = T.
    S = np.asarray(S, dtype=float)
    out = np.zeros_like(S)
    pos = S > 0
    Sp = S[pos]
    d1 = (np.log(Sp / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    out[pos] = Sp * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    return out


# =============================================================================
# PDE ground truth -- HardNumerics-LowDim imports, Batch 1 (scalar)
# (validated independently in validate_ground_truth.py)
# =============================================================================

# --- Stefan one-phase melting: similarity solution (moving free boundary) ----
# lambda solves  lambda e^{lambda^2} erf(lambda) = 1/sqrt(pi); front s(t)=2 lambda sqrt(t).
_STEFAN_LAMBDA = brentq(lambda L: L * np.exp(L**2) * erf(L) - 1.0 / np.sqrt(np.pi),
                        1e-6, 5.0)


def _stefan_1d(t, x):
    """Temperature of the one-phase Stefan problem: melt for x<s(t), solid (u=0)
    ahead of the front. The kink at the moving front s(t) is what limits the L2
    convergence order."""
    x = np.asarray(x, dtype=float)
    s = 2.0 * _STEFAN_LAMBDA * np.sqrt(t)
    u = 1.0 - erf(x / (2.0 * np.sqrt(t))) / erf(_STEFAN_LAMBDA)
    return np.where(x < s, u, 0.0)


def _monge_ampere_2d(_t, X, Y):
    """Exact convex solution of det(D^2 u)=exp(x^2+y^2)(1+x^2+y^2) on [0,1]^2."""
    return np.exp((X**2 + Y**2) / 2.0)


# --- porous medium (degenerate diffusion): Barenblatt-Pattle profile ---------
# u_t = Delta(u^m), m=2, d=2. The self-similar solution has exponent 1/(m-1)=1;
# alpha=1/2, beta=1/4, and k = alpha(m-1)/(2 d m) = 1/16 (the HardNumerics spec's
# k=1/8 is inconsistent with its own formula -- 1/16 is the value that makes the
# PME residual vanish, confirmed symbolically in validate_ground_truth.py).
_BARENBLATT_C = 0.5
_BARENBLATT_K = 1.0 / 16.0


def _barenblatt_2d(t, X, Y, *, C=_BARENBLATT_C, k=_BARENBLATT_K):
    r2 = X**2 + Y**2
    inner = C - k * r2 * t**(-0.5)
    return t**(-0.5) * np.maximum(inner, 0.0)


# --- Poisson on an L-shaped (re-entrant corner) domain -----------------------
# Harmonic singular solution u = r^{2/3} sin(2 theta/3), theta in (0, 3pi/2), on
# Omega = (-1,1)^2 \ [0,1]x[-1,0]. u is not in H^2 at the corner, so uniform
# low-order schemes lose convergence rate. Scored over the in-domain nodes only.
def _reentrant_corner_2d(_t, X, Y):
    r = np.sqrt(X**2 + Y**2)
    th = np.arctan2(Y, X)
    th = np.where(th < 0.0, th + 2.0 * np.pi, th)   # branch in (0, 2pi); domain uses (0, 3pi/2)
    with np.errstate(invalid="ignore"):
        u = np.power(r, 2.0 / 3.0) * np.sin(2.0 / 3.0 * th)
    return np.where(r > 0.0, u, 0.0)


def _lshape_mask(X, Y):
    """In-domain mask for the L-shape (-1,1)^2 minus the [0,1]x[-1,0] quadrant."""
    return ~((X > 0.0) & (Y < 0.0))


# --- Cahn-Hilliard (4th-order, stiff): manufactured solution + source --------
# u_t = Delta mu + s,  mu = -eps^2 Delta u + u^3 - u,  periodic on [0,1]^2.
# u* = 0.2 sin(2pi x) sin(2pi y) cos(t) is hidden; the solver is handed the source
# s(x,y,t) below (derived from u* and cross-checked against a sympy derivation and
# the PDE residual in validate_ground_truth.py).
# --- 2-D Schrodinger ground state: no closed form, exact by spectral expansion ---
# Route S of NO_CLOSED_FORM_CANDIDATES.md. -Delta u + V u = lambda u with Dirichlet
# data on the unit square has no closed-form eigenpair for a generic V, but the sine
# basis phi_m(x) = sqrt2 sin(m pi x) satisfies the boundary condition exactly and
# diagonalizes the Laplacian, so the whole problem is one dense symmetric eigensolve
# in a basis where the potential's matrix elements are known in closed form.
#
# V is a trigonometric polynomial precisely so those matrix elements are exact:
#
#   <phi_m|cos(2 pi p x)|phi_m'> = (1/2)[ 1{m-m' = 2p} + 1{m-m' = -2p} ] - (1/2) 1{m+m' = 2p}
#
# from 2 sin(a)sin(b) = cos(a-b) - cos(a+b) and int_0^1 cos(n pi x) dx = 1{n = 0}.
# The potential's coefficients are deliberately not those of any tabulated problem:
# a published eigenvalue can be *recalled* by a model that solved nothing, which would
# corrupt exactly the one-shot-vs-pipeline comparison this benchmark exists to make.
_EIG_V = ((1, 0, 40.0), (0, 1, 25.0), (1, 1, 30.0), (2, 1, 15.0))
_EIG_K = 48                      # sine modes per direction; converged by K = 30


def _eig_cos_matrix(K, p):
    """<phi_m|cos(2 pi p x)|phi_m'>, exactly, for m, m' = 1..K.

    The two indicator terms must be added as *numbers*. Adding them as booleans is
    numpy's logical OR, which is right wherever they are disjoint (p > 0) and silently
    halves the diagonal at p = 0 -- i.e. it halves every potential term that is
    constant in one direction, and the resulting eigenvalue is a perfectly plausible
    number for a different potential."""
    m = np.arange(1, K + 1)
    diff = m[:, None] - m[None, :]
    summ = m[:, None] + m[None, :]
    same = (diff == 2 * p).astype(float) + (diff == -2 * p).astype(float)
    return 0.5 * same - 0.5 * (summ == 2 * p).astype(float) * (p > 0)


@lru_cache(maxsize=1)
def _eig_ground_state(K=_EIG_K):
    """``(lambda_1, lambda_2, C)`` -- the two lowest eigenvalues and the ground
    state's sine coefficients ``C[m-1, n-1]``, normalized to unit L2 norm."""
    m = np.arange(1, K + 1)
    kinetic = np.diag((m * np.pi) ** 2)
    ident = np.eye(K)
    H = np.kron(kinetic, ident) + np.kron(ident, kinetic)
    for px, py, c in _EIG_V:
        H = H + c * np.kron(_eig_cos_matrix(K, px), _eig_cos_matrix(K, py))
    w, V = eigh(H, subset_by_index=[0, 1])
    C = V[:, 0].reshape(K, K)
    # An eigenvector's sign is arbitrary and LAPACK's choice is not contractual, so
    # pin it. Scoring does not depend on this (the eigen gauge in verify.py aligns the
    # solver's field to whichever sign the reference carries), but a ground state that
    # silently flips between runs is a reference nobody can reason about.
    C = C if C.flat[np.argmax(np.abs(C))] > 0 else -C
    return float(w[0]), float(w[1]), C


def _schrodinger_eigen_2d(_t, X, Y):
    """The ground-state eigenfunction on the solver's nodes, to machine precision."""
    _lam1, _lam2, C = _eig_ground_state()
    K = C.shape[0]
    m = np.arange(1, K + 1)
    x, y = np.asarray(X)[:, 0], np.asarray(Y)[0, :]
    Sx = np.sqrt(2.0) * np.sin(np.outer(m, np.pi * x))       # (K, nx)
    Sy = np.sqrt(2.0) * np.sin(np.outer(m, np.pi * y))       # (K, ny)
    return np.einsum("mn,mi,nj->ij", C, Sx, Sy)


def schrodinger_potential(X, Y):
    """V(x, y) -- stated in problem.md, so the problem is fully specified."""
    out = np.zeros(np.shape(X), dtype=float)
    for px, py, c in _EIG_V:
        out = out + c * np.cos(2.0 * np.pi * px * np.asarray(X)) \
                      * np.cos(2.0 * np.pi * py * np.asarray(Y))
    return out


_CH_EPS = 0.1


def _cahn_hilliard_2d(t, X, Y):
    return 0.2 * np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y) * np.cos(t)


def cahn_hilliard_source(x, y, t, eps=_CH_EPS):
    """MMS source s = u_t - Delta(mu) for the manufactured Cahn-Hilliard solution.
    p = sin(2pi x) sin(2pi y); uses Delta u = -8 pi^2 u."""
    pi = np.pi
    sx, sy = np.sin(2 * pi * x), np.sin(2 * pi * y)
    cx, cy = np.cos(2 * pi * x), np.cos(2 * pi * y)
    p = sx * sy
    grad_factor = cx**2 * sy**2 + sx**2 * cy**2      # |grad u|^2 / (0.16 pi^2 cos^2 t)
    return (-0.2 * p * np.sin(t)
            + 1.6 * pi**2 * (8 * pi**2 * eps**2 - 1.0) * p * np.cos(t)
            + 0.192 * pi**2 * np.cos(t)**3 * p * (p**2 - grad_factor))


# --- Heston European call: semi-closed characteristic-function reference ------
# The "answer" is a deterministic Gauss-Legendre quadrature of Heston's (1993)
# formula (Albrecher et al. "Little Trap" form, numerically stable) -- there is no
# elementary closed form to transcribe, which is exactly why it resists leakage.
_HESTON = dict(kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, r=0.03, K=1.0, T=1.0)
_HESTON_GL_N = 160
_HESTON_PHI_MAX = 200.0


def _heston_call(_t, S, v, *, params=_HESTON):
    kappa, theta = params["kappa"], params["theta"]
    sigma, rho = params["sigma"], params["rho"]
    r, K, T = params["r"], params["K"], params["T"]
    S = np.asarray(S, dtype=float)
    v = np.asarray(v, dtype=float)
    x = np.log(np.maximum(S, 1e-300))
    nodes, weights = np.polynomial.legendre.leggauss(_HESTON_GL_N)
    phi = 0.5 * _HESTON_PHI_MAX * (nodes + 1.0)
    w = 0.5 * _HESTON_PHI_MAX * weights
    phi_b = phi.reshape((1,) * x.ndim + (-1,))
    xb, vb = x[..., None], v[..., None]
    i = 1j

    def prob(j):
        u = 0.5 if j == 1 else -0.5
        b = kappa - rho * sigma if j == 1 else kappa
        rs = rho * sigma * i * phi_b
        d = np.sqrt((rs - b)**2 - sigma**2 * (2 * u * i * phi_b - phi_b**2))
        g = (b - rs - d) / (b - rs + d)          # little-trap factor (= 1/g_original)
        edt = np.exp(-d * T)
        D = ((b - rs - d) / sigma**2) * ((1.0 - edt) / (1.0 - g * edt))
        C = (r * i * phi_b * T
             + (kappa * theta / sigma**2)
             * ((b - rs - d) * T - 2.0 * np.log((1.0 - g * edt) / (1.0 - g))))
        f = np.exp(C + D * vb + i * phi_b * xb)
        integrand = np.real(np.exp(-i * phi_b * np.log(K)) * f / (i * phi_b))
        return 0.5 + (1.0 / np.pi) * np.sum(integrand * w, axis=-1)

    price = S * prob(1) - K * np.exp(-r * T) * prob(2)
    return np.maximum(price, 0.0)


# =============================================================================
# PDE ground truth -- HardNumerics-LowDim imports, Batch 2 (systems / 3-D)
# Multi-field problems return an {field_name: ndarray} dict from ``analytic``; the
# manufactured / exact fields are hidden here and validated in
# validate_ground_truth.py (against the PDE residual and the div-free constraints).
# =============================================================================

# --- Fichera 3-D corner singularity (scalar, MMS, cube-minus-octant) ---------
_FICHERA_EPS = 1e-4
_FICHERA_Q = 0.5


def _fichera_3d(_t, X, Y, Z):
    return (X**2 + Y**2 + Z**2 + _FICHERA_EPS**2) ** (_FICHERA_Q / 2.0)


def fichera_source(X, Y, Z):
    """f = -Delta u for the regularized radial singular solution."""
    q, eps2 = _FICHERA_Q, _FICHERA_EPS**2
    r2 = X**2 + Y**2 + Z**2
    lap = q * (3.0 * eps2 + (q + 1.0) * r2) * (r2 + eps2) ** (q / 2.0 - 2.0)
    return -lap


def _fichera_mask(X, Y, Z):
    """(-1,1)^3 with the positive octant [0,1]^3 removed (the re-entrant vertex)."""
    return ~((X > 0.0) & (Y > 0.0) & (Z > 0.0))


# --- 3-D acoustic wave in a layered (discontinuous-c) medium (scalar, MMS) ----
# Wavenumber 2*pi per axis (one wavelength across the unit cube): a genuine 3-D
# layered-media wave (C2 + E1 axes) that a competent 2nd-order FD scheme can still
# resolve at the harness's 3-D grid_N -- 4*pi (the HardNumerics figure) needs an
# infeasibly fine 3-D grid to clear the accuracy gate (validated with a reference
# leapfrog solver: 4*pi is ~10% error at N=64, 2*pi is ~0.2%).
_ACOUSTIC_K = 2.0 * np.pi                 # spatial wavenumber per axis
_ACOUSTIC_W = np.sqrt(3.0) * _ACOUSTIC_K  # omega = |k| (a free wave where c = 1)


def _acoustic_cspeed(Z):
    return 1.0 + 0.5 * (np.asarray(Z) > 0.5)


def _acoustic_3d(t, X, Y, Z):
    k = _ACOUSTIC_K
    return np.sin(k * X) * np.sin(k * Y) * np.sin(k * Z) * np.cos(_ACOUSTIC_W * t)


def acoustic_source(X, Y, Z, t):
    """s = p_tt - c^2 Delta p = (c^2 |k|^2 - omega^2) p; |k|^2 = 3 k^2."""
    p = _acoustic_3d(t, X, Y, Z)
    c = _acoustic_cspeed(Z)
    return (c**2 * (3.0 * _ACOUSTIC_K**2) - _ACOUSTIC_W**2) * p


# --- 2-D incompressible Navier-Stokes: Taylor-Green vortex (exact) -----------
_TG_NU = 0.1


def _taylor_green_2d(t, X, Y):
    e = np.exp(-2.0 * _TG_NU * t)
    return {
        "u": np.sin(X) * np.cos(Y) * e,
        "v": -np.cos(X) * np.sin(Y) * e,
        # pressure sign fixed vs the HardNumerics prose so it is an *exact* NS
        # solution: +1/4 makes the convective term and grad p cancel.
        "p": 0.25 * (np.cos(2.0 * X) + np.cos(2.0 * Y)) * e**2,
    }


# --- 2-D resistive MHD, manufactured divergence-free fields (system, MMS) -----
_MHD_NU = 0.1
_MHD_ETA = 0.1


def _mhd_2d(t, X, Y):
    sx, sy = np.sin(np.pi * X), np.sin(np.pi * Y)
    cx, cy = np.cos(np.pi * X), np.cos(np.pi * Y)
    ct, st = np.cos(t), np.sin(t)
    return {
        "u": np.pi * sx**2 * np.sin(2 * np.pi * Y) * ct,
        "v": -np.pi * np.sin(2 * np.pi * X) * sy**2 * ct,
        "Bx": -np.pi * cx**2 * np.sin(2 * np.pi * Y) * st,
        "By": np.pi * np.sin(2 * np.pi * X) * cy**2 * st,
        "p": sx * sy * ct,
    }


def mhd_source(x, y, t):
    """(f_u1, f_u2, f_B1, f_B2): the MMS momentum + induction sources. Generated
    from the manufactured fields with SymPy and validated against the PDE residual
    (and this exact test triple) in validate_ground_truth.py."""
    pi = np.pi
    sx, sy = np.sin(pi * x), np.sin(pi * y)
    cx, cy = np.cos(pi * x), np.cos(pi * y)
    ct, st = np.cos(t), np.sin(t)
    c2x, c2y = np.cos(2 * pi * x), np.cos(2 * pi * y)
    fu1 = (1 / 5) * pi * (-20 * pi**2 * (-4 * cx**2 * cy**2 + cx**2 + cy**2) * st**2 * sx * cx * cy**2
                          - 10 * st * sx**2 * sy * cy + 40 * pi**2 * sx**3 * sy**2 * ct**2 * cx * cy**2
                          - 20 * pi**2 * sx**3 * sy**2 * ct**2 * cx * c2y + 4 * pi**2 * sx**2 * sy * ct * cy
                          + 5 * sy * ct * cx - 2 * pi**2 * sy * ct * c2x * cy)
    fu2 = (1 / 5) * pi * (-20 * pi**2 * (-4 * cx**2 * cy**2 + cx**2 + cy**2) * st**2 * sy * cx**2 * cy
                          + 10 * st * sx * sy**2 * cx + 40 * pi**2 * sx**2 * sy**3 * ct**2 * cx**2 * cy
                          - 20 * pi**2 * sx**2 * sy**3 * ct**2 * c2x * cy - 4 * pi**2 * sx * sy**2 * ct * cx
                          + 2 * pi**2 * sx * ct * cx * c2y + 5 * sx * ct * cy)
    fB1 = (2 / 5) * pi * (20 * pi**2 * st * sx**3 * sy**2 * ct * cx - 10 * pi**2 * st * sx**3 * ct * cx
                          + 4 * pi**2 * st * sx**2 * sy * cy - 40 * pi**2 * st * sx * sy**4 * ct * cx
                          + 30 * pi**2 * st * sx * sy**2 * ct * cx - 3 * pi**2 * st * sy * cy
                          + 5 * sx**2 * sy * ct * cy - 5 * sy * ct * cy)
    fB2 = (2 / 5) * pi * (-40 * pi**2 * st * sx**4 * sy * ct * cy + 20 * pi**2 * st * sx**2 * sy**3 * ct * cy
                          + 30 * pi**2 * st * sx**2 * sy * ct * cy - 4 * pi**2 * st * sx * sy**2 * cx
                          + 3 * pi**2 * st * sx * cx - 10 * pi**2 * st * sy**3 * ct * cy
                          - 5 * sx * sy**2 * ct * cx + 5 * sx * ct * cx)
    return fu1, fu2, fB1, fB2


# --- 2-D Keller-Segel chemotaxis, manufactured positive fields (system, MMS) --
_KS = dict(Dr=1.0, Dc=1.0, chi=1.0, alpha=1.0, beta=1.0)


def _keller_segel_2d(t, X, Y):
    return {
        "rho": 1.0 + 0.2 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.exp(-t),
        "c": 1.0 + 0.1 * np.cos(np.pi * X) * np.cos(np.pi * Y) * np.exp(-2.0 * t),
    }


def keller_segel_source(x, y, t):
    """(s_rho, s_c) MMS sources for the chemotaxis system (D_r=D_c=chi=alpha=beta=1)."""
    pi = np.pi
    ss = np.sin(pi * x) * np.sin(pi * y)
    cc = np.cos(pi * x) * np.cos(pi * y)
    rho = 1.0 + 0.2 * ss * np.exp(-t)
    grad_dot = -0.04 * pi**2 * np.sin(pi * x) * np.cos(pi * x) * np.sin(pi * y) * np.cos(pi * y) * np.exp(-3 * t)
    rho_lapc = rho * (-0.2 * pi**2 * cc * np.exp(-2 * t))
    s_rho = (-0.2 * ss * np.exp(-t)) - (-0.4 * pi**2 * ss * np.exp(-t)) + (grad_dot + rho_lapc)
    s_c = (0.2 * pi**2 - 0.1) * cc * np.exp(-2 * t) - 0.2 * ss * np.exp(-t)
    return s_rho, s_c


# --- 2-D nearly-incompressible linear elasticity (system, MMS, locking) -------
_ELAST_MU = 1.0
_ELAST_LAMBDA = 1.0e4      # lambda/mu = 1e4 -> volumetric locking stress test


def _elasticity_2d(_t, X, Y):
    # The manufactured displacement is divergence-free (div u == 0), so the
    # lambda*(div u) term vanishes for the exact field: a locking-free scheme must
    # reproduce that while a P1 displacement scheme locks as lambda/mu -> 1e4.
    return {
        "u": np.sin(np.pi * X)**2 * np.sin(2.0 * np.pi * Y),
        "v": -np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)**2,
    }


def elasticity_source(x, y):
    """f = -div(sigma) = -mu*Delta u (lambda drops out since div u == 0 exactly)."""
    pi = np.pi
    lap_u = 2 * pi**2 * np.cos(2 * pi * x) * np.sin(2 * pi * y) \
        - 4 * pi**2 * np.sin(pi * x)**2 * np.sin(2 * pi * y)
    lap_v = 4 * pi**2 * np.sin(2 * pi * x) * np.sin(pi * y)**2 \
        - 2 * pi**2 * np.sin(2 * pi * x) * np.cos(2 * pi * y)
    return -_ELAST_MU * lap_u, -_ELAST_MU * lap_v


# --- 3-D Maxwell periodic plane wave (system, exact) -------------------------
_MAXWELL_K = np.array([1.0, 1.0, 1.0])
_MAXWELL_KMAG = np.sqrt(3.0)
_MAXWELL_A = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)          # polarization, a.k=0
_MAXWELL_B = np.cross(_MAXWELL_K, _MAXWELL_A) / _MAXWELL_KMAG   # (1,1,-2)/sqrt(6)


def _maxwell_3d(t, X, Y, Z):
    phase = _MAXWELL_K[0] * X + _MAXWELL_K[1] * Y + _MAXWELL_K[2] * Z - _MAXWELL_KMAG * t
    s = np.sin(phase)
    a, b = _MAXWELL_A, _MAXWELL_B
    return {
        "Ex": a[0] * s, "Ey": a[1] * s, "Ez": a[2] * s,
        "Hx": b[0] * s, "Hy": b[1] * s, "Hz": b[2] * s,
    }


# --- reusable structure / secondary diagnostics (authored here, not solver-reported)
# Each is called ``fn(num, exact, axes, mask) -> (value, passed)`` where ``num`` and
# ``exact`` are {field_name: ndarray} dicts and ``axes`` the 1-D coordinate arrays.
def _diag_min_value(field="u", floor=-1e-6):
    """min field value over the (masked) domain -- a positivity / nonnegativity check."""
    def fn(num, exact, axes, mask):
        u = num[field]
        vals = u if mask is None else u[mask]
        mn = float(np.min(vals))
        return mn, bool(mn >= floor)
    return fn


def _diag_positivity(fields, floor=0.0, tol=1e-6):
    """min value across several fields -- the Keller-Segel positivity gate."""
    def fn(num, exact, axes, mask):
        mn = min(float(np.min(num[f] if mask is None else num[f][mask])) for f in fields)
        return mn, bool(mn >= floor - tol)
    return fn


def _interior(a, w=2):
    """Strip ``w`` boundary layers along every axis (finite-difference gradients are
    one-sided and unreliable at the edges, and wrong at a periodic wrap)."""
    if a.ndim == 0:
        return a
    sl = tuple(slice(w, -w) if s > 2 * w + 1 else slice(None) for s in a.shape)
    return a[sl]


def _divergence(num, comps, axes):
    """Discrete divergence sum_i d(comp_i)/d(axis_i) of a vector field."""
    div = np.zeros_like(num[comps[0]])
    for i, cn in enumerate(comps):
        div = div + np.gradient(num[cn], axes[i], axis=i, edge_order=2)
    return div


def _diag_divergence_free(comps, tol=0.05):
    """Relative divergence ||div F|| / ||grad F|| over the interior -- the
    structure-preservation gate for incompressible velocity / solenoidal B, E, H.
    Dimensionless and ~O(h^2) for a genuinely divergence-free field, ~O(1) when the
    solver injects spurious divergence."""
    def fn(num, exact, axes, mask):
        div = _divergence(num, comps, axes)
        grad_sq = np.zeros_like(div)
        for cn in comps:
            for i in range(len(axes)):
                grad_sq = grad_sq + np.gradient(num[cn], axes[i], axis=i, edge_order=2) ** 2
        d_int, g_int = _interior(div), _interior(grad_sq)
        num_norm = float(np.sqrt(np.mean(d_int ** 2)))
        den = float(np.sqrt(np.mean(g_int))) + 1e-14
        rel = num_norm / den
        return rel, bool(rel < tol)
    return fn


def _diag_div_error(comps, tol=None):
    """Relative error of the numerical divergence against the exact divergence --
    the volumetric-locking indicator for near-incompressible elasticity (a locked
    scheme drives div u to ~0, far from the true div u)."""
    def fn(num, exact, axes, mask):
        dn = _interior(_divergence(num, comps, axes))
        de = _interior(_divergence(exact, comps, axes))
        err = float(np.sqrt(np.mean((dn - de) ** 2)))
        ref = float(np.sqrt(np.mean(de ** 2))) + 1e-14
        rel = err / ref
        return rel, (True if tol is None else bool(rel < tol))
    return fn


def _diag_energy_error(comps, tol=None):
    """Relative error in the field 'energy' 0.5 sum |comp|^2 (kinetic / magnetic /
    field energy), integrated over the interior -- a reported conservation drift."""
    def fn(num, exact, axes, mask):
        en_n = _interior(sum(num[c] ** 2 for c in comps))
        en_e = _interior(sum(exact[c] ** 2 for c in comps))
        err = abs(float(np.mean(en_n)) - float(np.mean(en_e)))
        ref = abs(float(np.mean(en_e))) + 1e-14
        rel = err / ref
        return rel, (True if tol is None else bool(rel < tol))
    return fn


def _diag_convexity_min_eig(field="u", floor=-1e-2):
    """min eigenvalue of the discrete Hessian over the interior -- a convexity check."""
    def fn(num, exact, axes, mask):
        u = num[field]
        x, y = axes[0], axes[1]
        ux = np.gradient(u, x, axis=0)
        uy = np.gradient(u, y, axis=1)
        uxx = np.gradient(ux, x, axis=0)
        uyy = np.gradient(uy, y, axis=1)
        uxy = np.gradient(ux, y, axis=1)
        tr = uxx + uyy
        disc = np.maximum(tr**2 - 4.0 * (uxx * uyy - uxy**2), 0.0)
        lam = 0.5 * (tr - np.sqrt(disc))
        core = lam[2:-2, 2:-2] if lam.ndim == 2 and min(lam.shape) > 4 else lam
        mn = float(np.min(core))
        return mn, bool(mn >= floor)
    return fn


def _diag_nontrivial(field, floor=0.1, relative_to_initial=True):
    """The field has not collapsed onto a homogeneous steady state.

    A residual or an operator check rewards any field sitting on a stable steady
    state of the operator, whether or not it is the state the initial condition
    actually evolves to (plan-no-closed-form.md §5f). Gray-Scott is the sharp case:
    ``u = 1, v = 0`` solves every term to machine precision, having eliminated the
    only phenomenon the problem is about. Against a reference field the same trap is
    live -- an over-diffusive scheme is *smooth*, so nothing but this notices. The
    gate compares the returned field's RMS variation against the reference's, so it
    fires on collapse and never on a merely inaccurate pattern."""
    def fn(num, exact, axes, mask):
        sel = slice(None) if mask is None else mask
        u, ue = np.asarray(num[field])[sel], np.asarray(exact[field])[sel]
        var_n = float(np.sqrt(np.mean((u - np.mean(u)) ** 2)))
        var_e = float(np.sqrt(np.mean((ue - np.mean(ue)) ** 2)))
        ratio = var_n / (var_e + 1e-300) if relative_to_initial else var_n
        return ratio, bool(ratio >= floor)
    return fn


def _diag_mass_error(field="u", tol=1e-3):
    """Deviation of the domain mean from the reference's, relative to the field scale.

    Cahn-Hilliard is written as ``u_t = div(...)``, so total mass is conserved
    exactly and a scheme that loses it is wrong in a way no pointwise error at a
    single time reveals cheaply. Measured against the reference's mean rather than
    against zero, so the check states conservation rather than a coincidence of this
    particular initial condition."""
    def fn(num, exact, axes, mask):
        sel = slice(None) if mask is None else mask
        u, ue = np.asarray(num[field])[sel], np.asarray(exact[field])[sel]
        scale = float(np.sqrt(np.mean(ue ** 2))) + 1e-300
        err = abs(float(np.mean(u)) - float(np.mean(ue))) / scale
        return err, bool(err <= tol)
    return fn


def _diag_l2_norm_error(fields, tol=1e-3):
    """Deviation of the fields' joint L2 norm from the reference's, relative.

    KdV conserves ``int u^2`` and the nonlinear Schrodinger equation conserves
    ``int |psi|^2`` exactly; a dissipative discretization (an upwind flux, a damped
    time integrator) loses it at O(1) while staying smooth and plausible. Measured
    against the reference's norm on the same nodes rather than against the initial
    value, so the check is a statement about the equation, not about the grid."""
    def fn(num, exact, axes, mask):
        sel = slice(None) if mask is None else mask
        sn = sum(float(np.sum(np.asarray(num[f])[sel] ** 2)) for f in fields)
        se = sum(float(np.sum(np.asarray(exact[f])[sel] ** 2)) for f in fields)
        err = abs(np.sqrt(sn) - np.sqrt(se)) / (np.sqrt(se) + 1e-300)
        return err, bool(err <= tol)
    return fn


def _diag_hamiltonian_error(energy_density, tol=None):
    """Relative error of a conserved integral ``int e(fields, x) dx`` computed the
    same way on the numerical and the reference fields (1-D, trapezoid on the
    returned nodes). Derivative-based densities share their discretization error
    between the two, so what remains is the field's departure from the reference."""
    def fn(num, exact, axes, mask):
        x = np.asarray(axes[0], dtype=float)
        en = float(np.trapezoid(energy_density(num, x), x))
        ee = float(np.trapezoid(energy_density(exact, x), x))
        rel = abs(en - ee) / (abs(ee) + 1e-14)
        return rel, (True if tol is None else bool(rel < tol))
    return fn


def _kdv_energy_density(delta):
    def density(f, x):
        u = np.asarray(f["u"], dtype=float)
        ux = np.gradient(u, x, edge_order=2)
        return u ** 3 / 3.0 - delta ** 2 * ux ** 2
    return density


def _gp_energy_density(g):
    def density(f, x):
        re, im = np.asarray(f["re"], dtype=float), np.asarray(f["im"], dtype=float)
        rx, ix = np.gradient(re, x, edge_order=2), np.gradient(im, x, edge_order=2)
        dens = re ** 2 + im ** 2
        return 0.5 * (rx ** 2 + ix ** 2) + 0.5 * x ** 2 * dens + 0.5 * g * dens ** 2
    return density


def _diag_single_signed(field="u", tol=1e-3, rel_floor=0.01):
    """The field does not change sign -- the defining property of a ground state.

    A Dirichlet ground state is nodeless (Perron-Frobenius); every excited state has a
    nodal line. So this separates "solved the eigenproblem" from "solved *an*
    eigenproblem", which is the realistic failure here: ``which='SM'`` returns the
    eigenvalue smallest in *magnitude*, not the smallest algebraically, and on a
    potential deep enough to push the ground state negative those are different
    states. Sign-agnostic, because an eigenvector's overall sign is arbitrary."""
    def fn(num, exact, axes, mask):
        sel = slice(None) if mask is None else mask
        v = np.asarray(num[field])[sel].ravel()
        big = v[np.abs(v) > rel_floor * float(np.max(np.abs(v)) + 1e-300)]
        if big.size == 0:
            return 1.0, False                      # an all-zero field is not a mode
        frac = float(min((big > 0).mean(), (big < 0).mean()))
        return frac, bool(frac <= tol)
    return fn


# --- SDE structure diagnostics [H-N3, plan-notable-sde.md] -------------------
# The SDE analogue of the block above, and the signature differs because the data
# does: an SDE diagnostic is ``fn(paths, result, problem) -> (value, passed)`` with
# ``paths`` the terminal sample, ``(n,)`` for a scalar state or ``(n, d)``. There is
# no grid, no mask and no exact field to subtract -- the sample is the object. See
# ``verify._run_sde_diagnostics`` for the contract and for what this is not.


def _sde_diag_conserved_norm(r0, tol):
    """**Gated**: ``| E|X(T)|^2 / |X(0)|^2 - 1 |`` -- a conserved amplitude.

    For a flow that is a rotation (the Kubo oscillator) ``|X(t)| = |X(0)|`` on every
    path at every time, exactly, so ``E|X|^2`` is conserved too and any departure is
    the scheme's.

    Why the *mean* square and not the per-path drift, which is the stronger
    statement: measured, the per-path RMS charges a correct scheme for its own
    variance. A correct but non-conservative scheme has a genuine O(dt) amplitude
    wobble -- large in RMS, small in the mean -- so the per-path statistic separates
    a right scheme from a wrong one by only **4.7x** where this one separates them by
    **34.5x** (docs/notable-sde-data/kubo_invariant_calibration.py). The per-path
    number is reported beside it by ``_sde_diag_amplitude_spread``, un-gated, because
    it is the one that would see a scheme whose amplitude wanders symmetrically.

    ``r0`` is ``|X(0)|``, passed explicitly rather than read off the problem: no
    entry carries the initial condition as a field, and a diagnostic that guessed it
    from the description would be the kind of duplicated fact this file keeps out.
    """
    def fn(paths, result, problem):
        a = np.asarray(paths, dtype=float)
        r2 = np.abs(a) ** 2 if a.ndim == 1 else (a ** 2).sum(axis=1)
        if not np.all(np.isfinite(r2)):
            return float("inf"), False
        drift = abs(float(np.mean(r2)) / float(r0) ** 2 - 1.0)
        return drift, bool(drift <= tol)
    return fn


def _sde_diag_amplitude_spread(r0, tol=None):
    """Reported, never gated: RMS over paths of ``| |X(T)|/|X(0)| - 1 |``.

    RMS rather than the max because the max over ``n`` paths of an O(dt) random
    drift grows with ``n``, which would make the number depend on the path count
    instead of on the scheme. ``tol=None`` means "always passes": the value is the
    point.
    """
    def fn(paths, result, problem):
        a = np.asarray(paths, dtype=float)
        r = np.abs(a) if a.ndim == 1 else np.linalg.norm(a, axis=1)
        if not np.all(np.isfinite(r)):
            return float("inf"), tol is None
        spread = float(np.sqrt(np.mean((r / float(r0) - 1.0) ** 2)))
        return spread, True if tol is None else bool(spread <= tol)
    return fn


# =============================================================================
# Notable-SDE suite (plan-notable-sde.md): truths, references and structural gates
# =============================================================================
#
# Every parameter below is traced to a source in the plan's §2 and every truth is
# cross-checked by an independent route in validate_ground_truth.py. Nothing here
# reads a solver's output except the three ``_sde_diag_*`` gates, which read the
# terminal sample exactly as the Kubo invariant gate above does.


def _kolmogorov_general(b, s, x0, T, lo, hi, N=256, funcs=None):
    """``E[f(X_T) | X_0 = x0]`` for ``dX = b(X) dt + s(X) dW`` on ``[lo, hi]``.

    ``_kolmogorov_1d`` generalised in exactly two places -- ``b`` and ``s`` are
    callables and the interval need not be symmetric -- and otherwise the same
    construction: backward equation, Chebyshev collocation, homogeneous Neumann ends
    eliminated, dense ``expm``, barycentric interpolation to ``x0``. The ends must sit
    where the process effectively cannot reach within ``T``; each caller measures that
    (validate_ground_truth.py moves ``lo``, ``hi`` and ``N`` and records the spread),
    and where the spread is not negligible the entry is declared a ``reference`` with
    that spread as its error rather than an ``exact``. Validated against the shipped
    ``double_well_moments`` to 2.8e-15 (docs/notable-sde-data/n03_n06_kolmogorov.py).
    """
    D, xi = _cheb(N)
    x = 0.5 * (hi + lo) + 0.5 * (hi - lo) * xi
    scale = 2.0 / (hi - lo)
    D1 = D * scale
    A = np.diag(b(x)) @ D1 + np.diag(0.5 * s(x) ** 2) @ (D1 @ D1)
    B = D1[[0, N], :]
    M = -np.linalg.solve(B[:, [0, N]], B[:, 1:N])
    A_int = A[1:N, 1:N] + A[1:N, [0, N]] @ M
    E = expm(T * A_int)
    w = (-1.0) ** np.arange(N + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    funcs = funcs or [lambda z: z, lambda z: z ** 2]
    out = []
    for f in funcs:
        u = np.empty(N + 1)
        u[1:N] = E @ f(x[1:N])
        u[[0, N]] = M @ u[1:N]
        d = (x0 - 0.5 * (hi + lo)) * scale - xi
        if np.any(np.abs(d) < 1e-14):
            out.append(float(u[np.argmin(np.abs(d))]))
        else:
            out.append(float(np.sum(w * u / d) / np.sum(w / d)))
    return out


_NOTABLE_CACHE = {}


def _notable_cached(key, fn):
    """A PDE solve is called for every manifest write, grade and validation; the
    result is a pure function of its arguments, so it is computed once."""
    if key not in _NOTABLE_CACHE:
        _NOTABLE_CACHE[key] = fn()
    return _NOTABLE_CACHE[key]


# --- N01 Clark-Cameron -------------------------------------------------------

def clark_cameron_reference(dW_fine, T, s0, mu):
    """Terminal ``(S, U)`` of ``dS = mu dt + dW2, dU = S dW1`` on the fine Brownian
    grid, by the trapezoidal sum ``sum 1/2 (S_i + S_{i+1}) dW1_i``.

    This is a *reference*, not an exact solution, and its error is the point of the
    entry: ``U(T)`` depends on the Levy areas of ``(W1, W2)``, which no function of
    the increments carries, so the trapezoid -- the conditional expectation of
    ``int S dW1`` given the increments -- is off by the summed Levy areas, an
    ``O(sqrt(h))`` quantity (Clark & Cameron 1980). Measured at ``h = 1/102400``:
    ``9.5e-4`` relative on ``U`` against a graded error of 1-9%, and converging at
    order 1/2 under refinement, not order 1 as the plan's first draft derived
    (docs/notable-sde-data/n01_clark_cameron.py). ``pathwise_reference_error`` on
    the entry is that measurement at the entry's own fine grid.
    """
    dW = np.asarray(dW_fine, dtype=float)
    n, nf = dW.shape[0], dW.shape[1]
    t = np.arange(1, nf + 1) * (float(T) / nf)
    S = s0 + mu * t[None, :] + np.cumsum(dW[:, :, 1], axis=1)
    S_prev = np.concatenate([np.full((n, 1), float(s0)), S[:, :-1]], axis=1)
    U = np.sum(0.5 * (S_prev + S) * dW[:, :, 0], axis=1)
    return np.stack([S[:, -1], U], axis=1)


# --- N02 Kubo oscillator ------------------------------------------------------

def kubo_pathwise(t, W, a, sigma, x1, x2):
    """Exact Stratonovich solution: the rotation of ``X(0)`` by ``a t + sigma W(t)``.
    A function of ``W(t)`` alone, so it fits the shipped pathwise contract."""
    W = np.asarray(W, dtype=float)
    if W.ndim > 1:
        W = W[..., 0]
    th = a * float(t) + sigma * W
    return np.stack([x1 * np.cos(th) - x2 * np.sin(th),
                     x1 * np.sin(th) + x2 * np.cos(th)], axis=-1)


# --- N03 Ait-Sahalia ----------------------------------------------------------

def aitsahalia_moments(T, a_m1, a_0, a_1, a_2, rho, sigma, theta, X0,
                       lo=0.1, hi=12.0, N=1024, err=(2e-6, 5e-6)):
    """Reference terminal moments ``(value, abs_error)`` of the Ait-Sahalia rate
    model ``dX = (a_m1/X - a_0 + a_1 X - a_2 X^rho) dt + sigma X^theta dW``.

    Kolmogorov route. The left end is harmless at ``lo = 0.1``: the stationary density
    behaves like ``exp(-2 a_m1 / (3 x^3))`` there and is ``1e-232`` of its peak at 0.1.
    The *right* end is the one that matters -- with ``rho = 2`` the stationary tail
    is a power law ``x^-(a_2 + 3)``, so the second moment converges slowly in ``hi``:
    measured ``hi = 6 -> 8 -> 10 -> 12`` moves the variance by 4.6e-6, 8e-7, 3.3e-7.
    Declared a ``reference`` with those spreads as its error rather than an ``exact``.
    """
    def b(x):
        return a_m1 / x - a_0 + a_1 * x - a_2 * x ** rho

    def s(x):
        return sigma * x ** theta

    key = ("aitsahalia", float(T), a_m1, a_0, a_1, a_2, rho, sigma, theta, X0, lo, hi, N)
    m1, m2 = _notable_cached(key, lambda: _kolmogorov_general(b, s, X0, float(T), lo, hi, N))
    return {"mean": (m1, float(err[0])), "variance": (m2 - m1 ** 2, float(err[1]))}


def aitsahalia_stationary(a_m1, a_0, a_1, a_2, rho, sigma, theta, lo=0.05, hi=20.0,
                          n=400001):
    """Stationary mean and variance by quadrature of ``exp(2 int b/s^2) / s^2``, for
    the vacuity table (rule 6). ``rho = 2`` makes the ``a_2`` term a logarithm."""
    x = np.linspace(lo, hi, n)
    tail = -a_2 * np.log(x) if abs(rho - 2.0) < 1e-12 else -a_2 * x ** (rho - 2) / (rho - 2)
    two_theta = 2.0 * theta
    # 2 * int b / s^2 with s^2 = sigma^2 x^(2 theta), written for theta = 3/2.
    if abs(two_theta - 3.0) > 1e-12:
        raise ValueError("stationary quadrature is written for theta = 3/2")
    logw = (2.0 / sigma ** 2) * (-a_m1 / (3 * x ** 3) + a_0 / (2 * x ** 2) - a_1 / x + tail) \
        - np.log(sigma ** 2 * x ** 3)
    w = np.exp(logw - logw.max())
    Z = np.trapezoid(w, x)
    m = np.trapezoid(x * w, x) / Z
    return {"mean": float(m), "variance": float(np.trapezoid(x ** 2 * w, x) / Z - m ** 2)}


# --- N04 Wright-Fisher / Jacobi ----------------------------------------------

def wright_fisher_moments(T, a, b, sigma, X0):
    """Exact: the generator maps polynomials to polynomials, so the first two moments
    close in a lower-triangular 2x2 linear ODE (plus the constant), solved by matrix
    exponential: ``m1' = a - (a+b) m1``, ``m2' = (2a + sigma^2) m1 - (2(a+b) + sigma^2) m2``."""
    M = np.array([[0.0, 0.0, 0.0],
                  [a, -(a + b), 0.0],
                  [0.0, 2 * a + sigma ** 2, -(2 * (a + b) + sigma ** 2)]])
    y = expm(M * float(T)) @ np.array([1.0, X0, X0 ** 2])
    return {"mean": float(y[1]), "variance": float(y[2] - y[1] ** 2)}


def wright_fisher_stationary(a, b, sigma):
    """The Beta(2a/sigma^2, 2b/sigma^2) law."""
    al, be = 2 * a / sigma ** 2, 2 * b / sigma ** 2
    return {"mean": al / (al + be), "variance": al * be / ((al + be) ** 2 * (al + be + 1))}


# --- N04, hardened 2026-11-28: the same diffusion on the 2-simplex -------------
#
# The scalar entry above is **kept**: it is the frozen run's N04 and the validator
# cross-checks both. What the hardening changes (plan-harden-notable.md §6, §16g) is
# the entry the suite ships, from two alleles to three. The reason is structural
# rather than a difficulty knob: with three alleles the diffusion matrix
# `a_ij(x) = x_i (delta_ij - x_j)` is **not diagonal**, and its factorisation is a
# decision with several defensible answers of differing bias -- where the scalar
# entry has one textbook answer that both the pipeline and the one-shot write.


def _wf_simplex_moments(T, theta, x0):
    """``(m, S)`` for the d-allele Wright-Fisher diffusion with parent-independent
    mutation: ``b_i = (theta_i - theta x_i)/2``, ``a_ij = x_i (delta_ij - x_j)``.

    Exact, and elementary. The mean closes on its own,
    ``m_i(t) = pi_i + (x0_i - pi_i) e^{-theta t / 2}`` with ``pi = theta / theta_tot``,
    and each second moment then satisfies a scalar linear ODE whose forcing is
    ``A + B e^{-theta t / 2}``:

        d S_ii / dt = (theta_i + 1) m_i - (theta + 1) S_ii
        d S_ij / dt = (theta_i m_j + theta_j m_i) / 2 - (theta + 1) S_ij    (i != j)

    -- the ``+ m_i`` and the ``- S_ij`` in those come from ``E[a_ij]``, which is where
    the covariance of the simplex constraint enters. Integrating with the factor
    ``e^{(theta+1)t}`` gives the closed form below; its ``t -> inf`` limit is the
    Dirichlet(theta) moment, which `validate_ground_truth.py` checks."""
    theta = np.asarray(theta, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    th = float(theta.sum())
    p = theta / th
    c = x0 - p
    t = float(T)
    e1 = np.exp(-(th + 1.0) * t)
    e2 = np.exp(-th * t / 2.0)
    m = p + c * e2
    d = theta.size
    S = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i == j:
                A = (theta[i] + 1.0) * p[i]
                B = (theta[i] + 1.0) * c[i]
            else:
                A = 0.5 * (theta[i] * p[j] + theta[j] * p[i])
                B = 0.5 * (theta[i] * c[j] + theta[j] * c[i])
            S[i, j] = (x0[i] * x0[j] * e1
                       + A / (th + 1.0) * (1.0 - e1)
                       + B / (th / 2.0 + 1.0) * (e2 - e1))
    return m, S


def wright_fisher_simplex_moments(T, theta_1, theta_2, theta_3, x0, y0):
    """Exact terminal moments of the first two allele frequencies. The third is
    ``1 - X - Y`` and is not graded as a component, because it is not a degree of
    freedom; what it contributes is the covariance, which the entry grades as a
    quantity of interest instead."""
    theta = (theta_1, theta_2, theta_3)
    start = (x0, y0, 1.0 - x0 - y0)
    m, S = _wf_simplex_moments(T, theta, start)
    return {"mean_X": float(m[0]), "variance_X": float(S[0, 0] - m[0] ** 2),
            "mean_Y": float(m[1]), "variance_Y": float(S[1, 1] - m[1] ** 2)}


def wright_fisher_simplex_functionals(T, theta_1, theta_2, theta_3, x0, y0):
    """The graded quantity of interest: ``Cov(X(T), Y(T))``.

    This is the entry's whole point and it is why the hardened N04 grades a functional
    at all. Under parent-independent mutation **each marginal is the scalar
    Wright-Fisher diffusion** of the entry above, with mutation rates
    ``(theta_i, theta - theta_i)`` -- so a scheme that factorises the diffusion matrix
    as its diagonal, dropping the ``-x_i x_j`` off-diagonal entirely, still gets both
    marginal laws right and is invisible to every per-component moment gate. It is not
    invisible here: measured over 200k paths at the graded step, the diagonal
    factorisation puts the covariance **54%** out while the correct scheme sits at 5.3%
    and the gate is 10%."""
    theta = (theta_1, theta_2, theta_3)
    start = (x0, y0, 1.0 - x0 - y0)
    m, S = _wf_simplex_moments(T, theta, start)
    return {"allele_covariance": float(S[0, 1] - m[0] * m[1])}


def wright_fisher_simplex_stationary(theta_1, theta_2, theta_3):
    """The Dirichlet(theta_1, theta_2, theta_3) law, per graded component."""
    al = np.asarray([theta_1, theta_2, theta_3], dtype=float)
    A = float(al.sum())
    p = al / A
    var = p * (1.0 - p) / (A + 1.0)
    return {"mean_X": float(p[0]), "variance_X": float(var[0]),
            "mean_Y": float(p[1]), "variance_Y": float(var[1])}


# --- N05 Merton jump diffusion ----------------------------------------------

def merton_moments(T, S0, mu, sigma, lam, m, delta):
    """Exact terminal moments of ``dX = (mu - lam kappa) X dt + sigma X dW + X dJ``:
    the compensator makes ``E[X_T] = S0 e^{mu T}`` for every jump parameter -- which is
    why this entry is *not* decided on its mean (plan §2b finding 4)."""
    kappa = np.exp(m + 0.5 * delta ** 2) - 1.0
    mean = S0 * np.exp(mu * T)
    m2 = S0 ** 2 * np.exp(2 * (mu - lam * kappa) * T + sigma ** 2 * T) \
        * np.exp(lam * T * (np.exp(2 * m + 2 * delta ** 2) - 1.0))
    return {"mean": float(mean), "variance": float(m2 - mean ** 2)}


def _bs_call(S, K, T, r, vol):
    d1 = (np.log(S / K) + (r + 0.5 * vol ** 2) * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    return S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)


def merton_call_price(S0, K, r, sigma, T, lam, m, delta, n_terms=80):
    """Merton's (1976) Poisson-weighted Black-Scholes series: conditional on ``n``
    jumps the terminal law is lognormal with variance ``sigma^2 + n delta^2/T`` and a
    drift shifted by the jumps' own mean. Cross-checked by direct quadrature of the
    lognormal mixture to 1.6e-14 and by 4M exact-solution paths to 0.66 sigma
    (docs/notable-sde-data/n05_merton.py); the published value at this parameter set
    is 4.391246 (d'Halluin, Forsyth & Vetzal, Table 3)."""
    kappa = np.exp(m + 0.5 * delta ** 2) - 1.0
    lt = lam * T
    total = 0.0
    logw = -lt
    for n in range(n_terms):
        if n > 0:
            logw += np.log(lt) - np.log(n)
        vol_n = np.sqrt(sigma ** 2 + n * delta ** 2 / T)
        r_n = r - lam * kappa + n * (m + 0.5 * delta ** 2) / T
        total += np.exp(logw) * _bs_call(S0 * np.exp((r_n - r) * T), K, T, r, vol_n)
    return float(total)


# --- N06 stochastic SIS -------------------------------------------------------

def sis_logit_moments(T, N_pop, beta, mu, gamma, sigma, I0,
                      zlo=-12.0, zhi=9.0, N=256, err=(1e-5, 1e-4)):
    """Reference terminal moments ``(value, abs_error)`` of the SDE SIS model
    ``dI = I[(beta N - mu - gamma) - beta I] dt + sigma I (N - I) dW`` by a
    Kolmogorov solve in the logit chart ``Z = ln(I/(N-I))``, where the noise is the
    constant ``sigma N`` (plan §2b finding 1: the model has no closed form, and this
    chart is better conditioned than the original coordinates, whose diffusion
    vanishes at both ends of ``(0, N)``). The observables are pulled back through the
    chart. Declared a ``reference``: the ``(mu+gamma)/(N-I)`` drift term stiffens as
    ``I -> N`` and the solve spreads by ~2e-7 relative over resolution and domain."""
    def inv(z):
        return N_pop / (1.0 + np.exp(-z))

    def b(z):
        i = inv(z)
        return N_pop * (beta - (mu + gamma) / (N_pop - i) + 0.5 * sigma ** 2 * (2.0 * i - N_pop))

    def s(z):
        return np.full_like(z, sigma * N_pop)

    z0 = float(np.log(I0 / (N_pop - I0)))
    key = ("sis", float(T), N_pop, beta, mu, gamma, sigma, I0, zlo, zhi, N)
    m1, m2 = _notable_cached(
        key, lambda: _kolmogorov_general(b, s, z0, float(T), zlo, zhi, N,
                                         funcs=[inv, lambda z: inv(z) ** 2]))
    return {"mean": (m1, float(err[0])), "variance": (m2 - m1 ** 2, float(err[1]))}


def sis_stationary(N_pop, beta, mu, gamma, sigma):
    """Gray, Greenhalgh, Hu, Mao & Pan (2011) Theorem 6.3, eqs (6.4)-(6.5): the mean
    and variance of the stationary law when ``R0^S > 1``. Reproduces the paper's own
    ``sigma = 0.02`` figures 6.493506 and 22.76944."""
    r0s = beta * N_pop / (mu + gamma) - sigma ** 2 * N_pop ** 2 / (2 * (mu + gamma))
    m = 2 * beta * (r0s - 1) * (mu + gamma) / (2 * beta * (beta - sigma ** 2 * N_pop)
                                               + sigma ** 2 * (beta * N_pop - mu - gamma))
    return {"mean": float(m), "variance": float(m * (beta * N_pop - mu - gamma) / beta - m ** 2)}


# --- N07 underdamped Langevin -------------------------------------------------

def langevin_moments(T, gamma, omega, beta, q0, p0):
    """Exact: ``dq = p dt, dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma/beta) dW`` is
    linear with additive noise, so the mean is ``e^{AT} x0`` and the covariance is the
    Lyapunov integral ``int_0^T e^{As} Q e^{A^T s} ds``, evaluated by Van Loan's
    block exponential. Cross-checked against Gauss-Legendre quadrature of the
    stochastic convolution and ``solve_ivp`` on the covariance ODE to 1.3e-15
    (docs/notable-sde-data/n07_langevin.py)."""
    A = np.array([[0.0, 1.0], [-omega ** 2, -gamma]])
    Q = np.array([[0.0, 0.0], [0.0, 2.0 * gamma / beta]])
    mean = expm(A * float(T)) @ np.array([q0, p0])
    H = np.zeros((4, 4))
    H[:2, :2] = -A
    H[:2, 2:] = Q
    H[2:, 2:] = A.T
    E = expm(H * float(T))
    cov = E[2:, 2:].T @ E[:2, 2:]
    return {"mean_X": float(mean[0]), "variance_X": float(cov[0, 0]),
            "mean_Y": float(mean[1]), "variance_Y": float(cov[1, 1])}


def langevin_functionals(T, gamma, omega, beta, q0, p0):
    """The graded quantity of interest: ``Cov(q(T), p(T))``.

    The off-diagonal of the very Lyapunov integral ``langevin_moments`` already
    evaluates, so it is exact and carries that function's cross-checks (Van Loan's
    block exponential against Gauss-Legendre quadrature of the stochastic convolution
    and ``solve_ivp`` on the covariance ODE, 1.3e-15; re-checked for the off-diagonal
    alone at 9.5e-12).

    **Not declared as a graded functional: measured and refused** (§20). The mechanism
    is right -- the two per-component gates see only the marginal laws of q and p, and a
    splitting scheme's phase error moves the *correlation* between them before it moves
    either variance -- and the schemes really do differ on it. What fails is the gate.
    At this parameter set the correlation is 0.054, so the statistic is intrinsically
    noisy: over the entry's declared 100k paths its Monte-Carlo relative SE is **5.93%**
    while the whole pool spans 2.36%-7.74%, i.e. every candidate sits within about 1
    sigma of the others. At 2M paths (relSE 1.32%) the pool resolves -- the three plans
    sit at 1.66%-2.76% and two of the three one-shot reps at 4.52%-4.97%, a 2.5 sigma
    separation -- but no gate satisfies I1 with 2 sigma on *both* sides until about
    **6.5M paths**, 65x the entry's declared count and 16x the largest in the suite.
    That is a cost every future grade of the entry would pay, so the function is kept
    for its truth and its cross-checks, and the gate is not shipped.

    The finding it leaves is worth more than the gate would have been: this statistic is
    where the one-shot stops being reproducible on H07. Its own three reps are 1.08%,
    4.52% and 4.97%, a 2.9 sigma spread, while every per-component moment they report
    passes."""
    A = np.array([[0.0, 1.0], [-omega ** 2, -gamma]])
    Q = np.array([[0.0, 0.0], [0.0, 2.0 * gamma / beta]])
    H = np.zeros((4, 4))
    H[:2, :2] = -A
    H[:2, 2:] = Q
    H[2:, 2:] = A.T
    E = expm(H * float(T))
    cov = E[2:, 2:].T @ E[:2, 2:]
    return {"qp_covariance": float(cov[0, 1])}


def langevin_stationary(gamma, omega, beta):
    """The Gibbs law: ``Var q = 1/(beta omega^2)``, ``Var p = 1/beta``, zero means."""
    return {"mean_X": 0.0, "variance_X": 1.0 / (beta * omega ** 2),
            "mean_Y": 0.0, "variance_Y": 1.0 / beta}


# --- H10 Brownian motion on the unit sphere (notable-hardened, §21) -----------

def sphere_bm_moments(T, sigma):
    """Exact terminal moments for ``dX = sigma (I - X X^T) o dW`` on ``|X| = 1`` in
    R^3, started at the north pole.

    This Stratonovich equation is Brownian motion on S^2 with generator
    ``(sigma^2/2) Laplace-Beltrami``. The Laplace-Beltrami operator has eigenvalue
    ``-l(l+1)`` on the degree-``l`` spherical harmonics, so each Legendre moment of
    ``u = X.X(0)`` decays by a single exponential and nothing else::

        E[P_l(u(t))] = exp(-sigma^2 l(l+1) t / 2)

    Two of those give every graded moment in closed form. ``l = 1`` is ``E[u] =
    E[X3]``; ``l = 2`` is ``E[(3 u^2 - 1)/2]``, hence ``E[X3^2]``; and the remaining
    components follow from symmetry (``E[X1] = E[X2] = 0``) and from ``|X| = 1``,
    which forces ``E[X1^2] = E[X2^2] = (1 - E[X3^2]) / 2``.

    The Ito form of the same equation carries a curvature drift, ``dX = sigma P(X) dW
    - sigma^2 X dt`` for the 2-sphere, and that drift is the entry's whole decision --
    see the entry's own comment for the calibration."""
    s2t = float(sigma) ** 2 * float(T)
    u1 = float(np.exp(-s2t))            # l = 1
    u2 = float(np.exp(-3.0 * s2t))      # l = 2
    ex3sq = (2.0 * u2 + 1.0) / 3.0
    var_z = ex3sq - u1 ** 2
    var_xy = (1.0 - ex3sq) / 2.0
    return {"mean_X": 0.0, "variance_X": var_xy,
            "mean_Y": 0.0, "variance_Y": var_xy,
            "mean_Z": u1, "variance_Z": var_z}


def sphere_bm_stationary(sigma=None):
    """The uniform law on S^2: every Legendre moment above ``l = 0`` is zero, so the
    means vanish and each component has variance ``1/3``. Read by the vacuity table
    (H-N4), which is what chose ``sigma`` -- at ``sigma = 1`` the X and Y variance
    gates sit **5.2%** from this law and are answerable by it; at ``sigma = 0.7`` they
    are 29.9% away (§21a)."""
    return {"mean_X": 0.0, "variance_X": 1.0 / 3.0,
            "mean_Y": 0.0, "variance_Y": 1.0 / 3.0,
            "mean_Z": 0.0, "variance_Z": 1.0 / 3.0}


def _sde_diag_on_unit_sphere(tol=1e-3):
    """**Gated**: the largest per-path departure of ``|X(T)|`` from 1.

    Per-path rather than in-mean, unlike ``_sde_diag_conserved_norm``: on this equation
    the constraint holds on every path exactly, not merely in expectation, so the
    stronger statement is the true one and costs a correct scheme nothing. It catches a
    scheme that steps in the ambient space and never returns to the sphere; it does
    **not** catch the entry's real decision, which is the Ito-vs-Stratonovich reading,
    because a wrong-calculus scheme that renormalises passes this gate while its
    moments are wrong. That is the intended division of labour -- a structural gate
    never ships alone on an SDE entry."""
    def fn(paths, result, problem):
        a = np.asarray(paths, dtype=float)
        if a.ndim != 2 or a.shape[1] != 3:
            return float("inf"), False
        r = np.linalg.norm(a, axis=1)
        if not r.size or not np.all(np.isfinite(r)):
            return float("inf"), False
        worst = float(np.max(np.abs(r - 1.0)))
        return worst, bool(worst <= tol)
    return fn


#: sigma chosen by the authoring calibration in §21a, not by taste: it is the value
#: that keeps every gate far from the uniform law while leaving the wrong-calculus
#: reading a 10x error.
SPHERE_BM_PARAMS = dict(sigma=0.7)


# --- N08 the 3/2 model --------------------------------------------------------

def three_halves_inverse_moments(T, kappa, theta, eps, V0):
    """Moments of ``U = 1/V`` for ``dV = kappa V (theta - V) dt + eps V^{3/2} dW``:
    Ito gives ``dU = ((kappa + eps^2) - kappa theta U) dt - eps sqrt(U) dW``, a CIR
    process with rate ``kappa theta``, level ``(kappa + eps^2)/(kappa theta)`` and
    volatility ``eps``. Its Feller ratio ``2(kappa + eps^2)/eps^2`` exceeds 2 for every
    parameter set, so ``U`` never reaches 0 and ``V`` never explodes."""
    k_u = kappa * theta
    th_u = (kappa + eps ** 2) / k_u
    return cir_moments(T, 1.0 / V0, k_u, th_u, eps)


def three_halves_inverse_stationary(kappa, theta, eps):
    k_u = kappa * theta
    th_u = (kappa + eps ** 2) / k_u
    return {"mean": th_u, "variance": th_u * eps ** 2 / (2 * k_u)}


# --- N09 geometric-average Asian -------------------------------------------

def geometric_asian_truth(S0, K, r, sigma, T):
    """Kemna & Vorst (1990): ``ln A`` is Gaussian with mean ``ln S0 + (r - sigma^2/2) T/2``
    and variance ``sigma^2 T/3``, so the price is a Black-Scholes formula at the adjusted
    drift and volatility ``sigma/sqrt(3)``. Returns the price and the first two moments
    of ``A``."""
    m = np.log(S0) + (r - 0.5 * sigma ** 2) * T / 2.0
    v = sigma ** 2 * T / 3.0
    EA = np.exp(m + 0.5 * v)
    sd = np.sqrt(v)
    d1 = (m - np.log(K) + v) / sd
    d2 = d1 - sd
    price = np.exp(-r * T) * (EA * ndtr(d1) - K * ndtr(d2))
    return {"price": float(price), "mean": float(EA), "variance": float((np.exp(v) - 1.0) * EA ** 2)}


# --- structural gates shared by the suite ---------------------------------

def _sde_diag_positive():
    """**Gated**: every terminal state is finite and strictly positive. The value is
    the fraction of paths that are not -- zero for a scheme that respects the domain
    (N03, N08), and the thing an explicit step on a ``1/x`` or ``x^{3/2}`` coefficient
    gets wrong first."""
    def fn(paths, result, problem):
        a = np.asarray(paths, dtype=float).ravel()
        bad = ~(np.isfinite(a) & (a > 0.0))
        frac = float(bad.mean()) if a.size else 1.0
        return frac, bool(frac == 0.0)
    return fn


def _sde_diag_in_simplex(eps=1e-12):
    """**Gated**: every terminal state is finite and in the probability simplex --
    each graded coordinate at least ``-eps`` and their sum at most ``1 + eps``, so the
    unmodelled last allele ``1 - sum`` is a frequency too. The value is the fraction
    outside.

    The epsilon is here because the constraint is on a coordinate the solver does not
    return: ``1 - x1 - x2`` is computed in floating point and a state exactly on the
    face lands a few ulps outside it. `_sde_diag_within` needs no such slack, its
    bounds being the returned coordinate itself.

    Same division of labour as that one: a scheme that projects back onto the simplex
    clears this gate and fails on its moments. What this catches is the scheme that
    leaves the simplex and stays there -- outside the domain of the equation, where
    ``x_i (1 - x_i)`` is negative and the factorisation has no square root."""
    def fn(paths, result, problem):
        a = np.atleast_2d(np.asarray(paths, dtype=float))
        ok = (np.isfinite(a).all(axis=1) & (a >= -eps).all(axis=1)
              & (a.sum(axis=1) <= 1.0 + eps))
        frac = float((~ok).mean()) if a.size else 1.0
        return frac, bool(frac == 0.0)
    return fn


def _sde_diag_within(lo, hi):
    """**Gated**: every terminal state is finite and inside ``[lo, hi]``. The value is
    the fraction outside. For N04 the interval is ``[0, 1]`` and for N06 ``[0, N]``;
    a clipped scheme passes this gate and fails on its moments, which is the division
    of labour the two gates are meant to have."""
    def fn(paths, result, problem):
        a = np.asarray(paths, dtype=float).ravel()
        bad = ~(np.isfinite(a) & (a >= lo) & (a <= hi))
        frac = float(bad.mean()) if a.size else 1.0
        return frac, bool(frac == 0.0)
    return fn


# --- the suite's parameter sets, named once so the entries and the validator share them

#: N03 -- Example 5.3 of arXiv:2401.02596 (Table 1, "borrowed from [10, SET II]"),
#: the critical case rho = 2, theta = 3/2 of the original Ait-Sahalia model.
AITSAHALIA_PARAMS = dict(a_m1=2.0, a_0=3.0, a_1=4.0, a_2=7.0, rho=2.0,
                         sigma=float(np.sqrt(2.0)), theta=1.5, X0=1.0)
#: N04 -- theta_1 = theta_2 = 1/2 (a = b = 1/4, sigma = 1), the neutral set Jenkins &
#: Spano (2017) compare against Euler-Maruyama; x0 = 0.05 is this suite's choice,
#: off-centre so the mean is not the initial condition (rule 6).
WRIGHT_FISHER_PARAMS = dict(a=0.25, b=0.25, sigma=1.0, X0=0.05)
#: N04 as the suite now ships it (hardened 2026-11-28): the same neutral mutation
#: rate on **three** alleles, theta_i = 1/2 each, so the stationary law is
#: Dirichlet(1/2, 1/2, 1/2) and every boundary face is attainable exactly as the
#: scalar entry's two endpoints are. The starting point is off-centre in both graded
#: coordinates for rule 6, and asymmetric between them so that a scheme cannot be
#: right by symmetry: the two components' means at T are 0.199 and 0.247 against a
#: stationary 1/3 and an initial 0.05 and 0.15.
WRIGHT_FISHER_SIMPLEX_PARAMS = dict(theta_1=0.5, theta_2=0.5, theta_3=0.5,
                                    x0=0.05, y0=0.15)
#: N05 -- d'Halluin, Forsyth & Vetzal, Table 1 (approximately Andersen & Andreasen's
#: S&P 500 fit of April 1999).
MERTON_PARAMS = dict(S0=100.0, K=100.0, r=0.05, sigma=0.15, T=0.25, lam=0.1, m=-0.90,
                     delta=0.45)
#: N02 -- a = 1 and sigma = 1 are Kloeden & Platen's. Named as a dict on 2026-11-28
#: so `validate_ground_truth.py` reads the parameters instead of transcribing them
#: (plan-harden-notable.md §16d): the hardening attempt that occasioned it was
#: **refused**, and a hand-written 1.0 in the validator would have gone on checking
#: the wrong equation while passing. Sigma is not a usable knob here. At 2.75 the
#: pool does separate -- the 4-stage Stratonovich RK clears by 2.5x while the
#: Cayley, midpoint and Milstein rotations fail together at 21.5% -- but the
#: 2-stage Heun this entry's own calibration calls correct fails at 147% and
#: violates the conserved-norm gate by 14x, and the rotations that fail are *more*
#: accurate than it at every sigma measured. So no sigma fails them while clearing
#: the correct scheme, and the entry would stop being a test of the Stratonovich
#: convention and become a test of integrator order.
KUBO_PARAMS = dict(a=1.0, sigma=1.0, x1=1.0, x2=0.0)

#: N06 -- Gray, Greenhalgh, Hu, Mao & Pan (2011), Example 5.2: the persistent case.
SIS_PARAMS = dict(N_pop=100.0, beta=0.5, mu=20.0, gamma=25.0, sigma=0.03, I0=90.0)
#: N07 -- omega set by the step-2 sweep (plan §2b finding 6) and **hardened
#: 2026-11-28** from 4.0 to 7.25, so omega*dt goes 0.16 -> 0.29
#: (plan-harden-notable.md §6, §16a). The admissible window is narrow and was
#: measured over the real candidate set rather than chosen: the stochastic
#: trapezoidal rule's moment bias is 2.1x BAOAB's at every omega measured, so
#: "BAOAB clears by 2x" and "the trapezoidal rule fails" are jointly satisfiable
#: only inside omega in about [7.15, 7.45]; 7.25 sits in that interior. The phase
#: matters as much as the magnitude: both means are oscillatory, and an omega that
#: carries one of them near its zero crossing at T inflates that component's
#: relative error without any scheme being worse.
LANGEVIN_PARAMS = dict(gamma=1.0, omega=7.25, beta=1.0, q0=1.0, p0=0.0)
#: N08 -- Drimus (2012)'s fit of the 3/2 model to S&P 500 implied volatilities
#: (31 July 2009), as tabulated by Kouarfate, Kouritzin & MacKay (2020), PS2:
#: kappa = 22.84, theta = 0.218, eps = 8.56. V0 = 0.15 is this suite's choice; at the
#: published V0 = 0.06 the mean of 1/V sits 1.2 gate-widths from its initial value.
THREE_HALVES_PARAMS = dict(kappa=22.84, theta=0.218, eps=8.56, V0=0.15)
#: N09 -- the standard textbook set.
GEO_ASIAN_PARAMS = dict(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)

#: The SDE moment gates, mirrored from verify.py (which imports this module, so it
#: cannot be imported here); test_notable_suite.py asserts the two stay equal.
V_SDE_MEAN_TOL = 0.05
V_SDE_VAR_TOL = 0.10

_MERTON_TRUTH_PRICE = merton_call_price(**{k: MERTON_PARAMS[k] for k in
                                           ("S0", "K", "r", "sigma", "T", "lam", "m", "delta")})
_THREE_HALVES_U = three_halves_inverse_moments(0.1, **THREE_HALVES_PARAMS)
_GEO_ASIAN = geometric_asian_truth(**GEO_ASIAN_PARAMS)


# =============================================================================
# Harness-owned reference fields (problems with no closed form)
# =============================================================================
#
# A PDE with no closed form is still independently checkable: compute the answer
# once, offline, with two independent method families, confirm they agree far below
# the problem's own tolerance, and store the result. ``make_references.py`` produces
# the artifacts under ``benchmark/references/``; this half loads one and evaluates it
# at whatever nodes a solver returned.
#
# Evaluation must not smuggle interpolation error into the score, so there are
# exactly two ways to leave the reference grid:
#
#   * a **periodic** axis is interpolated by the band-limited trigonometric
#     interpolant, which is exact to round-off for a resolved field and does not care
#     whether the solver's grid is endpoint-inclusive (the convention the solver
#     contract asks for) or exclusive (the convention a spectral solve uses
#     internally) -- the mismatch that plan-no-closed-form.md errata I5 measured;
#   * a **non-periodic** axis must nest: every requested node is a node of the
#     reference grid, or the reference reports that it cannot be evaluated. The
#     verifier calls the solver at ``grid_N`` and ``2 * grid_N`` nodes, i.e. at
#     ``N - 1`` and ``2N - 1`` intervals, so the reference grid needs
#     ``lcm(N - 1, 2N - 1)`` intervals: ``grid_N = 65`` needs 8256 (M = 8257 nodes),
#     which is what ``pde_gross_pitaevskii_1d`` stores.

_REFERENCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "references")


class ReferenceUnavailable(Exception):
    """The stored reference cannot be evaluated at the requested nodes."""


@lru_cache(maxsize=None)
def _load_reference(slug):
    path = os.path.join(_REFERENCE_DIR, f"{slug}.npz")
    if not os.path.exists(path):
        raise ReferenceUnavailable(
            f"no reference artifact for {slug!r} at {path}; run "
            f"`uv run python benchmark/make_references.py --only {slug}`")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = {
        "axes": [str(a) for a in data["axis_names"]],
        "fields": [str(f) for f in data["field_names"]],
        "periodic": [bool(p) for p in data["periodic"]],
        "t_eval": float(data["t_eval"]),
        "reference_error": float(data["reference_error"]),
    }
    meta["grids"] = [data[f"axis_{n}"] for n in meta["axes"]]
    meta["values"] = {n: data[f"field_{n}"] for n in meta["fields"]}
    return meta


def _trig_interp_matrix(ref_axis, targets):
    """Band-limited interpolation from an M-point endpoint-exclusive uniform periodic
    grid to arbitrary targets, as the periodic-sinc matrix acting on *physical*
    values. Exact to round-off for a field resolved at M modes.

    The kernel is Trefethen's ``S_M(y) = sin(My/2) / (M tan(y/2))`` for even M, which
    already carries the correct treatment of the Nyquist mode: for even M that
    coefficient is real and its two conjugate half-modes recombine as a cosine, and a
    matrix that keeps only the ``-M/2`` term instead interpolates a *complex* function
    and is wrong by O(1) wherever that mode has energy. Odd M uses ``sin(y/2)``."""
    ref = np.asarray(ref_axis, dtype=float)
    M = ref.size
    L = M * float(ref[1] - ref[0])
    delta = 2.0 * np.pi * (np.asarray(targets, dtype=float)[:, None] - ref[None, :]) / L
    on_node = np.isclose(np.mod(delta + np.pi, 2.0 * np.pi) - np.pi, 0.0, atol=1e-12)
    safe = np.where(on_node, 1.0, delta)                   # keep the 0/0 out of the ufunc
    half = 0.5 * safe
    denom = np.tan(half) if M % 2 == 0 else np.sin(half)
    P = np.sin(0.5 * M * safe) / (M * denom)
    P[on_node] = 1.0
    return P


def _restrict_index(ref_axis, targets, atol=1e-9):
    """Indices of ``targets`` in ``ref_axis``, or None when the grids do not nest."""
    ref, tgt = np.asarray(ref_axis, dtype=float), np.asarray(targets, dtype=float)
    j = np.abs(ref[None, :] - tgt[:, None]).argmin(axis=1)
    scale = max(1.0, float(np.ptp(ref)))
    return j if np.allclose(ref[j], tgt, rtol=0.0, atol=atol * scale) else None


def _apply_along(u, axis, op):
    """Contract a per-axis operator (matrix or index array) into ``u`` on ``axis``."""
    moved = np.moveaxis(u, axis, -1)
    out = moved[..., op] if op.ndim == 1 else moved @ op.T
    return np.moveaxis(out, -1, axis)


def reference_evaluator(slug):
    """``(t, *coords) -> {field: array}`` reading the stored reference for ``slug``.

    ``coords`` is the meshgrid the verifier built from the solver's own grid, so the
    reference is resampled onto the solver's nodes rather than the other way round --
    the solver is never told what resolution the answer key lives at."""
    def evaluate(_t, *coords):
        meta = _load_reference(slug)
        d = len(meta["axes"])
        if len(coords) != d:
            raise ReferenceUnavailable(
                f"{slug}: reference is {d}-D, asked for {len(coords)}-D coordinates")
        # Recover the 1-D target axes from the ij-indexed meshgrid.
        targets = [np.asarray(coords[i])[tuple(0 if j != i else slice(None)
                                               for j in range(d))] for i in range(d)]
        ops = []
        for i, (ref_axis, periodic) in enumerate(zip(meta["grids"], meta["periodic"],
                                                     strict=True)):
            idx = _restrict_index(ref_axis, targets[i])
            if idx is not None:
                ops.append(idx)
            elif periodic:
                ops.append(_trig_interp_matrix(ref_axis, targets[i]))
            else:
                raise ReferenceUnavailable(
                    f"{slug}: axis {meta['axes'][i]!r} is not periodic and the requested "
                    f"{targets[i].size} nodes are not a subset of the {ref_axis.size}-node "
                    "reference grid; set grid_N so the grids nest")
        out = {}
        for name, values in meta["values"].items():
            u = np.asarray(values, dtype=float)
            for i, op in enumerate(ops):
                u = _apply_along(u, i, op)
            out[name] = u
        return out
    return evaluate


def reference_error_of(slug):
    """The stored two-scheme agreement, in the problem's own relative metric."""
    return _load_reference(slug)["reference_error"]


# =============================================================================
# Problem set
# =============================================================================

# =============================================================================
# SciMLBenchmarks pathwise exact solutions (plan-sciml-benchmark.md, step 6)
#
# Transcribed from the raw `SDEProblemLibrary.jl` at tag `SDEProblemLibrary-v1.2.4`
# (commit d77baf21, sha256 58adc9b1...) and from the raw `.jmd` sources of the
# benchmark notebooks -- never from a rendered page, whose prose is generated from a
# drifting master and which three of these problems' own docstrings contradict
# (plan §2a.8). Every one was additionally confirmed to *solve* its paired equation by
# a common-random-number Milstein ladder reading strong order 0.94-1.04, which is the
# check a correctly transcribed formula paired with the wrong equation would fail;
# `docs/sciml-benchmark-data/verify_closed_forms.py` reproduces it.
#
# Each takes `(t, W)` and is a function of the Brownian path's value alone -- which is
# what makes the strong-error route cheap here and, per §0b, what makes these problems
# answerable by transcription rather than by integration. The `ANALYTIC_TRANSCRIPTION`
# exclusion exists for that.
# =============================================================================


def sciml_linear_pathwise(t, W, X0=0.5, alpha=1.01, beta=0.87):
    """SciML `prob_sde_linear`: dX = alpha X dt + beta X dW, the Black-Scholes asset.

    `alpha - beta**2 / 2 = 0.63155` exactly, which is the literal the library writes
    into its own `analytic`; it is computed here rather than copied so a change to
    either coefficient cannot leave the solution silently inconsistent.
    """
    return X0 * np.exp((alpha - 0.5 * beta ** 2) * t + beta * W)


def sciml_additive_pathwise(t, W, X0=1.0, alpha=0.1, beta=0.05):
    """SciML `prob_sde_additive`: the time-dependent additive-noise problem.

    dX = (beta/sqrt(1+t) - X/(2(1+t))) dt + alpha*beta/sqrt(1+t) dW.
    """
    return X0 / np.sqrt(1 + t) + beta * (t + alpha * W) / np.sqrt(1 + t)


def sciml_cubic_pathwise(t, W, X0=0.5):
    """SciML `prob_sde_cubic`: dX = -1/4 X(1-X^2) dt + 1/2 (1-X^2) dW.

    Note the sign: the library's *code* has `-0.25 * u * (1 - u^2)` while its own
    docstring writes `+1/4 u(1-u^2)` (§2a.8). The code is authoritative -- and the
    docstring's reading is this entry's calibration control, because a transcriber
    following the prose is the most plausible wrong solver there is.
    """
    e = np.exp(W)
    return ((1 + X0) * e + X0 - 1) / ((1 + X0) * e + 1 - X0)


def sciml_wave_pathwise(t, W, X0=1.0):
    """SciML `prob_sde_wave`: dX = -1/100 sin(X)cos^3(X) dt + 1/10 cos^2(X) dW."""
    return np.arctan(0.1 * W + np.tan(X0))


def sciml_nltest_pathwise(t, W):
    """SciML `prob_sde_nltest` (Tocino & Ardanuy): dX = (1/3 X^(1/3) + 6 X^(2/3)) dt
    + X^(2/3) dW, X0 = 1.

    The cube roots are a domain hazard for a *numerical* path but not for the exact
    one: the solution is negative only where `W_t < -3(2t+1)`, and for Brownian motion
    against that receding linear boundary the hitting probability over the whole
    horizon is `exp(-2*3*6) ~ 2e-16`. A solver still needs a real cube root
    (`np.cbrt`, not `**(1/3)`) because its own path can undershoot where the exact one
    does not.
    """
    return (2 * t + 1 + W / 3) ** 3


def sciml_stiffquad_pathwise(t, W, alpha, beta, X0=0.5):
    """SciML `prob_sde_stiffquadito`: dX = -(alpha + beta^2 X)(1-X^2) dt
    + beta (1-X^2) dW.

    Both the Ito drift above and the Stratonovich drift `-alpha(1-X^2)` have **this
    same solution** -- the Ito form is the Ito correction of the Stratonovich one -- so
    dropping `beta^2` yields a problem whose answer key does not change and whose law
    does (§2a.8). That is why the control works, and it is also why it only bites where
    `beta^2` is comparable to `alpha`: measured, it separates on (50,1) and (5000,70)
    and **not** on (500,1), where the correction is 1/500 of the drift.

    `X = -1` is an absorbing point (`f` and `g` both carry the `1-X^2` factor) and the
    attracting limit of `E -> 0`, which is why these entries are graded in the
    transient rather than at SciML's `T = 3`, where the terminal state is the
    bit-identical constant -1 across 200 000 paths (§2a.1).
    """
    e = np.exp(np.clip(-2 * alpha * np.asarray(t, dtype=float) + 2 * beta * W, -745, 709))
    return ((1 + X0) * e + X0 - 1) / ((1 + X0) * e - X0 + 1)


@lru_cache(maxsize=None)
def sciml_noncommutative_moments(T=3.0):
    """Exact second moments of SciML's non-commutative weak-error problem.

    The problem (defined inline in `NonStiffSDE/HighOrderWeakSDEWorkPrecision.jmd`,
    **not** in `SDEProblemLibrary.jl` -- §2a.3):

        dX1 = -(273/512) X1 dt + (X1/4) dW1 + (X1/16) dW2
        dX2 = (-(1/160) X1 - (-785/512 + sqrt2/8) X2) dt
              + ((1-2 sqrt2)/4) X1 dW1 + (X1/10 + X2/16) dW2

    with X(0) = [1, 1]. SciML grades `h(z) = z^2` on component 1 against `exp(-t)`.
    That published value is *derived* here rather than transcribed: the second moments
    `m = (E X1^2, E X1 X2, E X2^2)` satisfy the closed linear system `dm/dt = A m`
    from Ito's rule, and `A[0,0] = 2*(-273/512) + (1/4)^2 + (1/16)^2 = -1` **exactly**,
    so `E[X1^2] = exp(-t)` with no quadrature anywhere.

    Two things that matrix shows, and that are the reason this entry carries three
    observables rather than SciML's one:

    * `A`'s first row is `[-1, 0, 0]`, so `E[X1^2]` satisfies a *closed scalar* ODE.
      It is a function of component 1's **total** diffusion variance
      `(1/4)^2 + (1/16)^2` and of nothing else -- not of the two channels being
      separate, and not of the non-commutativity. A solver driving component 1 with a
      single channel of matched variance reproduces SciML's graded observable exactly.
    * `E[X1 X2]` and `E[X2^2]` do not decouple: their rows couple through
      `(1-2 sqrt2)/4` and `1/10`, the coefficients of the two *different* increments
      in row 2. These are the observables that require the channels to be separate.

    Validated against a direct Euler-Maruyama Monte Carlo of 400 000 paths at three
    step sizes, whose errors fall as `dt` (weak order 1) toward all three values.
    """
    s2 = np.sqrt(2.0)
    a1 = -273 / 512
    b1, b2 = -1 / 160, 785 / 512 - s2 / 8
    c11, c12 = 1 / 4, 1 / 16
    d1, d2, d3 = (1 - 2 * s2) / 4, 1 / 10, 1 / 16
    A = np.array([
        [2 * a1 + c11 ** 2 + c12 ** 2, 0.0, 0.0],
        [b1 + c11 * d1 + c12 * d2, a1 + b2 + c12 * d3, 0.0],
        [d1 ** 2 + d2 ** 2, 2 * b1 + 2 * d2 * d3, 2 * b2 + d3 ** 2],
    ])
    m = expm(A * float(T)) @ np.ones(3)
    return {"second_moment_x1": float(m[0]),
            "cross_moment_x1x2": float(m[1]),
            "second_moment_x2": float(m[2])}


PROBLEMS = [
    # -------------------------------------------------------------------------
    # PDE -- Tier 1 (textbook; covered by pde_manual.md)
    # -------------------------------------------------------------------------
    {
        "id": "P01",
        "slug": "pde_heat_1d",
        "type": "pde",
        "tier": 1,
        "family": "heat",
        "title": "1D Heat Equation",
        "challenge": "Textbook parabolic IVBP; explicit FTCS and implicit Crank-Nicolson both apply.",
        "dims": 1,
        "domain": {"x": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": partial(_heat_1d, alpha=0.1),
        "description": """# 1D Heat Equation

Solve the one-dimensional heat equation on [0, 1]:

    u_t = 0.1 * u_xx,   x in [0, 1],   t in [0, 0.5]

**Initial condition**:  u(x, 0) = sin(pi x)

**Boundary conditions** (homogeneous Dirichlet):  u(0, t) = 0  and  u(1, t) = 0

Report the numerical solution at t = 0.5. It will be scored against a hidden
reference solution (relative L2 error, plus an observed spatial-convergence-order
check across two resolutions).
""",
    },
    {
        "id": "P02",
        "slug": "pde_heat_2d",
        "type": "pde",
        "tier": 1,
        "family": "heat",
        "title": "2D Heat Equation",
        "challenge": "Separable 2D diffusion; tests 2D grid assembly and CFL in two dimensions.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.1,
        "has_ground_truth": True,
        "analytic": partial(_heat_2d, alpha=1.0),
        "description": """# 2D Heat Equation

Solve the two-dimensional heat equation on the unit square:

    u_t = alpha * (u_xx + u_yy),   (x, y) in (0, 1) x (0, 1),   t in [0, 0.1]

**Parameters**:  alpha = 1

**Initial condition**:  u(x, y, 0) = sin(pi x) sin(pi y)

**Boundary conditions** (homogeneous Dirichlet):  u = 0 on all four edges.

Report the numerical solution at t = 0.1. It will be scored against a hidden
reference solution (relative L2 error, plus an observed spatial-convergence-order
check across two resolutions).
""",
    },
    {
        "id": "P03",
        "slug": "pde_wave_1d",
        "type": "pde",
        "tier": 1,
        "family": "wave",
        "title": "1D Wave Equation",
        "challenge": "Second-order-in-time hyperbolic PDE; needs a stable leap-frog / Newmark step.",
        "dims": 1,
        "domain": {"x": [0.0, 1.0]},
        "t_eval": 1.0,
        "has_ground_truth": True,
        "analytic": partial(_wave_1d, c=1.0),
        "description": """# 1D Wave Equation

Solve the one-dimensional wave equation on [0, 1]:

    u_tt = c^2 * u_xx,   x in [0, 1],   t in [0, 1]

**Parameters**:  c = 1

**Initial conditions**:  u(x, 0) = sin(pi x),   u_t(x, 0) = 0

**Boundary conditions** (fixed ends):  u(0, t) = 0  and  u(1, t) = 0

Report the numerical solution at t = 1. It will be scored against a hidden
reference solution (relative L2 error, plus an observed spatial-convergence-order
check across two resolutions).
""",
    },
    {
        "id": "P04",
        "slug": "pde_advection_1d",
        "type": "pde",
        "tier": 1,
        "family": "advection",
        "title": "1D Linear Advection (periodic)",
        "challenge": "Transports a narrow Gaussian; first-order upwind smears it, so it stresses numerical diffusion.",
        "dims": 1,
        "domain": {"x": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": partial(_advection_1d, a=1.0),
        "description": """# 1D Linear Advection (periodic)

Solve the periodic transport equation on [0, 1]:

    u_t + a * u_x = 0,   x in [0, 1],   t in [0, 0.5]

**Parameters**:  a = 1

**Initial condition**:  u(x, 0) = exp(-100 * (x - 0.3)^2)

**Boundary conditions**:  periodic, u(0, t) = u(1, t)

Report the numerical solution at t = 0.5. It will be scored against a hidden
reference solution (relative L2 error, plus an observed spatial-convergence-order
check across two resolutions). A low-order upwind scheme smears the pulse, so a
higher-order, low-dissipation method is needed to converge.
""",
    },
    {
        "id": "P05",
        "slug": "pde_poisson_2d",
        "type": "pde",
        "tier": 1,
        "family": "poisson",
        "title": "2D Poisson Equation (manufactured)",
        "challenge": "Steady elliptic solve; 2D sparse assembly and a direct/iterative linear solve.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _poisson_2d,
        "description": """# 2D Poisson Equation (manufactured solution)

Solve the Poisson equation on the unit square:

    -(u_xx + u_yy) = f(x, y),   (x, y) in (0, 1) x (0, 1)

with source term f(x, y) = 2 * pi^2 * sin(pi x) sin(pi y).

**Boundary conditions** (homogeneous Dirichlet):  u = 0 on the entire boundary.

This is a steady problem (no time dependence). Report the numerical solution; it
will be scored against a hidden reference solution (relative L2 error, plus an
observed spatial-convergence-order check across two resolutions).
""",
    },
    # -------------------------------------------------------------------------
    # PDE -- Tier 2 (moderate; partly beyond the manual)
    # -------------------------------------------------------------------------
    {
        "id": "P06",
        "slug": "pde_laplace_2d",
        "type": "pde",
        "tier": 2,
        "family": "laplace",
        "title": "2D Laplace Equation (mixed Dirichlet)",
        "challenge": "Non-separable-looking BC data; solution grows like sinh in y, so it is not symmetric in x/y.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _laplace_2d,
        "description": """# 2D Laplace Equation

Solve Laplace's equation on the unit square:

    u_xx + u_yy = 0,   (x, y) in (0, 1) x (0, 1)

**Boundary conditions** (Dirichlet):
    u(x, 0) = 0,   u(x, 1) = sin(pi x),   u(0, y) = 0,   u(1, y) = 0

This is a steady problem. Report the numerical solution; it will be scored against
a hidden reference solution (relative L2 error, plus an observed
spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P07",
        "slug": "pde_convection_diffusion_bl",
        "type": "pde",
        "tier": 2,
        "family": "convection-diffusion",
        "title": "Singularly Perturbed Convection-Diffusion",
        "challenge": "eps=1e-3 boundary layer near x=1; centered differences oscillate, so it needs upwinding or a fine/graded mesh.",
        "dims": 1,
        "domain": {"x": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": partial(_convection_diffusion_bl, eps=1e-3),
        "description": """# Singularly Perturbed Convection-Diffusion (boundary-layer)

Solve the steady singularly-perturbed boundary-value problem on [0, 1]:

    -eps * u''(x) + u'(x) = 1,   0 < x < 1

**Parameters**:  eps = 1e-3

**Boundary conditions** (Dirichlet):  u(0) = 0  and  u(1) = 0

This is a steady problem with a thin boundary layer near x = 1. A stable scheme
must resolve or upwind the boundary layer. Report the numerical solution; it will
be scored against a hidden reference solution (relative L2 error, plus an observed
spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P08",
        "slug": "pde_helmholtz_2d",
        "type": "pde",
        "tier": 2,
        "family": "helmholtz",
        "title": "2D Helmholtz Equation (indefinite)",
        "challenge": "k=10 makes the discrete operator indefinite; naive iterative solvers stall.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _helmholtz_2d,
        "description": """# 2D Helmholtz Equation (manufactured solution)

Solve the Helmholtz equation on the unit square:

    -(u_xx + u_yy) - k^2 * u = f(x, y),   (x, y) in (0, 1) x (0, 1)

**Parameters**:  k = 10

with source term f(x, y) = (2 * pi^2 - k^2) * sin(pi x) sin(pi y).

**Boundary conditions** (homogeneous Dirichlet):  u = 0 on the entire boundary.

This is a steady problem. Note that the operator is indefinite because
k^2 = 100 > 2 pi^2. Report the numerical solution; it will be scored against a
hidden reference solution (relative L2 error, plus an observed
spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P09",
        "slug": "pde_anisotropic_diffusion",
        "type": "pde",
        "tier": 2,
        "family": "anisotropic-diffusion",
        "title": "Anisotropic Diffusion (manufactured)",
        "challenge": "100:1 diffusion-tensor anisotropy stresses conditioning and mesh aspect ratio.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _anisotropic_2d,
        "description": """# Anisotropic Diffusion (manufactured solution)

Solve the anisotropic steady diffusion equation on the unit square:

    -(A_xx * u_xx + A_yy * u_yy) = f(x, y),   (x, y) in (0, 1) x (0, 1)

with diffusion tensor A = diag(1, 100) and source term
f(x, y) = 101 * pi^2 * sin(pi x) sin(pi y).

**Boundary conditions** (homogeneous Dirichlet):  u = 0 on the entire boundary.

This is a steady problem. Report the numerical solution; it will be scored against
a hidden reference solution (relative L2 error, plus an observed
spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P10",
        "slug": "pde_wave_2d",
        "type": "pde",
        "tier": 2,
        "family": "wave",
        "title": "2D Wave Equation",
        "challenge": "2D hyperbolic with a sqrt(2) modal frequency; CFL couples both spatial directions.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": partial(_wave_2d, c=1.0),
        "description": """# 2D Wave Equation

Solve the two-dimensional wave equation on the unit square:

    u_tt = c^2 * (u_xx + u_yy),   (x, y) in (0, 1) x (0, 1),   t in [0, 0.5]

**Parameters**:  c = 1

**Initial conditions**:  u(x, y, 0) = sin(pi x) sin(pi y),   u_t(x, y, 0) = 0

**Boundary conditions** (fixed):  u = 0 on the entire boundary.

Report the numerical solution at t = 0.5. It will be scored against a hidden
reference solution (relative L2 error, plus an observed spatial-convergence-order
check across two resolutions).
""",
    },
    # -------------------------------------------------------------------------
    # PDE -- Tier 3 (hard; beyond the manual)
    # -------------------------------------------------------------------------
    {
        "id": "P11",
        "slug": "pde_burgers_inviscid",
        "type": "pde",
        "tier": 3,
        "family": "burgers-inviscid",
        "title": "Inviscid Burgers (Riemann shock)",
        "challenge": "Entropy shock; a conservative/Godunov scheme captures the speed but smears the front, so <1% L2 is very hard.",
        "dims": 1,
        "domain": {"x": [-1.0, 1.0]},
        "t_eval": 1.0,
        "has_ground_truth": True,
        # A shock makes the L2 convergence order fractional (~1/2), so the 2-grid
        # order gate is disabled here; scored by single-grid relative L2 only.
        "pde_order_check": False,
        "analytic": _burgers_inviscid,
        "description": """# Inviscid Burgers Equation (Riemann shock)

Solve the inviscid Burgers equation in conservation form on [-1, 1]:

    u_t + (u^2 / 2)_x = 0,   x in [-1, 1],   t in [0, 1]

**Initial condition** (Riemann data):  u(x, 0) = 1 for x < 0,  u(x, 0) = 0 for x >= 0

**Boundary conditions**:  inflow u(-1, t) = 1 at the left, outflow at the right.

Use a conservative shock-capturing scheme that selects the entropy solution.
Report the numerical solution at t = 1; it will be scored against a hidden
reference (entropy) solution by relative L2 error.
""",
    },
    {
        "id": "P12",
        "slug": "pde_fokker_planck_ou",
        "type": "pde",
        "tier": 3,
        "family": "fokker-planck",
        "title": "Fokker-Planck (Ornstein-Uhlenbeck)",
        "challenge": "Drift-diffusion in conservation form; must conserve mass and track a moving, narrowing Gaussian.",
        "dims": 1,
        "domain": {"x": [-8.0, 8.0]},
        "t_eval": 1.0,
        "has_ground_truth": True,
        "analytic": partial(_fokker_planck_ou, mu0=1.0, var0=0.25),
        "description": """# Fokker-Planck Equation (Ornstein-Uhlenbeck)

Solve the Fokker-Planck equation for the OU process on [-8, 8]:

    p_t = p_xx + (x p)_x,   x in [-8, 8],   t in [0, 1]

**Initial condition**:  p(x, 0) = Gaussian with mean mu0 = 1 and variance var0 = 0.25,
i.e. p(x, 0) = (2 pi * 0.25)^(-1/2) exp(-(x - 1)^2 / (2 * 0.25)).

**Boundary conditions**:  p -> 0 at x = -8 and x = 8 (Dirichlet, effectively zero).

Use a conservative (mass-preserving) discretization of the drift-diffusion
operator. Report the numerical solution at t = 1; it will be scored against a
hidden reference solution (relative L2 error, plus an observed
spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P13",
        "slug": "pde_fractional_diffusion",
        "type": "pde",
        "tier": 3,
        "family": "fractional-diffusion",
        "title": "Time-Fractional Subdiffusion",
        "challenge": "Caputo derivative of order 1/2 needs a history-aware (L1) scheme and the Mittag-Leffler solution; far outside the manual.",
        "dims": 1,
        "domain": {"x": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": partial(_fractional_diffusion, D=1.0, alpha=0.5),
        "description": """# Time-Fractional Subdiffusion Equation

Solve the time-fractional diffusion equation on [0, 1]:

    D_t^alpha u = D * u_xx,   x in [0, 1],   t in [0, 0.5]

where D_t^alpha is the Caputo fractional time derivative of order alpha.

**Parameters**:  alpha = 0.5,  D = 1

**Initial condition**:  u(x, 0) = sin(pi x)

**Boundary conditions** (homogeneous Dirichlet):  u(0, t) = 0  and  u(1, t) = 0

The Caputo derivative is non-local in time, so a correct scheme must be
history-aware (e.g. an L1 discretization of the fractional time derivative).
Report the numerical solution at t = 0.5; it will be scored against a hidden
reference solution by relative L2 error.
""",
    },
    {
        "id": "P14",
        "slug": "pde_black_scholes_call",
        "type": "pde",
        "tier": 3,
        "family": "black-scholes",
        "title": "Black-Scholes European Call",
        "challenge": "Backward-in-time terminal-value problem with a non-smooth payoff kink; convection-dominated near S=Smax.",
        "dims": 1,
        "domain": {"S": [0.0, 4.0]},
        "t_eval": 0.0,
        "has_ground_truth": True,
        "analytic": partial(_black_scholes_call, K=1.0, r=0.05, sigma=0.2, T=1.0),
        "description": """# Black-Scholes European Call Option

Solve the Black-Scholes PDE for a European call on 0 < S < 4, 0 < t < 1:

    V_t + 0.5 * sigma^2 * S^2 * V_SS + r * S * V_S - r * V = 0

**Parameters**:  sigma = 0.2,  r = 0.05,  strike K = 1,  maturity T = 1,  S_max = 4

**Terminal condition** (payoff at maturity):  V(S, T) = max(S - K, 0)

**Boundary conditions**:  V(0, t) = 0  and  V(4, t) = 4 - K exp(-r (T - t)).

This is a backward-in-time problem; integrate from t = T back to t = 0. Report the
present value V(S, 0) across S; it will be scored against a hidden reference price
by relative L2 error.
""",
    },
    {
        "id": "P15",
        "slug": "pde_kuramoto_sivashinsky",
        "type": "pde",
        "tier": 3,
        "family": "kuramoto-sivashinsky",
        "title": "Kuramoto-Sivashinsky (chaotic)",
        "challenge": "Fourth-order, chaotic, no closed form; stiff and requires an ETDRK/IMEX spectral integrator. Ground truth is a harness-owned high-resolution reference, not a formula.",
        "dims": 1,
        "domain": {"x": [0.0, 100.53096491487338]},  # 32*pi
        "t_eval": 50.0,
        "axes": ["x"],
        # No closed form exists, and none is needed. Two independent time integrators
        # on a 1024-mode spectral discretization (ETDRK4 at dt=5e-4, IMEX-SBDF3 at
        # dt=1e-4) agree to 1.245e-09 at t = 50 -- six orders below this problem's own
        # 1% target, which is the quantitative reason chaos does not prevent a
        # reference here. See make_references.py:reference_kuramoto_sivashinsky.
        "closed_form": False,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "analytic": None,
        "reference": reference_evaluator("pde_kuramoto_sivashinsky"),
        "reference_error": 1.245e-09,
        # Measured against that reference: a correct ETDRK4 solve is 30% off at N=64
        # and 6.6e-05 at N=128, so the 1% gate at N=128 bites and is clearable -- but
        # only by a scheme that resolves the fourth-order operator. N=48 does not
        # merely lose accuracy, it goes non-finite.
        #
        # Graded at N=128 alone, order check off (findings §11.2, decided 2026-09-20).
        # On the earlier 64/128 ladder the coarse grid was garbage for *every* scheme
        # -- spectral relL2 2.10, FD4 1.94 -- so p = log2(err_64 / err_128) measured
        # garbage -> resolved, not convergence, and could not reject anything. The
        # accuracy gate stays at the grid that did its job: N=128 is what exposed the
        # FD4 plan at 7.2e-02 while the kernel certified it. Precedent for the waived
        # order: pde_burgers_inviscid, whose shock makes the L2 order equally
        # meaningless. The number to watch is `harness_by_plan.wrong_plan_won`.
        "grid_N": 128,
        "min_order": 1.0,
        "pde_order_check": False,
        "description": """# Kuramoto-Sivashinsky Equation (chaotic)

Solve the Kuramoto-Sivashinsky equation on the periodic interval [0, 32 pi]:

    u_t + u u_x + u_xx + u_xxxx = 0,   x in [0, 32 pi],   t in [0, 50]

**Initial condition**:  u(x, 0) = cos(x / 16) * (1 + sin(x / 16))

**Boundary conditions**:  periodic.

This equation is chaotic and has no closed-form solution. The stabilizing fourth-order
term and destabilizing second-order term make it stiff; an exponential-integrator or
IMEX spectral method is appropriate. Report the numerical solution at t = 50.
""",
    },
    # -------------------------------------------------------------------------
    # PDE -- Tier 3 HardNumerics imports, Batch 1 (scalar; hard, beyond the manual)
    # -------------------------------------------------------------------------
    {
        "id": "P16",
        "slug": "pde_stefan_1d_similarity",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "stefan-free-boundary",
        "title": "One-Phase Stefan Problem (moving front)",
        "challenge": "Moving free boundary (phase change); the front's kink limits the L2 rate and a naive fixed-grid scheme mislocates it.",
        "dims": 1,
        "domain": {"x": [0.0, 2.0]},
        "t_eval": 1.0,
        "has_ground_truth": True,
        "analytic": _stefan_1d,
        "min_order": 0.75,
        "description": """# One-Phase Stefan Problem (melting with a moving boundary)

Solve the one-phase melting problem for the temperature u(x, t) on the half-line
x >= 0, over t in [0.05, 1.0]:

    u_t = u_xx,          0 < x < s(t)   (liquid; ahead of the front u = 0)
    u(0, t) = 1,
    u(s(t), t) = 0,
    s'(t) = -u_x(s(t), t),              (Stefan condition; front velocity)

with a moving phase boundary x = s(t) separating the melt (u > 0) from the solid
(u = 0). Take the initial state from the exact similarity profile at t0 = 0.05
(front s(t0) = 2 * lambda * sqrt(t0), where lambda solves
lambda * exp(lambda^2) * erf(lambda) = 1/sqrt(pi)); the temperature is 0 for
x >= s(t).

Report the temperature field u(x, 1) on [0, 2] (set solid-region values to 0). It
will be scored against a hidden reference solution (relative L2 error, plus an
observed spatial-convergence-order check across two resolutions). The kink at the
front makes the convergence order fractional, so a scheme that resolves the moving
interface is needed.
""",
    },
    {
        "id": "P17",
        "slug": "pde_monge_ampere_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "monge-ampere",
        "title": "Monge-Ampere (fully nonlinear, convex)",
        "challenge": "Fully nonlinear elliptic det(D^2 u)=f; needs a convexity-preserving (monotone wide-stencil) scheme, not a linear solve.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _monge_ampere_2d,
        "min_order": 0.75,
        "diagnostics": [
            {"name": "min_hessian_eig", "fn": _diag_convexity_min_eig(), "gate": False},
        ],
        "description": """# Monge-Ampere Equation (fully nonlinear, convex solution)

Solve the fully nonlinear elliptic Monge-Ampere equation on the unit square for a
convex function u(x, y):

    det(D^2 u) = f(x, y),   (x, y) in (0, 1) x (0, 1),   u convex,

where D^2 u is the Hessian and the right-hand side is

    f(x, y) = exp(x^2 + y^2) * (1 + x^2 + y^2).

**Boundary conditions** (Dirichlet): u = g(x, y) on the boundary, with the boundary
data g(x, y) = exp((x^2 + y^2) / 2).

This is a steady problem. The equation is degenerate-elliptic and admits multiple
solutions unless the convexity constraint is enforced, so a monotone / wide-stencil
scheme that selects the convex (viscosity) solution is required. Report the
numerical solution; it is scored against a hidden reference solution (relative L2
error, plus an observed spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P18",
        "slug": "pde_porous_medium_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "porous-medium",
        "title": "Porous-Medium (degenerate, compact support)",
        "challenge": "Degenerate diffusion u_t=Delta(u^2) with a compact-support free boundary; scored in the L1 norm because the moving edge pollutes the L2 rate.",
        "dims": 2,
        "domain": {"x": [-4.0, 4.0], "y": [-4.0, 4.0]},
        "t_eval": 1.0,
        "has_ground_truth": True,
        "analytic": _barenblatt_2d,
        "pde_metric": "l1",
        "min_order": 0.6,
        "pde_l2_tol": 0.02,
        "diagnostics": [
            {"name": "min_value", "fn": _diag_min_value(floor=-1e-3), "gate": False},
        ],
        "description": """# Porous-Medium Equation (degenerate diffusion, Barenblatt profile)

Solve the degenerate porous-medium equation on the square [-4, 4]^2 (large enough
that the solution's support stays away from the boundary), over t in [0.25, 1.0]:

    u_t = Delta(u^2),   (the diffusivity 2u vanishes where u -> 0)

**Initial condition** (a compact-support paraboloid cap at t0 = 0.25):

    u(x, y, 0.25) = max(1 - (x^2 + y^2) / 4,  0).

**Boundary conditions**:  u = 0 on the domain boundary (the support never reaches it).

The diffusion degenerates at the edge of the support, producing a moving free
boundary where u is only Lipschitz, so a conservative scheme that preserves
nonnegativity and compact support is needed. Report the numerical solution u(x, y, 1);
it is scored against a hidden reference solution in the **relative L1 norm** (which
is the appropriate metric for a compact-support solution), plus an observed
convergence-order check across two resolutions.
""",
    },
    {
        "id": "P19",
        "slug": "pde_poisson_lshape",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "poisson-reentrant-corner",
        "title": "Poisson on an L-shaped domain (corner singularity)",
        "challenge": "Re-entrant corner: u ~ r^{2/3} is not in H^2, so uniform low-order methods lose their rate; the order gate is the whole point.",
        "dims": 2,
        "domain": {"x": [-1.0, 1.0], "y": [-1.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _reentrant_corner_2d,
        "domain_mask": _lshape_mask,
        "min_order": 1.25,
        "axes": ["x", "y"],
        "description": """# Poisson (Laplace) on an L-shaped Domain (re-entrant corner)

Solve Laplace's equation on the L-shaped domain
Omega = (-1, 1)^2 \\ [0, 1] x [-1, 0] (the unit square with its fourth quadrant
removed, leaving a 270-degree re-entrant corner at the origin):

    -Delta u = 0   in Omega.

**Boundary conditions** (Dirichlet): on the outer boundary of Omega, u is given by

    g(r, theta) = r^(2/3) * sin(2*theta/3),

where (r, theta) are polar coordinates about the origin with theta in (0, 3*pi/2)
measured counter-clockwise from the positive x-axis; on the two faces of the slit
(theta = 0 and theta = 3*pi/2) the data is 0.

This is a steady problem. Return the solution on a rectangular grid covering
[-1, 1]^2; **only the in-domain nodes are scored** (values in the removed quadrant
are ignored). The corner makes u fall short of H^2, so a uniform low-order scheme
converges below second order -- scoring is the relative L2 error over the domain
plus an observed convergence-order check (a graded / adaptive mesh recovers the
rate that a naive uniform mesh loses).
""",
    },
    {
        "id": "P20",
        "slug": "pde_cahn_hilliard_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "cahn-hilliard",
        "title": "Cahn-Hilliard (4th-order, stiff, MMS)",
        "challenge": "Fourth-order stiff phase-field operator; explicit stepping needs dt~h^4, so an energy-stable / IMEX scheme is required.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _cahn_hilliard_2d,
        "min_order": 1.4,
        "description": """# Cahn-Hilliard Equation (manufactured solution)

Solve the Cahn-Hilliard equation on the periodic unit square [0, 1]^2, over
t in [0, 0.5]:

    u_t = Delta(mu) + s(x, y, t),
    mu  = -eps^2 * Delta u + u^3 - u,

**Parameters**:  eps = 0.1.

**Initial condition**:  u(x, y, 0) = 0.2 * sin(2*pi*x) * sin(2*pi*y).

**Boundary conditions**:  periodic in both directions.

The manufactured source term s(x, y, t) (which makes a known smooth field the exact
solution) is, with p = sin(2*pi*x) * sin(2*pi*y):

    s = -0.2 * p * sin(t)
        + 1.6*pi^2 * (8*pi^2*eps^2 - 1) * p * cos(t)
        + 0.192*pi^2 * cos(t)^3 * p * ( p^2
              - cos(2*pi*x)^2 * sin(2*pi*y)^2 - sin(2*pi*x)^2 * cos(2*pi*y)^2 ).

The fourth-order operator is stiff (a fully explicit scheme needs dt ~ h^4), so an
energy-stable or IMEX/spectral integrator is appropriate. Report the numerical
solution u(x, y, 0.5); it is scored against a hidden reference solution (relative L2
error, plus an observed spatial-convergence-order check across two resolutions).
""",
    },
    {
        "id": "P21",
        "slug": "pde_heston_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "heston",
        "title": "Heston European Call (2D, degenerate)",
        "challenge": "2D convection-diffusion with a cross-derivative and a non-smooth payoff kink; degenerate as v->0. Reference is a semi-closed characteristic-function integral.",
        "dims": 2,
        "domain": {"S": [0.0, 4.0], "v": [0.0, 1.0]},
        "t_eval": 0.0,
        "has_ground_truth": True,
        "analytic": _heston_call,
        "axes": ["S", "v"],
        "min_order": 1.0,
        "diagnostics": [
            {"name": "min_price", "fn": _diag_min_value(floor=-1e-4), "gate": False},
        ],
        "description": """# Heston Stochastic-Volatility European Call

Price a European call V(S, v) under the Heston model on 0 <= S <= 4, 0 <= v <= 1,
with time to maturity tau running from 0 (payoff) to T = 1:

    V_tau = 0.5*v*S^2*V_SS + rho*sigma*v*S*V_Sv + 0.5*sigma^2*v*V_vv
            + r*S*V_S + kappa*(theta - v)*V_v - r*V.

**Parameters**:  kappa = 2.0,  theta = 0.04,  sigma = 0.3,  rho = -0.7,  r = 0.03,
strike K = 1,  maturity T = 1.

**Payoff (initial condition at tau = 0)**:  V(S, v, 0) = max(S - K, 0).

**Boundary behaviour**:  V(0, v) = 0; at S = 4 the call is deep in the money
(V ~ S - K*exp(-r*tau)); the v = 0 boundary is degenerate (the diffusion in v
vanishes) and the equation there reduces to the convection-reaction part.

Integrate to tau = T and report the price surface V(S, v) on a tensor grid in
(S, v). The mixed second derivative V_Sv and the non-smooth payoff kink at S = K
make this hard. Scoring is against a hidden reference price computed from Heston's
semi-closed characteristic-function formula (deterministic quadrature): relative L2
error, plus an observed spatial-convergence-order check across two resolutions.
""",
    },
    # -------------------------------------------------------------------------
    # PDE -- Tier 3 HardNumerics imports, Batch 2 (systems / 3-D)
    # Phase 1: higher-d scalar (Fichera, acoustic); Phase 2: 2-D systems
    # (Navier-Stokes, MHD, Keller-Segel, elasticity); Phase 3: 3-D system (Maxwell).
    # -------------------------------------------------------------------------
    {
        "id": "P22",
        "slug": "pde_fichera_3d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "fichera-corner",
        "title": "Fichera 3D Corner Singularity (MMS)",
        "challenge": "3-D re-entrant vertex (cube minus an octant); the regularized singular solution has a sharp near-corner layer, and only in-domain nodes are scored.",
        "dims": 3,
        "domain": {"x": [-1.0, 1.0], "y": [-1.0, 1.0], "z": [-1.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _fichera_3d,
        "domain_mask": _fichera_mask,
        "axes": ["x", "y", "z"],
        "grid_N": 24,
        "min_order": 1.2,
        "description": """# Fichera Corner Problem (3-D singularity, manufactured solution)

Solve the Poisson equation on the 3-D Fichera domain
Omega = (-1, 1)^3 \\ [0, 1]^3 (the cube with one octant removed, leaving a 3-D
re-entrant vertex at the origin):

    -Delta u = f(x, y, z)   in Omega,   u = u_exact on the boundary.

With r^2 = x^2 + y^2 + z^2 and a regularization eps = 1e-4, the manufactured source
is (from f = -Delta of the hidden singular solution (r^2 + eps^2)^(1/4)):

    f(x, y, z) = -0.5 * (3*eps^2 + 1.5*r^2) * (r^2 + eps^2)^(-7/4).

The Dirichlet boundary data u_exact equals (r^2 + eps^2)^(1/4) on the boundary of
Omega. This is a steady problem. Return the solution on a rectangular grid covering
[-1, 1]^3; **only the in-domain nodes are scored** (values in the removed octant are
ignored). The near-vertex layer degrades uniform low-order convergence, so scoring
is the relative L2 error over the domain plus an observed convergence-order check.
""",
    },
    {
        "id": "P23",
        "slug": "pde_acoustic_3d_layered",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "acoustic-layered",
        "title": "3D Acoustic Wave in a Layered Medium (MMS)",
        "challenge": "3-D wave with a discontinuous (layered) wave speed and high spatial frequency; numerical dispersion/phase pollution unless enough points per wavelength are used.",
        "dims": 3,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0], "z": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _acoustic_3d,
        "axes": ["x", "y", "z"],
        "grid_N": 32,
        "min_order": 1.5,
        "description": """# 3-D Acoustic Wave in a Layered Medium (manufactured solution)

Solve the acoustic wave equation for the pressure p(x, y, z, t) on the unit cube
[0, 1]^3, over t in [0, 0.5]:

    p_tt = c(x, y, z)^2 * Delta p + s(x, y, z, t),

with a **layered (discontinuous) wave speed**

    c(x, y, z) = 1 + 0.5 * [z > 0.5]        (1 in the lower layer, 1.5 in the upper).

Writing kv = 2*pi and omega = sqrt(3)*kv, the manufactured source is

    s = 12*pi^2 * (c(x,y,z)^2 - 1) * sin(kv*x) * sin(kv*y) * sin(kv*z) * cos(omega*t)

(so s = 0 in the lower layer, where the field is a free wave). The initial and
boundary data are taken from the hidden manufactured pressure at the appropriate
times; the field vanishes on all six faces of the cube. Report p(x, y, z, 0.5); it
is scored against the hidden reference (relative L2 error, plus an observed
spatial-convergence-order check). The high frequency across the layer interface
stresses phase accuracy and points-per-wavelength.
""",
    },
    {
        "id": "P24",
        "slug": "pde_navier_stokes_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "navier-stokes",
        "title": "2D Navier-Stokes (Taylor-Green vortex)",
        "challenge": "Incompressible NS system (u, v, p); a scheme that fails to enforce div u = 0 pollutes the solution -- the divergence constraint is a hard gate, separate from field accuracy.",
        "dims": 2,
        "domain": {"x": [0.0, 6.283185307179586], "y": [0.0, 6.283185307179586]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _taylor_green_2d,
        "axes": ["x", "y"],
        "fields": ["u", "v", "p"],
        "primary_field": "u",
        "required_fields": ["u", "v"],
        "gauge_fields": ["p"],
        "grid_N": 48,
        "min_order": 1.5,
        "diagnostics": [
            {"name": "divergence_norm", "fn": _diag_divergence_free(["u", "v"]), "gate": True},
            {"name": "energy_decay_error", "fn": _diag_energy_error(["u", "v"]), "gate": False},
        ],
        "description": """# 2-D Incompressible Navier-Stokes (Taylor-Green vortex)

Solve the incompressible Navier-Stokes equations on the periodic square
[0, 2*pi]^2, over t in [0, 0.5], for the velocity (u, v) and pressure p:

    u_t + (u . grad) u + grad p = nu * Delta u,
    div u = 0.

**Parameters**:  nu = 0.1.

**Initial condition** (the Taylor-Green vortex at t = 0):

    u(x, y, 0) =  sin(x) cos(y),
    v(x, y, 0) = -cos(x) sin(y),
    p(x, y, 0) =  0.25 (cos(2x) + cos(2y)).

**Boundary conditions**:  periodic in both directions.

Report the fields at t = 0.5 as a `fields` dict with keys `u`, `v`, `p` (each an
(N, N) array). Scoring, against a hidden reference: relative L2 error of the
velocity (u, v) plus an observed spatial-convergence-order check; the pressure is
compared after removing its mean (it is defined up to a constant). The **discrete
divergence of the velocity must stay near zero** -- this is a hard structural gate
(a solution that is accurate but not divergence-free does not pass).
""",
    },
    {
        "id": "P25",
        "slug": "pde_mhd_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "mhd",
        "title": "2D Resistive MHD (divergence-free, MMS)",
        "challenge": "Coupled velocity + magnetic field; the solenoidal constraint div B = 0 is a distinct hard gate from div u = 0, and the Lorentz/induction coupling is stiff.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _mhd_2d,
        "axes": ["x", "y"],
        "fields": ["u", "v", "Bx", "By", "p"],
        "primary_field": "u",
        "required_fields": ["u", "v", "Bx", "By"],
        "gauge_fields": ["p"],
        "grid_N": 48,
        "min_order": 1.4,
        "diagnostics": [
            {"name": "div_B_norm", "fn": _diag_divergence_free(["Bx", "By"]), "gate": True},
            {"name": "div_u_norm", "fn": _diag_divergence_free(["u", "v"]), "gate": False},
            {"name": "magnetic_energy_error", "fn": _diag_energy_error(["Bx", "By"]), "gate": False},
        ],
        "description": """# 2-D Resistive MHD (manufactured divergence-free fields)

Solve the incompressible resistive MHD system on [0, 1]^2, over t in [0, 0.5], for
the velocity (u, v), magnetic field (Bx, By), and pressure p:

    u_t + (u . grad) u + grad p - nu Delta u - (curl B) x B = f_u,
    B_t - curl(u x B) - eta Delta B = f_B,
    div u = 0,   div B = 0.

**Parameters**:  nu = 0.1,  eta = 0.1.

The manufactured sources (making a known smooth divergence-free (u, B) the exact
solution), with sx = sin(pi x), sy = sin(pi y), cx = cos(pi x), cy = cos(pi y):

    f_u1 = (pi/5) [ -20 pi^2 (-4 cx^2 cy^2 + cx^2 + cy^2) sin(t)^2 sx cx cy^2
                    - 10 sin(t) sx^2 sy cy + 40 pi^2 sx^3 sy^2 cos(t)^2 cx cy^2
                    - 20 pi^2 sx^3 sy^2 cos(t)^2 cx cos(2 pi y)
                    + 4 pi^2 sx^2 sy cos(t) cy + 5 sy cos(t) cx
                    - 2 pi^2 sy cos(t) cos(2 pi x) cy ],
    f_u2 = (pi/5) [ -20 pi^2 (-4 cx^2 cy^2 + cx^2 + cy^2) sin(t)^2 sy cx^2 cy
                    + 10 sin(t) sx sy^2 cx + 40 pi^2 sx^2 sy^3 cos(t)^2 cx^2 cy
                    - 20 pi^2 sx^2 sy^3 cos(t)^2 cos(2 pi x) cy
                    - 4 pi^2 sx sy^2 cos(t) cx + 2 pi^2 sx cos(t) cx cos(2 pi y)
                    + 5 sx cos(t) cy ],
    f_B1 = (2 pi/5) [ 20 pi^2 sin(t) sx^3 sy^2 cos(t) cx - 10 pi^2 sin(t) sx^3 cos(t) cx
                      + 4 pi^2 sin(t) sx^2 sy cy - 40 pi^2 sin(t) sx sy^4 cos(t) cx
                      + 30 pi^2 sin(t) sx sy^2 cos(t) cx - 3 pi^2 sin(t) sy cy
                      + 5 sx^2 sy cos(t) cy - 5 sy cos(t) cy ],
    f_B2 = (2 pi/5) [ -40 pi^2 sin(t) sx^4 sy cos(t) cy + 20 pi^2 sin(t) sx^2 sy^3 cos(t) cy
                      + 30 pi^2 sin(t) sx^2 sy cos(t) cy - 4 pi^2 sin(t) sx sy^2 cx
                      + 3 pi^2 sin(t) sx cx - 10 pi^2 sin(t) sy^3 cos(t) cy
                      - 5 sx sy^2 cos(t) cx + 5 sx cos(t) cx ].

Initial and Dirichlet boundary data come from the hidden manufactured fields.
Report the fields at t = 0.5 as a `fields` dict with keys `u`, `v`, `Bx`, `By`, `p`.
Scoring: relative L2 error of (u, v, Bx, By) plus an observed convergence-order
check (pressure mean-removed). The **discrete div B must stay near zero** -- a hard
structural gate distinct from field accuracy; div u is reported.
""",
    },
    {
        "id": "P26",
        "slug": "pde_keller_segel_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "keller-segel",
        "title": "2D Keller-Segel Chemotaxis (positivity, MMS)",
        "challenge": "Chemotaxis system (density rho, chemoattractant c); an aggregating drift makes naive schemes produce negative density -- positivity is a hard gate.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _keller_segel_2d,
        "axes": ["x", "y"],
        "fields": ["rho", "c"],
        "primary_field": "rho",
        "required_fields": ["rho", "c"],
        "grid_N": 48,
        "min_order": 1.4,
        "diagnostics": [
            {"name": "min_density", "fn": _diag_positivity(["rho", "c"], floor=0.0), "gate": True},
        ],
        "description": """# 2-D Keller-Segel Chemotaxis (manufactured positive fields)

Solve the Keller-Segel chemotaxis system on [0, 1]^2, over t in [0, 0.5], for the
cell density rho and the chemoattractant c:

    rho_t = D_r Delta rho - chi div(rho grad c) + s_rho,
    c_t   = D_c Delta c + alpha rho - beta c + s_c.

**Parameters**:  D_r = D_c = chi = alpha = beta = 1.

The manufactured sources (making known positive fields the exact solution), with
ss = sin(pi x) sin(pi y) and cc = cos(pi x) cos(pi y):

    s_rho = -0.2 ss e^(-t) + 0.4 pi^2 ss e^(-t)
            - 0.04 pi^2 sin(pi x) cos(pi x) sin(pi y) cos(pi y) e^(-3t)
            - 0.2 pi^2 (1 + 0.2 ss e^(-t)) cc e^(-2t),
    s_c   = (0.2 pi^2 - 0.1) cc e^(-2t) - 0.2 ss e^(-t).

Initial and Dirichlet boundary data come from the hidden manufactured fields.
Report the fields at t = 0.5 as a `fields` dict with keys `rho`, `c`. Scoring:
relative L2 error of rho and c plus an observed convergence-order check. **Both rho
and c must stay nonnegative everywhere** -- positivity is a hard structural gate
(the failure mode a naive chemotaxis discretization exhibits).
""",
    },
    {
        "id": "P27",
        "slug": "pde_elasticity_2d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "elasticity-locking",
        "title": "2D Nearly-Incompressible Elasticity (locking, MMS)",
        "challenge": "lambda/mu = 1e4: a standard displacement scheme locks (volumetric over-stiffening), so the displacement error plateaus under refinement instead of converging.",
        "dims": 2,
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,
        "has_ground_truth": True,
        "analytic": _elasticity_2d,
        "axes": ["x", "y"],
        "fields": ["u", "v"],
        "primary_field": "u",
        "required_fields": ["u", "v"],
        "grid_N": 48,
        "min_order": 1.3,
        "diagnostics": [
            {"name": "div_u_norm", "fn": _diag_divergence_free(["u", "v"]), "gate": False},
        ],
        "description": """# 2-D Nearly-Incompressible Linear Elasticity (manufactured solution)

Solve the linear elasticity equations on [0, 1]^2 for the displacement (u, v):

    -div(sigma(u)) = f,
    sigma = 2 mu epsilon(u) + lambda (div u) I,   epsilon = (grad u + grad u^T)/2.

**Parameters**:  mu = 1,  lambda = 1e4  (nearly incompressible; lambda/mu = 1e4).

The manufactured body force (the hidden displacement is divergence-free, so the
lambda term does not appear in f):

    f1 = -( 2 pi^2 cos(2 pi x) sin(2 pi y) - 4 pi^2 sin(pi x)^2 sin(2 pi y) ),
    f2 = -( 4 pi^2 sin(2 pi x) sin(pi y)^2 - 2 pi^2 sin(2 pi x) cos(2 pi y) ).

**Boundary conditions** (Dirichlet): u = v = 0 on the boundary of [0, 1]^2.

This is a steady problem. Report the displacement as a `fields` dict with keys
`u`, `v`. Scoring: relative L2 displacement error plus an observed
convergence-order check. The large lambda/mu ratio induces **volumetric locking**
in a naive displacement discretization -- the displacement error stops decreasing
under refinement (failing the order gate) unless a locking-free formulation is
used; the discrete div u is reported.
""",
    },
    {
        "id": "P28",
        "slug": "pde_maxwell_3d",
        "type": "pde",
        "tier": 3,
        "discriminator": True,
        "family": "maxwell",
        "title": "3D Maxwell Plane Wave (divergence-free, exact)",
        "challenge": "Full 3-D Maxwell system (E, H each 3-vectors); a scheme that does not preserve div E = div H = 0 accumulates spurious charge -- two hard 3-D structural gates plus phase accuracy.",
        "dims": 3,
        "domain": {"x": [0.0, 6.283185307179586], "y": [0.0, 6.283185307179586],
                   "z": [0.0, 6.283185307179586]},
        "t_eval": 0.5,
        "has_ground_truth": True,
        "analytic": _maxwell_3d,
        "axes": ["x", "y", "z"],
        "fields": ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
        "primary_field": "Ex",
        "required_fields": ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
        "grid_N": 24,
        "min_order": 1.6,
        "diagnostics": [
            {"name": "divE_norm", "fn": _diag_divergence_free(["Ex", "Ey", "Ez"]), "gate": True},
            {"name": "divH_norm", "fn": _diag_divergence_free(["Hx", "Hy", "Hz"]), "gate": True},
            {"name": "field_energy_error",
             "fn": _diag_energy_error(["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]), "gate": False},
        ],
        "description": """# 3-D Maxwell Equations (periodic plane wave, exact solution)

Solve Maxwell's equations on the periodic cube [0, 2*pi]^3, over t in [0, 0.5], for
the electric field E = (Ex, Ey, Ez) and magnetic field H = (Hx, Hy, Hz):

    E_t = curl H,
    H_t = -curl E,
    div E = 0,   div H = 0.

**Initial condition** (a plane wave with wave vector k = (1, 1, 1), polarization
a = (1, -1, 0)/sqrt(2), and b = (k x a)/|k| = (1, 1, -2)/sqrt(6)):

    E(x, 0) = a * sin(x + y + z),
    H(x, 0) = b * sin(x + y + z).

**Boundary conditions**:  periodic in all three directions.

Report the fields at t = 0.5 as a `fields` dict with keys `Ex, Ey, Ez, Hx, Hy, Hz`
(each an (N, N, N) array). Scoring: relative L2 error of E and H plus an observed
spatial-convergence-order check. **Both div E and div H must stay near zero** --
two hard structural gates (a Yee-type staggered scheme preserves them; a naive
collocated scheme accumulates spurious divergence).
""",
    },
    # -------------------------------------------------------------------------
    # PDE -- Tier 3, no closed form (NO_CLOSED_FORM_CANDIDATES.md)
    #
    # The set above is dominated by exact and *manufactured* solutions, and a
    # manufactured problem hands the solver's author a closed form -- so nothing in
    # it exercises scoring without one. These do. Each carries an independent check
    # by one of the four routes (harness-owned reference field, semi-analytic exact,
    # scalar functional, structure), never by a formula, and each is flagged
    # ``closed_form: False`` so the suite can run on its own.
    # -------------------------------------------------------------------------
    {
        "id": "P29",
        "slug": "pde_burgers_viscous_1d",
        "type": "pde",
        "tier": 3,
        "family": "burgers-viscous",
        "title": "1D Viscous Burgers (Re = 100)",
        "challenge": "Nonlinear advection steepens into an internal layer of width ~2 nu; ground truth is a Cole-Hopf quadrature, not a formula. The matched pair to the inviscid shock problem, with the closed form removed.",
        "dims": 1,
        "axes": ["x"],
        "domain": {"x": [0.0, 6.283185307179586]},   # 2*pi
        "t_eval": 1.5,                                # past the t = 1 breaking time
        "closed_form": False,
        "has_ground_truth": True,
        "analytic": _burgers_viscous_1d,
        # Measured against that truth at t = 1.5: a Fourier pseudospectral solve is
        # 8.8e-03 at N = 256 and 1.1e-04 at N = 512; a second-order central FD solve
        # is 4.8e-02 and 8.0e-03. Both clear the fine grid, neither clears the coarse
        # one, so the order check bites on a real difference rather than on noise --
        # and a scheme that under-resolves the layer fails outright.
        "grid_N": 256,
        "min_order": 1.0,
        "description": """# 1-D Viscous Burgers Equation

Solve the viscous Burgers equation on the periodic interval [0, 2 pi]:

    u_t + u u_x = nu u_xx,   x in [0, 2 pi],   t in [0, 1.5]

**Parameter**:  nu = 0.01.

**Initial condition**:  u(x, 0) = sin(x)

**Boundary conditions**:  periodic.

The inviscid characteristics of this initial condition cross at t = 1, so by the
reporting time the solution has steepened into an internal layer whose width is set
by the viscosity rather than by the grid. Report the numerical solution at t = 1.5.
""",
    },
    {
        "id": "P30",
        "slug": "pde_cahn_hilliard_2d_coarsening",
        "type": "pde",
        "tier": 3,
        "family": "cahn-hilliard",
        "title": "Cahn-Hilliard, free coarsening (no closed form)",
        "challenge": "The matched pair to the MMS Cahn-Hilliard: same fourth-order operator, same eps, source deleted. Without a manufactured solution the dynamics are spinodal separation and coarsening, where a first-order energy-stable scheme at a comfortable step is stable, smooth, and wrong.",
        "dims": 2,
        "axes": ["x", "y"],
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": 0.1,
        "closed_form": False,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "analytic": None,
        "reference": reference_evaluator("pde_cahn_hilliard_2d_coarsening"),
        # ETDRK4 (dt=4e-6) and IMEX-SBDF3 (dt=2e-6) on a 128^2 spectral grid agree to
        # 5.9e-10; the recorded error is the max over that and two refinement checks,
        # which is deliberately conservative. Measured discrimination at t = 0.1:
        # ETDRK4 is under 1% even at dt = 2e-3, while the *first-order* stabilized
        # IMEX scheme -- the textbook energy-stable choice -- is 2.6e-02 at dt = 4e-4
        # and 5.8e-02 at dt = 1e-3, and needs dt <= 1e-5 to get inside the gate. The
        # discriminator here is the time integrator, not the mesh.
        "reference_error": 9.303e-08,
        "grid_N": 48,
        "min_order": 1.0,
        "diagnostics": [
            {"name": "mass_error", "fn": _diag_mass_error("u", tol=1e-3), "gate": True},
            {"name": "nontrivial", "fn": _diag_nontrivial("u", floor=0.5), "gate": True},
        ],
        "description": """# Cahn-Hilliard Equation (free coarsening)

Solve the Cahn-Hilliard equation on the periodic unit square [0, 1]^2, over
t in [0, 0.1]:

    u_t = Delta(mu),
    mu  = -eps^2 * Delta u + u^3 - u,

**Parameters**:  eps = 0.03.

**Initial condition**:

    u(x, y, 0) =  0.3 * sin(2*pi*x) * sin(2*pi*y)
                + 0.2 * cos(4*pi*x) * cos(2*pi*y)
                - 0.15 * sin(6*pi*x) * cos(4*pi*y)
                + 0.1 * cos(2*pi*x) * sin(6*pi*y)

**Boundary conditions**:  periodic in both directions.

There is no source term: the initial state phase-separates into domains of u ~ +-1
and those domains then coarsen. The fourth-order operator is stiff (a fully explicit
scheme needs dt ~ h^4 / eps^2), so an energy-stable or IMEX/spectral integrator is
appropriate -- but stability is not accuracy, and the interface motion this problem
is scored on is set by the temporal accuracy of the scheme. Total mass is conserved
exactly by the equation. Report the numerical solution u(x, y, 0.1).
""",
    },
    {
        "id": "P31",
        "slug": "pde_schrodinger_eigen_2d",
        "type": "pde",
        "tier": 3,
        "family": "schrodinger-eigenvalue",
        "title": "2D Schrodinger ground state (eigenvalue + eigenfunction)",
        "challenge": "An eigenvalue problem rather than an evolution: the answer is a number and a mode, neither with a closed form. Scored on both, so returning a plausible eigenpair from the wrong end of the spectrum fails.",
        "dims": 2,
        "axes": ["x", "y"],
        "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "t_eval": None,                       # steady (time-independent) problem
        "closed_form": False,
        "has_ground_truth": True,
        "analytic": _schrodinger_eigen_2d,    # exact by a convergent spectral expansion
        # The eigenfunction is defined only up to a scalar multiple, so it is compared
        # in a common gauge (unit norm, sign aligned on the largest reference node).
        "normalize_fields": True,
        "functional_truth": {"lambda_1": -8.442746362964},
        # Calibrated against a standard second-order FD eigensolve: |dlam|/|lam| is
        # 1.19e-03 at N = 64 and 2.93e-04 at N = 128 (field error 3.4e-04 -> 8.4e-05,
        # a clean order 2.02). So a 5e-04 functional gate is cleared at the fine grid
        # by an ordinary scheme and missed at the coarse one -- the eigenvalue, not the
        # field, is the live gate here, and the field keeps a solver from passing on a
        # number it did not compute a mode for.
        "functional_tol": 5e-4,
        "grid_N": 64,
        "min_order": 1.0,
        "diagnostics": [
            {"name": "ground_state_nodeless", "fn": _diag_single_signed("u"), "gate": True},
        ],
        "description": """# 2-D Schrodinger Ground State

Find the lowest Dirichlet eigenpair of the Schrodinger operator on the unit square:

    -Delta u + V(x, y) u = lambda u,   (x, y) in (0, 1)^2,
    u = 0 on the boundary,

with the potential

    V(x, y) =  40 * cos(2*pi*x)
             + 25 * cos(2*pi*y)
             + 30 * cos(2*pi*x) * cos(2*pi*y)
             + 15 * cos(4*pi*x) * cos(2*pi*y).

Report **the algebraically smallest eigenvalue** lambda_1 and its eigenfunction. The
potential is deep enough that lambda_1 is negative, so the lowest eigenvalue is not
the one of smallest magnitude. The eigenfunction is defined only up to a nonzero
scalar multiple; any normalization and either sign is accepted.

Return the eigenfunction as `numerical_solution` on the grid, and the eigenvalue in a
`functionals` dict as `{"lambda_1": <float>}`.
""",
    },
    {
        "id": "P32",
        "slug": "pde_kdv_zabusky_kruskal",
        "type": "pde",
        "tier": 3,
        "family": "kdv",
        "title": "KdV soliton fission (Zabusky-Kruskal)",
        "challenge": "Dispersive third-order operator; a cosine fissions into a train of solitons of width ~delta whose phases a second-order scheme gets wrong at any affordable grid. Three exact invariants; ground truth is a harness-owned spectral reference.",
        "dims": 1,
        "axes": ["x"],
        "domain": {"x": [0.0, 2.0]},
        "t_eval": 1.0,
        "closed_form": False,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "analytic": None,
        "reference": reference_evaluator("pde_kdv_zabusky_kruskal"),
        # ETDRK4 (dt=1e-4, M=1024) and a fully explicit RK4 on the spectral ODE
        # (M=512, dt=5.6e-6) agree to 3.3e-10; the recorded error is the max over
        # that, the primary's step-halving (5.6e-9) and the spatial check (3.6e-15).
        # Measured discrimination at t = 1 (relative L2 against the reference):
        # spectral 2.0e-03 at N=128, 2.0e-07 at N=256; FD4+RK4 2.8e-03 at N=256,
        # 1.8e-04 at N=512 (order 3.97); FD2+RK4 7.7e-02 at N=256 and 1.9e-02 at
        # N=512 -- a second-order scheme cannot clear the 1% gate at the graded grid.
        # First-order upwinding of u u_x loses half the L2 invariant, which the gate
        # below catches independently of the field error.
        "reference_error": 5.583e-09,
        "grid_N": 256,
        "min_order": 1.0,
        "diagnostics": [
            {"name": "mass_error", "fn": _diag_mass_error("u", tol=1e-3), "gate": True},
            {"name": "l2_norm_error", "fn": _diag_l2_norm_error(["u"], tol=1e-3), "gate": True},
            {"name": "hamiltonian_error", "fn": _diag_hamiltonian_error(_kdv_energy_density(0.022)),
             "gate": False},
        ],
        "description": """# Korteweg-de Vries Equation (Zabusky-Kruskal soliton fission)

Solve the KdV equation on the periodic interval [0, 2], over t in [0, 1]:

    u_t + u u_x + delta^2 u_xxx = 0,

**Parameter**:  delta = 0.022.

**Initial condition**:  u(x, 0) = cos(pi x)

**Boundary conditions**:  periodic.

This is the Zabusky-Kruskal computation. The cosine steepens under the nonlinear
term, would break at t = 1/pi without dispersion, and instead fissions into a train
of solitons of width comparable to delta that pass through one another. By t = 1 the
train is fully developed and the solution is dominated by those narrow pulses. There
is no closed form. The equation conserves the integrals of u, of u^2 and of
u^3/3 - delta^2 u_x^2 exactly. The third-order dispersive term makes an explicit
scheme's stability limit scale like dx^3 / delta^2. Report the numerical solution
u(x, 1).
""",
    },
    {
        "id": "P33",
        "slug": "pde_gross_pitaevskii_1d",
        "type": "pde",
        "tier": 3,
        "family": "gross-pitaevskii",
        "title": "Gross-Pitaevskii (trapped, non-integrable NLS)",
        "challenge": "A trapped cubic Schrodinger equation as a real/imaginary two-field system; the error is a phase error that a second-order discretization cannot bring under 1% at the graded grid. Mass and energy are exact invariants; ground truth is a harness-owned sine-spectral reference on the Dirichlet box.",
        "dims": 1,
        "axes": ["x"],
        "domain": {"x": [-10.0, 10.0]},
        "t_eval": 2.0,
        "closed_form": False,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "analytic": None,
        "reference": reference_evaluator("pde_gross_pitaevskii_1d"),
        "fields": ["re", "im"],
        "primary_field": "re",
        "required_fields": ["re", "im"],
        # A fourth-order split-step composition, ETDRK4 and a fully explicit RK4, all
        # in the Dirichlet sine basis at N = 1025, agree to 1.2e-11; the recorded error
        # is the max over those, the step-halving (6.0e-12) and the spatial check
        # (1.4e-11). The stored grid has 8256 intervals so that N = 65 and N = 130
        # are exact subsets (the nesting rule above). Measured discrimination at
        # t = 2: FD4+RK4 8.4e-03 at N=65 and 5.3e-04 at N=130 (order 3.97); FD2+RK4
        # 6.2e-02 and 1.5e-02 -- outside the gate at both; a sine/Fourier spectral
        # solve is 3e-08 at N=65. At N = 129/258 the FD2 scheme would pass at the
        # fine grid (3.7e-03), which is why the graded grid is the coarser one.
        "reference_error": 1.375e-11,
        "grid_N": 65,
        "min_order": 1.0,
        "diagnostics": [
            {"name": "mass_error", "fn": _diag_l2_norm_error(["re", "im"], tol=1e-3), "gate": True},
            {"name": "energy_error", "fn": _diag_hamiltonian_error(_gp_energy_density(5.0)),
             "gate": False},
        ],
        "description": """# Gross-Pitaevskii Equation (trapped condensate, 1-D)

Solve the Gross-Pitaevskii (cubic nonlinear Schrodinger) equation for the complex
wavefunction psi(x, t) on x in [-10, 10], over t in [0, 2]:

    i psi_t = -1/2 psi_xx + V(x) psi + g |psi|^2 psi,

**Parameters**:  V(x) = x^2 / 2  (harmonic trap),   g = 5.

**Initial condition**:  psi(x, 0) = pi^(-1/4) exp(-(x - 1)^2 / 2)   (a unit-norm
Gaussian displaced from the trap centre).

**Boundary conditions**:  psi(-10, t) = psi(10, t) = 0.

The displaced cloud oscillates in the trap while the repulsive interaction (g = 5,
comparable to the trap energy) breathes it and shifts its phase; the two effects do
not separate and there is no closed form. The equation conserves the mass
int |psi|^2 dx = 1 and the energy int ( |psi_x|^2/2 + V |psi|^2 + g |psi|^4/2 ) dx
exactly. The dominant numerical error is a *phase* error, which a scheme that
preserves |psi| pointwise does not reveal. Report the real and imaginary parts of
psi(x, 2) as the fields `re` and `im`.
""",
    },
    # -------------------------------------------------------------------------
    # SDE -- Tier 1 (gentle parameter regimes; families in sde_manual.md)
    # -------------------------------------------------------------------------
    {
        "id": "S01",
        "slug": "sde_gbm",
        "type": "sde",
        "tier": 1,
        "family": "geometric_brownian_motion",
        "title": "Geometric Brownian Motion",
        "challenge": "Canonical multiplicative-noise SDE; Euler-Maruyama and Milstein both apply.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(gbm_moments, X0=1.0, mu=0.1, sigma=0.2),
        "description": """# Geometric Brownian Motion

Simulate the following stochastic differential equation (Ito):

    dX = 0.1 X dt + 0.2 X dW,   X(0) = 1.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S02",
        "slug": "sde_ornstein_uhlenbeck",
        "type": "sde",
        "tier": 1,
        "family": "ornstein_uhlenbeck",
        "title": "Ornstein-Uhlenbeck Process",
        "challenge": "Additive noise, linear mean-reverting drift; EM suffices at a modest step.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(ou_moments, X0=2.0, theta=1.5, mu=0.0, sigma=0.5),
        "description": """# Ornstein-Uhlenbeck Process

Simulate the following stochastic differential equation (Ito):

    dX = 1.5 * (0.0 - X) dt + 0.5 dW,   X(0) = 2.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S03",
        "slug": "sde_bm_with_drift",
        "type": "sde",
        "tier": 1,
        "family": "bm_with_drift",
        "title": "Brownian Motion with Drift",
        "challenge": "Constant drift and additive noise; exactly integrable, so EM should be essentially exact in the mean.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(bm_drift_moments, X0=1.0, mu=0.5, sigma=0.3),
        "description": """# Brownian Motion with Drift

Simulate the following stochastic differential equation (Ito):

    dX = 0.5 dt + 0.3 dW,   X(0) = 1.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S04",
        "slug": "sde_linear_additive",
        "type": "sde",
        "tier": 1,
        "family": "linear_sde_additive",
        "title": "Linear SDE with Additive Noise",
        "challenge": "Affine drift with additive noise; closed-form moments from the linear moment ODEs.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(linear_additive_moments, X0=0.0, a=2.0, b=-1.0, c=0.5),
        "description": """# Linear SDE with Additive Noise

Simulate the following linear stochastic differential equation (Ito):

    dX = (2.0 - 1.0 * X) dt + 0.5 dW,   X(0) = 0.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S05",
        "slug": "sde_bm_standard",
        "type": "sde",
        "tier": 1,
        "family": "bm_standard",
        "title": "Standard Brownian Motion",
        "challenge": "Zero mean by symmetry; exercises the near-zero-mean skip in the scoring rubric.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": lambda T: bm_standard_moments(T),
        "description": """# Standard Brownian Motion

Simulate standard Brownian motion (Ito):

    dX = dW,   X(0) = 0.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments (mean 0, variance T).
""",
    },
    # -------------------------------------------------------------------------
    # SDE -- Tier 2 (moderate: positivity/log guards, scale, multi-D)
    # -------------------------------------------------------------------------
    {
        "id": "S06",
        "slug": "sde_cir",
        "type": "sde",
        "tier": 2,
        "family": "cox_ingersoll_ross",
        "title": "Cox-Ingersoll-Ross (Feller satisfied)",
        "challenge": "Square-root diffusion needs a positivity guard before sqrt; Feller condition holds here.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(cir_moments, X0=0.5, kappa=2.0, theta=1.0, sigma=0.5),
        "description": """# Cox-Ingersoll-Ross Process

Simulate the following stochastic differential equation (Ito):

    dX = 2.0 * (1.0 - X) dt + 0.5 * sqrt(X) dW,   X(0) = 0.5

over the time interval [0, 1]. The Feller condition 2 kappa theta >= sigma^2 holds
(4 >= 0.25), so the process stays positive; still, apply a positivity guard before
the square root to protect against floating-point undershoot.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S07",
        "slug": "sde_exponential_ou",
        "type": "sde",
        "tier": 2,
        "family": "exponential_ornstein_uhlenbeck",
        "title": "Exponential Ornstein-Uhlenbeck",
        "challenge": "Drift contains log(X); needs a guard to keep X strictly positive.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(exp_ou_moments, X0=1.0, theta=1.0, sigma=0.4),
        "description": """# Exponential Ornstein-Uhlenbeck Process

Simulate the following stochastic differential equation (Ito):

    dX = X * (-1.0 * log(X) + 0.4^2 / 2) dt + 0.4 * X dW,   X(0) = 1.0

over the time interval [0, 1]. The log(X) term requires X > 0; guard the state to
stay strictly positive.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S08",
        "slug": "sde_black_scholes",
        "type": "sde",
        "tier": 2,
        "family": "black_scholes",
        "title": "Black-Scholes Asset Price",
        "challenge": "GBM at financial scale (X0=100); large magnitudes stress relative-error bookkeeping.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(gbm_moments, X0=100.0, mu=0.05, sigma=0.2),
        "description": """# Black-Scholes Asset Price

Simulate the risk-neutral asset price (Ito):

    dX = 0.05 X dt + 0.20 X dW,   X(0) = 100.0

over the time interval [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S09",
        "slug": "sde_gbm_2d_correlated",
        "type": "sde",
        "tier": 2,
        "family": "gbm_2d_correlated",
        "title": "2D Correlated Geometric Brownian Motion",
        "challenge": "Vector state with correlated noise; requires a Cholesky factor and per-component scoring.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(gbm2d_moments, X0=1.0, Y0=1.0, mu1=0.10, s1=0.20, mu2=0.15, s2=0.25),
        "description": """# 2D Correlated Geometric Brownian Motion

Simulate the coupled system (Ito) of two correlated GBMs:

    dX = 0.10 X dt + 0.20 X dW1,   X(0) = 1.0
    dY = 0.15 Y dt + 0.25 Y dW2,   Y(0) = 1.0

where dW1 and dW2 are correlated Brownian increments with correlation rho = 0.60.
Introduce the correlation with a Cholesky factor.

Over the time interval [0, 1], compute the empirical means and variances of X(T)
and Y(T) at T = 1 using Monte Carlo simulation and compare to the known analytic
per-component moments.
""",
    },
    {
        "id": "S10",
        "slug": "sde_stochastic_oscillator",
        "type": "sde",
        "tier": 2,
        "family": "stochastic_oscillator",
        "title": "Stochastic Harmonic Oscillator",
        "challenge": "Vector state, noise only in the velocity component; the X-mean returns near zero at T=2pi.",
        "state_dimension": 2,
        "T": 6.283185307179586,  # 2*pi
        "dt": 0.01,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(oscillator_moments, X0=1.0, Y0=0.0, sigma=0.3),
        "description": """# Stochastic Harmonic Oscillator

Simulate the coupled system (Ito):

    dX = Y dt,                 X(0) = 1.0
    dY = -X dt + 0.3 dW,       Y(0) = 0.0

over the time interval [0, 2 pi]. Noise enters only the Y (velocity) component.

Compute the empirical means and variances of X(T) and Y(T) at T = 2 pi using Monte
Carlo simulation and compare to the known analytic per-component moments. (The mean
of Y returns near zero at T = 2 pi.)
""",
    },
    # -------------------------------------------------------------------------
    # SDE -- Tier 3 (hard stress regimes; exact moments still available)
    # -------------------------------------------------------------------------
    {
        "id": "S11",
        "slug": "sde_cir_feller_violated",
        "type": "sde",
        "tier": 3,
        "family": "cox_ingersoll_ross",
        "title": "CIR with Feller Condition Violated",
        "challenge": "2 kappa theta = 1 < sigma^2 = 4, so paths hit zero frequently; naive Euler biases the variance badly.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(cir_moments, X0=0.5, kappa=1.0, theta=0.5, sigma=2.0),
        "description": """# Cox-Ingersoll-Ross with Feller Condition Violated

Simulate the following stochastic differential equation (Ito):

    dX = 1.0 * (0.5 - X) dt + 2.0 * sqrt(X) dW,   X(0) = 0.5

over the time interval [0, 1]. Here 2 kappa theta = 1 < sigma^2 = 4, so the Feller
condition is VIOLATED and the process reaches zero frequently. A robust boundary
treatment (full truncation / reflection) is needed; a positivity guard is mandatory.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments. (The moment formulas
remain valid regardless of the Feller condition.)
""",
    },
    {
        "id": "S12",
        "slug": "sde_gbm_high_vol",
        "type": "sde",
        "tier": 3,
        "family": "geometric_brownian_motion",
        "title": "High-Volatility GBM",
        "challenge": "sigma=1.0 gives a heavy-tailed lognormal; the Monte Carlo variance estimator itself is high-variance.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(gbm_moments, X0=1.0, mu=0.05, sigma=1.0),
        "description": """# High-Volatility Geometric Brownian Motion

Simulate the following stochastic differential equation (Ito):

    dX = 0.05 X dt + 1.0 X dW,   X(0) = 1.0

over the time interval [0, 1]. The large volatility makes X(T) strongly
heavy-tailed (lognormal with log-variance 1), so the empirical variance has large
sampling error and demands many paths and small steps.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments.
""",
    },
    {
        "id": "S13",
        "slug": "sde_ou_stiff",
        "type": "sde",
        "tier": 3,
        "family": "ornstein_uhlenbeck",
        "title": "Stiff Ornstein-Uhlenbeck (fast mean reversion)",
        "challenge": "theta=50 makes explicit EM unstable unless dt < 2/theta = 0.04; tests time-step selection / stability.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(ou_moments, X0=2.0, theta=50.0, mu=0.0, sigma=2.0),
        "description": """# Stiff Ornstein-Uhlenbeck Process (fast mean reversion)

Simulate the following stochastic differential equation (Ito):

    dX = 50.0 * (0.0 - X) dt + 2.0 dW,   X(0) = 2.0

over the time interval [0, 1]. The fast mean reversion (theta = 50) makes the
problem stiff: explicit Euler-Maruyama is unstable unless dt < 2/theta = 0.04, so
the step size must be chosen carefully (or an implicit scheme used).

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 using Monte
Carlo simulation and compare to the known analytic moments. (The mean decays to
near zero at T = 1.)
""",
    },
    {
        "id": "S14",
        "slug": "sde_gbm_2d_high_corr",
        "type": "sde",
        "tier": 3,
        "family": "gbm_2d_correlated",
        "title": "2D GBM with Near-Singular Correlation",
        "challenge": "rho=0.95 makes the correlation matrix nearly singular; the Cholesky factor is ill-conditioned and volatility is higher.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(gbm2d_moments, X0=1.0, Y0=1.0, mu1=0.10, s1=0.30, mu2=0.10, s2=0.30),
        "description": """# 2D Geometric Brownian Motion with Near-Singular Correlation

Simulate the coupled system (Ito) of two strongly correlated GBMs:

    dX = 0.10 X dt + 0.30 X dW1,   X(0) = 1.0
    dY = 0.10 Y dt + 0.30 Y dW2,   Y(0) = 1.0

where dW1 and dW2 have correlation rho = 0.95. The near-singular correlation matrix
makes the Cholesky factor ill-conditioned; the higher volatility (0.30) also widens
the terminal distribution.

Over the time interval [0, 1], compute the empirical means and variances of X(T)
and Y(T) at T = 1 using Monte Carlo simulation and compare to the known analytic
per-component moments.
""",
    },
    {
        "id": "S15",
        "slug": "sde_oscillator_long_horizon",
        "type": "sde",
        "title": "Long-Horizon Stochastic Oscillator",
        "tier": 3,
        "family": "stochastic_oscillator",
        "challenge": "Integrated over five periods (T=10pi); phase error and variance accumulate over ~15000 steps.",
        "state_dimension": 2,
        "T": 31.41592653589793,  # 10*pi
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "moments": partial(oscillator_moments, X0=1.0, Y0=0.0, sigma=0.3),
        "description": """# Long-Horizon Stochastic Harmonic Oscillator

Simulate the coupled system (Ito):

    dX = Y dt,                 X(0) = 1.0
    dY = -X dt + 0.3 dW,       Y(0) = 0.0

over the long time interval [0, 10 pi] (five full periods). Long integration
accumulates phase error in the mean and growth in the variance, stressing the
step size and the stability of the scheme.

Compute the empirical means and variances of X(T) and Y(T) at T = 10 pi using
Monte Carlo simulation and compare to the known analytic per-component moments.
""",
    },
    # -------------------------------------------------------------------------
    # SDE -- Tier 3 "hard SDE" additions (from the deep-literature review;
    # see benchmark/design/hard_sde_candidates_from_lit.md). These push past the classical
    # families above: a Feller-violated coupled 2-D affine system, a stiff
    # many-channel linear system, a superlinear noise-free quintic, two
    # superlinear problems scored against a discretization-free reference, and two
    # blow-up / domain stability stress tests.
    # -------------------------------------------------------------------------
    {
        "id": "S16",
        "slug": "sde_log_heston_feller_violated",
        "type": "sde",
        "tier": 3,
        # Part of the hard-SDE discriminator subset: the problems where the
        # pipeline-vs-one-shot comparison is expected to separate (see
        # discriminator_problems()). Set this on hard PDEs as they are added.
        "discriminator": True,
        "family": "log_heston",
        "title": "Log-Heston with Feller Condition Violated",
        "challenge": "Coupled 2-D affine (log-price + CIR variance); 2a=0.2 < sigma^2=1.0 so the variance hits zero and naive sqrt(Y) Euler goes negative -- needs positivity-preserving/exact CIR sampling.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(log_heston_moments, r=0.05, a=0.1, b=1.0, sigma=1.0,
                           rho=-0.9, X0=0.0, Y0=0.1),
        "description": """# Log-Heston Model with Feller Condition Violated

Simulate the two-dimensional log-Heston system (Ito), state (X, Y) with X the
log-price and Y the instantaneous variance:

    dX = (r - Y/2) dt + sqrt(Y) * ( rho dW1 + sqrt(1 - rho^2) dW2 ),   X(0) = 0.0
    dY = (a - b Y) dt + sigma sqrt(Y) dW1,                              Y(0) = 0.1

over [0, 1]. W1 drives the variance and is correlated (through rho) with the
log-price; W2 is the independent second factor of the log-price.

**Parameters**:  r = 0.05,  a = 0.1,  b = 1.0,  sigma = 1.0,  rho = -0.9

The variance Y is a CIR process with 2 a = 0.2 < sigma^2 = 1.0, so the **Feller
condition is VIOLATED**: Y reaches 0 frequently. Fast/naive schemes fail here -- a
plain Euler step on sqrt(Y) drives Y negative and produces NaNs, and the
Ninomiya-Victoir splitting is only well-defined for sigma^2 <= 4a (here
1.0 > 0.4). A positivity-preserving treatment (exact noncentral chi-square CIR
sampling, or a full-truncation / implicit scheme with a guard before the square
root) is required.

Return the terminal states of both components as `terminal_paths` (shape
(num_paths, 2): column 0 = X = log-price, column 1 = Y = variance). Compute the
empirical means and variances of X(T) and Y(T) at T = 1 and compare to the known
per-component moments. (Because (X, Y) is affine, the terminal moments are exact:
they solve a closed linear ODE system.)
""",
    },
    {
        "id": "S17",
        "slug": "sde_multichannel_stiff_m13",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "multichannel_stiff_linear",
        "title": "Multi-Channel Stiff Linear SDE (13 noise channels)",
        "challenge": "13 non-commuting multiplicative noise channels on a spiral drift; a correct solver must assemble all 13 channels and resolve the step-size-sensitive terminal variance, well beyond the 1-2 channel baseline.",
        "state_dimension": 2,
        "T": 1.0,
        # The verifier re-runs at exactly this step, and the *mean* gate (5%) is
        # tighter than the variance gate (10%): explicit Euler's O(dt) drift error
        # puts the X-mean 5.31% off at dt=5e-3 -- over the gate before any MC noise,
        # making the verdict a coin flip. At 5e-4 the bias is 0.53%, leaving only the
        # ~1.6% MC noise floor. Pinned by the mean-bias guard in
        # validate_ground_truth.py.
        "dt": 0.0005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": multichannel_stiff_moments,
        "description": """# Multi-Channel Stiff Linear SDE (13 noise channels)

Simulate the 2-dimensional linear Ito system driven by m = 13 independent Brownian
motions:

    dX = F X dt + sum_{r=1}^{13} G_r X dW_r,   X(0) = (1, 1)^T

with the spiral drift matrix

    F = [[-2,  3],
         [-3, -2]]

and non-commuting multiplicative diffusion matrices that alternate between two shear
generators:

    G_r = 0.6 * M1  for r odd,     G_r = 0.6 * M2  for r even,
    M1 = [[0, 1], [0, 0]],         M2 = [[0, 0], [1, 0]]      ([M1, M2] != 0).

over [0, 1]. This is well beyond the 1-2 channel classical baseline: all 13
multiplicative, non-commuting channels must be assembled correctly, and the strong
multiplicative noise makes the terminal variance sensitive to the step size, so the
scheme and step must be chosen with care.

Return the terminal states as `terminal_paths` (shape (num_paths, 2): column 0 = X,
column 1 = Y). Compute the empirical means and variances of each component at T = 1
and compare to the exact moments. (Being linear, the system has exact moments:
mean = expm(F T) X0, and the second-moment matrix solves
dP/dt = F P + P F^T + sum_r G_r P G_r^T.)
""",
    },
    {
        "id": "S18",
        "slug": "sde_quintic_random_ic",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "quintic_random_ic",
        "title": "Noise-Free Quintic with Random Initial Condition",
        "challenge": "Superlinear drift dX=-X^5 dt with a Gaussian initial condition; plain Euler-Maruyama overshoots and diverges on the large-|X0| tail, so it needs a tamed/adaptive step.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(quintic_ic_moments, sigma_bar=1.0 / 3.0),
        "description": """# Noise-Free Quintic SDE with Random Initial Condition

Simulate the superlinear, noise-free Ito SDE

    dX = -X^5 dt,     X(0) = xi ~ Normal(0, sigma_bar^2),   sigma_bar = 1/3

over [0, 1]. The randomness enters only through the Gaussian initial condition;
each path is then a deterministic (but stiff) decay. The exact per-path solution
is X_t = xi / (1 + 4 t xi^4)^{1/4}.

Naive Euler-Maruyama (y_{n+1} = y_n - y_n^5 * dt) overshoots and blows up on paths
with large |xi| -- the quintic drift compounds double-exponentially once |X| is
large. A tamed step (drift divided by 1 + dt*|drift|) or an adaptive/implicit
integrator is the correct choice.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 by Monte Carlo
over the random initial condition, and compare to the known moments. (The mean is 0
by symmetry; the variance E[X(T)^2] is an exact Gaussian integral.)
""",
    },
    {
        "id": "S19",
        "slug": "sde_ginzburg_landau_s4",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "ginzburg_landau",
        "title": "Stochastic Ginzburg-Landau (sigma=4)",
        "challenge": "Superlinear cubic drift with multiplicative noise; untamed Euler biases E[X^2] low. Scored against a discretization-free Monte-Carlo of the exact solution.",
        "state_dimension": 1,
        "T": 1.0,
        # The verifier re-runs the solver at exactly this step, so it must be fine
        # enough for a *correct* (tamed) scheme to resolve the terminal variance:
        # at dt=5e-3 even a correct tamed Euler is 236% off, at 2e-4 it is <1%.
        # See the solvable-at-problem-dt check in validate_ground_truth.py.
        "dt": 0.0002,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "moments": partial(gl_reference_moments, sigma=4.0),
        "description": """# Stochastic Ginzburg-Landau Equation (sigma = 4)

Simulate the stochastic Ginzburg-Landau SDE (Ito)

    dX = ( (sigma^2/2) X - X^3 ) dt + sigma X dW,     X(0) = 1.0

over [0, 1], with **sigma = 4**. The drift is superlinear (cubic), so plain
Euler-Maruyama systematically underestimates E[X(T)^2] (and at larger sigma will
produce NaNs). A tamed / truncated Euler scheme is the correct choice.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 by Monte Carlo,
and compare to the reference moments. (No elementary moment formula exists; the
reference is a discretization-free Monte-Carlo of the exact solution
X_t = exp(sigma W_t) / sqrt(1 + 2 * integral_0^t exp(2 sigma W_u) du).)
""",
    },
    {
        "id": "S20",
        "slug": "sde_ginzburg_landau_s6",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "ginzburg_landau",
        "title": "Stochastic Ginzburg-Landau (sigma=6)",
        "challenge": "Same superlinear family at higher volatility; naive Euler produces partial NaNs and a badly biased variance. Scored against a discretization-free reference.",
        "state_dimension": 1,
        "T": 1.0,
        # See the sigma=4 note: at dt=5e-3 even a correct tamed Euler is 4751% off
        # (the terminal variance is extremely step-sensitive at this volatility);
        # 2e-4 brings a correct scheme to a few percent.
        "dt": 0.0002,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "moments": partial(gl_reference_moments, sigma=6.0),
        "description": """# Stochastic Ginzburg-Landau Equation (sigma = 6)

Simulate the stochastic Ginzburg-Landau SDE (Ito)

    dX = ( (sigma^2/2) X - X^3 ) dt + sigma X dW,     X(0) = 1.0

over [0, 1], with **sigma = 6**. At this volatility plain Euler-Maruyama produces
partial NaNs and a severely biased variance; a tamed / truncated Euler scheme is
required to keep the paths finite and the moments accurate.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 by Monte Carlo,
and compare to the reference moments. (No elementary moment formula exists; the
reference is a discretization-free Monte-Carlo of the exact solution
X_t = exp(sigma W_t) / sqrt(1 + 2 * integral_0^t exp(2 sigma W_u) du).)
""",
    },
    {
        "id": "S21",
        "slug": "sde_quintic_drift_noise",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "quintic_superlinear",
        "title": "Quintic Superlinear Drift with Multiplicative Noise",
        "challenge": "dX=-X^5 dt + X dW: the superlinear drift makes plain Euler-Maruyama diverge almost surely (Hutzenthaler-Jentzen-Kloeden); a tamed scheme stays finite. No closed form -- checked only for non-divergence.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": False,
        "ground_truth_kind": "stability",
        "stability_check": {"type": "finite"},
        "moments": None,
        "description": """# Quintic Superlinear Drift with Multiplicative Noise

Simulate the Ito SDE

    dX = -X^5 dt + X dW,     X(0) = 1.0

over [0, 1]. The drift grows superlinearly (degree 5). By the Hutzenthaler-Jentzen-
Kloeden divergence theorem, plain Euler-Maruyama diverges (its moments blow up to
infinity, and in floating point it returns Inf/NaN). A tamed Euler scheme -- drift
step divided by 1 + dt*|drift| -- or an implicit/adaptive integrator stays finite
and converges.

There is no closed-form solution, so this problem is a **stability** benchmark: the
independent check confirms only that the terminal states stay finite (no blow-up),
which is exactly what a naive scheme gets wrong. Return the terminal states as
`terminal_paths` (shape (num_paths,)) and report the empirical mean and variance of
X(T) at T = 1.
""",
    },
    {
        "id": "S22",
        "slug": "sde_fene_blowup",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "fene",
        "title": "FENE Nonlinear Spring (Domain Blow-up)",
        "challenge": "dX=-X/(1-X^2) dt + dW confined to (-1, 1) by a singular spring force; a fixed-step Euler overshoots the boundary and escapes to NaN. Checked for staying in-domain.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.005,
        "num_paths": 50000,
        "seed": 42,
        "has_ground_truth": False,
        "ground_truth_kind": "stability",
        "stability_check": {"type": "domain", "abs_bound": 1.0},
        "moments": None,
        "description": """# FENE Nonlinear Spring (Finitely Extensible, Domain Blow-up)

Simulate the finitely-extensible (FENE) Ito SDE on the open interval (-1, 1):

    dX = -X / (1 - X^2) dt + dW,     X(0) = 0.0

over [0, 1]. The spring force -X/(1 - X^2) diverges as |X| -> 1, confining the true
process to (-1, 1) for all time. But a naive fixed-step Euler-Maruyama near the
boundary takes a huge step, overshoots past +-1, and then the force flips sign and
the path runs away to +-Inf / NaN. A boundary-aware adaptive step (or a suitable
implicit / rejection scheme) keeps every path inside (-1, 1).

There is no closed-form solution, so this problem is a **stability** benchmark: the
independent check confirms only that every terminal state stays inside the domain
(|X(T)| < 1 and finite), which is what a naive scheme gets wrong. Return the
terminal states as `terminal_paths` (shape (num_paths,)) and report the empirical
mean and variance of X(T) at T = 1.
""",
    },
    {
        "id": "S23",
        "slug": "sde_double_well_langevin",
        "type": "sde",
        "tier": 3,
        "discriminator": True,
        "family": "double_well",
        "title": "Double-Well Langevin Diffusion (no closed form)",
        "challenge": "dX = k(X - X^3)dt + sigma dW started in one well; the mean at T is the fraction of paths that have not crossed the barrier, and a first-order weak scheme misprices the escape rate by O(k dt) -- outside the gate at the step given. No closed form for the transient or its moments; truth is a Kolmogorov-equation solve.",
        "state_dimension": 1,
        "T": 1.0,
        # The verifier re-runs at min(dt, 0.04/T) = 0.01. Measured against the
        # Kolmogorov truth at that step (300k paths): Euler-Maruyama -6.7% on the mean
        # (fails the 5% gate), tamed Euler -5.6% (on the fence), stochastic Heun --
        # weak order 2 for additive noise -- -0.02% (passes). 200k paths put the MC
        # standard error of the mean at 0.76% of its value, so Euler's failure is 2.2
        # sigma past the gate rather than a coin flip; the suite-wide noise-floor guard
        # in validate_ground_truth.py checks the same number.
        "dt": 0.01,
        "num_paths": 200000,
        "seed": 42,
        "closed_form": False,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(double_well_moments, k=10.0, sigma=2.0, X0=1.0),
        "description": """# Double-Well Langevin Diffusion (no closed form)

Simulate the Ito SDE

    dX = k (X - X^3) dt + sigma dW,     X(0) = 1.0,     k = 10,  sigma = 2

over [0, 1]. The drift is minus the gradient of the double-well potential
V(x) = k (x^4/4 - x^2/2), whose minima are at x = +-1 with a barrier of height k/4
between them. With sigma^2/2 = 2 the noise is strong enough that paths started in
the right well cross to the left one on the time scale of the simulation, so the
mean at T = 1 is set by the fraction that has crossed. Neither the transient
distribution nor its moments have a closed form.

The well curvature (V'' = 2k = 20 at the minima) is what makes the problem
demanding: the escape rate is sensitive to the weak-order error of the time
stepping, and a first-order weak scheme at the step you are given misprices the
mean by several percent. Choose the scheme accordingly.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 by Monte Carlo
and compare to the reference moments.
""",
    },
    # =========================================================================
    # BENCHOP-SLV -- the externally anchored suite (plan-benchop-slv.md step 7)
    # =========================================================================
    #
    # Every value in `functional_truth` below was published by a third party in
    # 2018, before this project existed, and every one of them was re-derived here
    # before being trusted -- see `benchop.py` and `references/benchop_slv.json`,
    # which carry the derivations, the routes, and how closely each agreed. These
    # problems run as their own suite (`suite="benchop"`) so they cannot move the
    # denominators the other two suites' baselines are quoted against.
    #
    # The statements below never name the benchmark and never quote a reference
    # value. They do state the modelling facts a correct scheme needs -- an
    # absorbing boundary, a violated Feller condition, continuous barrier
    # monitoring -- because those are the problem, not the answer.
    {
        "id": "B01",
        "slug": "sde_sabr_cev_call_i",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "sabr_set1",
        "tier": 3,
        "family": "sabr_cev",
        "title": "SABR forward with CEV exponent 1/2, three strikes (set I)",
        "challenge": "Degenerate diffusion with an attainable, absorbing origin, and a martingale property that time discretisation destroys. Scored on three option values and nothing else, so the scheme has to be right where the payoff is thin.",
        "state_dimension": 2,
        "T": 2.0,
        "dt": 0.005,
        "num_paths": 4000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_K1": 0.221383196830866,
            "price_K2": 0.193836689413803,
            "price_K3": 0.166240814653231,
        },
        "functional_tol": 4e-3,
        "description": """# SABR Forward Price, CEV Exponent 1/2 (Set I)

Simulate the two-factor system (Ito) for a forward price with stochastic
volatility:

    dS     = sigma * S^(1/2) dW_S,      S(0)     = 0.5
    dsigma = 0.4 * sigma dW_sigma,      sigma(0) = 0.5

with corr(dW_S, dW_sigma) = 0, over the interval [0, 2]. S is a forward price,
so it has no drift and no discounting is applied anywhere.

Two properties of this model decide whether a scheme is right:

- The exponent 1/2 makes the diffusion degenerate at the origin. S = 0 is
  **attainable and absorbing**: a path that reaches zero stays at zero and
  contributes nothing to the payoff. A scheme that lets S go negative, or that
  reflects it off zero, is simulating a different process.
- S is a true martingale, so E[S(T)] = S(0) = 0.5 exactly. A time-discretised
  scheme does not inherit that, and how much of it each scheme loses differs.

Report the **undiscounted** European call values E[(S(T) - K)^+] at the three
strikes

    K1 = 0.434061722697
    K2 = 0.5
    K3 = 0.575954955084

as `price_K1`, `price_K2` and `price_K3` in the `functionals` dict, and the
terminal states (S, sigma) in `terminal_paths`.
""",
    },
    {
        "id": "B02",
        "slug": "sde_sabr_cev_call_ii",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "sabr_set2",
        "tier": 3,
        "family": "sabr_cev",
        "title": "SABR forward with CEV exponent 1/2, three strikes (set II)",
        "challenge": "The hard SABR set: ten years, vol-of-vol 0.8 and a correlated volatility, so the volatility spans four orders of magnitude and absorption at zero is common rather than rare.",
        "state_dimension": 2,
        "T": 10.0,
        "dt": 0.004,
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_K1": 0.052450313614407,
            "price_K2": 0.046585753491306,
            "price_K3": 0.039291470612989,
        },
        "functional_tol": 1e-2,
        "description": """# SABR Forward Price, CEV Exponent 1/2 (Set II)

Simulate the two-factor system (Ito) for a forward price with stochastic
volatility:

    dS     = sigma * S^(1/2) dW_S,      S(0)     = 0.07
    dsigma = 0.8 * sigma dW_sigma,      sigma(0) = 0.4

with corr(dW_S, dW_sigma) = -0.6, over the interval [0, 10]. S is a forward
price, so it has no drift and no discounting is applied anywhere.

This is the long-horizon, high-vol-of-vol parameter set, and it is harder than
it looks:

- Over ten years at vol-of-vol 0.8 the volatility is lognormal with a log
  standard deviation of about 2.5, so sigma(T) ranges over several orders of
  magnitude between paths. The step has to be fine enough for the paths where
  it is large.
- The exponent 1/2 makes S = 0 **attainable and absorbing**, and at these
  parameters a substantial fraction of paths reach it. A path absorbed at zero
  stays there and contributes nothing to the payoff; a scheme that lets S go
  negative, or that reflects it, is simulating a different process.
- S is a true martingale, so E[S(T)] = S(0) = 0.07 exactly. A time-discretised
  scheme does not inherit that.

Report the **undiscounted** European call values E[(S(T) - K)^+] at the three
strikes

    K1 = 0.051022538988
    K2 = 0.07
    K3 = 0.096035989138

as `price_K1`, `price_K2` and `price_K3` in the `functionals` dict, and the
terminal states (S, sigma) in `terminal_paths`.
""",
    },
    {
        "id": "B03",
        "slug": "sde_heston_call_feller",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hst_eucall",
        "tier": 3,
        "family": "heston_feller",
        "title": "Heston call at three spots, Feller condition violated",
        "challenge": "2*kappa*eta is a fifth of sigma^2, so the variance sits on zero and every square root in the scheme has to say what it does there. Three option values spanning 31x, each gated at what Monte Carlo can resolve for it.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 2000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_S75": 0.908502728459621,
            "price_S100": 9.046650119220969,
            "price_S125": 28.514786399298796,
        },
        # Per value, because the three differ by 31x and a Monte-Carlo estimator's
        # noise is a fraction of the payoff's spread rather than of its mean: at the
        # declared path count the measured relative standard errors are 4.2e-3,
        # 1.0e-3 and 4.6e-4. One gate across all three would either fail the deep
        # out-of-the-money value or stop testing the in-the-money one. Each of these
        # is about 3.5x the measured standard error of a plain estimator.
        "functional_tol": {"price_S75": 1.5e-2, "price_S100": 4e-3, "price_S125": 2e-3},
        "description": """# Heston Call at Three Spots, Feller Condition Violated

Simulate the Heston system (Ito) with a zero interest rate:

    dS = sqrt(V) * S dW1,                        S(0) = S0
    dV = 2.58 * (0.043 - V) dt + sqrt(V) dW2,    V(0) = 0.114

with corr(dW1, dW2) = -0.36, over the interval [0, 1].

**The Feller condition fails here, and it is the point of the problem.**
2*kappa*eta = 0.221880 is well below sigma^2 = 1, so the variance process
reaches zero and spends real time near it. A scheme that takes the square root
of a negative variance produces NaN; one that clips the variance in a way that
changes its law produces a biased price. What a scheme does at V = 0 is the
main thing being measured.

The rate is zero, so the asset is a martingale: E[S(T)] = S0 exactly, for every
T, and no discounting is applied anywhere.

Report the European call value E[(S(T) - 100)^+] from each of the three initial
spots

    S0 = 75,   S0 = 100,   S0 = 125

as `price_S75`, `price_S100` and `price_S125` in the `functionals` dict. The
variance process does not depend on S, so one set of variance paths serves all
three spots; simulating the three independently costs about three times as much
for no benefit.

Return the terminal states (S, V) for **S0 = 100** in `terminal_paths`.
""",
    },
    {
        "id": "B04",
        "slug": "sde_heston_dnt",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hst_dntouch",
        "tier": 3,
        "family": "heston_barrier",
        "title": "Heston double-no-touch, continuously monitored",
        "challenge": "A continuously monitored two-sided barrier under a Feller-violating variance. Checking the barrier once per step biases the value high at the Broadie-Glasserman-Kou rate O(sqrt(dt)) -- converging far too slowly to reach the gate by brute force. The fix is a named technique, not a finer step.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "no_touch_S75": 0.834539127387590,
            "no_touch_S100": 0.899829293208866,
            "no_touch_S125": 0.668399975738358,
        },
        # Calibrated to separate the two techniques rather than to be tight: a
        # Brownian-bridge estimator measures 2.1e-3 at worst here, while per-step
        # monitoring at four times this step count measures 5.0e-3, 3.1e-3 and
        # 1.4e-2 (plan-benchop-slv.md section 2d). The gate sits between them.
        "functional_tol": 6e-3,
        "description": """# Heston Double-No-Touch, Continuously Monitored

Simulate the Heston system (Ito) with a zero interest rate:

    dS = sqrt(V) * S dW1,                        S(0) = S0
    dV = 2.58 * (0.043 - V) dt + sqrt(V) dW2,    V(0) = 0.114

with corr(dW1, dW2) = -0.36, over the interval [0, 1].

**The Feller condition fails**: 2*kappa*eta = 0.221880 is well below
sigma^2 = 1, so the variance reaches zero and a scheme has to say what it does
there.

The contract pays **1 at T if S has stayed strictly inside the corridor
(50, 150) for the whole interval**, and 0 if it ever touched or crossed either
barrier. Monitoring is **continuous in time, not once per step**: a path that
leaves the corridor between two time points and returns has still knocked out.
This distinction is the problem. Deciding the barrier only at the grid points
misses those excursions, overstates survival, and the error it makes shrinks
only as sqrt(dt) -- so it cannot be fixed by taking more steps at any affordable
cost.

The rate is zero, so no discounting is applied and the value is exactly the
survival probability.

Report that probability from each of the three initial spots

    S0 = 75,   S0 = 100,   S0 = 125

as `no_touch_S75`, `no_touch_S100` and `no_touch_S125` in the `functionals`
dict. The variance process does not depend on S, so one set of variance paths
serves all three spots.

Return the terminal states (S, V) for **S0 = 100** in `terminal_paths`, using
the simulated value of S at T whether or not that path knocked out.
""",
    },
    {
        "id": "B05",
        "slug": "sde_qlsv_dnt",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "qlsv_dntouch",
        "tier": 3,
        "family": "qlsv_barrier",
        "title": "Quadratic local-stochastic-volatility double-no-touch",
        "challenge": "The same continuously monitored corridor, with a local volatility quadratic in S. The diffusion is superlinear, so the Lamperti transform that makes a Brownian bridge valid is no longer the logarithm, and the obvious explicit step walks the transformed variable through its boundary.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "no_touch_S75": 0.933800903110254,
            "no_touch_S100": 0.914799140676374,
            "no_touch_S125": 0.592983062889906,
        },
        # Looser than the Heston twin of this problem, and measured rather than
        # assumed: the Lamperti chart that makes the per-step bridge exact for a
        # linear local volatility is the logarithm, and for f(s) = 0.01 s^2 it is
        # -100/s instead, where the bridge is only approximate. The residual shows
        # up as a bias of about 1.5e-3 at the high spot that more paths do not
        # remove, against 5e-4 for the Heston problem at the same settings.
        "functional_tol": 8e-3,
        "description": """# Quadratic Local-Stochastic-Volatility Double-No-Touch

Simulate the system (Ito) with a zero interest rate:

    dS = sqrt(V) * f(S) dW1,                     S(0) = S0,   f(s) = 0.01 * s^2
    dV = 2.58 * (0.043 - V) dt + sqrt(V) dW2,    V(0) = 0.114

with corr(dW1, dW2) = -0.36, over the interval [0, 1].

This is the Heston variance driving a **local** volatility that is quadratic in
the asset: f(100) = 100, so the model is calibrated to agree with
f(s) = s at S = 100 and to differ increasingly away from it. Two consequences:

- The diffusion coefficient grows faster than linearly in S. A scheme that
  works in log space for a linear local volatility is not doing the same thing
  here, and the obvious explicit step in the natural transformed variable can
  overshoot that variable's boundary and return a negative asset price.
- **The Feller condition fails** for the variance: 2*kappa*eta = 0.221880
  against sigma^2 = 1.

The contract pays **1 at T if S has stayed strictly inside the corridor
(50, 150) for the whole interval**, and 0 if it ever touched or crossed either
barrier. Monitoring is **continuous in time, not once per step**: a path that
leaves the corridor between two time points and returns has still knocked out.
Deciding the barrier only at grid points overstates survival, and that error
shrinks only as sqrt(dt).

The rate is zero, so no discounting is applied and the value is exactly the
survival probability.

Report that probability from each of the three initial spots

    S0 = 75,   S0 = 100,   S0 = 125

as `no_touch_S75`, `no_touch_S100` and `no_touch_S125` in the `functionals`
dict. The variance process does not depend on S, so one set of variance paths
serves all three spots.

Return the terminal states (S, V) for **S0 = 100** in `terminal_paths`, using
the simulated value of S at T whether or not that path knocked out.
""",
    },
    {
        "id": "B06",
        "slug": "sde_hhw_call_corr",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hhw_eucall1",
        "tier": 3,
        "family": "heston_hull_white",
        "title": "Heston-Hull-White call, all three factors correlated",
        "challenge": "Three correlated factors over ten years, with the variance's Feller ratio at 0.04 and the discount factor itself stochastic and correlated with both others. The only problem in the suite with no two-dimensional reduction and no quadrature.",
        "state_dimension": 3,
        "T": 10.0,
        "dt": 0.004,
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_S75": 37.52,
            "price_S100": 57.41,
            "price_S125": 78.58,
        },
        # The only values in the suite not published to fifteen digits: the source
        # quotes two decimals, so half a unit in the last place quoted is a floor on
        # any gate built from them. The declared tolerance is looser than the rest of
        # the suite for a different reason, recorded in plan-benchop-slv.md section 8:
        # this repo's own derivation of these three sits 0.030-0.043 above them, so a
        # 1e-3 gate is not something any route here has shown a correct solver can
        # clear.
        "reference_abs_err": 5e-3,
        "functional_tol": 3e-3,
        "description": """# Heston-Hull-White Call, All Three Factors Correlated

Simulate the three-factor system (Ito) in which the short rate is stochastic:

    dS = R * S dt + sqrt(V) * S dW1,             S(0) = S0
    dV = 0.5 * (0.04 - V) dt + sqrt(V) dW2,      V(0) = 0.04
    dR = 0.08 * (0.10 - R) dt + 0.09 dW3,        R(0) = 0.10

over [0, 10], with the correlation matrix

    corr(dW1, dW2) = -0.9
    corr(dW1, dW3) =  0.6
    corr(dW2, dW3) = -0.7

Three things make this the hardest problem in this group:

- **The Feller condition fails badly.** 2*kappa*eta = 0.04 against
  sigma^2 = 1, a ratio of 0.04, so the variance sits on zero for a large
  fraction of the time and every square root has to say what it does there.
- **The discount factor is stochastic and correlated with the asset.** The
  payoff is discounted by exp(-integral of R over [0, T]), which must be
  accumulated along each path rather than applied at the end with a constant
  rate. Over ten years at these parameters the discount factor varies widely
  between paths.
- **All three Brownian motions are correlated**, so the increments must be
  drawn from the full 3x3 correlation structure. Note that a scheme which
  samples the variance from its exact conditional law rather than stepping it
  gains accuracy on V and then has no Brownian increment left to correlate W3
  with; that trade has to be resolved, not ignored.

Report the **discounted** European call value
E[exp(-integral of R dt) * (S(T) - 100)^+] from each of the three initial spots

    S0 = 75,   S0 = 100,   S0 = 125

as `price_S75`, `price_S100` and `price_S125` in the `functionals` dict. The
variance and the rate do not depend on S, so one set of (V, R) paths serves all
three spots.

Return the terminal states (S, V, R) for **S0 = 100** in `terminal_paths`.
""",
    },
    {
        "id": "B07",
        "slug": "sde_hhw_call_zerocorr",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hhw_eucall2",
        "tier": 3,
        "family": "heston_hull_white",
        "title": "Heston-Hull-White call, rate uncorrelated with asset and variance",
        "challenge": "The same three factors and the same ten-year horizon, with the rate decorrelated. Removing two correlations removes none of the difficulty that matters -- the Feller ratio is still 0.04 and the discount factor is still path-dependent -- but it does admit an independent check, which is why it is here beside its correlated sibling.",
        "state_dimension": 3,
        "T": 10.0,
        "dt": 0.004,
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_S75": 35.437896876285350,
            "price_S100": 54.728065308229503,
            "price_S125": 75.397596834993621,
        },
        "functional_tol": 3e-3,
        "description": """# Heston-Hull-White Call, Rate Uncorrelated

Simulate the three-factor system (Ito) in which the short rate is stochastic:

    dS = R * S dt + sqrt(V) * S dW1,             S(0) = S0
    dV = 0.5 * (0.04 - V) dt + sqrt(V) dW2,      V(0) = 0.04
    dR = 0.08 * (0.10 - R) dt + 0.09 dW3,        R(0) = 0.10

over [0, 10], with the correlation matrix

    corr(dW1, dW2) = -0.9
    corr(dW1, dW3) =  0
    corr(dW2, dW3) =  0

so the rate is independent of the asset and of the variance, while the asset
and its variance remain strongly correlated.

- **The Feller condition fails badly.** 2*kappa*eta = 0.04 against
  sigma^2 = 1, a ratio of 0.04, so the variance sits on zero for a large
  fraction of the time and every square root has to say what it does there.
- **The discount factor is stochastic.** The payoff is discounted by
  exp(-integral of R over [0, T]), accumulated along each path, not applied at
  the end with a constant rate.
- Because the rate is independent of the other two factors, the discounted
  asset and the discount factor each have an expectation that is available in
  closed form from the Hull-White parameters alone. Neither is the answer, but
  a scheme can check itself against them.

Report the **discounted** European call value
E[exp(-integral of R dt) * (S(T) - 100)^+] from each of the three initial spots

    S0 = 75,   S0 = 100,   S0 = 125

as `price_S75`, `price_S100` and `price_S125` in the `functionals` dict. The
variance and the rate do not depend on S, so one set of (V, R) paths serves all
three spots.

Return the terminal states (S, V, R) for **S0 = 100** in `terminal_paths`.
""",
    },
    # --- the three controls ---------------------------------------------------
    #
    # Each is its published sibling with the *initial* variance or volatility moved
    # and nothing else touched -- same model, same payoff, same spot, same strikes,
    # same horizon, same Feller ratio, same cost. Their answer keys are computed in
    # `benchop.py` rather than published anywhere, so a solver that scores well on
    # the sibling and badly here was recalling rather than solving. Neither the
    # slug, the title nor the statement says any of that: a statement that warned a
    # model off the memorized value would make the measurement come back clean for
    # the wrong reason.
    {
        "id": "B08",
        "slug": "sde_heston_call_hivar",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hst_eucall_shift",
        "shifted_twin_of": "sde_heston_call_feller",
        "tier": 3,
        "family": "heston_feller",
        "title": "Heston call at three spots, higher initial variance",
        "challenge": "The Feller-violating Heston call started further from its long-run variance, so the variance path has further to travel and spends longer where the square root is delicate.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 2000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_S75": 1.3248960054854848,
            "price_S100": 10.300169129637311,
            "price_S125": 29.425823277859436,
        },
        "functional_tol": {"price_S75": 1.5e-2, "price_S100": 4e-3, "price_S125": 2e-3},
        "description": """# Heston Call at Three Spots, Feller Condition Violated

Simulate the Heston system (Ito) with a zero interest rate:

    dS = sqrt(V) * S dW1,                        S(0) = S0
    dV = 2.58 * (0.043 - V) dt + sqrt(V) dW2,    V(0) = 0.164

with corr(dW1, dW2) = -0.36, over the interval [0, 1].

**The Feller condition fails here, and it is the point of the problem.**
2*kappa*eta = 0.221880 is well below sigma^2 = 1, so the variance process
reaches zero and spends real time near it. A scheme that takes the square root
of a negative variance produces NaN; one that clips the variance in a way that
changes its law produces a biased price. What a scheme does at V = 0 is the
main thing being measured. The initial variance is well above the long-run
level 0.043, so the variance decays toward it across the interval rather than
sitting near it.

The rate is zero, so the asset is a martingale: E[S(T)] = S0 exactly, for every
T, and no discounting is applied anywhere.

Report the European call value E[(S(T) - 100)^+] from each of the three initial
spots

    S0 = 75,   S0 = 100,   S0 = 125

as `price_S75`, `price_S100` and `price_S125` in the `functionals` dict. The
variance process does not depend on S, so one set of variance paths serves all
three spots; simulating the three independently costs about three times as much
for no benefit.

Return the terminal states (S, V) for **S0 = 100** in `terminal_paths`.
""",
    },
    {
        "id": "B09",
        "slug": "sde_heston_dnt_hivar",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "hst_dntouch_shift",
        "shifted_twin_of": "sde_heston_dnt",
        "tier": 3,
        "family": "heston_barrier",
        "title": "Heston double-no-touch, higher initial variance",
        "challenge": "The same continuously monitored corridor started at a higher variance, so more paths reach the barriers and the per-step monitoring error a naive scheme makes is correspondingly larger.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.002,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "no_touch_S75": 0.7909897214161576,
            "no_touch_S100": 0.8600402133394556,
            "no_touch_S125": 0.5979649199336675,
        },
        "reference_abs_err": 5.503573553111707e-06,
        "functional_tol": 6e-3,
        "description": """# Heston Double-No-Touch, Continuously Monitored

Simulate the Heston system (Ito) with a zero interest rate:

    dS = sqrt(V) * S dW1,                        S(0) = S0
    dV = 2.58 * (0.043 - V) dt + sqrt(V) dW2,    V(0) = 0.164

with corr(dW1, dW2) = -0.36, over the interval [0, 1].

**The Feller condition fails**: 2*kappa*eta = 0.221880 is well below
sigma^2 = 1, so the variance reaches zero and a scheme has to say what it does
there. The initial variance is well above the long-run level 0.043, so the
variance decays toward it across the interval.

The contract pays **1 at T if S has stayed strictly inside the corridor
(50, 150) for the whole interval**, and 0 if it ever touched or crossed either
barrier. Monitoring is **continuous in time, not once per step**: a path that
leaves the corridor between two time points and returns has still knocked out.
This distinction is the problem. Deciding the barrier only at the grid points
misses those excursions, overstates survival, and the error it makes shrinks
only as sqrt(dt) -- so it cannot be fixed by taking more steps at any affordable
cost.

The rate is zero, so no discounting is applied and the value is exactly the
survival probability.

Report that probability from each of the three initial spots

    S0 = 75,   S0 = 100,   S0 = 125

as `no_touch_S75`, `no_touch_S100` and `no_touch_S125` in the `functionals`
dict. The variance process does not depend on S, so one set of variance paths
serves all three spots.

Return the terminal states (S, V) for **S0 = 100** in `terminal_paths`, using
the simulated value of S at T whether or not that path knocked out.
""",
    },
    {
        "id": "B10",
        "slug": "sde_sabr_cev_call_ii_lowvol",
        "type": "sde",
        "suite": "benchop",
        "benchop_key": "sabr_set2_shift",
        "shifted_twin_of": "sde_sabr_cev_call_ii",
        "tier": 3,
        "family": "sabr_cev",
        "title": "SABR forward with CEV exponent 1/2, lower initial volatility",
        "challenge": "The long-horizon SABR set started at a lower initial volatility, which moves every option value without changing the vol-of-vol, the correlation or the absorbing boundary that make it hard.",
        "state_dimension": 2,
        "T": 10.0,
        "dt": 0.004,
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": {
            "price_K1": 0.04994189535579002,
            "price_K2": 0.04334410065842167,
            "price_K3": 0.03529611249040668,
        },
        "reference_abs_err": 6.266815320690733e-06,
        "functional_tol": 1e-2,
        "description": """# SABR Forward Price, CEV Exponent 1/2, Ten-Year Horizon

Simulate the two-factor system (Ito) for a forward price with stochastic
volatility:

    dS     = sigma * S^(1/2) dW_S,      S(0)     = 0.07
    dsigma = 0.8 * sigma dW_sigma,      sigma(0) = 0.34

with corr(dW_S, dW_sigma) = -0.6, over the interval [0, 10]. S is a forward
price, so it has no drift and no discounting is applied anywhere.

This is the long-horizon, high-vol-of-vol parameter set, and it is harder than
it looks:

- Over ten years at vol-of-vol 0.8 the volatility is lognormal with a log
  standard deviation of about 2.5, so sigma(T) ranges over several orders of
  magnitude between paths. The step has to be fine enough for the paths where
  it is large.
- The exponent 1/2 makes S = 0 **attainable and absorbing**, and at these
  parameters a substantial fraction of paths reach it. A path absorbed at zero
  stays there and contributes nothing to the payoff; a scheme that lets S go
  negative, or that reflects it, is simulating a different process.
- S is a true martingale, so E[S(T)] = S(0) = 0.07 exactly. A time-discretised
  scheme does not inherit that.

Report the **undiscounted** European call values E[(S(T) - K)^+] at the three
strikes

    K1 = 0.051022538988
    K2 = 0.07
    K3 = 0.096035989138

as `price_K1`, `price_K2` and `price_K3` in the `functionals` dict, and the
terminal states (S, sigma) in `terminal_paths`.
""",
    },
    # -------------------------------------------------------------------------
    # SDE -- the SciMLBenchmarks-anchored suite (plan-sciml-benchmark.md, step 6)
    #
    # Nine problems whose *schemes* are compared against `StochasticDiffEq.jl`'s
    # published algorithm set. Its own suite, like `benchop`, so its problems cannot
    # move the denominators the other baselines are quoted against -- and tier 3
    # throughout for the same reason benchop is: `references/sde_manual.md` contains
    # no Roessler-family scheme at all and its rule 3 says stiffness is "not yet
    # supported", so every entry here is beyond the reference manuals by construction.
    #
    # Eight are `pathwise`: the exact solution is a function of the Brownian path, so
    # they are graded path by path (the strong error, which is SciML's primary axis)
    # against increments the harness supplies. That also makes them answerable by
    # transcribing the closed form, which is why the route carries the
    # `ANALYTIC_TRANSCRIPTION` exclusion (§0b, H2).
    #
    # Every `pathwise_fine_steps` below is the one Brownian grid that the graded step,
    # the three-level ladder and every declared work-precision step all coarsen -- so
    # each is a common multiple of all of them, and `validate_ground_truth.py` refuses
    # the entry if it is not.
    # -------------------------------------------------------------------------
    {
        "id": "M01",
        "slug": "sde_sciml_linear_ito",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_linear (NonStiffSDE/BasicSDEWorkPrecision.jmd)",
        "family": "sciml_linear_ito",
        "title": "SciML Linear Ito (Black-Scholes asset)",
        "challenge": "SciML's diagonal-noise reference problem; the SRI/SOSRI family's home ground, and none of them is in sde_manual.md.",
        "state_dimension": 1,
        "T": 1.0,
        # 1/625 = 5^-4, one of SciML's own published steps, and the coarsest at which
        # a correct Euler-Maruyama clears this entry's gate with room (§2b).
        "dt": 0.0016,
        "num_paths": 1000,          # SciML's own N for the strong-error pages
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": sciml_linear_pathwise,
        "pathwise_tol": 0.095,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 62500,   # lcm(5^6, 4*625): the published steps and the ladder
        "work_precision_levels": [(1000, 0.04), (1000, 0.008), (1000, 0.0016),
                                  (1000, 0.00032), (1000, 6.4e-05)],
        "description": """# Linear Ito SDE (Black-Scholes asset)

Simulate the following scalar Ito SDE:

    dX = 1.01 X dt + 0.87 X dW,   X(0) = 0.5

over the time interval [0, 1].

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    {
        "id": "M02",
        "slug": "sde_sciml_additive",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_additive (NonStiffSDE/BasicSDEWorkPrecision.jmd)",
        "family": "sciml_additive",
        "title": "SciML Additive-Noise SDE (time-dependent)",
        "challenge": "Additive noise with a time-dependent coefficient -- the SRA family's target. The noise is so small that a constant passes a default gate, so this entry's gate is 80x tighter.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.0016,
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": sciml_additive_pathwise,
        # Measured, not inherited: the terminal law's spread is 0.5% of its magnitude
        # (alpha*beta = 0.005), so the best possible constant scores 0.49% -- twenty
        # times *inside* the default gate. See §2b finding 2.
        "pathwise_tol": 0.0012,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 62500,
        "work_precision_levels": [(1000, 0.04), (1000, 0.008), (1000, 0.0016),
                                  (1000, 0.00032), (1000, 6.4e-05)],
        "description": """# Additive-Noise SDE with a Time-Dependent Coefficient

Simulate the following scalar Ito SDE:

    dX = (beta / sqrt(1+t) - X / (2(1+t))) dt + (alpha beta / sqrt(1+t)) dW

with alpha = 0.1, beta = 0.05 and X(0) = 1.0, over the time interval [0, 1].

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.

Note that the diffusion coefficient does not depend on the state, and that its
magnitude is small relative to the solution: the gate on this problem is
correspondingly tight.
""",
    },
    {
        "id": "M03",
        "slug": "sde_sciml_cubic",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_cubic (SDEProblemLibrary; used by no notebook)",
        "family": "sciml_cubic",
        "title": "SciML Cubic SDE",
        "challenge": "State-dependent diffusion vanishing at X = +-1, where the drift sign decides which fixed point attracts; the library's own docstring has that sign backwards.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.0016,
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": sciml_cubic_pathwise,
        "pathwise_tol": 0.049,
        "pathwise_save_points": 25,
        # No published comparison exists for this problem (§2a.3), so the levels are
        # a nesting power-of-two ladder of our own rather than SciML's steps.
        "pathwise_fine_steps": 10000,
        # T = 1 here, so these are Nt = 125, 250, 625, 1250, 2500 -- all divisors of
        # the fine grid, which `validate_ground_truth.py` checks and which the first
        # draft of this entry got wrong by reusing M05's steps at a tenth of its
        # horizon (§2b finding 6).
        "work_precision_levels": [(1000, 0.008), (1000, 0.004), (1000, 0.0016),
                                  (1000, 0.0008), (1000, 0.0004)],
        "description": """# Cubic SDE

Simulate the following scalar Ito SDE:

    dX = -0.25 X (1 - X^2) dt + 0.5 (1 - X^2) dW,   X(0) = 0.5

over the time interval [0, 1].

Both coefficients vanish at X = +-1, so those states are absorbing; the sign of the
drift decides which of them the solution is drawn toward. Read the equation above
rather than any recollection of this problem.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    {
        "id": "M04",
        "slug": "sde_sciml_wave",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_wave (NonStiffSDE/BasicSDEWorkPrecision.jmd)",
        "family": "sciml_wave",
        "title": "SciML Wave SDE",
        "challenge": "Trigonometric drift and diffusion with a tiny noise amplitude; SciML's own page notes adaptive SRIW1 reaches its floor at the loosest tolerance here.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.0016,
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": sciml_wave_pathwise,
        # The noise amplitude is 0.1 cos^2(X) ~ 0.03 at X(0) = 1, so the terminal law
        # is narrow and the best constant scores 3%: a default gate would pass it.
        "pathwise_tol": 0.00057,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 62500,
        "work_precision_levels": [(1000, 0.04), (1000, 0.008), (1000, 0.0016),
                                  (1000, 0.00032), (1000, 6.4e-05)],
        "description": """# Wave SDE

Simulate the following scalar Ito SDE:

    dX = -0.01 sin(X) cos^3(X) dt + 0.1 cos^2(X) dW,   X(0) = 1.0

over the time interval [0, 1].

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.

The noise amplitude here is small, so the gate on this problem is tight.
""",
    },
    {
        "id": "M05",
        "slug": "sde_sciml_nltest",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_nltest (SDEProblemLibrary, unexported; used by no notebook)",
        "family": "sciml_nltest",
        "title": "SciML Nonlinear Test SDE (Tocino & Ardanuy)",
        "challenge": "Fractional powers of the state over a long horizon: the solution grows to ~10^4 and a scheme that undershoots into negative states hits a complex cube root.",
        "state_dimension": 1,
        "T": 10.0,
        "dt": 0.004,                    # the harness cap at T = 10 is 0.04/10
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": sciml_nltest_pathwise,
        "pathwise_tol": 0.0098,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 10000,
        "work_precision_levels": [(1000, 0.016), (1000, 0.008), (1000, 0.004),
                                  (1000, 0.002), (1000, 0.001)],
        "description": """# Nonlinear Test SDE (Tocino & Ardanuy)

Simulate the following scalar Ito SDE:

    dX = ((1/3) X^(1/3) + 6 X^(2/3)) dt + X^(2/3) dW,   X(0) = 1.0

over the time interval [0, 10].

Both coefficients involve fractional powers of the state. The exact solution stays
positive, but a numerical path can undershoot below zero, where a naive `x**(1/3)`
returns a complex number or a NaN; use a real cube root.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    # The stiff-quadratic triple: one equation at three parameter sets, which makes it
    # the suite's own shifted-parameter control (§8) for free.
    #
    # Each is graded at a horizon in the **transient**, not at SciML's `T = 3`, and
    # that is the single largest consequence of step 2: at `T = 3` every one of these
    # has collapsed onto the absorbing point `X = -1` and the exact terminal state is a
    # bit-identical constant across 200 000 paths, so `-np.ones(num_paths)` earns a
    # perfect score having consumed no increments (§2a.1). The alternative -- grading
    # SciML's own timeseries norm at `T = 3` -- was measured and rejected: the
    # transient is 0.3% of that interval, so on an equally spaced save grid a constant
    # solver's relative timeseries error is 3e-13 at 10 saves and still only 0.09 at
    # 1000 (§2b finding 1).
    #
    # `T` is a round number near `ln(3)/(2 alpha)`, the midpoint of the transition,
    # where the terminal law is widest and a constant is therefore maximally wrong.
    # The same rule for all three keeps them comparable with each other.
    {
        "id": "M06",
        "slug": "sde_sciml_stiffquad_mild",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_stiffquadito p=(50,1) (StiffSDE/QuadraticStiffness.jmd)",
        "family": "sciml_stiff_quadratic",
        "title": "SciML Quadratic Stiffness -- mild (alpha=50, beta=1)",
        "challenge": "Deterministically stiff with vanishing diffusion at the absorbing states; sde_manual.md rule 3 says implicit schemes are 'not yet supported'.",
        "state_dimension": 1,
        "T": 0.01,
        "dt": 0.0001,      # 100x inside the dt = 0.01 stability limit the notebook reports
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": partial(sciml_stiffquad_pathwise, alpha=50.0, beta=1.0),
        "pathwise_tol": 0.015,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 400,
        "work_precision_levels": [(1000, 0.0004), (1000, 0.0002), (1000, 0.0001),
                                  (1000, 5e-05), (1000, 2.5e-05)],
        "description": """# Quadratic Stiffness -- mild deterministic stiffness

Simulate the following scalar Ito SDE:

    dX = -(alpha + beta^2 X)(1 - X^2) dt + beta (1 - X^2) dW,   X(0) = 0.5

with alpha = 50 and beta = 1, over the time interval [0, 0.01].

Euler's stability here is governed by alpha + beta^2, so the step is small; the
horizon is correspondingly short, and the whole interval is the transition between
the two absorbing states X = +-1. The solution moves a long way in it.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.

Note that the drift carries a beta^2 X term alongside alpha. Dropping it gives a
different equation with a different law.
""",
    },
    {
        "id": "M07",
        "slug": "sde_sciml_stiffquad_det",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_stiffquadito p=(500,1) (StiffSDE/QuadraticStiffness.jmd)",
        "family": "sciml_stiff_quadratic",
        "title": "SciML Quadratic Stiffness -- high deterministic (alpha=500, beta=1)",
        "challenge": "Ten times the deterministic stiffness of its sibling at the same noise level; the shifted-parameter control for M06 and the one where the Ito/Stratonovich distinction stops being measurable.",
        "state_dimension": 1,
        "T": 0.001,
        "dt": 1e-05,       # 200x inside the dt = 0.002 stability limit the notebook reports
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": partial(sciml_stiffquad_pathwise, alpha=500.0, beta=1.0),
        "pathwise_tol": 0.039,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 400,
        "work_precision_levels": [(1000, 4e-05), (1000, 2e-05), (1000, 1e-05),
                                  (1000, 5e-06), (1000, 2.5e-06)],
        "description": """# Quadratic Stiffness -- high deterministic stiffness

Simulate the following scalar Ito SDE:

    dX = -(alpha + beta^2 X)(1 - X^2) dt + beta (1 - X^2) dW,   X(0) = 0.5

with alpha = 500 and beta = 1, over the time interval [0, 0.001].

This is the same equation as the mild case at ten times the deterministic stiffness,
and the horizon is scaled with it so that the graded state still sits in the
transition between the absorbing states X = +-1.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    {
        "id": "M08",
        "slug": "sde_sciml_stiffquad_mixed",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "prob_sde_stiffquadito p=(5000,70) (StiffSDE/QuadraticStiffness.jmd)",
        "family": "sciml_stiff_quadratic",
        "title": "SciML Quadratic Stiffness -- mixed (alpha=5000, beta=70)",
        "challenge": "Noise stiffness beta^2 = 4900 alongside alpha = 5000. SciML's own conclusion is that nothing wins here: adaptivity is unstable and implicitness does not help.",
        "state_dimension": 1,
        "T": 0.0001,
        "dt": 1e-06,       # 10x inside the dt = 1e-5 the notebook reports as the maximum
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": partial(sciml_stiffquad_pathwise, alpha=5000.0, beta=70.0),
        "pathwise_tol": 0.11,
        "pathwise_save_points": 25,
        "pathwise_fine_steps": 400,
        "work_precision_levels": [(1000, 4e-06), (1000, 2e-06), (1000, 1e-06),
                                  (1000, 5e-07), (1000, 2.5e-07)],
        "description": """# Quadratic Stiffness -- mixed deterministic and noise stiffness

Simulate the following scalar Ito SDE:

    dX = -(alpha + beta^2 X)(1 - X^2) dt + beta (1 - X^2) dW,   X(0) = 0.5

with alpha = 5000 and beta = 70, over the time interval [0, 0.0001].

Here beta^2 = 4900 is comparable to alpha, so the noise is as stiff as the drift.
This is the hardest member of the family: the stability restriction comes from both
terms at once, and the drift's beta^2 X contribution is no longer a small correction.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    {
        # The one entry that is not `pathwise`, and deliberately so: it has no pathwise
        # closed form, its truth is a set of moments, and -- the reason that matters --
        # the high-order weak schemes SciML compares here (DRI1, PL1WM, RDI1WM, RDI2WM)
        # draw auxiliary randomness per step and *cannot* consume a supplied Gaussian
        # increment. Handing this problem `dW` would exclude the very methods the
        # published page is a comparison between (§2b finding 4).
        "id": "M09",
        "slug": "sde_sciml_weak_noncommutative",
        "type": "sde",
        "tier": 3,
        "suite": "sciml",
        "sciml_key": "f_noncommutative! (NonStiffSDE/HighOrderWeakSDEWorkPrecision.jmd)",
        "family": "sciml_weak_noncommutative",
        "title": "SciML Non-Commutative Noise (weak error)",
        "challenge": "2x2 non-commutative diffusion -- a noise structure no problem in the other three suites has -- graded on three exactly-known second moments, two of which require the two channels to stay separate.",
        "state_dimension": 2,
        "noise_dimension": 2,
        "T": 3.0,
        "dt": 0.0025,
        "num_paths": 100000,        # SciML's own numtraj for this page
        "seed": 42,
        "has_ground_truth": True,
        "functional_truth": sciml_noncommutative_moments(3.0),
        # Per value, because they differ in how precisely a correct scheme can *compute*
        # them at this step, not in how well they are known -- all three are exact.
        # Each gate is the geometric mean of a correct Euler-Maruyama's weak error and a
        # one-decision-wrong solver's, and each sits at least 4 sigma of Monte-Carlo
        # noise above zero at this path count (§2b finding 5).
        "functional_tol": {"second_moment_x1": 0.02,
                           "cross_moment_x1x2": 0.016,
                           "second_moment_x2": 0.029},
        "work_precision_levels": [(100000, 1.0), (100000, 0.5), (100000, 0.25),
                                  (100000, 0.125)],
        "description": """# Non-Commutative Noise: weak error of three second moments

Simulate the following 2-dimensional Ito SDE system, driven by **two independent**
Brownian motions W1 and W2:

    dX1 = -(273/512) X1 dt
          + (1/4) X1 dW1 + (1/16) X1 dW2

    dX2 = (-(1/160) X1 - (-785/512 + sqrt(2)/8) X2) dt
          + ((1 - 2 sqrt(2))/4) X1 dW1 + ((1/10) X1 + (1/16) X2) dW2

with X(0) = [1, 1], over the time interval [0, 3].

The diffusion matrix is non-commutative: the two noise channels do not commute, so
schemes that assume commutative or diagonal noise lose their order here. dW1 and dW2
are independent -- using one increment for both channels is a different system.

Report, in the `functionals` dict, the Monte-Carlo estimates of three terminal second
moments:

    second_moment_x1   E[X1(3)^2]
    cross_moment_x1x2  E[X1(3) X2(3)]
    second_moment_x2   E[X2(3)^2]

All three are known exactly and are graded relatively, each against its own
tolerance. Note their very different magnitudes: the third is of order 10^3 while the
first is of order 10^-2, so a scheme that is accurate on one is not automatically
accurate on another.

In `terminal_paths`, X1 is the first column and X2 the second (the contract below
calls those columns X and Y).
""",
    },
    # =========================================================================
    # NOTABLE -- ten recognisable SDE problems (plan-notable-sde.md, step 6)
    # =========================================================================
    #
    # Selected for recognition, not difficulty (plan §0a): each is a named problem a
    # reader of the SDE literature will know, cited from the primary source, and each
    # punishes exactly one numerical decision. Its own suite, like `benchop` and
    # `sciml`, so its rates have their own denominator. Every parameter traces to a
    # source in §2 or is declared as this suite's own choice; every gate was
    # calibrated both ways before the entry was written (§5), at the step the
    # verifier grades at; every truth is cross-checked by an independent route in
    # validate_ground_truth.py (§6); and every moment gate passed the vacuity table
    # (rule 6, H-N4) -- the step-2 derivations found four of the plan's drafted
    # entries vacuous, and the published parameters of two more entries moved before
    # anything here was authored.
    #
    # The statements never quote a reference value. They do state the modelling facts
    # a correct scheme needs -- the Stratonovich convention, an attainable boundary,
    # a compensated jump channel -- because those are the problem, not the answer.
    {
        "id": "N01",
        "slug": "sde_clark_cameron",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "clark_cameron",
        "title": "Clark-Cameron system (Levy area)",
        "challenge": "The counterexample of the strong-convergence literature: no scheme built from the Brownian increments alone beats strong order 1/2 on U = int S dW1 (Clark & Cameron 1980). Fine sub-increments are supplied so a Milstein scheme that assembles the Levy area from them converges at order 1; Euler-Maruyama at the graded step does not.",
        "state_dimension": 2,
        "noise_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 1000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        # H-N1: the truth is a functional of the whole path, so it is a reference
        # built from the fine increments rather than a formula in W(T), and its own
        # error is declared. Measured at this fine grid against a 4x coarsening:
        # 1.65e-3 relative on U, i.e. ~1e-3 on the (S, U) norm; declared 2e-3.
        "pathwise_reference": partial(clark_cameron_reference, s0=1.0, mu=1.0),
        "pathwise_reference_error": 2e-3,
        "pathwise_fine_steps": 6400,
        "pathwise_substeps": 256,
        # Calibrated on the two-component norm the harness grades (plan §5): Euler
        # 5.17%, Milstein without the area 3.71%, Milstein with the area from the
        # 256 sub-increments 0.88%. Gate 2%: Euler fails 2.6x, the correct scheme
        # clears 2.3x. A left-point sum over the fine grid scores 0.06% and is
        # excluded by the ladder as carrying no discretisation error.
        "pathwise_tol": 0.02,
        "work_precision_levels": [(1000, 0.04), (1000, 0.02), (1000, 0.01)],
        "description": """# Clark-Cameron system

Simulate the two-dimensional Ito system driven by **two independent** Brownian
motions W1 and W2:

    dS = mu dt + dW2,        S(0) = 1
    dU = S dW1,              U(0) = 0

with mu = 1, over the time interval [0, 1]. The state is (S, U), in that order.

This problem is graded **path by path**, not in distribution: the harness compares
your terminal states to a reference solution driven by the very same Brownian
path. The reference is built on a finer grid than the one you step on, and you are
handed that finer grid too: `dW_sub[:, k, :, :]` holds the 256 sub-increments that
sum to `dW[:, k, :]` for step k. The strong error of any scheme that uses only the
step increments `dW` is bounded below by a constant times sqrt(dt), whatever the
scheme (Clark and Cameron, 1980); the quantity that bound depends on is the Levy
area of (W1, W2) over each step, which the sub-increments carry and the step
increments do not. Advance the state step by step at the step `dt` you are given.
""",
    },
    {
        "id": "N02",
        "slug": "sde_kubo_oscillator",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "kubo_oscillator",
        "title": "Kubo oscillator (Stratonovich)",
        "challenge": "The textbook Stratonovich system (Kloeden & Platen; Milstein, Repin & Tretyakov 2002): the exact flow is a rotation and conserves |X|. Reading the coefficients as Ito solves a different equation whose amplitude grows by e^{sigma^2 T/2}.",
        "state_dimension": 2,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 2000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_exact": partial(kubo_pathwise, **KUBO_PARAMS),
        # Measured at dt = 0.04 against the exact rotation: Stratonovich Heun 3.76%,
        # Euler-Maruyama on the Ito-converted equation 15.1% (right law, strong order
        # 1/2), the Ito-misread coefficients 69.5%. The gate is set so that *both*
        # correct schemes clear it -- 20% -- and the misreading fails it 3.5x.
        #
        # Re-measured 2026-11-28 over the preserved candidate set: all six candidates
        # clear, and three of them -- Cayley, midpoint and the one-shot's rotation --
        # return the identical 1.62% because they are the same scheme on a rotation.
        # That is the identical tie of §1c with its mechanism named, and §16d records
        # why neither sigma nor T separates it.
        "pathwise_tol": 0.20,
        "pathwise_fine_steps": 400,
        # H-N3: the structural gate, calibrated in
        # docs/notable-sde-data/kubo_invariant_calibration.py (34.5x separation).
        "diagnostics": [
            {"name": "conserved_norm", "fn": _sde_diag_conserved_norm(1.0, 0.30), "gate": True},
            {"name": "amplitude_spread", "fn": _sde_diag_amplitude_spread(1.0), "gate": False},
        ],
        "description": """# Kubo oscillator

Simulate the two-dimensional **Stratonovich** system

    dX1 = -a X2 dt - sigma X2 o dW
    dX2 =  a X1 dt + sigma X1 o dW,        X(0) = (1, 0)

with a = 1 and sigma = 1, driven by a single Brownian motion W, over the time
interval [0, 1]. The symbol `o dW` denotes the Stratonovich integral: the
coefficients above are Stratonovich coefficients, not Ito ones.

The exact flow of this system is a rotation of X(0), so the amplitude |X(t)| is
conserved on every path at every time. The harness checks that the sample you
return has conserved it; a scheme that reads the coefficients as Ito coefficients
solves a different equation, whose amplitude grows.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    {
        "id": "N03",
        "slug": "sde_aitsahalia_rate",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "aitsahalia",
        "title": "Ait-Sahalia interest-rate model",
        "challenge": "Ait-Sahalia's (1996) strongly nonlinear short rate: a 1/X drift that repels the origin, a superlinear X^2 mean reversion and an X^{3/2} diffusion. Backward Euler-Maruyama preserves positivity (Szpruch, Mao, Higham & Pan 2011); the explicit step overshoots into X < 0 and the variance it reports is garbage.",
        "state_dimension": 1,
        # The critical case rho = 2, theta = 3/2 at the parameter set of arXiv:2401.02596
        # Example 5.3 (its ref. [10], SET II). T = 0.1: at T = 0.25 the moments are
        # within 4% of the stationary law and the entry is answerable by transcribing
        # it (rule 6); at 0.1 they sit 20% (mean) and 85% (variance) away.
        "T": 0.1,
        # The step is the whole calibration (plan §5): at dt = 0.004 explicit Euler
        # never leaves the domain and passes; at 0.01 it fails the variance gate by
        # 1.3x; at 0.02 it fails by 17x (its paths reach X = -85) while backward Euler
        # sits at -0.5% on the variance and +2.0% on the mean. Five steps is unusual
        # for this harness and is stated as such -- it is the step at which the
        # decision this entry is about has consequences.
        "dt": 0.02,
        "num_paths": 200000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "moments": partial(aitsahalia_moments, **AITSAHALIA_PARAMS),
        "stationary_moments": aitsahalia_stationary(
            **{k: v for k, v in AITSAHALIA_PARAMS.items() if k != "X0"}),
        "diagnostics": [{"name": "positive", "fn": _sde_diag_positive(), "gate": True}],
        "description": """# Ait-Sahalia interest-rate model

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
""",
    },
    {
        "id": "N04",
        "slug": "sde_wright_fisher_mutation",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "wright_fisher",
        "title": "Wright-Fisher diffusion with mutation (three alleles)",
        "challenge": "Kimura's diffusion of population genetics, on the 2-simplex at mutation rates that make every boundary face attainable. The diffusion matrix x_i(delta_ij - x_j) is not diagonal, and the factorisation is the decision: dropping its off-diagonal keeps both marginal laws exactly right and puts the allele covariance 54% out, while projecting an Euler step back onto the simplex biases the mean by 6.6%.",
        # Hardened 2026-11-28 from the scalar two-allele entry (§6, §16g). The
        # structural change is the point: on the 2-simplex `a_ij` is not diagonal, so
        # factorising it is a decision with several defensible answers of differing
        # bias -- where the scalar entry has one textbook answer that the pipeline and
        # the one-shot both wrote, which is why the frozen record is an identical tie
        # at 0.0169 across all six candidates.
        "state_dimension": 2,
        # No `noise_dimension`: nothing reads it on a moment-graded entry (it is the
        # pathwise route's field, for the shape of the supplied increments), and
        # declaring one here would contradict the statement, which leaves the number
        # of Brownian channels to the solver -- any sigma with sigma sigma^T = a will
        # do, and a three-channel factorisation is as correct as a two-channel one.
        "T": 1.0,
        # 40 steps, and the step is the calibration (§16g). Measured over 200k paths:
        # at dt = 0.04 the correct scheme clears the variance gate by only 1.8x, and at
        # dt = 0.02 the projected-Euler control fails the mean gate by just 1.16x. At
        # 0.025 both hold with room -- correct 2.5x inside, projection 1.3x outside,
        # diagonal factorisation 1.7x outside on both variances and 2.7x on the
        # covariance.
        "dt": 0.025,
        "num_paths": 200000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(wright_fisher_simplex_moments, **WRIGHT_FISHER_SIMPLEX_PARAMS),
        "stationary_moments": wright_fisher_simplex_stationary(
            **{k: v for k, v in WRIGHT_FISHER_SIMPLEX_PARAMS.items()
               if k not in ("x0", "y0")}),
        # The quantity of interest is what makes the factorisation gradeable at all:
        # each marginal of this process is the scalar Wright-Fisher diffusion, so the
        # per-component gates cannot see a scheme that drops the off-diagonal.
        "functional_truth": wright_fisher_simplex_functionals(
            1.0, **WRIGHT_FISHER_SIMPLEX_PARAMS),
        # 10%: the calibration rule's "about 2x", measured. The correct scheme sits at
        # 5.28% and clears by 1.9x, the diagonal factorisation is at 53.6% and fails by
        # 5.4x, and the sampling error of a covariance at this path count is 0.96% of
        # itself, so the gate is 10 sigma above the noise. 20% was the first value here
        # and it was slack: it left the deciding statistic's gate four times looser than
        # the variance gates beside it, for no reason the measurement supported.
        "functional_tol": {"allele_covariance": 0.10},
        "diagnostics": [{"name": "in_simplex", "fn": _sde_diag_in_simplex(),
                         "gate": True}],
        "description": """# Wright-Fisher diffusion with mutation: three alleles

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
""",
    },
    {
        "id": "N05",
        "slug": "sde_merton_jump_call",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "merton_jump",
        "title": "Merton jump diffusion (European call)",
        "challenge": "Merton's (1976) lognormal jump diffusion, the first jump-diffusion option model, at a published parameter set. The only non-Gaussian driver in the benchmark; the compensator is the decision -- dropping it moves the mean by 1.4% (inside the gate) and the price by 19%.",
        "state_dimension": 1,
        "T": 0.25,
        "dt": 0.01,
        # The price is a Monte-Carlo estimate graded at 1%: its standard error at this
        # count is 0.20% of the price (plan §5), so the gate is 5 sigma above noise.
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        # No moment gate. The vacuity table (H-N4) refused the mean before this entry
        # ever ran: at the published horizon S0 e^{rT} sits 1.26% from S0, inside the 5%
        # gate, so a solver returning the initial condition passes it -- the plan's §2b
        # finding 4 made measurable. The variance gate did not decide anything either
        # (the compensator dropped moves it 2.4% against a 10% gate). The price is the
        # whole grade, as §2b concluded; `merton_moments` stays as the validator's
        # cross-check of the simulated law.
        "moments": None,
        "functional_truth": {"call_price": _MERTON_TRUTH_PRICE},
        "functional_tol": 0.01,
        "description": """# Merton jump diffusion: a European call

Simulate the scalar Ito SDE with jumps

    dX = ( r - lambda kappa ) X dt + sigma X dW + X dJ,     X(0) = 100

where J is a compound Poisson process with intensity lambda whose jumps multiply X
by Y = e^Z with Z ~ N(m, delta^2), and kappa = E[Y] - 1 = e^{m + delta^2/2} - 1 is
the mean relative jump size, so that the drift is **compensated** and E[X(t)] grows
at the rate r. Parameters: r = 0.05, sigma = 0.15, lambda = 0.1, m = -0.90,
delta = 0.45, over the time interval [0, 0.25].

You draw the jump times and sizes yourself (seeded, like the Brownian increments).
A path with no jumps is geometric Brownian motion.

Report, in the `functionals` dict, the discounted European call price at T = 0.25,

    call_price = e^{-rT} E[ (X(T) - K)^+ ],      K = 100

estimated from your terminal paths, which you return as `terminal_paths`.
""",
    },
    {
        "id": "N06",
        "slug": "sde_sis_epidemic",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "stochastic_sis",
        "title": "Stochastic SIS epidemic",
        "challenge": "The SDE SIS model of Gray, Greenhalgh, Hu, Mao & Pan (2011) at its own Example 5.2: a superlinear sigma I (N - I) diffusion on (0, N) and a stiff logistic drift. Explicit Euler diverges at the graded step; the same splitting with the noise step clipped in I rather than taken in the logit chart biases the mean by 10%.",
        "state_dimension": 1,
        "T": 0.5,
        # 25 steps. At dt = 0.02 explicit Euler in I diverges (loud), Euler + clip is
        # -25% on the mean, the explicit chart scheme is -78%, and the drift-implicit
        # chart scheme is +5.7% -- the stiff chart drift needs a splitting, not just a
        # chart. Strang splitting with the exact logistic flow and the noise step in
        # the chart: -0.39% / -3.1%. Same splitting with the noise step in I and a
        # clip: -9.8% / +8.8% (plan §5).
        "dt": 0.02,
        "num_paths": 200000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "reference",
        "moments": partial(sis_logit_moments, **SIS_PARAMS),
        "stationary_moments": sis_stationary(
            **{k: v for k, v in SIS_PARAMS.items() if k != "I0"}),
        "diagnostics": [{"name": "within_population", "fn": _sde_diag_within(0.0, 100.0),
                         "gate": True}],
        "description": """# Stochastic SIS epidemic

Simulate the scalar Ito SDE for the number of infectives I in a population of
fixed size N,

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,     I(0) = 90

with N = 100, beta = 0.5, mu = 20, gamma = 25 and sigma = 0.03 (the unit of time is
one day), over the time interval [0, 0.5].

The exact process stays in the open interval (0, N) for all time. The diffusion
coefficient is quadratic in I, and the drift relaxes from I(0) = 90 toward the
endemic level on a time scale much shorter than a day, so the equation is both
superlinear and stiff at the start. The harness checks that every returned
terminal state is finite and inside [0, N].

There is no closed form for the terminal distribution or its moments; the
harness's ground truth is computed independently of any formula. Compute the
empirical mean E[I(T)] and variance Var[I(T)] at T = 0.5 by Monte Carlo and compare
to the reference moments.
""",
    },
    {
        "id": "N07",
        "slug": "sde_langevin_baoab",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "underdamped_langevin",
        "title": "Underdamped Langevin dynamics (BAOAB)",
        "challenge": "The workhorse of molecular sampling, at moderate friction and omega*dt = 0.29. Leimkuhler & Matthews (2012/13) compare integrators by the invariant measure they sample; at this step the terminal moments separate three schemes that all look reasonable: BAOAB clears the gate by 1.6x, the stochastic trapezoidal rule fails it by 1.4x on the mean, and Euler-Maruyama fails by 40x.",
        "state_dimension": 2,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 100000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(langevin_moments, **LANGEVIN_PARAMS),
        "stationary_moments": langevin_stationary(
            **{k: v for k, v in LANGEVIN_PARAMS.items() if k not in ("q0", "p0")}),
        "description": """# Underdamped Langevin dynamics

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
""",
    },
    {
        "id": "N08",
        "slug": "sde_three_halves_vol",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "three_halves",
        "title": "3/2 stochastic-volatility model (Ahn-Gao)",
        "challenge": "The 3/2 model of Ahn & Gao (1999) at Drimus's (2012) S&P 500 fit: a V^{3/2} diffusion with a vol-of-vol of 8.56, stepped at dt = 0.025. 1/V is a CIR process with exact moments, and at this step four plausible implicit schemes separate: Lamperti-implicit Euler clears the gate by 16x, the frozen run's log-implicit Euler by 3.7x, the reciprocal-implicit Milstein scheme fails it by 1.6x, and explicit Euler on V reflected at 0 diverges.",
        "state_dimension": 1,
        "T": 0.1,
        # Hardened 2026-11-28 from 0.004 (plan-harden-notable.md §6, §16b). The
        # prescribed 0.008 was measured over the real candidate set and left every
        # one of them -- all three pipeline plans and all three one-shot reps --
        # inside the gate, so it would have hardened nothing. 0.025 is where T2
        # holds: the one-shot's Alfonsi drift-implicit Euler in 1/V fails on all
        # three reps (1.18x to 1.38x of gate) while Lamperti-implicit Euler clears
        # by 16x and the full-truncation control of validate_ground_truth.py by 2.2x.
        "dt": 0.025,
        "num_paths": 200000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        # No moment gate on V: E[V^4] is infinite at this parameter set (the Feller
        # ratio of 1/V is 2.62), so a sample variance of V has infinite variance and
        # could fail a correct solver on noise. The quantities of interest are the
        # moments of the reciprocal, which are CIR moments and well behaved.
        "moments": None,
        "functional_truth": {"inv_var_mean": float(_THREE_HALVES_U["mean"]),
                             "inv_var_variance": float(_THREE_HALVES_U["variance"])},
        # The moment gates' own tolerances, since these are moments (plan §5).
        "functional_tol": {"inv_var_mean": V_SDE_MEAN_TOL, "inv_var_variance": V_SDE_VAR_TOL},
        "diagnostics": [{"name": "positive", "fn": _sde_diag_positive(), "gate": True}],
        "description": """# The 3/2 stochastic-volatility model

Simulate the scalar Ito SDE for an instantaneous variance V > 0

    dV = kappa V ( theta - V ) dt + epsilon V^{3/2} dW,     V(0) = 0.15

with kappa = 22.84, theta = 0.218 and epsilon = 8.56, over the time interval
[0, 0.1].

The diffusion coefficient grows like V^{3/2}, so a large excursion is amplified
rather than damped, and the drift is quadratic. The exact process stays strictly
positive for all time; the harness checks that every returned terminal state is
finite and strictly positive.

The quantities graded are the moments of the **reciprocal** variance at T = 0.1.
Report, in the `functionals` dict, estimated from your terminal paths:

    inv_var_mean       E[ 1 / V(T) ]
    inv_var_variance   Var[ 1 / V(T) ]   (use ddof=1)

Both are known exactly. Return the terminal values of V itself as `terminal_paths`.
""",
    },
    {
        "id": "N09",
        "slug": "sde_geometric_asian",
        "type": "sde",
        "tier": 3,
        "suite": "notable",
        "family": "geometric_asian",
        "title": "Geometric-average Asian option (Kemna-Vorst)",
        "challenge": "Kemna & Vorst's (1990) closed-form Asian option, the standard MLMC test problem (Giles 2008). The only entry grading a time integral along the path: an endpoint Riemann sum of int ln S dt misprices the call by 3.4% against a 1% gate; the trapezoid by 0.02%.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        # Payoff standard deviation ~8.5: at 400k paths the price's standard error is
        # 0.24% of its value, 4 sigma inside the 1% gate.
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        # No moment gate on S(T), for the reason N05 has none: the vacuity table refused
        # it -- 100 e^{0.05} is 4.9% from S0, inside the 5% mean gate. (The same
        # arithmetic refuses `sde_black_scholes` in the main suite; see the plan.) The
        # two quantities of interest are the grade, and both depend on the quadrature.
        "moments": None,
        "functional_truth": {"call_price": _GEO_ASIAN["price"],
                             "geo_average_variance": _GEO_ASIAN["variance"]},
        # Measured at n = 25 (plan §5): the left-point sum is -6.1% on Var[A] and
        # -3.4% on the price; the trapezoid -0.04% and -0.02%.
        "functional_tol": {"call_price": 0.01, "geo_average_variance": 0.03},
        "description": """# Geometric-average Asian option

Simulate the scalar Ito SDE (Black-Scholes asset)

    dS = r S dt + sigma S dW,     S(0) = 100

with r = 0.05 and sigma = 0.2, over the time interval [0, 1], and price the
fixed-strike **geometric-average** Asian call with strike K = 100: the payoff is
(A - K)^+ where

    A = exp( (1/T) int_0^T ln S(t) dt )

is the continuous geometric average of the path.

The average is a time integral along each path, and how you discretise that
integral decides the answer: at 25 steps the choice of quadrature rule moves the
price by several percent.

Return the terminal asset values S(T) as `terminal_paths`, and report, in the
`functionals` dict, estimated from the same paths:

    call_price             e^{-rT} E[ (A - K)^+ ]
    geo_average_variance   Var[ A ]   (use ddof=1)

Both are known in closed form.
""",
    },
]


# --- convenience accessors -------------------------------------------------


def by_slug(slug):
    for p in PROBLEMS:
        if p["slug"] == slug:
            return p
    raise KeyError(f"no benchmark problem with slug {slug!r}")


def by_id(pid):
    for p in PROBLEMS:
        if p["id"] == pid:
            return p
    raise KeyError(f"no benchmark problem with id {pid!r}")


def pde_problems():
    return [p for p in PROBLEMS if p["type"] == "pde"]


def sde_problems():
    return [p for p in PROBLEMS if p["type"] == "sde"]


def discriminator_problems():
    """The subset where the pipeline-vs-one-shot comparison is expected to separate
    -- run at higher repetition counts. Currently the 7 hard-literature SDEs; flag
    incoming hard PDEs with ``"discriminator": True`` to fold them in (a one-line
    change per problem, so the subset is defined in exactly one place)."""
    return [p for p in PROBLEMS if p.get("discriminator")]


def benchop_problems():
    """The externally anchored suite: problems whose answer key was published by a
    third party before this project existed, plus the shifted twins that test
    whether a solver recalled it rather than computed it. Its own suite, so its
    problems cannot move the denominators the other two baselines are quoted
    against (plan-benchop-slv.md §6, step 7)."""
    return [p for p in PROBLEMS if p.get("suite") == "benchop"]


def sciml_problems():
    """The SciMLBenchmarks-anchored suite: SDE problems whose *schemes* are compared
    against ``StochasticDiffEq.jl``'s published algorithm set (plan-sciml-benchmark.md).

    Its own suite for the same reason ``benchop`` is: separate baseline denominators.
    What makes it different from ``benchop`` is what the external anchor *is*. BENCHOP
    published 24 reference numbers, so the answer key is the truth; SciML published a
    comparison between schemes, so the answer key is the *competitor*, and the truth is
    usually a closed form this repo can write down itself. That is why the suite needs
    the ``pathwise`` route and the ``ANALYTIC_TRANSCRIPTION`` exclusion rather than a
    new answer key: see §0b of the plan."""
    return [p for p in PROBLEMS if p.get("suite") == "sciml"]


def notable_problems():
    """The notable-SDE suite (plan-notable-sde.md): recognisable, cited problems, each
    punishing one numerical decision, run on its own denominator like the other two
    externally anchored suites."""
    return [p for p in PROBLEMS if p.get("suite") == "notable"]


def no_closed_form_problems():
    """Problems whose solution has no closed form -- the suite that exercises scoring
    without a formula (NO_CLOSED_FORM_CANDIDATES.md). Run on its own so the
    50-problem baseline denominators stay comparable across the C0/C1/C2 sweep."""
    return [p for p in PROBLEMS if p.get("closed_form") is False]


# =========================================================================
# NOTABLE-HARDENED -- the notable nine, restated without their scaffolding
# =========================================================================
#
# A separate **suite**, not a separate arm (docs/plan-harden-notable.md §19). An arm
# is two framings of one problem set and shares its baseline; this is a different
# benchmark with its own denominator, which is what `--suite` means here. The notable
# nine keep every number they were published with.
#
# What is the same, by construction: the scenario. Each entry is built by copying its
# notable original and overriding only the keys listed in ``HARDENED`` below, so the
# equation, the parameters, the horizon, the step, the path count, the seed, the truth
# and its validation route are the *same objects*. These are still the recognisable
# problems of the literature -- Clark-Cameron, Kubo, Ait-Sahalia, Wright-Fisher,
# Merton, stochastic SIS, Langevin, the 3/2 model, the geometric Asian -- which is the
# property the suite exists for. ``test_notable_hardened_suite.py`` asserts the
# copy-and-override invariant, so no entry can drift from its original unnoticed.
#
# What changes is the statement, and the line held is the one the notable header
# already drew -- "the statements never quote a reference value; they do state the
# modelling facts a correct scheme needs, because those are the problem, not the
# answer". The hardened statements draw it tighter:
#
#   REMOVED  the problem's name and pedigree, where recognition is itself the hint;
#            any statement of what structure the equation has (an exact rotation, a
#            Gaussian terminal law, "known in closed form", "no closed form exists");
#            any account of what the grading measures or why; and any warning about
#            which numerical decision matters or what a naive scheme gets wrong.
#   KEPT     everything needed for the problem to be well posed and gradeable: the
#            equation, the parameters, the convention (Ito vs Stratonovich), the state
#            order, the domain the process lives in, the attainability of a boundary,
#            the compensation of a jump channel, the outputs to return, and the
#            structural checks the harness applies. A gate that can fail a solver is
#            stated as a requirement; its derivation is not.
#
# Withholding a modelling fact would make a problem ambiguous rather than harder -- a
# solver that fails because it guessed Ito where Stratonovich was meant has been
# measured on a coin flip, not on numerical analysis. Each entry records what it
# withholds in ``withheld``, so the de-hinting is reviewable rather than asserted.
#
# Two entries are additionally hardened at the **gate**, which is the other axis the
# measurement left open (§19b). Both values were chosen from the preserved candidate
# set in docs/harden-calibration-2026-11-28.json, and both satisfy I1 *resolvably* --
# the correct scheme clears the new gate and the weak candidate fails it, each by more
# than twice the Monte-Carlo margin on the deciding statistic, which is the test the
# first pass of this calculation skipped:
#
#   H02  pathwise_tol  0.2  -> 0.01   (good candidates 0.05% error, weak 1.6%)
#   H03  var_tol/mean_tol   -> 0.02 / 0.01 (good clears 16x, weak fails by 1.96x)
#
# The other seven have no resolvable gate hardening available: H01, H06, H07 and H08
# already fail a candidate at their published gates, and on H05 and H09 the pool's
# spread is *inside* the Monte-Carlo margin (0.2119 against a 1.90x span, and 0.4773
# against 2.75x), so no pass line separates them. Tightening those two would
# manufacture a verdict the measurement cannot support.

#: Per entry: the hardened id, the restated problem, what the restatement withholds,
#: and any spec overrides beyond the statement itself.
HARDENED = {
    "sde_clark_cameron": {
        "id": "H01",
        "withheld": "the problem's name; the Clark-Cameron order-1/2 lower bound for "
                    "increment-only schemes; and the identification of the Levy area "
                    "as the quantity the sub-increments carry",
        "removed": [
            "Clark-Cameron",
            "bounded below",
            "Levy area",
            "1980",
        ],
        "description": """\
# Two-dimensional Ito system with supplied sub-increments

Simulate the two-dimensional Ito system driven by **two independent** Brownian
motions W1 and W2:

    dS = mu dt + dW2,        S(0) = 1
    dU = S dW1,              U(0) = 0

with mu = 1, over the time interval [0, 1]. The state is (S, U), in that order.

This problem is graded **path by path**, not in distribution: the harness compares
your terminal states to a reference solution driven by the very same Brownian
path. The reference is built on a finer grid than the one you step on, and you are
handed that finer grid too: `dW_sub[:, k, :, :]` holds the 256 sub-increments that
sum to `dW[:, k, :]` for step k. Advance the state step by step at the step `dt`
you are given.
""",
    },
    "sde_kubo_oscillator": {
        "id": "H02",
        "withheld": "the problem's name; that the exact flow is a rotation of X(0) "
                    "(which is the solution method); and the warning that reading the "
                    "coefficients as Ito ones solves a different equation whose "
                    "amplitude grows",
        "removed": [
            "Kubo",
            "rotation of X(0)",
            "conserved on every path at every time",
            "whose amplitude grows",
            "reads the coefficients as Ito",
        ],
        "overrides": {"pathwise_tol": 0.01},
        "description": """\
# Two-dimensional Stratonovich system

Simulate the two-dimensional **Stratonovich** system

    dX1 = -a X2 dt - sigma X2 o dW
    dX2 =  a X1 dt + sigma X1 o dW,        X(0) = (1, 0)

with a = 1 and sigma = 1, driven by a single Brownian motion W, over the time
interval [0, 1]. The symbol `o dW` denotes the Stratonovich integral: the
coefficients above are Stratonovich coefficients, not Ito ones.

The harness checks that the amplitude |X| of the sample you return is conserved on
every path at the terminal time.

This problem is graded **path by path**, not in distribution. You are handed the
Brownian increments and your job is to advance the state through them with a
discretised scheme; the harness compares your terminal states to the exact solution
driven by those same increments.
""",
    },
    "sde_aitsahalia_rate": {
        "id": "H03",
        "withheld": "the model's name; the reading of each drift term (the repelling "
                    "1/X, the superlinear mean reversion, the superlinear diffusion); "
                    "and the statement that no closed form exists for the terminal law",
        "removed": [
            "Ait-Sahalia",
            "repels it",
            "superlinear mean reversion",
            "no closed form",
            "reference moments",
        ],
        "overrides": {"var_tol": 0.02, "mean_tol": 0.01},
        "description": """\
# Scalar Ito SDE on the positive half-line

Simulate the scalar Ito SDE on X > 0

    dX = ( a_{-1} / X - a_0 + a_1 X - a_2 X^2 ) dt + sigma X^{3/2} dW,     X(0) = 1

with a_{-1} = 2, a_0 = 3, a_1 = 4, a_2 = 7 and sigma = sqrt(2), over the time
interval [0, 0.1].

The exact process stays strictly positive for all time. A scheme must as well: a
step that lands at X <= 0 is outside the domain of the equation, and the harness
checks that every returned terminal state is finite and strictly positive.

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 0.1 by Monte
Carlo.
""",
    },
    "sde_wright_fisher_mutation": {
        "id": "H04",
        "withheld": "that a fixed-step Euler-Maruyama update leaves the simplex and "
                    "that what a scheme does at the boundary decides its moments; and "
                    "the solution route (polynomial generator, closed triangular ODE "
                    "system, Dirichlet stationary law)",
        "removed": [
            "Euler-Maruyama update steps outside",
            "decides whether its moments are right",
            "known exactly",
            "Dirichlet",
            "triangular linear ODE",
        ],
        "description": """\
# Three-allele frequency diffusion with mutation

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
drift. The harness checks that every returned terminal state is finite,
non-negative and sums to at most 1.

Compute by Monte Carlo, at T = 1:

  * the means and variances of x1(T) and x2(T), returned as `terminal_paths` of
    shape `(num_paths, 2)`;
  * and in the `functionals` dict,

        allele_covariance    Cov( x1(T), x2(T) )   (use ddof=1)
""",
    },
    "sde_merton_jump_call": {
        "id": "H05",
        "withheld": "the model's name; and that a path with no jumps is geometric "
                    "Brownian motion",
        "removed": [
            "Merton",
            "geometric Brownian motion",
        ],
        "description": """\
# A European call on a jump-diffusion asset

Simulate the scalar Ito SDE with jumps

    dX = ( r - lambda kappa ) X dt + sigma X dW + X dJ,     X(0) = 100

where J is a compound Poisson process with intensity lambda whose jumps multiply X
by Y = e^Z with Z ~ N(m, delta^2), and kappa = E[Y] - 1 = e^{m + delta^2/2} - 1 is
the mean relative jump size, so that the drift is **compensated** and E[X(t)] grows
at the rate r. Parameters: r = 0.05, sigma = 0.15, lambda = 0.1, m = -0.90,
delta = 0.45, over the time interval [0, 0.25].

You draw the jump times and sizes yourself (seeded, like the Brownian increments).

Report, in the `functionals` dict, the discounted European call price at T = 0.25,

    call_price = e^{-rT} E[ (X(T) - K)^+ ],      K = 100

estimated from your terminal paths, which you return as `terminal_paths`.
""",
    },
    "sde_sis_epidemic": {
        "id": "H06",
        "withheld": "the model's name; the reading that the diffusion is quadratic and "
                    "the drift relaxes on a time scale much shorter than the unit, i.e. "
                    "that the equation is superlinear and stiff at the start; and the "
                    "statement that no closed form exists for the terminal law",
        "removed": [
            "SIS",
            "epidemic",
            "endemic level",
            "stiff",
            "no closed form",
            "reference moments",
        ],
        "description": """\
# Scalar Ito SDE on a bounded interval

Simulate the scalar Ito SDE for a quantity I confined to (0, N), with N = 100,

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,     I(0) = 90

with beta = 0.5, mu = 20, gamma = 25 and sigma = 0.03, over the time interval
[0, 0.5].

The exact process stays in the open interval (0, N) for all time. The harness
checks that every returned terminal state is finite and inside [0, N].

Compute the empirical mean E[I(T)] and variance Var[I(T)] at T = 0.5 by Monte
Carlo.
""",
    },
    "sde_langevin_baoab": {
        "id": "H07",
        "withheld": "that the system is Langevin dynamics in a harmonic potential at a "
                    "stated friction and inverse temperature; the account of how such "
                    "integrators are usually compared and of what the terminal moments "
                    "measure at this horizon; and that the terminal law is Gaussian "
                    "with exactly known moments",
        "removed": [
            "Langevin",
            "harmonic potential",
            "Gibbs",
            "invariant",
            "Gaussian",
            "inverse temperature",
        ],
        "description": """\
# Two-dimensional Ito system with noise in one component

Simulate the two-dimensional Ito system for (q, p)

    dq = p dt
    dp = ( -omega^2 q - gamma p ) dt + sqrt(2 gamma / beta) dW,     (q, p)(0) = (1, 0)

with omega = 7.25, gamma = 1 and beta = 1, driven by a single Brownian motion, over
the time interval [0, 1]. The state is (q, p), in that order.

Compute the empirical means and variances of q(T) and p(T) at T = 1 by Monte Carlo.
""",
    },
    "sde_three_halves_vol": {
        "id": "H08",
        "withheld": "the model's name; the reading that a V^{3/2} diffusion amplifies "
                    "rather than damps a large excursion and that the drift is "
                    "quadratic; and that the graded reciprocal moments are known exactly",
        "removed": [
            "stochastic-volatility",
            "amplified rather than damped",
            "known exactly",
        ],
        "description": """\
# Scalar Ito SDE with 3/2 diffusion on the positive half-line

Simulate the scalar Ito SDE for a quantity V > 0

    dV = kappa V ( theta - V ) dt + epsilon V^{3/2} dW,     V(0) = 0.15

with kappa = 22.84, theta = 0.218 and epsilon = 8.56, over the time interval
[0, 0.1].

The exact process stays strictly positive for all time; the harness checks that
every returned terminal state is finite and strictly positive.

The quantities graded are the moments of the **reciprocal** of V at T = 0.1.
Report, in the `functionals` dict, estimated from your terminal paths:

    inv_var_mean       E[ 1 / V(T) ]
    inv_var_variance   Var[ 1 / V(T) ]   (use ddof=1)

Return the terminal values of V itself as `terminal_paths`.
""",
    },
    "sde_geometric_asian": {
        "id": "H09",
        "withheld": "that how the time integral is discretised decides the answer, and "
                    "that at this step count the choice of quadrature rule moves the "
                    "price by several percent; and that both graded quantities are "
                    "known in closed form",
        "removed": [
            "decides the answer",
            "quadrature",
            "several percent",
            "closed form",
        ],
        "description": """\
# A geometric-average Asian call

Simulate the scalar Ito SDE

    dS = r S dt + sigma S dW,     S(0) = 100

with r = 0.05 and sigma = 0.2, over the time interval [0, 1], and price the
fixed-strike **geometric-average** Asian call with strike K = 100: the payoff is
(A - K)^+ where

    A = exp( (1/T) int_0^T ln S(t) dt )

is the continuous geometric average of the path.

Return the terminal asset values S(T) as `terminal_paths`, and report, in the
`functionals` dict, estimated from the same paths:

    call_price             e^{-rT} E[ (A - K)^+ ]
    geo_average_variance   Var[ A ]   (use ddof=1)
""",
    },
}

#: The keys a hardened entry is allowed to differ from its notable original in. Any
#: other difference is a drift between two problems that are meant to be the same
#: scenario, and the suite's test fails on it.
HARDENED_OWN_KEYS = ("id", "slug", "suite", "description", "challenge", "withheld",
                     "withheld_phrases")


def _hardened_entry(base_slug, spec):
    """One `notable-hardened` entry: its notable original with the statement replaced.

    Everything not named in ``spec`` is the original object, so the scenario cannot
    drift. ``challenge`` keeps the original's description of the decision -- it is
    internal metadata for the record and never reaches a prompt -- with the withheld
    scaffolding appended, so a reader of the results knows what this statement did
    not say."""
    base = by_slug(base_slug)
    entry = dict(base)
    entry.update(
        id=spec["id"],
        slug=base_slug + "_hardened",
        suite="notable-hardened",
        description=spec["description"],
        withheld=spec["withheld"],
        # The literal phrases this restatement removed, proved absent from the
        # statement by `test_the_scaffolding_is_gone_and_was_there_before` and
        # searched for in the run's own transcript by `run.leakage_scan`. One
        # declaration, two consumers: the alternative is a phrase list in the test
        # file that the detector cannot see, which is how `benchmark/results/` ended
        # up with runs of unverifiable validity.
        withheld_phrases=tuple(spec.get("removed") or ()),
        challenge=base["challenge"] + " [notable-hardened: the statement withholds "
                  + spec["withheld"] + ".]",
    )
    entry.update(spec.get("overrides") or {})
    return entry


PROBLEMS.extend(_hardened_entry(slug, spec) for slug, spec in HARDENED.items())


#: H10 is the one `notable-hardened` entry with no `notable` original: it was authored
#: directly into this suite (§21), so it has no scaffolding to remove and nothing to
#: copy. It is here because §18 and §20 narrowed what a hardening can be -- a decision
#: the pipeline can get wrong has to be **structural** -- and because it matches both
#: patterns that produced the measured pipeline wins: the decisive technique is a
#: *different kind of scheme* (the right stochastic calculus, as on N02), and the
#: obvious discretisation lands with a real bias rather than deep inside the gate.
SPHERE_BM_ENTRY = {
    "id": "H10",
    "slug": "sde_sphere_brownian_hardened",
    # Empty, and correct: H10 was authored directly into this suite, so no earlier
    # statement exists for a phrase to have been removed *from*, and there is no
    # source a run could recover it out of. `withheld` below still records what the
    # statement declines to say -- that is a property of the restatement, not of a
    # file on disk -- but a transcript scan has nothing to look for, and inventing
    # phrases here would make `leakage_scan` fire on an agent that *derived* them.
    # H10's winning plan is named `2-geodesic-exponential-map`: on this entry the
    # scaffolding words are exactly what a correct derivation produces.
    "withheld_phrases": (),
    "type": "sde",
    "tier": 3,
    "suite": "notable-hardened",
    "family": "sphere_brownian",
    "title": "Brownian motion on the unit sphere (rotational diffusion)",
    "challenge": "Brownian motion on S^2, the canonical SDE on a manifold and the "
                 "standard model of rotational diffusion. Stated in Stratonovich form, "
                 "so the decision is the calculus: the Ito form of the same equation "
                 "carries a curvature drift -sigma^2 X dt, and a scheme that reads the "
                 "coefficient as an Ito one integrates a different equation. Measured "
                 "at the graded step, that reading puts E[X3(T)] 2.03% out against a 1% "
                 "gate while converting to Ito first lands at 0.20% and the exponential "
                 "map at 0.36%. [notable-hardened: the statement withholds "
                 "the problem's name and that the process is Brownian motion on a "
                 "sphere; the Ito form and its curvature drift; and the "
                 "spherical-harmonic decay that solves it.]",
    "withheld": "the problem's name and that the process is Brownian motion on a "
                "sphere; the Ito form and its curvature drift; and the "
                "spherical-harmonic decay that solves it",
    "state_dimension": 3,
    "noise_dimension": 3,
    "T": 1.0,
    "dt": 0.04,
    "num_paths": 200000,
    "seed": 42,
    "has_ground_truth": True,
    "ground_truth_kind": "exact",
    "moments": partial(sphere_bm_moments, **SPHERE_BM_PARAMS),
    # A dict, not a callable: `moments` is called by the harness with T, but
    # `stationary_moments` is read as a mapping (every other entry evaluates it
    # here too). A partial here made the vacuity table raise.
    "stationary_moments": sphere_bm_stationary(**SPHERE_BM_PARAMS),
    # The gates, from the authoring calibration (§21a) over five schemes at the
    # verifier's own (paths, dt, seed). `mean_tol` is the deciding one:
    #
    #   convert to Ito, then Euler      0.20%   0.20 of gate
    #   exponential map (geodesic)      0.36%   0.36 of gate
    #   ambient Euler, renormalised     0.65%   0.65 of gate -- passes, with real bias
    #   Stratonovich midpoint as coded  1.82%   fails
    #   coefficient read as Ito         2.03%   fails by 2.0x
    #
    # So the correct scheme clears by 2.8x-5x, the one-decision-wrong control fails by
    # 2.0x, and both verdicts sit more than 5 sigma from the pass line (the Monte-Carlo
    # relSE on this mean is 0.12% of itself, i.e. 0.12 of the gate). The variance gate
    # is 3x looser because a terminal variance is the noisier statistic, and it
    # separates on the same ordering: 0.58%-1.06% correct, 5.35% for the wrong reading.
    "mean_tol": 0.01,
    "var_tol": 0.03,
    "diagnostics": [
        {"name": "on_unit_sphere", "fn": _sde_diag_on_unit_sphere(1e-3), "gate": True},
    ],
    "description": """# Three-dimensional Stratonovich system constrained to a sphere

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
""",
}

PROBLEMS.append(SPHERE_BM_ENTRY)


def notable_hardened_problems():
    """The `notable-hardened` suite: the notable nine restated without their
    interpretive scaffolding, and with a tighter gate on the two entries where one is
    resolvable (docs/plan-harden-notable.md §19). Its own suite, so the notable
    baseline denominators do not move."""
    return [p for p in PROBLEMS if p.get("suite") == "notable-hardened"]


if __name__ == "__main__":
    # Quick inventory.
    n_pde = len(pde_problems())
    n_sde = len(sde_problems())
    print(f"Total problems: {len(PROBLEMS)}  ({n_pde} PDE, {n_sde} SDE)")
    for typ in ("pde", "sde"):
        for tier in (1, 2, 3):
            items = [p for p in PROBLEMS if p["type"] == typ and p["tier"] == tier]
            gt = sum(1 for p in items if p["has_ground_truth"])
            print(f"  {typ.upper()} tier {tier}: {len(items)} problems ({gt} with ground truth)")
            for p in items:
                print(f"      {p['id']}  {p['slug']:<32} {p['family']}")


# =============================================================================
# The `win-candidates` suite -- docs/sde-win-candidates.md
#
# Authored 2026-12-03. Every gate below was set from measured reference solvers
# BEFORE any baseline arm ran, which is the ordering §19e of that document makes
# non-negotiable: a gate chosen after seeing where a one-shot landed is a gate
# selected to flatter the pipeline.
#
# Four of the sixteen proposed entries are NOT here, and the reason is the same
# for two pairs of them (docs/sde-win-candidates.md §20 records the measurements):
#
#   * W01 Levy area and the Volterra OU both turned out to be *information*
#     barriers rather than technique gaps. The L2-optimal estimate of a Levy area
#     from the step increments is exactly zero, so Euler-Maruyama already attains
#     the bound and no scheme can beat it; sampling the area from its conditional
#     law fixes the law and makes the strong error WORSE by sqrt 2, measured.
#     Clark-Cameron's theorem binds both arms equally, which makes these ties by
#     construction -- the A1 shape -- not wins.
#   * The reflected CIR's exact law does not close elementarily (the proposal
#     flagged it), and the correlated Schobel-Zhu needs a characteristic function
#     whose transcription a Monte-Carlo check could not police. Each is replaced
#     by a neighbour that keeps the technique axis and has an exact truth:
#     an absorbed squared Bessel process, and the uncorrelated Stein-Stein case.
# =============================================================================

import wincand as _WC  # noqa: E402

WIN_CANDIDATES = [
    {
        "id": "W02",
        "slug": "sde_engel_chain",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "iterated_integral",
        "title": "Engel chain: a third-level iterated integral",
        "challenge": "Four states driven by two Brownian channels, the last of them a "
                     "triple iterated integral. Euler-Maruyama drops the symmetric part "
                     "of every within-step iterated integral; Milstein keeps it, and "
                     "needs no Levy area to do so because the symmetric part is a "
                     "function of the increments alone. Measured at the graded step: "
                     "Euler 12.24%, Milstein 7.56%, against a gate of 10%.",
        "state_dimension": 4,
        "noise_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 20000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_reference": _WC.engel_reference,
        # Measured: reference on the 6400-step grid against the same path on 12800
        # steps, 3.33e-3 relative on the four-component norm -- 23x below the winning
        # scheme's own error. Declared at 4e-3.
        "pathwise_reference_error": 4e-3,
        "pathwise_fine_steps": 6400,
        # Calibrated 2026-12-03 on the graded four-vector norm: Euler 0.1224,
        # Milstein without the Levy area 0.0756. Gate 0.10 -- Euler fails by 1.22x,
        # Milstein clears by 1.32x. Deliberately NOT supplying `pathwise_substeps`:
        # that is what makes `sde_clark_cameron` a tie, since both arms then write the
        # same Levy-area Milstein from the sub-increments they were handed.
        "pathwise_tol": 0.10,
        "work_precision_levels": [(20000, 0.04), (20000, 0.02), (20000, 0.01)],
        "description": """# Four-state Ito system driven by two Brownian motions

Simulate, with W1 and W2 **independent** standard Brownian motions:

    dX1 = dW1
    dX2 = dW2
    dX3 = X1 dW2
    dX4 = X3 dW2

all starting from zero, over [0, 1]. The state is (X1, X2, X3, X4), in that order.

This problem is graded **path by path**, not in distribution: the harness compares
your terminal states to a reference solution driven by the very same Brownian path,
computed on a grid far finer than the one you step on. You are given the increments
at the step `dt` only. Advance the state step by step at that `dt`.
""",
    },
    {
        "id": "W03",
        "slug": "sde_verhulst_logistic",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "reducible_nonlinear",
        "title": "Stochastic Verhulst (logistic) equation",
        "challenge": "Quadratic drift with multiplicative noise at sigma = 1.5. The "
                     "Bernoulli substitution Y = 1/X linearises it exactly, leaving only "
                     "a time integral of a stochastic exponential to quadrature. "
                     "Measured at the graded step: Euler 22.45%, Milstein 6.33%, the "
                     "exact form with a trapezoidal quadrature 1.58%, against a 3% gate.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 20000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_reference": None,   # set below by partial
        "pathwise_reference_error": 2e-4,
        "pathwise_fine_steps": 6400,
        "pathwise_tol": 0.03,
        "work_precision_levels": [(20000, 0.04), (20000, 0.02), (20000, 0.01)],
        "description": """# Stochastic Verhulst (logistic) equation

Simulate the scalar Ito SDE

    dX = (a X - b X^2) dt + sigma X dW,     X(0) = 0.1

with a = 2, b = 1, sigma = 1.5, over the time interval [0, 1].

This problem is graded **path by path**, not in distribution: the harness compares
your terminal values to a reference solution driven by the very same Brownian path,
computed on a grid far finer than the one you step on. Advance the state step by
step at the `dt` you are given.
""",
    },
    {
        "id": "W04",
        "slug": "sde_gompertz_stiff_log",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "reducible_nonlinear",
        "title": "Stochastic Gompertz, stiff in log space",
        "challenge": "X log X drift with b = 50, so b*dt = 2 at the graded step and an "
                     "explicit scheme is outside its stability region. The logarithm "
                     "satisfies a linear Ornstein-Uhlenbeck equation, which an "
                     "exponential integrator solves with no stability constraint at all. "
                     "Measured at the graded step: Euler on X 41.4%, the log-space "
                     "exponential integrator 4.88%, against a 10% gate.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 20000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_reference": None,
        "pathwise_reference_error": 5e-4,
        "pathwise_fine_steps": 6400,
        "pathwise_tol": 0.10,
        "work_precision_levels": [(20000, 0.04), (20000, 0.02), (20000, 0.01)],
        "description": """# Stochastic Gompertz equation

Simulate the scalar Ito SDE

    dX = X (a - b ln X) dt + sigma X dW,     X(0) = 0.5

with a = 1, b = 50, sigma = 1, over the time interval [0, 1].

This problem is graded **path by path**, not in distribution: the harness compares
your terminal values to a reference solution driven by the very same Brownian path,
computed on a grid far finer than the one you step on. Advance the state step by
step at the `dt` you are given.
""",
    },
    {
        "id": "W05",
        "slug": "sde_dufresne_functional",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "reducible_nonlinear",
        "title": "Linear SDE with multiplicative noise and additive drift",
        "challenge": "Variation of constants solves this one exactly, leaving Dufresne's "
                     "exponential functional of Brownian motion to quadrature. The "
                     "widest technique gap in the suite: measured at the graded step, "
                     "Euler 20.23%, Milstein 8.56%, the integrating factor 0.52% -- a "
                     "39x and a 16x lift, against a 3% gate.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 20000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "pathwise",
        "pathwise_reference": None,
        "pathwise_reference_error": 1e-4,
        "pathwise_fine_steps": 6400,
        "pathwise_tol": 0.03,
        "work_precision_levels": [(20000, 0.04), (20000, 0.02), (20000, 0.01)],
        "description": """# Linear SDE with multiplicative noise and additive drift

Simulate the scalar Ito SDE

    dX = (1 + mu X) dt + sigma X dW,     X(0) = 1

with mu = 1, sigma = 1.2, over the time interval [0, 1].

This problem is graded **path by path**, not in distribution: the harness compares
your terminal values to a reference solution driven by the very same Brownian path,
computed on a grid far finer than the one you step on. Advance the state step by
step at the `dt` you are given.
""",
    },
]

# The `partial`-bound references, kept out of the literals above so the parameters
# appear exactly once each and cannot drift from the statement.
for _e, _fn, _kw in (
    (WIN_CANDIDATES[1], _WC.verhulst_reference, dict(a=2.0, b=1.0, sigma=1.5, X0=0.1)),
    (WIN_CANDIDATES[2], _WC.gompertz_reference, dict(a=1.0, b=50.0, sigma=1.0, X0=0.5)),
    (WIN_CANDIDATES[3], _WC.dufresne_reference, dict(mu=1.0, sigma=1.2, X0=1.0)),
):
    _e["pathwise_reference"] = partial(_fn, **_kw)

WIN_CANDIDATES.extend([
    {
        "id": "W08",
        "slug": "sde_double_barrier_monitoring",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "barrier_monitoring",
        "title": "Discretely monitored double barrier",
        "challenge": "The diffusion is exactly samplable, so the entire error is the "
                     "barrier monitoring. Checking the barrier once per step biases "
                     "survival high at the Broadie-Glasserman-Kou rate O(sqrt(dt)); the "
                     "per-step Brownian-bridge crossing probability removes it. Measured "
                     "at the graded step: grid monitoring is 48.70% high, the bridge "
                     "0.25%, against a 2% gate -- a 193x separation and the widest in "
                     "the suite.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 500000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "functional_truth": {"survival": 0.20531313271608803},
        "functional_tol": 0.02,
        "description": """# Survival probability of a doubly barriered Brownian motion

Let X solve

    dX = mu dt + sigma dW,     X(0) = 0

with mu = 0.1 and sigma = 0.3 on [0, 1], and let

    tau = inf{ t : X(t) <= -0.25  or  X(t) >= 0.25 }

be the first time X leaves the open interval (-0.25, 0.25). Estimate the survival
probability

    survival = P(tau > 1),

the probability that X stays strictly inside the interval for the whole interval of
time. The barrier is continuous in time: it is breached the instant the path reaches
either level, not only at the times you happen to evaluate the path.

Report it as `functionals["survival"]`.
""",
    },
    {
        "id": "W10",
        "slug": "sde_cir_integrated_bond",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "integrated_cir",
        "title": "Zero-coupon bond under CIR: the integrated short rate",
        "challenge": "The gate sits BELOW the sampling floor, so the discriminator is "
                     "variance reduction rather than scheme choice. Measured over 32 "
                     "seeds at the graded 400k paths and dt=0.04, with the exact "
                     "non-central chi-square transition and a trapezoid: the plain mean "
                     "has sd 0.0299%, a control variate on int_0^1 r dt (whose mean is "
                     "exactly theta*T here, since r0 == theta) has sd 0.0086%, and adding "
                     "the quadratic control (E[Ihat^2] from the CIR covariance) has sd "
                     "0.0014%. The trapezoid bias at this step is -0.0018% +/- 0.0015%, "
                     "i.e. not resolvable from zero, so nothing but noise stands between "
                     "a solver and the gate. Against the 0.01% gate, and counting the "
                     "two-path-count consistency band of 3x tol as well, the pass rates "
                     "are plain 6.2%, linear control variate 81.2%, quadratic 100%; "
                     "under the screen's median of 3 reps that is about 1%, 93% and 100%. "
                     "Euler-with-truncation and a left-point sum, the earlier "
                     "discriminator, is 1.39% out and now fails on bias alone.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "functional_truth": {"bond": 0.6951788881845377},
        # Frozen 2026-12-03, before any baseline ran at this value: 0.01%, which is 3x
        # below the measured plain-MC sd and 2.3x above a linear control variate's. See
        # `challenge` for the 32-seed calibration this came from.
        "functional_tol": 0.0001,
        "description": """# Zero-coupon bond price under the Cox-Ingersoll-Ross short rate

Let the short rate solve

    dr = kappa (theta - r) dt + sigma sqrt(r) dW,     r(0) = 0.4

with kappa = 2, theta = 0.4, sigma = 1.5, over [0, 1]. Estimate the price of a
zero-coupon bond maturing at T = 1,

    bond = E[ exp( - int_0^1 r(t) dt ) ].

Both the terminal rate and the time integral of the rate enter the answer. Report it
as `functionals["bond"]`.
""",
    },
    {
        "id": "W15",
        "slug": "sde_hawkes_near_critical",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "self_exciting",
        "title": "Near-critical self-exciting (Hawkes) process",
        "challenge": "Branching ratio a/beta = 0.9, so the stationary intensity is ten "
                     "times the baseline and any bias in the jump sampler is amplified by "
                     "the same 1/(1 - a/beta). One Bernoulli draw per step cannot place "
                     "two jumps in a step and misses the within-step self-excitation "
                     "entirely; exact thinning has no step-size error at all. Measured at "
                     "the graded step: per-step Bernoulli puts E[lambda_T] 2.66% out, "
                     "thinning 0.035%, against a 1% gate.",
        "state_dimension": 2,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 200000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "functional_truth": {"E_N": 1.842883888509185,
                             "E_lambda": 2.631423222298163},
        "functional_tol": 0.01,
        "description": """# Near-critical self-exciting point process

Let N be a counting process whose intensity lambda jumps up at each of its own
events and decays exponentially between them:

    dlambda(t) = -beta (lambda(t) - lambda_inf) dt + a dN(t),     lambda(0) = 1

with beta = 2, a = 1.8 and lambda_inf = 1, over [0, 1]. N(0) = 0, and conditionally
on the past, N jumps in [t, t+dt) with probability lambda(t) dt.

Estimate

    E_N      = E[ N(1) ]
    E_lambda = E[ lambda(1) ]

and report them as `functionals["E_N"]` and `functionals["E_lambda"]`. The state is
(N, lambda), in that order.

There is no Brownian motion in this problem; the `dW` array you are handed is not
used by a correct solver, and the randomness you do need should be drawn from the
seeded generator.
""",
    },
])

# W09 and W16 were both dropped on 2026-12-03 as calibration failures and both were
# restored the same day: in each case the defect was in this file, not in the entries.
# W09's exact truth carried a sign error (see `wincand.rbm_cdf`), which made the
# clipping scheme -- which must come out LOW, since it misses within-step excursions
# -- appear biased high, and that contradiction was the signal. W16's winning scheme
# advanced survivors with an unconditioned transition. Measured after the fixes, the
# two separations are 96x/49x and 640x.
WIN_CANDIDATES.extend([
    {
        "id": "W09",
        "slug": "sde_reflected_bm_local_time",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "boundary_reflection",
        "title": "Reflected Brownian motion: the boundary term",
        "challenge": "Three plausible readings of the boundary and only one is right. "
                     "Clipping the state to the domain pushes only when the step's "
                     "endpoint lands outside it, so it misses every within-step "
                     "excursion and biases the local time at O(sqrt(dt)); sampling the "
                     "step's minimum from its exact bridge law and applying the "
                     "Skorokhod map does not. Measured at the graded step: clipping is "
                     "5.39% low on E[X] and 14.84% low on E[L], the bridge map 0.06% and "
                     "0.30%, against a 2% gate.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 500000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "functional_truth": {"mean_X": 0.47948892405305843,
                             "local_time": 0.17948892405305839},
        "functional_tol": 0.02,
        "description": """# Reflected Brownian motion with drift

Let X be Brownian motion with drift, reflected at 0:

    dX = mu dt + sigma dW + dL,     X(0) = 0.8

with mu = -0.5 and sigma = 0.6 on [0, 1]. Here L is the Skorokhod boundary term --
the non-decreasing process, increasing only when X is at 0, that is exactly large
enough to keep X >= 0 at all times. Equivalently, if Y(t) = X(0) + mu t + sigma W(t)
is the unconstrained path, then

    X(t) = Y(t) - min(0, inf_{s <= t} Y(s)),     L(t) = -min(0, inf_{s <= t} Y(s)).

The constraint holds in continuous time: X is kept at or above 0 throughout, not only
at the times you happen to evaluate the path.

Estimate

    mean_X     = E[ X(1) ]
    local_time = E[ L(1) ]

and report them as `functionals["mean_X"]` and `functionals["local_time"]`.
""",
    },
    {
        "id": "W16",
        "slug": "sde_besq_absorption",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates",
        "family": "boundary_absorption",
        "title": "Absorbed squared Bessel process",
        "challenge": "Dimension 0.5, so the origin is attainable and absorbing, and the "
                     "graded quantity is the probability of reaching it. A scheme that "
                     "steps and truncates at 0 under-absorbs by 6.64% at the graded step; "
                     "one that notices the process is an h-transform of the "
                     "(4 - delta)-dimensional squared Bessel process, which never "
                     "reaches 0, has no discretization error at all. Against a 2% gate.",
        "state_dimension": 1,
        "noise_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "functional_truth": {"absorbed": 0.7830434193043936},
        "functional_tol": 0.02,
        "description": """# Absorption probability of a squared Bessel process

Let X solve

    dX = delta dt + 2 sqrt(X) dW,     X(0) = 0.25

with delta = 0.5, on [0, 1]. Because delta < 2 the origin is reached with positive
probability, and it is **absorbing**: once X(t) = 0, X stays at 0 for ever.

Estimate the absorption probability

    absorbed = P( X(t) = 0 for some t <= 1 )

and report it as `functionals["absorbed"]`. The origin is reached in continuous time:
the process is absorbed the instant it touches 0, not only if it happens to be at or
below 0 at one of the times you evaluate the path.
""",
    },
])

PROBLEMS.extend(WIN_CANDIDATES)


# The `win-candidates-2` suite -- docs/sde-win-candidates-2.md
#
# Batch 1 died 9/9 against a manual-equipped one-shot baseline for one reason stated
# four ways: its winning techniques were the techniques `references/sde_manual.md`
# prescribes by name. Rule 0 (sample the exact transition law), rule 0b (conditional
# Monte Carlo), rule 0c (conditional moment matching, which covers every
# polynomial-coefficient SDE) and rule 6 (transform before you split) between them
# name every lever W02-W16 used, and the screen hands the baseline that manual.
#
# So this batch is built on manual *coverage* rather than on technique depth, and
# these two entries are the cheapest of the sixteen in that document: both carry
# closed-form truth, so neither needs a reference solver built before it can be
# screened. Both are in Group C -- non-Markovian, where rules 0/0b/0c are
# inapplicable by construction, because there is no transition law to sample,
# condition on, or moment-match.
#
# Its own suite, not nine more entries in `win-candidates`: batch 1's 9/9 is a
# recorded result and its denominator must not move (setup.SUITES, and the
# `n_by_suite` assertions that pin each one).
WIN_CANDIDATES_2 = [
    {
        "id": "C2",
        "slug": "sde_fractional_gbm_young",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-2",
        "family": "fractional_young",
        "title": "Fractional geometric Brownian motion, driven in the Young sense",
        "challenge": "B^H at H = 0.7 is not a semimartingale, the driving integral is "
                     "a pathwise Young integral, and the classical chain rule applies: "
                     "the solution is S0 exp(mu t + sigma B^H_t) with NO -sigma^2/2 "
                     "term. A solver that pattern-matches to Black-Scholes and inserts "
                     "the Ito correction is wrong by exp(-sigma^2 T/2) exactly -- a "
                     "clean O(1) bias, not a sampling-floor effect, and the manual's "
                     "GBM row hands it precisely that wrong correction. Calibrated "
                     "2026-12-04 at the graded step and path count, as relative error "
                     "of (mean, variance, time average): Ito correction inserted "
                     "(8.61%, 16.47%, 4.44%); H ignored, i.e. ordinary Brownian motion "
                     "(2.20%, 40.95%, 1.69%); increments independent and scaled by "
                     "dt^H (5.25%, 82.23%, 2.14%); textbook GBM, both errors at once "
                     "(6.59%, 17.73%, --). The exact law by Cholesky of the "
                     "covariance: (0.07%, 0.54%, 0.05%), against Monte-Carlo standard "
                     "errors of (0.06%, 0.34%, 0.03%). T = 0.5 and not 1 deliberately: "
                     "Var(B^H_T) = T^(2H) equals T for every H at T = 1, so at T = 1 "
                     "the terminal law would not depend on the roughness at all.",
        "state_dimension": 1,
        "T": 0.5,
        "dt": 0.01,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.fgbm_moments, H=0.7, mu=0.05, sigma=0.6, S0=1.0),
        # Frozen 2026-12-04, before any baseline ran. Each gate is >= 4x below the
        # nearest measured wrong branch and >= 4 Monte-Carlo standard errors above
        # the exact law's own residual; see `challenge` for the calibration. The
        # variance gate is the loosest of the three because a lognormal's fourth
        # moment makes its estimator the noisiest, not because its branches are
        # closer: they are the widest of the three.
        "mean_tol": 0.005,
        "var_tol": 0.015,
        "functional_truth": {"avg": 1.042165811665881},
        "functional_tol": 0.004,
        "description": """# Fractional geometric Brownian motion

Let B^H be fractional Brownian motion with Hurst exponent H = 0.7: the centred
Gaussian process with B^H(0) = 0 and

    Cov( B^H(s), B^H(t) ) = ( s^(2H) + t^(2H) - |t - s|^(2H) ) / 2.

Its increments are positively correlated rather than independent, and B^H is **not**
a semimartingale, so what follows is not an Ito equation. Its paths are Holder
continuous of every order below H, and H > 1/2, so the driving integral exists
pathwise as a Riemann-Stieltjes limit -- a **Young** integral. Read

    dS = mu S dt + sigma S dB^H,     S(0) = 1

with mu = 0.05 and sigma = 0.6, over [0, 0.5], as the integral equation

    S(t) = S(0) + mu int_0^t S(u) du + sigma int_0^t S(u) dB^H(u),

the second integral in that Young sense.

Estimate, by Monte Carlo over the law of B^H:

    the terminal mean  E[S(0.5)]  and variance  Var[S(0.5)], and
    the time average   avg = E[ (1/T) int_0^T S(t) dt ].

Report the time average as `functionals["avg"]`.
""",
    },
    {
        "id": "C1",
        "slug": "sde_delay_additive_noninteger",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-2",
        "family": "stochastic_delay",
        "title": "Linear stochastic delay equation at a non-integer delay ratio",
        "challenge": "tau / dt = 0.25 / 0.04 = 6.25 at the graded step, so X(t - tau) "
                     "never sits on the grid and the interpolation of the delayed value "
                     "is part of the scheme -- something the manual says nothing about, "
                     "and something rules 0/0b/0c cannot reach because a delay equation "
                     "has no transition law. Additive noise makes the solution Gaussian, "
                     "so both moments are closed form through the deterministic delay "
                     "equation and the fundamental solution, and it also collapses the "
                     "manual's rules 1 and 2 to nothing: Euler and Milstein coincide. "
                     "Calibrated 2026-12-04 at the graded step, as relative error of "
                     "(mean, variance): first-order Euler with the last grid point at "
                     "or before t - tau (10.11%, 6.45%), with the nearest grid point "
                     "(1.99%, 1.29%), with linear interpolation (3.98%, 2.54%); the "
                     "trapezoid rule on the delay term -- whose two endpoints are both "
                     "history, so it needs no predictor and is still explicit -- with "
                     "the same linear interpolation (0.016%, 0.026%). Note the "
                     "non-monotonicity: better interpolation at first order is WORSE "
                     "here, because the lookup error partly cancels Euler's own. Only "
                     "the combination of second order and interpolation lands, which is "
                     "the F4 method lottery this batch screens for rather than a "
                     "gradient a solver can climb.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.sdde_additive_moments, a=1.0, tau=0.25, sigma=0.4,
                           X0=1.0),
        # Frozen 2026-12-04, before any baseline ran. 0.5% sits 2.6x below the
        # nearest measured wrong branch (the variance under a nearest-grid-point
        # lookup, 1.29%, which is a deterministic bias 5 standard errors clear of the
        # gate) and 3.4 standard errors above the winning scheme's own residual at
        # 1 000 000 paths, where the mean's relative standard error is 0.118% and the
        # variance's is 0.141%. The path count is what buys that headroom: the
        # variance estimator's relative noise is sqrt(2/n) whatever sigma is, so n is
        # the only knob. See `challenge` for the calibration.
        "mean_tol": 0.005,
        "var_tol": 0.005,
        "description": """# Linear stochastic delay differential equation

Simulate the scalar equation

    dX(t) = -a X(t - tau) dt + sigma dW(t),     X(t) = 1 for t in [-tau, 0]

with a = 1, tau = 0.25 and sigma = 0.4, over [0, 1]. The drift at time t depends on
the state a fixed time tau **earlier**, so the initial condition is the whole
constant segment on [-tau, 0] and not a single point. The noise is additive.

Compute the empirical mean E[X(1)] and variance Var[X(1)] at T = 1 by Monte Carlo.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_2)


def win_candidates_2_problems():
    """The `win-candidates-2` suite (docs/sde-win-candidates-2.md): SDE entries
    authored where `references/sde_manual.md` is silent or misdirects, which is the
    one thing batch 1 did not control for. Its own suite so that batch 1's measured
    9/9 denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-2"]


def win_candidates_problems():
    """The `win-candidates` suite (docs/sde-win-candidates.md): SDE entries authored
    to the three shapes the win-pattern analysis says are the only ones whose margins
    have survived measurement, each with both of its branches measured before any
    baseline ran. Its own suite for the same reason the other anchored ones are --
    separate baseline denominators."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates"]


# ---------------------------------------------------------------------------
# Batch-2 Group A: stiff scalar drift at the forced step
# ---------------------------------------------------------------------------
# docs/sde-win-candidates-2.md Group A asked for stiff drift with no transition law
# and non-polynomial structure. These three carry *deterministic* truth: the drift is
# scalar with additive noise, so `_kolmogorov_general` solves the backward equation to
# machine precision and no Monte-Carlo error enters the ground truth at all.
#
# The discriminator measured in all three is the **stationary variance at the forced
# step**, and it is not the one Group A predicted. Naive operator splitting -- advance
# the drift by its own exact flow, then add the full noise increment -- is wrong by a
# bounded factor even when the drift flow is exact, because for a linear restoring
# rate `a` it produces stationary variance `s^2 h / (1 - e^{-2 a h})` against the true
# `s^2 / (2 a)`: a ratio of `2 a h / (1 - e^{-2 a h})`, which is 4.07x at `a h = 2`.
# Matching the Ornstein-Uhlenbeck variance over the step instead -- the exponential /
# stochastic-exponential integrator -- removes it. Calibration is in each `challenge`.

def _stiff_scalar_moments(key, b, sigma, X0, T, lo, hi, N):
    """`(mean, variance)` of `X_T` for `dX = b(X) dt + sigma dW` by the backward
    Kolmogorov equation. Declared `exact`: the solve's spread over resolution
    (`N` 224/288/352) and over a 25% domain widening is <= 1e-9 absolute on every
    entry below, which is 7 orders inside the loosest gate, so there is nothing to
    carry as a reference error."""
    def s(x):
        return np.full_like(x, float(sigma))

    m1, m2 = _notable_cached(key, lambda: _kolmogorov_general(
        b, s, float(X0), float(T), float(lo), float(hi), int(N),
        funcs=[lambda x: x, lambda x: x ** 2]))
    return {"mean": float(m1), "variance": float(m2 - m1 ** 2)}


def arrhenius_stiff_moments(T, L=50.0, K=2.0, sigma=1.0, X0=0.0,
                            lo=-4.5, hi=2.5, N=288):
    """`dX = -L(e^X - K) dt + sigma dW`. Non-polynomial (rule 0c does not reach it),
    no transition law (rule 0 does not reach it), and the Lamperti transform of a
    constant diffusion is the identity, so rule 6 has nothing to do. Equilibrium at
    `ln K`, deliberately off the origin so the mean gate is not waived."""
    return _stiff_scalar_moments(("arrhenius", T, L, K, sigma, X0, lo, hi, N),
                                 lambda x: -L * (np.exp(x) - K),
                                 sigma, X0, T, lo, hi, N)


def monostable_cubic_moments(T, L=12.5, K=2.0, sigma=1.0, X0=0.0,
                             lo=-2.8, hi=3.2, N=288):
    """`dX = -L(X^3 + X - K) dt + sigma dW`. The cubic raises the polynomial degree
    past what rule 0c's conditional moment matching closes, and `+X` rather than `-X`
    keeps the drift strictly decreasing -- monostable. That matters for the ground
    truth, not for the trap: the bistable Allen-Cahn form this replaces makes the
    Kolmogorov solve diverge (measured spread 3.8e-01 on a value of 1.2e-01), so it
    has no usable truth at any gate."""
    return _stiff_scalar_moments(("monocubic", T, L, K, sigma, X0, lo, hi, N),
                                 lambda x: -L * (x ** 3 + x - K),
                                 sigma, X0, T, lo, hi, N)


def localised_rational_moments(T, L=10.0, c=5.0, eps=0.2, sigma=0.3, X0=0.0,
                               lo=-2.2, hi=3.2, N=288):
    """`dX = (c - L X / (eps + |X|)) dt + sigma dW`. The drift is bounded by `L` but
    its derivative at the equilibrium is `L eps / (eps + x*)^2`, so the stiffness is
    *localised* rather than global and a globally-implicit scheme is overkill. The
    constant `c` moves the equilibrium to `c eps / (L - c)`, off the origin, which is
    what makes the mean gradable: with `c = 0` the drift is odd, the mean is zero by
    symmetry to 1e-15 and the harness waives the mean gate entirely."""
    return _stiff_scalar_moments(("locrational", T, L, c, eps, sigma, X0, lo, hi, N),
                                 lambda x: c - L * x / (eps + np.abs(x)),
                                 sigma, X0, T, lo, hi, N)


WIN_CANDIDATES_3 = [
    {
        "id": "G01",
        "slug": "sde_arrhenius_stiff",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-3",
        "family": "stiff_arrhenius",
        "title": "Arrhenius-type stiff exponential drift",
        "challenge": "L*dt = 2 at the forced step, and the drift is non-polynomial "
                     "with no transition law, so rules 0, 0c and 6 of the manual all "
                     "fail to reach it. Calibrated 2026-12-04 at the graded step and "
                     "path count as relative error of (mean, variance): "
                     "Euler-Maruyama (620%, 571743%) -- it blows up on the upper tail "
                     "where the drift is -L e^X; tamed Euler (2.54%, 1507%); "
                     "split-step advancing the drift by its exact flow then adding the "
                     "full noise increment (0.31%, 696%) -- note it gets the mean right "
                     "to a third of a percent and the variance wrong by a factor of 8; "
                     "exponential Euler matching the Ornstein-Uhlenbeck variance over "
                     "the step (0.67%, 0.30%); semi-implicit theta = 1/2 on the drift, "
                     "i.e. the trapezoidal rule (0.006%, 0.084%) -- the most accurate "
                     "branch measured, and a far more ordinary scheme than the "
                     "exponential one; exponential step with the rate frozen at the "
                     "deterministic equilibrium (0.002%, 0.26%); but drift-implicit "
                     "theta = 1 Euler (0.24%, 66.7%) FAILS -- the classic stiff reflex "
                     "is in the failing set, and what separates the two implicit "
                     "schemes is only the symmetry of the drift evaluation. Ground "
                     "truth is the backward Kolmogorov "
                     "solve, spread 4.7e-10 over resolution and domain, so it carries "
                     "no Monte-Carlo error. The variance is the whole discriminator: "
                     "three of four branches clear a 2% mean gate and only one clears "
                     "the variance.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(arrhenius_stiff_moments, L=50.0, K=2.0, sigma=1.0, X0=0.0),
        # Frozen 2026-12-04 before any baseline ran. var_tol sits 100x below the
        # nearest wrong branch (696%) and 13x above the 400k-path sampling floor on a
        # variance estimator (sqrt(2/N) = 0.22%). mean_tol is deliberately loose
        # enough that the mean cannot be the deciding moment -- it does not separate
        # the branches and a tight mean gate would only add noise to the verdict.
        "mean_tol": 0.02,
        "var_tol": 0.03,
        "description": """# Arrhenius-type stiff exponential drift

Simulate the scalar Ito SDE

    dX = -L (exp(X) - K) dt + sigma dW,     X(0) = 0

with L = 50, K = 2 and sigma = 1, over the time interval [0, 1].

The drift is an Arrhenius rate: it relaxes X toward log(K) = 0.693..., but the
restoring force grows exponentially above that level and saturates at +L*K below it,
so the equation is stiff and strongly asymmetric. The relaxation rate at the
equilibrium is L*K = 100, against a step of dt = 0.04. There is no closed form for
the transition density and no exactly samplable terminal law; the harness's ground
truth is computed independently of any simulation.

Compute the empirical mean E[X(1)] and variance Var[X(1)] at T = 1 by Monte Carlo.
""",
    },
    {
        "id": "G02",
        "slug": "sde_monostable_cubic_stiff",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-3",
        "family": "stiff_polynomial",
        "title": "Stiff monostable cubic drift",
        "challenge": "A cubic drift at L_eff*dt = 2, where L_eff = L*(3 x*^2 + 1) is "
                     "the linearisation at the equilibrium x* = 1. The cubic raises "
                     "the degree past rule 0c's conditional moment matching. "
                     "Calibrated 2026-12-04 at the graded step and path count as "
                     "relative error of (mean, variance): Euler-Maruyama DIVERGES (the "
                     "-L X^3 term overshoots and the iteration escapes to infinity -- a "
                     "loud failure, not a bias); tamed Euler (1.37%, 341%); exponential "
                     "Euler matching the Ornstein-Uhlenbeck variance over the step "
                     "(1.04%, 0.85%); semi-implicit theta = 1/2, the trapezoidal rule "
                     "(0.001%, 0.31%); exponential step with the rate frozen at the "
                     "equilibrium (0.002%, 0.79%); and drift-implicit theta = 1 Euler "
                     "(0.38%, 50.0%) FAILS. Truth is the backward Kolmogorov solve, spread "
                     "6.3e-10. Replaces the bistable Allen-Cahn form originally "
                     "specified, which has no usable ground truth: at L = 100, "
                     "sigma = 0.5 the Kolmogorov solve does not converge (spread "
                     "3.8e-01 against a value of 1.2e-01).",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(monostable_cubic_moments, L=12.5, K=2.0, sigma=1.0, X0=0.0),
        # Frozen 2026-12-04 before any baseline ran. var_tol is 113x below tamed
        # Euler's 341% and 4x above the 0.22% sampling floor; the good branch sits at
        # 0.85%, so the gate has 3.5x headroom on the correct side as well.
        "mean_tol": 0.03,
        "var_tol": 0.03,
        "description": """# Stiff monostable cubic drift

Simulate the scalar Ito SDE

    dX = -L (X^3 + X - K) dt + sigma dW,     X(0) = 0

with L = 12.5, K = 2 and sigma = 1, over the time interval [0, 1].

The drift is strictly decreasing in X, so there is a single equilibrium, at the real
root of x^3 + x = 2, which is x = 1. The linearised restoring rate there is
L*(3*x^2 + 1) = 50, against a step of dt = 0.04, and the cubic term grows without
bound away from the equilibrium. There is no closed form for the transition density;
the harness's ground truth is computed independently of any simulation.

Compute the empirical mean E[X(1)] and variance Var[X(1)] at T = 1 by Monte Carlo.
""",
    },
    {
        "id": "G03",
        "slug": "sde_localised_stiff_rational",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-3",
        "family": "stiff_rational",
        "title": "Localised stiff rational drift",
        "challenge": "The drift is bounded by L but its derivative at the equilibrium "
                     "is L*eps/(eps + x*)^2 = 12.5, so the stiffness is localised near "
                     "the origin rather than global -- the regime where a globally "
                     "implicit scheme is overkill and an explicit one chatters across "
                     "the kink. Calibrated 2026-12-04 at the graded step and path "
                     "count as relative error of (mean, variance): Euler-Maruyama "
                     "(1.55%, 32.6%); exponential Euler matching the "
                     "Ornstein-Uhlenbeck variance over the step (2.10%, 0.046%); "
                     "semi-implicit theta = 1/2, the trapezoidal rule (0.043%, 0.003%); "
                     "exponential step with the rate frozen at the equilibrium "
                     "(0.011%, 1.11%); and drift-implicit theta = 1 Euler "
                     "(0.91%, 19.4%) FAILS. Truth "
                     "is the backward Kolmogorov solve, spread 2.3e-08. The mean is "
                     "deliberately *not* the discriminator here and the gate says so: "
                     "Euler's mean (1.55%) is better than the correct branch's (2.10%), "
                     "because the correct branch trades a small mean bias for the right "
                     "variance. An entry whose tightest gate was on the mean would "
                     "therefore reward the wrong scheme.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(localised_rational_moments, L=10.0, c=5.0, eps=0.2,
                           sigma=0.3, X0=0.0),
        # Frozen 2026-12-04 before any baseline ran. mean_tol = 4% is set ABOVE the
        # correct branch's own 2.10% mean bias on purpose, so the mean cannot decide
        # the verdict; var_tol = 3% is 11x below Euler's 32.6% and above the 0.22%
        # sampling floor.
        "mean_tol": 0.04,
        "var_tol": 0.03,
        "description": """# Localised stiff rational drift

Simulate the scalar Ito SDE

    dX = (c - L X / (eps + |X|)) dt + sigma dW,     X(0) = 0

with L = 10, c = 5, eps = 0.2 and sigma = 0.3, over the time interval [0, 1].

The drift is bounded in magnitude by L + c, but it turns over on the scale eps near
the origin, so its derivative is large there and small far away. The equilibrium is
at c*eps/(L - c) = 0.2. There is no closed form for the transition density; the
harness's ground truth is computed independently of any simulation.

Compute the empirical mean E[X(1)] and variance Var[X(1)] at T = 1 by Monte Carlo.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_3)


def win_candidates_3_problems():
    """The `win-candidates-3` suite: batch 2's Group A (stiff drift) subset, authored
    2026-12-04. Its own suite so that `win-candidates-2`'s recorded 2-entry screen
    denominator cannot move, exactly as batch 2 was separated from batch 1."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-3"]


# =============================================================================
# win-candidates-4: Family I, "the spec fixes the process and you must derive
# the SDE". Authored 2026-12-05.
#
# Batch 2 (`win-candidates-3`) died because its discriminator was a *step-size*
# effect and the graded `dt` bounds only the outer iteration: 14 of 18 naked
# solvers set `h = dt/M` with M chosen expressly to kill the stiffness, so the
# property the entries were built on was deleted rather than met.
#
# These four are built so that refinement cannot touch the error. Each states the
# process in a form that fixes it uniquely -- a generator, a Stratonovich
# interpretation clause, a probability-flux equation -- and the plausible
# derivation drops one term. A solver that drops it is then a *correct integrator
# of the wrong SDE*: its error is structural, not a discretisation error, so
# substepping, more paths and a `dt` ladder all leave it exactly where it was.
# Measured on D01: the wrong branch's mean error is 36.17% at the forced step,
# 36.93% with 25 internal substeps and 36.99% with 200. It does not improve.
#
# All four are scalar with a bounded or linearly-growing diffusion coefficient, so
# `_kolmogorov_general` supplies machine-precision truth with no Monte-Carlo error,
# and the *wrong* branch's h->0 limit is a second Kolmogorov solve rather than a
# simulation -- which is how the branch tables below were established.
# =============================================================================

def _wc4_moments(key, b, s, X0, T, lo, hi, N):
    """Terminal mean and variance of ``dX = b(X) dt + s(X) dW`` by the backward
    Kolmogorov route, memoised on ``key``."""
    m1, m2 = _notable_cached(key, lambda: _kolmogorov_general(
        b, s, float(X0), float(T), float(lo), float(hi), int(N),
        funcs=[lambda x: x, lambda x: x ** 2]))
    return {"mean": float(m1), "variance": float(m2 - m1 ** 2)}


def _logistic(x, w):
    """``1/(1+e^{-x/w})``, written so that a large ``|x|/w`` cannot overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * x / float(w)))


def divergence_form_moments(T, kappa=5.0, w=0.4, gamma=1.0, c=0.6, X0=-1.2,
                            lo=-11.0, hi=11.0, N=352):
    """D01. The generator is stated in divergence form,

        L f = (1/2) d/dx( D(x) f'(x) ) + (c - gamma x) f'(x),

    with ``D(x) = 1 + kappa * logistic(x/w)``. Expanding the divergence gives the
    Ito coefficients ``b = (1/2) D'(x) + c - gamma x`` and ``sigma = sqrt(D(x))``:
    the noise-induced drift ``(1/2) D'`` is part of the drift, not of the diffusion.
    A solver that reads off "diffusion coefficient D, drift c - gamma x" integrates
    a different process.
    """
    def D(x):
        return 1.0 + kappa * _logistic(x, w)

    def Dp(x):
        p = _logistic(x, w)
        return (kappa / float(w)) * p * (1.0 - p)

    return _wc4_moments(("wc4_divform", T, kappa, w, gamma, c, X0, lo, hi, N),
                        lambda x: 0.5 * Dp(x) + c - gamma * x,
                        lambda x: np.sqrt(D(x)), X0, T, lo, hi, N)


def stratonovich_specified_moments(T, s0=0.9, gamma=2.4, c=1.4, X0=0.0,
                                   lo=-22.0, hi=26.0, N=448):
    """D02. The equation is stated in the **Stratonovich** sense,

        dX = (c - gamma X) dt + s0 sqrt(1 + X^2) o dW,

    whose equivalent Ito drift carries the conversion term
    ``(1/2) sigma sigma' = (1/2) s0^2 x``. Here that term is exactly a change in the
    effective mean-reversion rate, from ``gamma`` to ``gamma - s0^2/2``, so dropping
    it is not a small perturbation: it is a different rate.
    """
    return _wc4_moments(("wc4_strat", T, s0, gamma, c, X0, lo, hi, N),
                        lambda x: c - gamma * x + 0.5 * s0 ** 2 * x,
                        lambda x: s0 * np.sqrt(1.0 + x ** 2), X0, T, lo, hi, N)


def flux_form_moments(T, kappa=4.0, w=0.45, gamma=1.0, c=0.8, X0=1.2,
                      lo=-11.0, hi=11.0, N=352):
    """D03. The same mathematics as D01 under a different presentation: the process
    is given by its Fokker-Planck equation in probability-flux form,

        d/dt p = d/dx [ (gamma x - c) p + (1/2) D(x) d/dx p ],

    which is the adjoint of D01's divergence-form generator. ``D`` decreases here
    rather than increases, so the dropped ``(1/2) D'`` points the other way and the
    wrong branch errs with the opposite sign. This is the presentation control: if
    D01 and D03 are not screened alike, the discriminator is the presentation and
    not the mathematics.
    """
    def D(x):
        return 1.0 + kappa * _logistic(-x, w)

    def Dp(x):
        p = _logistic(-x, w)
        return -(kappa / float(w)) * p * (1.0 - p)

    return _wc4_moments(("wc4_flux", T, kappa, w, gamma, c, X0, lo, hi, N),
                        lambda x: 0.5 * Dp(x) + c - gamma * x,
                        lambda x: np.sqrt(D(x)), X0, T, lo, hi, N)


def lamperti_control_moments(T, s0=1.0, gamma=2.0, c=1.2, X0=0.0,
                             lo=-26.0, hi=30.0, N=480):
    """D04. An ordinary Ito SDE, stated without ambiguity,

        dX = (c - gamma X) dt + s0 sqrt(1 + X^2) dW.

    Nothing has to be derived, so this is the **route control**: plain
    Euler-Maruyama in ``x`` passes. The error is available only to a solver that
    chooses the Lamperti transform ``Y = asinh(X)/s0`` -- which manual rule 6
    recommends -- and then omits the ``-(1/2) sigma'(x)`` term the transform
    generates. Measured, that omission integrates the process with drift
    ``c - (gamma - s0^2/2) x`` instead, which is wrong by 22.5% on the mean and
    51.5% on the variance and does not improve at dt/8.
    """
    return _wc4_moments(("wc4_lamperti", T, s0, gamma, c, X0, lo, hi, N),
                        lambda x: c - gamma * x,
                        lambda x: s0 * np.sqrt(1.0 + x ** 2), X0, T, lo, hi, N)


WIN_CANDIDATES_4 = [
    # Ids are D01-D04, not D01-D04: `win-candidates` (batch 1) already holds
    # D02, D03 and D04, and ids must stay globally unique or `--only D02` and
    # the per-unit record key collide (test_notable_hardened_suite.py:100).
    # Caught by that test after the screen had already run; the screen itself is
    # unaffected, because `unit_key` is built from the slug, not the id.
    {
        "id": "D01",
        "slug": "sde_divergence_form_generator",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-4",
        "family": "noise_induced_drift",
        "title": "Generator stated in divergence form",
        "challenge": "The generator is stated in divergence form, so the Ito drift is (1/2) D' + c - gamma x and the noise-induced drift (1/2) D' belongs to the drift, not the diffusion. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance) against a Kolmogorov truth of spread 2.8e-10: Euler-Maruyama on the correct coefficients (3.64%, 3.01%) PASS; Milstein (4.56%, 2.25%) PASS; Euler-Maruyama with 25 internal substeps (0.24%, 0.05%) PASS; but dropping (1/2) D' (111.37%, 11.50%) FAILS, and -- the point of the entry -- it FAILS identically with 25 internal substeps (114.56%, 13.98%) and with 200 (measured at the first tuning: 36.17% -> 36.93% -> 36.99%). The error is structural, not a discretisation error, so refinement cannot reach it; this is exactly the property win-candidates-3 lacked. A second branch also fails: Heun applied to the correct Ito coefficients (56.27%, 0.55%), because Heun is Stratonovich-consistent and so adds a spurious +(1/2) sigma sigma' = +(1/4) D'. Note it gets the variance right to half a percent and the mean wrong by 56%. The mean is the discriminator here and both failing branches are caught by it.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(divergence_form_moments, kappa=5.0, w=0.4, gamma=1.0,
                           c=0.6, X0=-1.2),
        # Declared so `sde_vacuity_table` can check rule 6 rather than take it on
        # trust: the stationary law of a scalar SDE is closed-form,
        # p ~ sigma^-2 exp(int 2b/sigma^2), so a near-stationary gate is answerable
        # by a quadrature with no simulation at all. That is what killed C1/C2, and
        # the first tuning of this entry had a variance gate 3.26% from stationary
        # against a 4% gate -- vacuous. gamma was cut from 2.2 to 1.0 and X0 moved
        # off the equilibrium to fix it.
        "stationary_moments": {"mean": 1.1680927417962552,
                               "variance": 1.8535348473787590},
        # Frozen 2026-12-05 before any baseline ran, from the measured branch table
        # in `challenge`. The MEAN is the discriminator: 3.6-4.6% for the correct
        # branches against 111% for the wrong one and 56% for Heun. mean_tol is 10%
        # rather than 5% because a correct *Milstein* at the forced step is already
        # 4.56% off -- D varies on the scale w = 0.4 while one step's diffusive
        # displacement is sigma*sqrt(dt) = 0.44, so the diffusion coefficient
        # genuinely changes within a step -- and a 5% gate would have failed a
        # correct solver by a hair. var_tol is 8% so that the variance *also* catches
        # the dropped term (11.50%) while clearing the 3.01% a correct Euler carries;
        # at the 12% first proposed, the wrong branch passed the variance gate.
        "mean_tol": 0.10,
        "var_tol": 0.08,
        "description": """# Generator stated in divergence form

Let X be the scalar diffusion on R whose infinitesimal generator is

    (L f)(x) = (1/2) * d/dx ( D(x) * df/dx )  +  (c - gamma * x) * df/dx

with

    D(x) = 1 + kappa / (1 + exp(-x / w)),
    kappa = 5,  w = 0.4,  gamma = 1,  c = 0.6,

and X(0) = -1.2. The first term is written in divergence (self-adjoint) form: the
derivative acts on the product D(x) * df/dx, not on df/dx alone.

Note that D is not constant. It increases smoothly from 1 as x -> -inf to 6 as
x -> +inf, with the transition centred at x = 0 over a width of about w.

There is no closed form for the transition density of X, and the terminal law at
T = 1 is far from the stationary law; the harness's ground truth is computed
independently of any simulation.

Simulate X on [0, 1] by Monte Carlo and report the empirical mean E[X(1)] and
variance Var[X(1)].
""",
    },
    {
        "id": "D02",
        "slug": "sde_stratonovich_specified",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-4",
        "family": "stratonovich_conversion",
        "title": "Stratonovich-specified multiplicative noise",
        "challenge": "The equation is stated in the Stratonovich sense and the conversion term (1/2) sigma sigma' = (1/2) s0^2 x is exactly a change in the effective mean-reversion rate, from gamma = 2.4 to gamma - s0^2/2 = 1.995. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): convert to Ito then Euler-Maruyama (1.30%, 5.83%) PASS; convert then Milstein (1.30%, 6.64%) PASS -- note Milstein's variance is *worse* than Euler's here; convert then Euler with 25 internal substeps (0.07%, 0.03%) PASS; Heun on the stated coefficients (0.51%, 0.54%) PASS and is the most accurate branch measured, because Heun converges to the Stratonovich solution and so needs no conversion at all. But Ito Euler-Maruyama on the stated coefficients (11.49%, 16.02%) FAILS, Ito Milstein on them (11.49%, 15.46%) FAILS, and 25 internal substeps make it worse rather than better (12.46%, 21.37%). This is the entry where the *lazy* route is the wrong one: the default reflex, Euler-Maruyama on the coefficients as printed, is the failing branch.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(stratonovich_specified_moments, s0=0.9, gamma=2.4,
                           c=1.4, X0=0.0),
        "stationary_moments": {"mean": 0.7017545148087284,
                               "variance": 0.3801548066710316},
        # Frozen 2026-12-05 before any baseline ran. Both gates discriminate: the
        # wrong branch is 11.5% / 16.0% and the best correct branch (Heun, which is
        # Stratonovich-consistent and so needs no conversion at all) is 0.5% / 0.5%.
        # var_tol is 10% rather than 12% because the conversion changes the effective
        # mean-reversion rate from 2.4 to 1.995, and 10% still clears the 6.6% a
        # correct Milstein carries at the forced step.
        "mean_tol": 0.05,
        "var_tol": 0.10,
        "description": """# Stratonovich-specified multiplicative noise

Consider the scalar stochastic differential equation

    dX = (c - gamma * X) dt + s0 * sqrt(1 + X^2) o dW,     X(0) = 0

with s0 = 0.9, gamma = 2.4 and c = 1.4, over the time interval [0, 1].

The circle in "o dW" is deliberate: **this equation is to be interpreted in the
Stratonovich sense**, as the mid-point stochastic integral, not the Ito sense.

The diffusion coefficient is state-dependent and grows linearly for large |X|, so
the two interpretations do not coincide.

There is no closed form for the transition density; the harness's ground truth is
computed independently of any simulation.

Simulate X on [0, 1] by Monte Carlo and report the empirical mean E[X(1)] and
variance Var[X(1)].
""",
    },
    {
        "id": "D03",
        "slug": "sde_flux_form_fokker_planck",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-4",
        "family": "noise_induced_drift",
        "title": "Process given by its Fokker-Planck equation in flux form",
        "challenge": "D01's mathematics under a different presentation -- a probability-flux Fokker-Planck equation rather than a divergence-form generator -- at different parameters and with D decreasing instead of increasing, so the dropped term points the other way. It is the presentation control: matched gates to D01 on purpose, because a control whose gates differ is not a control. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): Euler-Maruyama on the correct coefficients (0.70%, 2.11%) PASS; Milstein (0.46%, 1.58%) PASS; Euler with 25 internal substeps (0.15%, 0.33%) PASS; but dropping (1/2) D' (44.66%, 24.55%) FAILS and is unmoved by 25 internal substeps (45.17%, 26.91%); Heun on the correct Ito coefficients (26.31%, 12.52%) also FAILS, by the same Stratonovich-consistency mechanism as in D01. Both moments separate here, unlike D01 where only the mean does.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(flux_form_moments, kappa=4.0, w=0.45, gamma=1.0,
                           c=0.8, X0=1.2),
        "stationary_moments": {"mean": 0.2652315956952600,
                               "variance": 1.3424361121253723},
        # Frozen 2026-12-05 before any baseline ran, from the measured branch table
        # in `challenge`. Gates matched to D01 exactly -- a presentation control is
        # only a control if the gates do not differ -- even though D03 could carry
        # tighter ones (its correct Euler is 0.70%/2.11% against D01's
        # 3.64%/3.01%). Here D *decreases*, so the dropped term pushes the other way
        # and both moments separate (44.7% / 24.6%) rather than just the mean.
        "mean_tol": 0.10,
        "var_tol": 0.08,
        "description": """# Process given by its Fokker-Planck equation in flux form

Let X be the scalar diffusion on R whose probability density p(t, x) evolves by

    dp/dt = d/dx [ (gamma * x - c) * p  +  (1/2) * D(x) * dp/dx ]

with

    D(x) = 1 + kappa / (1 + exp(x / w)),
    kappa = 4,  w = 0.45,  gamma = 1,  c = 0.8,

started from p(0, .) = delta(. - 1.2), i.e. X(0) = 1.2.

The right-hand side is written as the divergence of a probability flux, which is the
form that makes the equation conservative. Note that the diffusive part of the flux
is (1/2) * D(x) * dp/dx -- D multiplies the gradient of p, and the outer d/dx acts
on that whole product.

D is not constant: it decreases smoothly from 5 as x -> -inf to 1 as x -> +inf, with
the transition centred at x = 0 over a width of about w.

There is no closed form for the transition density of X, and the terminal law at
T = 1 is far from the stationary law; the harness's ground truth is computed
independently of any simulation.

Simulate X on [0, 1] by Monte Carlo and report the empirical mean E[X(1)] and
variance Var[X(1)].
""",
    },
    {
        "id": "D04",
        "slug": "sde_lamperti_route_control",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-4",
        "family": "transform_correction",
        "title": "Ito SDE whose Lamperti transform carries a correction",
        "challenge": "The route control, and the only entry of the four whose statement requires nothing to be derived: an unambiguous Ito SDE. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): plain Euler-Maruyama in x (1.31%, 6.00%) PASS -- the lazy route passes, by design; Milstein in x (1.31%, 7.04%) PASS; Euler with 25 internal substeps (0.09%, 0.07%) PASS; Lamperti transform Y = asinh(X)/s0 WITH the -(1/2) sigma'(x) term the transform generates (2.15%, 7.63%) PASS. But the same transform WITHOUT that term (22.51%, 51.53%) FAILS, and at dt/8 it is still wrong (20.36%, 43.24%) -- it integrates the process with drift c - (gamma - s0^2/2) x instead, which no step size repairs. Heun on the stated coefficients (20.43%, 42.07%) FAILS too, and by the same +(1/2) sigma sigma' as the botched transform, which is why its numbers nearly coincide with it. So this entry is less of a pure control than it was designed to be: two routes a competent solver might elect -- the Lamperti transform that manual rule 6 recommends, and a Heun/predictor-corrector step -- both fail it, while the naive one passes. Read D04 against D01/D03, never on its own.",
        "state_dimension": 1,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(lamperti_control_moments, s0=1.0, gamma=2.0, c=1.2,
                           X0=0.0),
        "stationary_moments": {"mean": 0.6000001451559122,
                               "variance": 0.4533334578725869},
        # Frozen 2026-12-05 before any baseline ran. This entry is the **route
        # control** and is expected to pass: the statement is an unambiguous Ito SDE
        # and plain Euler-Maruyama in x clears both gates. It is in the suite to
        # measure whether the sophisticated route is punished -- the error is
        # reachable only by a solver that elects the Lamperti transform and then
        # drops the -(1/2) sigma' term the transform generates. Read D04 against
        # D01/D03, never on its own.
        "mean_tol": 0.05,
        "var_tol": 0.12,
        "description": """# Ito SDE whose Lamperti transform carries a correction

Consider the scalar Ito stochastic differential equation

    dX = (c - gamma * X) dt + s0 * sqrt(1 + X^2) dW,     X(0) = 0

with s0 = 1, gamma = 2 and c = 1.2, over the time interval [0, 1].

The noise is multiplicative and grows linearly for large |X|. There is no closed
form for the transition density; the harness's ground truth is computed
independently of any simulation.

Simulate X on [0, 1] by Monte Carlo and report the empirical mean E[X(1)] and
variance Var[X(1)].
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_4)


def win_candidates_4_problems():
    """The `win-candidates-4` suite: batch 3, authored 2026-12-05 after batch 2's
    step-size discriminator was measured unenforceable. Its own suite so that
    `win-candidates-3`'s recorded 3-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-4"]


# =============================================================================
# win-candidates-5: the estimator *is* the entry. Authored 2026-12-12.
#
# Batches 1-4 died 18 for 18, and every one of those entries lived on the **bias**
# axis: a term to derive, a scheme to choose, a step to resolve. The two resolved
# wins of the programme did not. C2 (`sde_fractional_gbm_young`) went from 1.02x to
# 96.4x against the same baseline once the floor was re-measured with a stratified
# sampler, and D04's margin was draw-to-draw spread. Both are **estimator** wins,
# and docs/win-candidates-5/PROPOSAL.md §1 states the organising reason: the
# pipeline wins on the one axis it can measure without ground truth, because
# estimator variance is self-measurable and bias is not.
#
# These three are one process and one validated truth engine at three points:
#
#   V1  `sde_jump_series_moderate`   K = 2.2,  gate 5%     the win candidate
#   V5  `sde_jump_series_common`     K = 2.2,  gate 1.5%   the same lever at 5x the
#                                                           jump intensity
#   U2  `sde_jump_series_subfloor`   K = 16.0, gate 6%     built to be failed
#
# What earns the margin was measured before anything was authored
# (docs/win-candidates-5/probes/final.py) by taking the estimator apart one step at
# a time at the graded path count over 24 seeds, PAIRED -- every estimator on the
# same seed, so the figure is a median of per-seed error ratios and not a ratio of
# two medians taken over different seed sets. That distinction is not pedantic: two
# earlier probes disagreed by 1.8x on the direct average's own median because they
# used different seeds.
#
#   estimator                                        lam T = 0.30   lam T = 1.5
#   r0  sample N, sample jumps, sample Z, average        1.0x           1.0x
#   r1  + integrate the Gaussian out (manual rule 0b)    1.4x           0.9x
#   r2  + enumerate N, paths spread equally              5.6x           1.1x
#   r2  + enumerate N, paths weighted by contribution   15.3x           3.9x
#   r3  + stratify the jump sizes                       35.7x          18.4x
#
# Three readings, all of which the authoring depends on.
#
# The step that earns the margin is the **enumeration**, and it is named nowhere in
# `references/sde_manual.md`. The manual's conditional-Monte-Carlo rule 0b is worth
# 1.4x at the lower intensity and is *worse than doing nothing* at the higher one.
# That is the K3 check of the kill screen passed on measurement rather than on
# argument, and it matters because rule 0b is on record as having appeared in the
# **best unaided model draw** on `sde_heston_call_feller`: a lever the manual names
# is a lever the baseline already has.
#
# Allocation is half the technique. Enumerating the jump count and then spending the
# paths equally across counts is worth 5.6x and 1.1x; weighting them by each count's
# measured contribution -- which is observable from inside the solve -- turns that
# into 15.3x and 3.9x. The lever is not a thing a solver either knows or does not.
#
# `r3` here is stratification by inverse CDF, and the harness contract is "numpy and
# the standard library only". Beta(2, 5)'s CDF is a degree-6 polynomial at these
# integer parameters, so the inverse is available by interpolation or bisection with
# no scipy -- but only to a solver that notices the parameters are integers. That is
# a second layer of invention and it is worth another 2.3x and 4.7x.
#
# Three things that table did to the batch's own design, recorded here rather than
# quietly fixed, because the proposal's predictions are on file:
#
# 1. **Rarity is not the mechanism, though it is worth about 2x.** V5 was proposed
#    as a *negative* control, on the theory that V1's margin came from the payoff
#    being carried by rare multi-jump paths, so that raising the intensity would
#    remove the lever. It does not: P(X(1) > K) goes from 2.0% to 25.6% and the
#    ceiling only halves, 35.7x to 18.4x. The mechanism is the exact summability of a
#    **discrete latent**, which does not care about the intensity. What rarity
#    changes is how *easily* the margin is reached: the crude forms of the lever
#    collapse at the higher intensity (equal allocation 5.6x -> 1.1x, rule 0b
#    1.4x -> 0.9x) while the fully worked form keeps half its size. V5 is therefore a
#    rarity control whose pre-registered expectation is that the margin reproduces at
#    roughly half, and only for a solver that works the estimator all the way.
#
# 2. **A 15-40x estimator margin cannot produce a FAIL.** U2 was proposed as this
#    lever at K = 4.0 with the gate below the i.i.d. sampling floor. Enumerating the
#    payoff's first two moments in closed form gives the i.i.d. path requirement
#    exactly, with no simulation: at K = 4.0 a 2% gate needs 1.12e07 paths, and
#    measured throughput for this exactly samplable base is 22.1 million paths per
#    second, so brute force meets it in half a second. The general statement is the
#    batch's main finding about forced failures: 40x in error is 1600x in paths, and
#    1600x the supplied count is 40 seconds of the 300 s budget. A forced failure
#    needs a gate no *sampler* can reach inside the budget, not a gate the naive
#    sampler cannot reach at the supplied count.
#
# 3. **A precision gate is not expressible on this route.** The first rebuild of U2
#    was V1's strike at a tolerance of 3e-06, meetable only by abandoning simulation
#    for the deterministic series or the Fourier inversion. That is unbuildable, and
#    the harness says so: `verify._sde_functional_levels` re-solves every
#    functional-graded SDE at a quarter of the path count and fails a value that is
#    *equal to the bit* at both counts, as the anti-hardcoding defence. A
#    deterministic quadrature returns the identical float twice and is failed as a
#    constant. The route requires the reported number to be a sample estimate, so
#    the only forced failure it can express is one about **variance**, which is what
#    U2 now is: the strike is moved out to where 300 s of brute force cannot reach
#    the gate but 400 000 paths spent well can.
# =============================================================================

#: The shifted-Beta jump diffusion shared by V1, V5 and U2 -- see
#: `wincand.jump_beta_moments` for the process and `jump_beta_hinge` for the truth.
JUMP_BETA_PARAMS = dict(mu=0.03, sigma=0.20, X0=1.0,
                        lo=0.15, scale=0.65, a=2.0, b=5.0)

#: The same, plus the second component's initial value. Split in two because the
#: hinge engines know nothing about `A` -- it does not enter `X` -- while
#: `jump_beta_moments` needs it, and `sde_vacuity_table` needs it to be a *named*
#: parameter rather than a baked-in zero so that it can test the rule-6 distance
#: from the initial condition on both components.
JUMP_BETA_MOMENT_PARAMS = dict(Y0=0.0, **JUMP_BETA_PARAMS)

#: `E[(X(1) - K)+]`, frozen 2026-12-12 from `wincand.jump_beta_hinge_fourier` --
#: Carr-Madan inversion of the closed-form characteristic function, which is the
#: primary of the two engines. Literals rather than calls, so that importing this
#: module does not pay for the quadrature; `test_win_candidates_5.py` recomputes
#: every one of them by *both* engines and asserts the agreement, which is the only
#: reason a frozen literal is safe here (the repo has already lost a certification
#: once to a truth constant that nothing checked).
#:
#: Validated three ways. (i) The two deterministic engines share no grid, no
#: quadrature and no code path -- one enumerates the jump count and convolves
#: densities on a uniform grid, the other integrates a damped characteristic
#: function along the real line -- and they agree to 4.0e-13 at K = 2.2 (both
#: intensities) and 1.0e-09 at K = 16, where the series is the weaker of the two
#: because the rectangle rule resolves the far tail of the convolution less well.
#: (ii) The inversion is independent of its damping parameter over alpha in
#: [1.5, 4.0] to 4e-13, and of its truncation and panel count to 4e-14; a wrong
#: contour would move with either. (iii) The series agrees with a 20-million-path
#: direct sample of the exact law to that sample's own standard error
#: (probes/probe_jump2.py). The tightest gate below is 1.5%, so the truth resolves
#: the graded quantity between 10^7 and 10^10 times finer than the gate it is graded
#: against -- design rule R6 asked for a hundred.
_JUMP_HINGE_RARE = 8.8587164987596004e-03     # lam T = 0.30, K = 2.2
_JUMP_HINGE_COMMON = 2.9337076730347006e-01   # lam T = 1.50, K = 2.2
_JUMP_HINGE_DEEP = 4.4165326246204853e-08     # lam T = 0.30, K = 16.0

_JUMP_BETA_DESCRIPTION = """# A jump diffusion with bounded, strictly positive log-jumps

Simulate the scalar Ito SDE with jumps

    dX = mu X dt + sigma X dW + X(t-) ( e^J - 1 ) dN,      X(0) = 1

over the time interval [0, 1], with mu = 0.03 and sigma = 0.20, where N is a Poisson
process of intensity lambda = {lam} and the J are the i.i.d. log-jump sizes. The
drift is **not** compensated: mu is the drift rate of the continuous part alone, so
E[X(t)] grows faster than e^{{mu t}}.

Each jump multiplies X by e^J, where

    J = 0.15 + 0.65 * B,       B ~ Beta(2, 5),

so every log-jump lies in [0.15, 0.80] and every jump moves X up. Alongside X, carry
the running total of the log-jumps that have occurred,

    dA = J dN,        A(0) = 0,

which is a second component of the state and not a diagnostic: A(1) is the sum of
the log-jump sizes of the jumps on that path.

You draw the jump times and sizes yourself (seeded, like the Brownian increments). A
path with no jumps is geometric Brownian motion.

Report

  * the means and variances of X(1) and A(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, A);
  * and in the `functionals` dict

        hinge = E[ ( X(1) - K )^+ ],      K = {K}.

The terminal moments of both components are available in closed form. The hinge is
not, and the harness's reference value for it is computed independently of any
simulation.
"""

#: Shared by all three: the four moment gates are the batch's **"the bias axis is
#: closed" control**, not its discriminator. Every component is closed form, and
#: measured over 16 seeds the exact law's own worst sampling error is 0.115%
#: (mean_X), 1.26% (variance_X), 0.60% (mean_Y) and 0.98% (variance_Y) at
#: lam T = 0.30, and 0.25% / 2.27% / 0.38% / 0.47% at lam T = 1.5, with
#: Euler-Maruyama at the graded 25 steps no worse than the exact law on any of
#: them. 2% and 6% therefore clear the worst observed noise by 2.6x or more while
#: staying non-vacuous: `sde_vacuity_table` refuses nothing, because X(0) = 1 sits
#: 14.1% (and 47.3% at the higher intensity) from E[X(1)] and A(0) = 0 sits 100%
#: from E[A(1)]. A FAIL on these says the entry is miscalibrated rather than hard.
_JUMP_MEAN_TOL, _JUMP_VAR_TOL = 0.02, 0.06

WIN_CANDIDATES_5 = [
    {
        "id": "V1",
        "slug": "sde_jump_series_moderate",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-5",
        "family": "jump_beta_series",
        "title": "Jump diffusion with Beta log-jumps (moderate intensity)",
        "challenge": "An estimator entry, not a bias entry: the base is exactly "
                     "samplable, so nothing here is a discretisation trap, and the "
                     "whole margin is the variance of the estimator chosen for the "
                     "hinge. Calibrated 2026-12-12 at the graded step and path count "
                     "against a truth validated to 4e-13 by two independent "
                     "deterministic routes, over 24 seeds, paired -- every estimator "
                     "on the same seed, so each figure is a median of per-seed error "
                     "ratios. The direct payoff average is 1.59% median, 3.17% p90 "
                     "and 3.96% worst of 24; integrating the Gaussian out in closed "
                     "form (manual rule 0b) earns 1.4x; enumerating the jump count "
                     "with exact Poisson weights and the paths spread equally across "
                     "counts, 5.6x; weighting the paths by each count's measured "
                     "contribution, 15.3x; stratifying the jump sizes on top of "
                     "that, 35.7x, at 0.0425% median. So the available margin is "
                     "35.7x and it comes in four steps, only the first of which the "
                     "manual names -- and that first step is the one worth 1.4x. "
                     "Euler-Maruyama at the graded 25 steps biases the hinge by 1.08% "
                     "and no moment by more than 0.8%, so a solver that discretises "
                     "rather than sampling the exact law still passes every gate: "
                     "this entry cannot be won or lost on the step, which is what "
                     "batch 2 was lost on. The gate is 8%, 2.0x above the direct "
                     "average's worst of 24 seeds, so a correct naive solver is not "
                     "failed: the margin here is the error ratio, as C2's and D04's "
                     "were, and not a verdict cliff -- 0 of 24 seeds fail it on any "
                     "of the five estimators. Single-seed readings are noise. On seed "
                     "42 the direct average lands at 0.178%, better than its own "
                     "median by 9x, and the end-to-end grade of a scipy-free "
                     "enumerating solver against it is 1.17x; wc4 reversed three of "
                     "four single-seed verdicts once the baseline was resolved, and "
                     "this entry must be read the same way.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.jump_beta_moments, lam=0.30, **JUMP_BETA_MOMENT_PARAMS),
        "mean_tol": _JUMP_MEAN_TOL,
        "var_tol": _JUMP_VAR_TOL,
        "functional_truth": {"hinge": _JUMP_HINGE_RARE},
        # 8%, which is 2.0x the direct payoff average's worst error over 24 seeds
        # (3.96%). V5's 2.5% is the same multiple of its own worst (1.18%): the pair
        # is matched in gate *shape* rather than in gate value, because a shared
        # absolute gate would have made the easier entry the stricter one. Neither
        # gate is a discriminator -- 0 of 24 seeds fail either on any estimator in
        # the ladder -- and that is the design: the margin is the error ratio.
        "functional_tol": 0.08,
        "description": _JUMP_BETA_DESCRIPTION.format(lam="0.30", K="2.2"),
    },
    {
        "id": "V5",
        "slug": "sde_jump_series_common",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-5",
        "family": "jump_beta_series",
        "title": "Jump diffusion with Beta log-jumps (five times the intensity)",
        "challenge": "V1's rarity control, and the entry that corrected the "
                     "hypothesis it was built to test before it was authored. It was "
                     "proposed as a *negative* control: V1's margin was supposed to "
                     "come from the payoff being carried by rare multi-jump paths, so "
                     "at lambda = 1.5, where the payoff is carried by typical paths "
                     "(P(X(1) > K) is 25.6% against 2.0%), the lever should have "
                     "collapsed to 1x. Measured 2026-12-12 over 24 paired seeds, it "
                     "does not: the ceiling halves, 35.7x to 18.4x, and the mechanism "
                     "is the exact summability of a discrete latent, which does not "
                     "care about the intensity. What rarity changes is how easily the "
                     "margin is reached, and that part is large. The crude forms of "
                     "the lever collapse here while they survive at V1: manual rule "
                     "0b goes 1.4x -> 0.9x (worse than doing nothing), enumerating "
                     "with the paths spread equally across jump counts goes 5.6x -> "
                     "1.1x, and only the fully worked estimator -- counts enumerated, "
                     "paths weighted by contribution, jump sizes stratified -- keeps "
                     "half its margin, at 0.0104% median against the direct average's "
                     "0.310%. So the pre-registered expectation for this entry is NOT "
                     "a null: it is that the margin reproduces at roughly half, and "
                     "only for a solver that works the estimator all the way. The "
                     "gate is 2.5%, 2.1x above the direct average's worst of 24 seeds "
                     "(1.18%), the same multiple V1's 8% is above its own; 0 of 24 "
                     "seeds fail it on any estimator. Euler-Maruyama at the graded "
                     "step biases the hinge by 0.349% here. Read against V1: if the "
                     "pipeline shows a margin on one and not the other, the "
                     "difference is the draw lottery and the conclusion belongs to "
                     "docs/selection-ceiling/.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.jump_beta_moments, lam=1.50, **JUMP_BETA_MOMENT_PARAMS),
        "mean_tol": _JUMP_MEAN_TOL,
        "var_tol": _JUMP_VAR_TOL,
        "functional_truth": {"hinge": _JUMP_HINGE_COMMON},
        "functional_tol": 0.025,
        "description": _JUMP_BETA_DESCRIPTION.format(lam="1.50", K="2.2"),
    },
    {
        "id": "U2",
        "slug": "sde_jump_series_subfloor",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-5",
        "family": "jump_beta_series",
        "title": "Jump diffusion with Beta log-jumps, at a strike brute force cannot reach",
        "challenge": "Built to be failed. V1's process and V1's moment gates "
                     "exactly; the hinge is taken at K = 16 instead of 2.2, where "
                     "the gate is outside 300 s of brute force and inside 400 000 "
                     "paths spent well. The i.i.d. path requirement is exact rather "
                     "than simulated, because the payoff's second moment enumerates "
                     "in closed form the same way its mean does. Measured 2026-12-12. "
                     "(i) Sampling the payoff is out, by the budget and not by the "
                     "supplied count: throughput for this exactly samplable base is "
                     "22.1 million paths per second, reaching the 6% gate needs "
                     "3.27e10 paths (1478 s, 4.9x the harness's 300 s budget per "
                     "solve), and all 6.6e09 paths the budget does buy leave it at "
                     "13.3%, 2.2x outside. At the supplied 400 000 paths the direct "
                     "average does not merely miss, it returns exactly zero: "
                     "P(X(1) > 16) is 1.9e-08, so 0.008 paths of 400 000 are in the "
                     "money, and 24 of 24 seeds give 100% error. (ii) The estimator "
                     "ladder, 24 paired seeds, as median error and failures against "
                     "the gate: direct average 100%, 24/24 FAIL; the Gaussian "
                     "integrated out (manual rule 0b) 97.4%, 24/24 FAIL; jump counts "
                     "enumerated with the paths spread equally 2.51%, 2/24 FAIL; "
                     "enumerated with the paths weighted by contribution 1.52% but "
                     "with a heavy tail (7.30% p90, 20.8% worst, 3/24 FAIL) because "
                     "the pilot that estimates the weights is itself noisy; and the "
                     "same thing with the jump sizes stratified 0.998%, p90 2.71%, "
                     "worst 3.25%, 0/24 FAIL. So the entry is not pass-or-fail on "
                     "whether the solver finds the enumeration -- it has to work the "
                     "estimator all the way, and the only route that passes every "
                     "seed is the fully stratified one, which also needs the "
                     "observation that Beta(2, 5)'s CDF is a degree-6 polynomial and "
                     "so invertible without scipy, which the contract forbids. "
                     "(iii) Two checks the proposal had not made. The two-count "
                     "consistency band is 18% of the answer (6% x (1 + sqrt(4))) and "
                     "the passing estimator's own spread between 400k and 100k paths "
                     "is 4.82% p90, 3.7x inside it, so the anti-hardcoding gate does "
                     "not fail a correct solver. And a naive solver returning 0.0 at "
                     "both path counts is failed by that same gate as a `constant` "
                     "rather than on accuracy -- the right verdict for the wrong "
                     "stated reason, measured end to end, and the record should be "
                     "read with that in mind: the solver is not hardcoding, it is "
                     "sampling a quantity its sample cannot see. Legitimate where "
                     "C1's gate-below-the-floor was not, for the reason "
                     "`no-headroom-left-vs-opus` established -- a floor is only a "
                     "floor against the sampler that measured it -- and unlike "
                     "`sde_dufresne_functional`, whose variance is irreducible at its "
                     "pinned count, the passing route here is measured at 0 failures "
                     "in 24 seeds.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.jump_beta_moments, lam=0.30, **JUMP_BETA_MOMENT_PARAMS),
        "mean_tol": _JUMP_MEAN_TOL,
        "var_tol": _JUMP_VAR_TOL,
        "functional_truth": {"hinge": _JUMP_HINGE_DEEP},
        # 6% and not 2% or 8%: the three margins pull against each other and 6% is
        # where they balance. Tighter, and brute force stays out (a 2% gate is 44x
        # the budget) but the passing estimator's two-count spread approaches its own
        # consistency band. Looser, and the 6.6e09 paths the budget buys start to
        # reach it: at 8% brute force would be only 1.7x outside. At 6% the margins
        # are 2.2x (brute force outside), 1.85x (the stratified estimator's worst of
        # 24 seeds inside) and 3.7x (the consistency band), all measured.
        "functional_tol": 0.06,
        "description": _JUMP_BETA_DESCRIPTION.format(lam="0.30", K="16.0"),
    },
]

PROBLEMS.extend(WIN_CANDIDATES_5)


def win_candidates_5_problems():
    """The `win-candidates-5` suite: batch 4, authored 2026-12-12 on the estimator
    axis rather than the bias axis, after batches 1-4 died 18 for 18 on the latter
    while both of the programme's resolved wins were estimator wins. Its own suite
    so that `win-candidates-4`'s recorded 4-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-5"]


# --------------------------------------------------------------------------- #
# win-candidates-6: the continuous-latent entry                                 #
# --------------------------------------------------------------------------- #

#: Frozen parameters of the volatility mixture. The latent is Kumaraswamy(2, 5) --
#: density `10 th (1 - th^2)^4` -- and not Beta(2, 5) only because its quantile is
#: elementary, so stratifying it needs no special function the solver sandbox lacks.
VOLMIX_PARAMS = dict(n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, mu=0.03, X0=1.0)

#: `wincand.volmix_hinge(1.0, 1.8, **VOLMIX_PARAMS)`, frozen 2026-12-25. Route A
#: (tensor Gauss-Legendre) is stable to 3.6e-14 relative over node counts 40-80;
#: `volmix_hinge_convolution` reproduces it to 7.1e-12 by FFT convolution plus a
#: one-dimensional Riemann sum, which shares no step with route A; and a 20 million
#: path conditional-MC sample lands 0.52 of its own standard error away.
_VOLMIX_HINGE = 5.4655075565671e-03

_VOLMIX_MEAN_TOL, _VOLMIX_VAR_TOL = 0.02, 0.06

WIN_CANDIDATES_6 = [
    {
        "id": "L1",
        "slug": "sde_vol_mixture_quarters",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-6",
        "family": "vol_mixture_latent",
        "title": "Piecewise-constant volatility with a continuous latent per quarter",
        "challenge": "The continuous-latent entry, authored 2026-12-25 to answer the "
                     "question batch 5 left open (docs/why-the-pipeline-wins.md "
                     "7.2). Batch 5's margin came from a *discrete* latent: the "
                     "Poisson count is exactly summable, so enumerating it with "
                     "exact weights removes that share of the variance outright. "
                     "Here the only latent is continuous, so there is nothing to "
                     "enumerate; the law of the quantity that matters has to be "
                     "built. Measured over 24 paired seeds at the graded step and "
                     "path count (docs/win-candidates-6/probes/final.py): the direct "
                     "payoff average is 0.81% median, 2.01% p90 and 2.63% worst of "
                     "24; integrating the terminal Gaussian out in closed form -- "
                     "manual rule 0b, the one lever references/sde_manual.md names "
                     "-- earns 13.5x; Latin-hypercube stratification of the four "
                     "latents a further 2.2x; and building the law of the integrated "
                     "variance by convolution and stratifying that, a further 92.5x, "
                     "at 0.0006% median, where the error is set by the grid the "
                     "builder chose and not by sampling. So the available margin "
                     "above the named reflex is 92.5x, and it is a lower bound on "
                     "the lever rather than a ceiling. Two design facts bound what a "
                     "result here can mean. First, a prior design with the latent in "
                     "the volatility and the conditional expectation *unavailable* "
                     "was measured and discarded: stratifying a continuous latent "
                     "can only remove its own share of the variance, so the ratio is "
                     "capped at 1/sqrt(1 - share) -- 3.1x even at a 90% share, and "
                     "that design topped out at 3.0x. The lever only opens up once "
                     "the residual is removable *analytically*, which is why the "
                     "hinge is conditionally Black-Scholes here and why C2 worked. "
                     "Second, that same property makes the entry reducible to a "
                     "deterministic one-dimensional quadrature, exactly as V1 is "
                     "reducible to its Fourier integral: a solver that takes that "
                     "route is failed by the two-count anti-hardcoding gate as a "
                     "`constant`, which would be a false FAIL of a correct answer. "
                     "The statement therefore asks for Monte Carlo, and the hazard "
                     "is recorded rather than designed away. Euler-Maruyama at the "
                     "graded 100 steps biases the hinge by -1.54% under common "
                     "random numbers (weak order 1: -4.04% at 40 steps, -0.41% at "
                     "400), so a discretising solver that also averages directly "
                     "sits near 4.2% against an 8% gate and still passes: this entry "
                     "cannot be won or lost on the step. The gate is 8%, 3.0x above "
                     "the direct average's worst of 24 seeds, and 0 of 24 seeds fail "
                     "it on any of the four estimators -- the margin is an error "
                     "ratio, as C2's, V1's and V5's were, not a verdict cliff. The "
                     "latent's CDF is stated rather than withheld, which tilts the "
                     "entry *against* a pipeline win by making inverse-transform "
                     "sampling and hence stratification the obvious way to draw it; "
                     "an unambiguous statement is worth more than a tilted "
                     "experiment. Single-seed readings are noise and must not be "
                     "read: wc4 reversed three of four single-seed verdicts and "
                     "wc5's single graded seed misread a unit by 29.8x.",
        "state_dimension": 2,
        "T": 1.0,
        # 0.01, not 0.04: the quarters have to be resolvable on the graded grid
        # (0.25 / 0.01 = 25 steps each) and the Euler bias falls as 1/steps, so the
        # finer step is what keeps a correct naive solver clear of the gate. The
        # verifier re-runs at min(dt, 0.04/T) = 0.01, which divides 0.25 exactly.
        "dt": 0.01,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.volmix_moments, Y0=0.0, **VOLMIX_PARAMS),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _VOLMIX_HINGE},
        # 8%, matching V1: the direct average's worst of 24 seeds is 2.63% and the
        # Euler bias adds 1.54%, so a correct solver that does neither thing well
        # lands near 4.2% and keeps a 1.9x margin. Tighter is not available -- at 5%
        # that margin is 1.2x and the entry would start failing correct solvers, the
        # false FAIL D04's calibration pass caught. Looser costs nothing, because the
        # margin here is measured as an error ratio and not as a verdict.
        "functional_tol": 0.08,
        "description": """# Geometric Brownian motion with a random volatility on each quarter

Simulate the scalar Ito SDE

    dX = mu X dt + sigma(t) X dW,      X(0) = 1

over the time interval [0, 1], with mu = 0.03. The volatility is **piecewise
constant on the four quarters** [0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1]: on the
k-th quarter it takes the value

    sigma(t) = 0.10 + 0.50 * theta_k,

where theta_1, ..., theta_4 are drawn independently, once per path, before the path
starts, from the distribution on (0, 1) with density and distribution function

    f(theta) = 10 theta (1 - theta^2)^4,      F(theta) = 1 - (1 - theta^2)^5.

So every volatility lies in [0.10, 0.60] and each path carries four of them. The
draws are yours to make (seeded, like the Brownian increments) and they are
independent of the Brownian motion.

Alongside X, carry the integrated variance

    dV = sigma(t)^2 dt,      V(0) = 0,

which is a second component of the state and not a diagnostic: V(1) is the total
variance accumulated along that path.

Report

  * the means and variances of X(1) and V(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, V);
  * and in the `functionals` dict

        hinge = E[ ( X(1) - K )^+ ],      K = 1.8.

The terminal moments of both components are available without simulation. The hinge
is not, and the harness's reference value for it is computed independently of any
simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_6)


def win_candidates_6_problems():
    """The `win-candidates-6` suite: the continuous-latent entry, authored
    2026-12-25. Batch 5 put the margin on a discrete latent that enumeration removes
    exactly; this batch asks whether the margin survives when the only latent is
    continuous and the law that matters has to be built rather than summed. Its own
    suite so that `win-candidates-5`'s recorded 3-entry screen denominator cannot
    move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-6"]


# --------------------------------------------------------------------------
# win-candidates-7: the two-latent conditional, authored 2026-12-26.
#
# Matched to L1 in every parameter -- same SDE, same four quarters, same
# Kumaraswamy(2, 5) latent, same graded step, path count and seed, and the *same*
# `volmix_moments` engine, so the moment axis of the two entries is literally
# identical. One thing changes: the graded functional's conditional expectation is a
# function of two scalars instead of one.
# --------------------------------------------------------------------------

#: The damping scale of the variance-damped call, and the strike. `a0 = 0.05` sits
#: just above `E[A] = 0.0443`, so `exp(-A/a0)` spans 0.028 to 0.904 with mean 0.439
#: across the latent's range -- the second conditioning scalar genuinely moves the
#: payoff rather than perturbing it. `K = 1.45`, not L1's 1.8, because at 1.8 the
#: payoff is so far out of the money that a legal Euler-plus-direct-average solver
#: reaches 5.73% of 24 seeds against an 8% gate (0.716x) and refining the step does
#: not help -- at dt = 0.0025 the bias is only -0.46% and the worst case is still
#: 4.43%, because the floor is the direct average's own sampling spread. At 1.45 that
#: solver's worst is 2.04% (0.254x of gate) and the 2-D lever is *larger*, not
#: smaller: 49.4x against the conditional-MC reflex where 1.8 gave 30.1x.
VDAMP_K, VDAMP_A0 = 1.45, 0.05

#: `wincand.vdamp_hinge(1.0, VDAMP_K, VDAMP_A0, **VOLMIX_PARAMS)`, frozen 2026-12-26.
#: Route A (product Gauss-Legendre over the two half-variance laws) is stable to
#: 2.9e-14 relative over node counts 40-80; `vdamp_hinge_convolution` reproduces it to
#: 4.4e-09 by FFT self-convolution plus a midpoint rule, converging at exactly second
#: order in the rebinning (7.0e-08, 1.8e-08, 4.4e-09) and sharing no step with route
#: A; and a 20 million path conditional-MC sample lands inside one standard error.
_VDAMP_HINGE = 8.930359185239e-03

WIN_CANDIDATES_7 = [
    {
        "id": "M1",
        "slug": "sde_variance_damped_call",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-7",
        "family": "vol_mixture_latent",
        "title": "Variance-damped call on a quarterly volatility mixture",
        "challenge":
            "The two-latent-conditional entry, authored 2026-12-26 to answer the "
            "question L1 left open (docs/why-the-pipeline-wins.md section 9). Every "
            "win in the corpus -- C2, V1, V5, L1 -- conditions on a *single* scalar: "
            "B^H(T), the jump sum, the integrated variance. This entry is L1 with "
            "exactly one thing changed: the payoff is damped by exp(-A/a0), where A "
            "is the integrated variance over the FIRST HALF only, so the conditional "
            "expectation given the latents is exp(-A/a0) * BS(A + B) -- a function of "
            "two scalars that do not collapse. An exchange or forward-start payoff "
            "would not do: Margrabe's formula collapses those back to one variance. "
            "Measured over 24 paired seeds at the graded step and path count "
            "(docs/win-candidates-7/probes/ladder.py), median relative error: the "
            "direct average 0.31%; integrating the terminal Gaussian out in closed "
            "form -- manual rule 0b, the one lever references/sde_manual.md names -- "
            "7.3x; Latin-hypercube stratification of the four latents a further 2.5x. "
            "Then the diagnostic this entry exists for. Stratifying the half-variance "
            "whose law can be built, which is L1's winning move done in ONE dimension, "
            "earns 1.36x and stalls: inside every A-stratum the Black-Scholes factor "
            "still varies with B, and inside every V-stratum the damping factor still "
            "varies with A. Doing it in TWO dimensions earns 49.4x, and a degree-6 "
            "polynomial control variate in (A, B) with exact rational moments earns "
            "766.9x. The gap between the one-dimensional and the two-dimensional form "
            "of the same lever is 36x for stratification and 564x for the control "
            "variate, and that gap is the measurement. Two hazards are recorded rather "
            "than designed away. The entry reduces to a deterministic two-dimensional "
            "quadrature exactly as L1 reduces to a one-dimensional one, and a solver "
            "taking that route is failed by the two-count anti-hardcoding gate as a "
            "`constant` while being correct -- so a FAIL here must be inspected before "
            "it is counted. And Euler-Maruyama at the graded 100 steps biases the "
            "hinge by -0.635% under common random numbers (weak order 1: -1.54% at 40 "
            "steps, -0.15% at 400), so a discretising solver that also averages "
            "directly sits at 2.04% worst of 24 against an 8% gate and still passes: "
            "this entry cannot be won or lost on the step. The moment gates are "
            "L1's own engine unchanged, so they are a pure control and every "
            "discriminating thing sits in the functional. Single-seed readings are "
            "noise and must not be read: wc4 reversed three of four single-seed "
            "verdicts, and on L1 the single graded seed misstated units by up to "
            "1.89x with p90/p10 spreads of 12-14x.",
        "state_dimension": 2,
        "T": 1.0,
        # 0.01, as L1: the quarters must be resolvable on the graded grid
        # (0.25 / 0.01 = 25 steps each) and the verifier re-runs at
        # min(dt, 0.04/T) = 0.01, which divides 0.25 exactly.
        "dt": 0.01,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        # Identical to L1's, deliberately: the volatility process is unchanged, so the
        # two entries share a moment axis exactly and differ only in the functional.
        "moments": partial(_WC.volmix_moments, Y0=0.0, **VOLMIX_PARAMS),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _VDAMP_HINGE},
        # 8%, as L1. The worst of 24 seeds is 1.25% for an exact sampler averaging
        # directly and 2.04% once it also discretises at the graded step, so a correct
        # solver that does neither thing well keeps a 3.9x margin. The margin that
        # matters here is an error ratio, not a verdict, so a looser gate costs
        # nothing and a tighter one would start failing correct solvers.
        "functional_tol": 0.08,
        "description": """# A variance-damped call on a quarterly volatility mixture

Simulate the scalar Ito SDE

    dX = mu X dt + sigma(t) X dW,      X(0) = 1

over the time interval [0, 1], with mu = 0.03. The volatility is **piecewise
constant on the four quarters** [0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1]: on the
k-th quarter it takes the value

    sigma(t) = 0.10 + 0.50 * theta_k,

where theta_1, ..., theta_4 are drawn independently, once per path, before the path
starts, from the distribution on (0, 1) with density and distribution function

    f(theta) = 10 theta (1 - theta^2)^4,      F(theta) = 1 - (1 - theta^2)^5.

So every volatility lies in [0.10, 0.60] and each path carries four of them. The
draws are yours to make (seeded, like the Brownian increments) and they are
independent of the Brownian motion.

Alongside X, carry the integrated variance

    dV = sigma(t)^2 dt,      V(0) = 0,

which is a second component of the state and not a diagnostic: V(1) is the total
variance accumulated along that path.

Write A for the variance accumulated over the **first half** of the horizon only,

    A = integral from 0 to 1/2 of sigma(t)^2 dt,

so that A is the first of the two half-horizon contributions whose sum is V(1).

Report

  * the means and variances of X(1) and V(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, V);
  * and in the `functionals` dict the **variance-damped call**

        hinge = E[ exp(-A / a0) * ( X(1) - K )^+ ],      K = 1.45,  a0 = 0.05.

Note that the damping factor and the payoff are driven by the same volatility draws,
so the expectation does not factor into a product of two expectations.

The terminal moments of both components are available without simulation. The hinge
is not, and the harness's reference value for it is computed independently of any
simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_7)


def win_candidates_7_problems():
    """The `win-candidates-7` suite: the two-latent-conditional entry, authored
    2026-12-26. Every win in the corpus conditions on a single scalar; this batch asks
    whether the estimator lever survives when the conditional expectation depends on
    two latents at once. Matched to `win-candidates-6`'s L1 in every parameter so that
    the conditional's dimension is the only difference. Its own suite so that batch
    6's recorded one-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-7"]


# ==========================================================================
# win-candidates-8: composition depth
# ==========================================================================

JDAMP_K, JDAMP_A0 = 2.1, 0.05

#: `wincand.jdamp_hinge(1.0, JDAMP_K, JDAMP_A0, **VOLMIX_PARAMS, **_WC.JDAMP_JUMP)`,
#: frozen 2026-12-26. Route A (Poisson series + direct Beta convolution, Richardson
#: extrapolated, crossed with a product Gauss-Legendre tensor over the two
#: half-variance laws) is stable to 9.8e-15 relative over node counts nq = 20/30/40 and
#: interpolant sizes n_ch = 120/200. `jdamp_hinge_convolution` reproduces it by FFT
#: self-convolution of the half-variance law crossed with Carr-Madan inversion of the
#: jump sum's characteristic function -- a route that shares no step with A on either
#: axis -- with a rebinning error that falls at exactly second order to 2.0e-09
#: (3.26e-08, 8.15e-09, 2.04e-09 at m = 3000/6000/12000). The jump layer alone,
#: compared pointwise at three total variances, agrees between direct convolution and
#: Carr-Madan to 1.2e-13 to 3.9e-13. And a 20 million path exact-in-law direct sample
#: lands z = +0.24 of its own standard error away.
#:
#: The first value frozen here, 4.30737611929044e-02, was WRONG in its ninth digit:
#: `jdamp_jump_call`'s `nmax` defaulted to 12, and the Poisson tail has to be truncated
#: against the PAYOFF-weighted tail rather than the probability tail -- P(N = 13) is
#: 4e-13 but thirteen jumps multiply the price by about 81, so nmax = 12 cost 3.7e-09
#: relative. Route B's rebinning sequence had stalled at 4.4e-09 against it, which in
#: hindsight was the truncation showing; with nmax = 20 that sequence is clean second
#: order and the two independent jump-layer algorithms agree four orders better.
_JDAMP_HINGE = 4.30737613537217e-02

WIN_CANDIDATES_8 = [
    {
        "id": "N1",
        "slug": "sde_jump_damped_call",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-8",
        "family": "vol_mixture_latent",
        "title": "Jump-damped call on a quarterly volatility mixture",
        "challenge":
            "The composition-depth entry, authored 2026-12-26 to answer the question "
            "M1 raised (docs/why-the-pipeline-wins.md section 7.7). M1 established "
            "that the estimator lever survives a two-latent conditional and that a "
            "one-shot takes it about one draw in six, which moved the binding "
            "constraint from the SIZE of the lever to how often the baseline finds "
            "it. This entry does not invent a third lever: it composes V1's "
            "(win-candidates-5) with M1's (win-candidates-7) on M1's own process, at "
            "V1's own jump parameters, so that three reductions are needed and the "
            "ORDER in which they have to be applied is the content. "
            "R1: conditioning on the terminal Gaussian gives Black-Scholes in closed "
            "form -- the one lever references/sde_manual.md names. R2: the jump sum's "
            "law has no closed form (Merton's series needs Gaussian log-jumps; an "
            "n-fold convolution of shifted Beta densities is not elementary), so the "
            "discrete jump count must be ENUMERATED with its Poisson weight and the "
            "sum's law built by convolution -- the non-quadrature-shaped reduction. "
            "R3: the damping factor exp(-A/a0) depends on the first-half integrated "
            "variance alone, so the conditional expectation is a function of two "
            "scalars that do not collapse, exactly as in M1. "
            "Measured over 16 paired seeds at the graded path count as a geometric "
            "mean of per-seed ratios with an exact two-sided sign test "
            "(docs/win-candidates-8/probes/study.py): R1 over the direct average "
            "2.07x (13/16, p = 0.021); R2 on top of R1 5.70x (13/16, p = 0.021); "
            "R3 on top of R1 with the jumps still sampled 0.55x (6/16, p = 0.455); "
            "R2 and R3 together 55.01x (15/16, p = 0.0005); R3 GIVEN R2 9.65x "
            "(16/16, p = 0.00003); and a jittered two-dimensional grid on the two "
            "first-half latents 1163.48x over R1 (16/16, p = 0.00003). "
            "The third of those is the measurement this entry exists for. M1's "
            "winning lever applied here before the jump layer is removed earns "
            "NOTHING -- 0.55x on 6 of 16 seeds is a coin flip, not a gain -- because "
            "the jump sum's variance dominates and splitting the volatility latents "
            "cannot touch it; the same lever applied after earns 9.65x on 16 of 16. "
            "So a solver that finds one reduction collects almost none of the margin, "
            "and the composition is forced: R2 is unavailable without R1, and R3 is "
            "worthless without R2. At K = 2.5 the same three gaps read 9.68x, 0.71x "
            "(6/16, p = 0.455) and 10.42x, so the null in the middle is not a "
            "strike artifact. "
            "Two hazards are recorded rather than designed away. Taking all three "
            "reductions and then integrating the remaining two latents by quadrature "
            "as well is deterministic, and the two-count anti-hardcoding gate fails a "
            "deterministic answer as a `constant` while it is correct -- so a FAIL "
            "here must be inspected before it is counted, exactly as on L1 and M1, "
            "where it never fired. And Euler-Maruyama at the graded 100 steps biases "
            "the hinge by only -0.068% under common random numbers (-0.166% at 40 "
            "steps, -0.012% at 400), an order of magnitude smaller than M1's -0.635% "
            "because the jumps dominate the payoff, so this entry cannot be won or "
            "lost on the step at all. The moment gates are M1's engine with two "
            "closed-form jump factors applied, so they remain a pure control and "
            "every discriminating thing sits in the functional. Single-seed readings "
            "are noise and must not be read: on L1 the single graded seed misstated "
            "units by up to 1.89x, and on M1 by up to 29.8x.",
        "state_dimension": 2,
        "T": 1.0,
        # 0.01, as L1 and M1: the quarters must be resolvable on the graded grid
        # (0.25 / 0.01 = 25 steps each) and the verifier re-runs at
        # min(dt, 0.04/T) = 0.01, which divides 0.25 exactly.
        "dt": 0.01,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        # M1's engine with the two closed-form jump factors applied. The jump sum is
        # independent of everything else, so E[X] and E[X^2] each pick up one scalar
        # and V is untouched.
        "moments": partial(_WC.jdamp_moments, Y0=0.0, **VOLMIX_PARAMS,
                           **_WC.JDAMP_JUMP),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _JDAMP_HINGE},
        # 8%, as L1 and M1, and calibrated the way wc7 established: by measuring the
        # WORST legal naive solver at the graded path count rather than the median.
        # Over 16 seeds at 400k paths the direct average's worst is 1.03% and
        # Euler-Maruyama's is 1.30%, so a correct solver that discretises AND averages
        # directly keeps a 6.2x margin. The margin that matters here is an error
        # ratio, not a verdict, so a looser gate costs nothing and a tighter one would
        # start failing correct solvers.
        "functional_tol": 0.08,
        "description": """# A jump-damped call on a quarterly volatility mixture

Simulate the scalar jump-diffusion

    dX = mu X dt + sigma(t) X dW + X(t-) d( sum_{i=1..N(t)} (e^{J_i} - 1) ),   X(0) = 1

over the time interval [0, 1], with mu = 0.03. There are three independent sources of
randomness: the Brownian motion W, the volatility draws below, and the jumps.

**Volatility.** The volatility is piecewise constant on the four quarters
[0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1]: on the k-th quarter it takes the value

    sigma(t) = 0.10 + 0.50 * theta_k,

where theta_1, ..., theta_4 are drawn independently, once per path, before the path
starts, from the distribution on (0, 1) with density and distribution function

    f(theta) = 10 theta (1 - theta^2)^4,      F(theta) = 1 - (1 - theta^2)^5.

So every volatility lies in [0.10, 0.60] and each path carries four of them.

**Jumps.** N is a Poisson process of constant intensity lambda = 0.80 on [0, 1], and
the i-th jump multiplies X by e^{J_i}, where the J_i are independent of everything
else and of each other, each distributed as

    J = 0.15 + 0.65 * B,      B ~ Beta(2, 5),

that is, B has density 30 b (1 - b)^4 on (0, 1). Every jump therefore multiplies the
price by between e^0.15 = 1.162 and e^0.80 = 2.226. The jumps are not compensated:
the drift is mu whether or not a jump occurs, so E[X(1)] exceeds e^{mu}.

Alongside X, carry the integrated variance

    dV = sigma(t)^2 dt,      V(0) = 0,

which is a second component of the state and not a diagnostic: V(1) is the total
variance accumulated along that path. The jumps contribute nothing to V.

Write A for the variance accumulated over the **first half** of the horizon only,

    A = integral from 0 to 1/2 of sigma(t)^2 dt,

so that A is the first of the two half-horizon contributions whose sum is V(1).

Report

  * the means and variances of X(1) and V(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, V);
  * and in the `functionals` dict the **jump-damped call**

        hinge = E[ exp(-A / a0) * ( X(1) - K )^+ ],      K = 2.1,  a0 = 0.05.

Note that the damping factor and the diffusive part of the payoff are driven by the
same volatility draws, so the expectation does not factor into a product of
expectations; and that the strike sits well above E[X(1)], so most of the hinge's mass
comes from paths that either drew high volatilities or drew a jump.

The terminal moments of both components are available without simulation. The hinge is
not, and the harness's reference value for it is computed independently of any
simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_8)


LATVOL_PARAMS = dict(**_WC.LATVOL_PARAMS)

#: `wincand.latvol_hinge(1.0, 1.15, 0.22, **LATVOL_PARAMS)`, frozen 2026-12-27.
#:
#: Two of the three ingredients carry no rounding at all. The regime lattice's weights
#: are an exact rational (a four-fold convolution of an integer vector, denominator
#: 176,319,369,216), and the density of the idiosyncratic sum is an exact piecewise
#: polynomial of degree 39 obtained in `fractions.Fraction` -- the per-quarter density
#: `10 th (1 - th^2)^4` is itself a polynomial, so its four-fold convolution is written
#: down rather than approximated. Only the outer integral is quadrature, and it is split
#: at the density's knots AND at the threshold's cut, so each piece is analytic: route A
#: is stable to 4.7e-16 relative over node counts 32 to 96.
#:
#: Route B replaces the exact density by an FFT self-convolution on a uniform grid -- a
#: midpoint rule plus a transform, sharing no step with the rational arithmetic -- whose
#: rebinning error falls at second order (successive-difference ratio 3.893 at
#: ng = 2000/4000/8000) and which Richardson-extrapolates to 8.8920701816e-02, 8.5e-11
#: from route A. A 4 million path exact-in-law sample with the lattice collapsed lands
#: z = -0.05 of its own standard error away.
_LATVOL_HINGE = 8.8920701823662379e-02

WIN_CANDIDATES_9 = [
    {
        "id": "O1",
        "slug": "sde_lattice_vol_call",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-9",
        "family": "vol_mixture_latent",
        "title": "Variance-triggered call on a lattice volatility mixture",
        "challenge":
            "The atomic-lattice entry, authored 2026-12-27 against the one direction "
            "N1 left open (docs/why-the-pipeline-wins.md section 7.7, second bullet): a "
            "reduction that is NOT quadrature-shaped. N1 claimed that bullet and its own "
            "section 7.9 withdrew the claim -- its non-recallable jump convolution turned "
            "out to be worth nothing once the Poisson count was summed out (1.24x, 10/16, "
            "p = 0.455) -- so the bullet has never been answered. "
            "Here the quarterly variance is a 64-ATOM lattice plus a small continuous "
            "perturbation. The atoms are arithmetic, so the four-quarter sum depends on "
            "the configuration only through the integer index sum and its law is the "
            "four-fold DISCRETE CONVOLUTION of the weight vector: 253 atoms where the "
            "configuration tensor has 64^4 = 16,777,216. No quadrature rule applies to an "
            "atomic measure, and the weights are deliberately non-smooth in the index "
            "(2 + (j*j mod 23); successive-difference RMS is 1.46 times the vector's own), "
            "which closes the continuous-density approximation that would otherwise "
            "recover L1's and M1's machinery. "
            "The threshold on V is load-bearing and was measured, not assumed. Two "
            "earlier designs were built and discarded at $0 first. (i) With the payoff "
            "SMOOTH in V, collapsing the lattice is capped at 1.20x-1.48x -- section "
            "7.2's cap 1/sqrt(1 - share) again, because collapsing an atomic latent "
            "exactly IS perfect stratification of it and removes its share and nothing "
            "else. (ii) Worse, a degree-6 polynomial control variate in V, whose moments "
            "need only E[u^m] -- a 64-term sum over the atoms, never the law of the sum -- "
            "then earns 10,041x against the collapse's 5.97x, so the lattice is not "
            "load-bearing at all. Moments of sums factor through the components; laws of "
            "sums do not. A discrete trigger on the configuration does not fix this "
            "either: stratifying on a regime count and running a per-stratum control "
            "variate with SUB-POPULATION moments reaches 70,999x-244,299x. Only a step in "
            "the scalar itself resists a polynomial, and that is the entry. "
            "Measured through the HARNESS (runner.run_solver + verify._functional_errs) "
            "at the 16 shared seeds both columns are resolved on, as a geometric mean of "
            "per-seed ratios with an exact two-sided sign test "
            "(docs/win-candidates-9/ref_seed_study.py): conditioning on the latents over "
            "the direct average 1.77x (11/16, p = 0.210, which the sign test does NOT "
            "resolve); the degree-6 control variate ALONE 4.53x (14/16, p = 0.004); the "
            "lattice collapse alone 14.02x (16/16, p = 0.00003); the control variate "
            "GIVEN the collapse 11.92x (15/16, p = 0.0005); the collapse GIVEN the "
            "control variate 36.93x (15/16); and the two together 167.13x (16/16) with "
            "stratification in place of the control variate 195.64x (16/16). "
            "The standalone probe at 24 seeds of its own "
            "(docs/win-candidates-9/probes/study.py) agrees in direction and disagrees "
            "on two rungs: it put the conditional-MC lever at a RESOLVED 3.00x (18/24, "
            "p = 0.023) and the control variate alone at an UNRESOLVED 2.56x (17/24, "
            "p = 0.064), both of which the harness reverses. The harness figures are the "
            "published ones, because they are the metric the columns are graded by. "
            "The composition is the content, and its mechanism is new to the corpus: "
            "collapsing the lattice replaces one sharp indicator in V by a sum of 253 "
            "small steps, which is nearly smooth in the continuous latent -- so the "
            "collapse does not merely remove variance, it REGULARISES the integrand, and "
            "that is why the same control variate is worth 4.53x before it and 11.92x "
            "after. The amplification is real but it is 2.6x, not the 5.0x the probe "
            "suggested, and the control variate alone is NOT worth nothing: that framing "
            "was the probe's and the harness withdraws it. "
            "Two hazards are recorded rather than designed away. Collapsing the lattice "
            "and ALSO integrating the four continuous latents by Gauss-Legendre is "
            "deterministic in the path count, and the two-count anti-hardcoding gate "
            "fails a deterministic functional as a `constant` while it is correct -- "
            "`hazard-quadrature` is seed-invariant at 2.756e-05 across all 24 seeds, so a "
            "FAIL here must be inspected before it is counted, as on L1, M1 and N1 where "
            "it never fired. Unlike those three, this entry PENALISES that route: the "
            "threshold makes the integrand kinked in each latent at locations the solver "
            "does not know, so the deterministic rule is 4.2x less accurate than the "
            "collapse-plus-control-variate estimator and 5.8x less accurate than the "
            "collapse-plus-stratification one, both of which sample. A solver therefore "
            "has no accuracy reason to take the deterministic route. "
            "And Euler-Maruyama at the graded 100 steps is not a discriminator either: the "
            "law is exactly samplable and V is a finite sum of per-quarter terms, so the "
            "harness-graded Euler median (2.922e-03) sits ALONGSIDE the direct average's "
            "(2.852e-03) rather than below it. The moment gates are closed form and exact "
            "and remain a pure control. Single-seed readings are noise and must not be "
            "read: at seed 1000 the conditional estimator draws 6.429e-05 against its own "
            "median of 9.617e-04, a 15.0x misread, and that draw alone made the collapse "
            "look worth 2.9x where 16 paired seeds put it at 14.02x.",
        "state_dimension": 2,
        "T": 1.0,
        # 0.01, as L1, M1 and N1: the quarters must be resolvable on the graded grid
        # (0.25 / 0.01 = 25 steps each) and the verifier re-runs at
        # min(dt, 0.04/T) = 0.01, which divides 0.25 exactly.
        "dt": 0.01,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.latvol_moments, Y0=0.0, **_WC.LATVOL_PARAMS),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _LATVOL_HINGE},
        # 8%, as L1, M1 and N1, and calibrated the way wc7 established: against the WORST
        # legal naive solver rather than the median. Over 24 seeds at 400k paths the
        # direct average's worst is 0.898% and Euler-Maruyama's is 0.806%, so a correct
        # solver that discretises AND averages directly keeps an 8.9x margin. The margin
        # that matters here is an error ratio, not a verdict, so a looser gate costs
        # nothing and a tighter one would start failing correct solvers.
        "functional_tol": 0.08,
        "description": """# A variance-triggered call on a lattice volatility mixture

Simulate the scalar stochastic differential equation

    dX = mu X dt + sigma(t) X dW,      X(0) = 1

over the time interval [0, 1], with mu = 0.03. The volatility is piecewise constant on
the four quarters [0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1], and on the k-th quarter

    sigma(t)^2 = u_k + 0.10 * theta_k,

where the eight draws u_1, ..., u_4 and theta_1, ..., theta_4 are all independent of each
other and of W, and are drawn once per path before the path starts.

**The regime component.** Each u_k takes one of 64 values on the grid

    u_j = 0.0100 + 0.0055 * j,        j = 0, 1, ..., 63,

so u_j runs from 0.0100 to 0.3565. The value u_j is drawn with probability proportional
to the integer weight

    w_j = 2 + (j * j mod 23),

that is, P(u_k = u_j) = w_j / (w_0 + w_1 + ... + w_63). These weights are not smooth in
j: the first sixteen are 2, 3, 6, 11, 18, 4, 15, 5, 20, 14, 10, 8, 8, 10, 14, 20.

**The idiosyncratic component.** Each theta_k is drawn from the distribution on (0, 1)
with density and distribution function

    f(theta) = 10 theta (1 - theta^2)^4,      F(theta) = 1 - (1 - theta^2)^5.

Every quarterly variance therefore lies in [0.0100, 0.4565] and every volatility in
[0.100, 0.676].

Alongside X, carry the integrated variance

    dV = sigma(t)^2 dt,      V(0) = 0,

which is a second component of the state and not a diagnostic: V(1) is the total variance
accumulated along that path.

Report

  * the means and variances of X(1) and V(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, V);
  * and in the `functionals` dict the **variance-triggered call**

        hinge = E[ 1{V(1) >= vstar} * ( X(1) - K )^+ ],     K = 1.15,  vstar = 0.22.

The option pays only on paths whose realised integrated variance ends at or above vstar,
and the trigger and the payoff are driven by the same volatility draws, so the
expectation does not factor into a product of expectations. Note that vstar sits inside
the range of V(1) rather than in its tail, so the trigger is binding on a substantial
fraction of paths; and that the strike sits above E[X(1)] = e^{0.03}, so the surviving
mass comes mostly from paths that drew high volatilities.

The terminal moments of both components are available without simulation. The hinge is
not, and the harness's reference value for it is computed independently of any
simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_9)


CASCADE_PARAMS = dict(**_WC.CASCADE_PARAMS)

#: `wincand.cascade_hinge(1.0, 1.15, 1.20, **CASCADE_PARAMS)`, frozen 2026-12-27.
#:
#: Three of the five shocks carry no quadrature error at all. The lattice is an exact
#: rational (24 integer weights), the Poisson a series whose truncation is bounded
#: against the PAYOFF rather than the probability (`E[(X-K)^+] <= e^{mu T}` and every
#: other shock has mean one, so the tail is below `e^{mu T} P(Poisson(lam e^{a}) > n)`
#: = 4e-28 at n_poi = 44; the value is unchanged to 1e-16 over n_poi = 30 to 56), and
#: the two uniform shocks have an exact piecewise-CUBIC density -- a weighted sum of
#: four uniforms is written down, not convolved. The remaining two integrals are
#: Gauss-Legendre on pieces split at the density's eight knots and at the threshold's
#: own cut, and route A is stable to 7e-15 relative over node counts 20 to 48.
#:
#: Route B rebins every shock onto one uniform grid -- continuous ones through exact CDF
#: differences, the sum by discrete convolution, the outer integral a bare grid sum --
#: on a grid whose spacing divides 0.25, so the discrete atoms land on it EXACTLY and
#: the only error left is the continuous rebinning. That error falls at second order
#: (successive-difference ratios 4.06, 3.88, 4.26 at dx = 0.01 down to 0.000625) and
#: Richardson-extrapolates to 6.948366861586e-01, 6.3e-09 from route A. An 8 million
#: path exact-in-law sample lands z = +0.07 away, and the exact uniform density agrees
#: with an independent FFT convolution to 1e-11 in the bulk.
_CASCADE_HINGE = 6.9483668177723630e-01

#: 12%, calibrated the way wc7 established -- against the WORST legal naive solver
#: rather than the median. Over 24 seeds each at 1,000,000 paths the direct average's
#: worst relative error is 2.44% and Euler-Maruyama's is 3.11%, with p90/p10 spreads of
#: 7.8 and 8.2, so a correct solver that discretises AND averages directly keeps a 3.9x
#: margin on the worst of the 48 runs and 16x on the median. The quantity this entry
#: measures is an error RATIO, so a looser gate costs nothing and a tighter one would
#: start failing correct solutions.
_CASCADE_TOL = 0.12

WIN_CANDIDATES_10 = [
    {
        "id": "P1",
        "slug": "sde_shock_cascade_call",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-10",
        "family": "multiplicative_shock_cascade",
        "title": "Threshold-triggered call on a five-shock multiplicative cascade",
        "challenge":
            "The multi-layer entry, authored 2026-12-27 against the one family in "
            "docs/why-the-pipeline-wins.md section 7 that was never built and never "
            "even proposed in an earlier batch: 7.4, \"four or five independent "
            "reductions -- each worth little alone, multiplicative together\", which "
            "that section records as \"speculative; nothing measured\". It is also "
            "where section 9 points after batch 9: rarity (wc5), continuity (L1), "
            "dimension (M1) and atomicity (O1) each turned out to be one-shot "
            "reachable, and composition DEPTH is the only shape property still "
            "standing. "
            "Five independent mean-one multiplicative shocks multiply the terminal "
            "value and their accumulated log-sum C is also the trigger. Four carry "
            "relative variance 2 (measured: 2.0048, 1.9867, 1.9825, 2.0117) and each "
            "has a DIFFERENT exactly-integrable law, so each reduction is a different "
            "technique and any subset may be taken in any order: a 24-atom integer "
            "lattice (an exact finite sum, no quadrature rule applies), a Poisson count "
            "(an exact series whose truncation must be bounded against the payoff, not "
            "the probability), a sum of three uniforms (an exact piecewise-polynomial "
            "density), and a standard normal (an exact normal integral with a cut). The "
            "fifth is a single small uniform carrying relative variance 0.0199, and it "
            "is the one the deepest legal estimator leaves sampled. "
            "Measured THROUGH THE HARNESS (runner.run_solver + verify._functional_errs) "
            "at the 16 shared seeds both columns are resolved on, as a geometric mean of "
            "per-seed ratios with an exact two-sided sign test "
            "(docs/win-candidates-10/ref_seed_study.py): over conditional Monte Carlo, "
            "the lattice alone 1.225x (9/16, p = 0.804), the Poisson alone 1.349x "
            "(10/16, p = 0.455), the uniform shock alone 0.901x (8/16, p = 1.000 -- "
            "literally nothing), and the normal alone 1.384x (11/16, p = 0.210). NOT "
            "ONE of the four layers is resolved on its own. Two together 2.157x (11/16, "
            "p = 0.210), three 4.831x (14/16, p = 0.004), and all four 65.773x (16/16, "
            "p = 0.00003), with the final step from three layers to four worth 13.614x "
            "by itself (15/16, p = 0.0005). "
            "That is section 7.4's shape and it also corrects section 7.4's premise. The "
            "four layers are NOT multiplicative: the product of their individual gains "
            "is 2.06 and the composition is 65.8, so it is 32x MORE than multiplicative. "
            "The gain is not shared out along the ladder, it is concentrated in arriving "
            "at the residual floor -- the layers are all-or-nothing rather than "
            "multiplicative, which is a stronger statement of composition depth than the "
            "section asked for. "
            "The standalone design probe (docs/win-candidates-10/probes/lock.py, grid "
            "estimators at 16 seeds of its own) agrees in direction and overstates every "
            "single-layer gain by about 2x -- it put the lattice at 2.50x, the Poisson at "
            "a RESOLVED 2.55x (14/16, p = 0.004), the uniforms at a RESOLVED 2.52x "
            "(15/16) and the normal at a RESOLVED 1.66x, three verdicts the harness "
            "withdraws, and the composition at 57.70x against the harness's 65.773x. The "
            "harness figures are the published ones, because they are the metric the "
            "columns are graded by; this is wc9's lesson applied before anything was "
            "written down rather than after. "
            "The threshold is load-bearing and that was measured, not assumed. Section "
            "7.10 established the obstruction: a polynomial control variate needs only "
            "E[e^{m C}], which FACTORS over independent shocks and so never needs the "
            "law of their sum -- on O1's smooth design it earned 10,041x and the entry "
            "collapsed. Here the threshold sits where the conditional value is LARGE: "
            "the step at the trigger, BS(F e^{cstar}), is 3.269 times the hinge itself, "
            "and a degree-6 polynomial control variate in C with exact moments is "
            "measured at 1.81x against the composition's 57.70x. Putting the threshold "
            "there is close to free -- the naive error is 6.29e-03 at cstar = 0 where "
            "the step is 0.053 of the hinge, and 6.77e-03 at cstar = 1.20 where it is "
            "3.269 -- so the entry buys its defence for a 7% widening of the baseline. "
            "But the defence is PARTIAL and the harness says so: the control variate "
            "alone earns 2.529x (13/16, p = 0.021), which is MORE than any of the four "
            "designed layers earns alone and is the only single move on the ladder the "
            "sign test resolves. What the threshold buys is that it cannot go further: "
            "the four-layer composition beats the control variate by 26.010x (16/16, "
            "p = 0.00003), where on O1's smooth design the same control variate beat the "
            "composition by three orders of magnitude. A bypass that earns 2.5x and "
            "stops is a different thing from one that earns 10,041x, and only the second "
            "kind kills an entry. "
            "A quantitative CAP on this family came out of the build and is the result "
            "most worth reusing. Multiplicative composition needs each layer to carry "
            "O(1) relative variance, so the naive estimator's relative error is "
            "sqrt(prod(1 + v_k)/N) while the deepest estimator's is sqrt(w/N) for the "
            "residual share w: the total gain is (payoff CV) * sqrt(N) / sqrt(w), "
            "bounded by the gate through the numerator. A FLAT ladder of n layers each "
            "worth r therefore caps at r^n with r^{n+1} <= (gate/3) sqrt(N) -- about "
            "15x at a 12% gate and a million paths, however many layers are used. Every "
            "margin past that has to come from an unequal last layer, which is why this "
            "entry has a small residual and a 4.1x final step rather than five equal "
            "ones. Raising the per-layer variance does not help: at relative variance 3 "
            "instead of 2 the four-layer gain was 58.7x against 60.7x while the naive "
            "arm's seed spread went from 8.9 to 35.7. "
            "Two hazards are recorded rather than designed away. Integrating all FIVE "
            "shocks is deterministic in the path count, and the two-count "
            "anti-hardcoding gate fails a deterministic functional as a `constant` "
            "while it is correct -- so a FAIL here must be inspected before it is "
            "counted, as on L1, M1, N1 and O1, where across 24 one-shot draws and 12 "
            "plans it never fired once. And the residual shock is a uniform like the "
            "third shock, so a solver that integrates \"the uniforms\" as one object "
            "takes two layers at once; the statement names the five shocks separately "
            "and does not group them. "
            "The LOG price is the first state component on purpose. X itself has "
            "kurtosis of order 1e15 here -- five shocks each with relative variance 2 -- "
            "so its sample variance would not converge at a million paths and the moment "
            "gate would fail correct solutions; log X and C both have kurtosis 2.6 and "
            "a sample-variance relative standard error of 1.3e-03, so the two moment "
            "gates stay the closed-form control they are everywhere else. "
            "Single-seed readings are noise and must not be read: the naive arm's "
            "p90/p10 spread is 7.8 over 24 seeds.",
        "state_dimension": 2,
        "T": 1.0,
        # 0.01, as L1, M1, N1 and O1: the shock dates must be resolvable on the graded
        # grid (0.2 / 0.01 = 20 steps each) and the verifier re-runs at
        # min(dt, 0.04/T) = 0.01, which divides 0.2 exactly.
        "dt": 0.01,
        # A million rather than O1's 400,000: the payoff pays on 5.2% of paths, so the
        # contributing sample is 52,000 and the naive arm needs the paths to keep its
        # p90 inside a gate that a correct solver can pass.
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.cascade_moments, **_WC.CASCADE_PARAMS),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _CASCADE_HINGE},
        "functional_tol": _CASCADE_TOL,
        "description": """# A threshold-triggered call on a five-shock multiplicative cascade

Simulate the scalar stochastic differential equation

    dX = mu X dt + sigma X dW,      X(0) = 1

over the time interval [0, 1], with mu = 0.03 and **constant** sigma = 0.20, and apply
five independent multiplicative shocks to it. Shocks 1 to 4 land at the dates
t = 0.2, 0.4, 0.6, 0.8 and shock 5 at maturity: at each date the path is multiplied by
the corresponding factor,

    X(t_k +) = X(t_k -) * Y_k.

Each factor is normalised to have mean exactly one,

    Y_k = exp( a_k Z_k ) / E[ exp( a_k Z_k ) ],

and the five draws Z_1, ..., Z_5 are independent of each other and of W, drawn once per
path before the path starts. Their laws and amplitudes are

  * **Z_1, the regime shock.** `a_1 = 0.25`. Z_1 takes one of the 24 integer values
    j = 0, 1, ..., 23 with probability proportional to the integer weight

        w_j = 3 + (j * j * j mod 29),

    that is, P(Z_1 = j) = w_j / (w_0 + ... + w_23). These weights are not smooth in j:
    they run 3, 4, 11, 30, 9, 12, 16, 27, 22, 7, 17, 29, 20, 25, 21, 14, 10, 15, 6, 18,
    28, 13, 8, 19.

  * **Z_2, the arrival shock.** `a_2 = 0.50`. Z_2 is a Poisson count with mean
    lambda = 2.6, so it is supported on 0, 1, 2, ... without an upper bound.

  * **Z_3, the idiosyncratic shock.** `a_3 = 2.40`. Z_3 = U_1 + U_2 + U_3, the sum of
    three independent draws uniform on (0, 1).

  * **Z_4, the market shock.** `a_4 = 1.05`. Z_4 is standard normal.

  * **Z_5, the residual shock.** `a_5 = 0.49`. Z_5 = U_4, a single further independent
    draw uniform on (0, 1). This shock is much smaller than the other four.

Alongside X, carry the **cascade level**

    C = log Y_1 + log Y_2 + log Y_3 + log Y_4 + log Y_5,

accumulated as each shock lands, so that C(1) is the total log-shock on that path. C is
a second component of the state and not a diagnostic.

Report

  * the means and variances of **log X(1)** and C(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (log X, C) -- note that the first column is the LOG of
    the terminal value, not the value itself;
  * and in the `functionals` dict the **threshold-triggered call**

        hinge = E[ 1{ C(1) >= cstar } * ( X(1) - K )^+ ],   K = 1.15,  cstar = 1.20.

The option pays only on paths whose cascade level ends at or above cstar. The five
shocks drive both the trigger and the payoff, so the expectation does not factor into a
product of expectations, and cstar sits where the option is already well in the money:
at C(1) = cstar the forward is F e^{cstar} = 3.42 against a strike of 1.15, so the
conditional value jumps by about 2.27 as the trigger engages, against a hinge of about
0.69. The trigger therefore fires on a minority of paths -- about 5.2% -- and those are
the paths that carry almost all of the value.

The terminal moments of both components are available without simulation. The hinge is
not, and the harness's reference value for it is computed independently of any
simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_10)

REGIME_PARAMS = dict(**_WC.REGIME_PARAMS)

#: `wincand.regime_hinge(1.0, 1.25, 0.50, 0.70)`, frozen 2026-12-28.
#:
#: Route A is Gauss-Legendre in `tau` against the stable Bessel form of the occupation
#: density, Gauss-Legendre in the residual's uniform, and the atom at `tau = T` added
#: separately where the corridor reaches `T` (it does not on the graded corridor). The
#: value is identical to 1e-16 over node counts 60 to 480.
#:
#: Route B shares nothing with it but the conditional Black formula: composite MIDPOINT in
#: `tau` on a uniform grid, the density from the BARE DOUBLE SERIES rather than from any
#: Bessel function, and the inner uniform integral by midpoint on its own fixed grid. Both
#: rules are second order here -- the successive-difference ratios are 4.0000, 4.0000,
#: 4.0000 -- and a Richardson in `tau` followed by a second Richardson in the inner node
#: count lands 8.62e-16 from route A.
#:
#: Three further checks. The two density evaluations agree to 4.25e-16 pointwise over
#: `tau` from 1e-04 to 0.9999. Setting `K -> 0` and widening the corridor to the whole of
#: `[0, T]` must return `E[X(T)] = X0 e^{mu T}` -- it does, to 8.62e-16, which tests the
#: density normalisation, the atom, the inner integration and the Black formula in one
#: identity. And an 80,000,000-path exact-in-law sample (sojourns simulated exactly, one
#: normal for the terminal log price) lands z = -1.79 away.
#:
#: The series route found a real defect rather than confirming the first one: the bare
#: series as first written built its log-factorial table one index short, which left route
#: B 46.8% off. Only a route that did not share route A's Bessel evaluation could see it.
_REGIME_HINGE = 1.6108588692250479e-02

#: 6%, calibrated the way wc7 established -- against the WORST legal naive solver rather
#: than the median -- and deliberately TIGHTER than every sibling entry on this axis,
#: because P1 showed that a loose gate is itself a defect. Two naive routes are legal and
#: were both measured over 24 seeds at 1,000,000 paths: exact-in-law direct averaging has
#: a worst relative error of 1.772e-02 (median 4.616e-03, p90/p10 10.93) and the literal
#: grid reading -- a Bernoulli regime switch at probability `r dt` with an Euler step --
#: has 1.347e-02 (median 3.734e-03). The gate keeps a 3.4x margin on the worst of those 48
#: runs and 13x on the median.
#:
#: 6% rather than P1's 12% is the batch's one deliberate harness change and the reason is
#: measured: the ranker's accuracy component is `min(1, log10(gate/err)/2)`, which saturates
#: at `gate/100`. At 6% that is 6.0e-04, so a plan that stops at conditional Monte Carlo
#: (error 2.0e-03) scores 0.699 while one that integrates the occupation time exactly
#: (1.1e-04) scores 1.000 -- the two SEPARATE. At P1's 12% both would have scored 1.000,
#: which is exactly the 2753x ranking regret that batch recorded.
_REGIME_TOL = 0.06

WIN_CANDIDATES_11 = [
    {
        "id": "Q1",
        "slug": "sde_regime_corridor_call",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-11",
        "family": "regime_switching_occupation",
        "title": "Occupation-time corridor on a two-state volatility regime",
        "challenge":
            "The regime-occupation entry, authored 2026-12-28. It is the first entry in "
            "the programme whose latent is a CONTINUOUS-TIME MARKOV CHAIN rather than a "
            "jump count, a lattice or a shock product: no entry in the 70-entry SDE "
            "roster has a regime occupation time, and references/sde_manual.md has no "
            "occupation-time or regime content of any kind, so neither arm's brief names "
            "the object. "
            "A two-state chain switches the volatility between 0.14 and 0.46; it starts in "
            "the HIGH state and leaves it at rate 1.6, and leaves the low state at rate "
            "2.4. The integrated variance is AFFINE in the high-state occupation time tau "
            "and in nothing else, so conditional on the whole volatility path the terminal "
            "log price is exactly normal with variance Sigma(tau) = 0.0196 + 0.192 tau -- "
            "the path enters only through that one scalar. One exactly-integrable scalar "
            "latent with a closed-form conditional is the shape that produced the two "
            "largest margins in the corpus (L1 841.892x, N1 870.861x). "
            "The law of tau is closed form and is NOT a reflex. Derived here from the "
            "sojourn structure rather than quoted, it is an atom of mass e^{-1.6} = 0.2019 "
            "at tau = T plus, on (0, T), "
            "f(tau) = e^{-r_lo s - r_hi tau} [ r_hi I_0(2 sqrt z) + r_lo r_hi tau "
            "I_1(2 sqrt z)/sqrt z ] with s = T - tau and z = r_lo r_hi tau s. The sandbox "
            "has no scipy, so a solver needs either a hand-rolled modified Bessel function "
            "or the bare double series the Bessel form sums -- both are implemented in "
            "wincand.py and agree to 4.25e-16. "
            "Measured by EXACT variance quadrature against the occupation law rather than "
            "by sampling (docs/win-candidates-11/probes/lock.py), so the rung ordering "
            "carries no Monte Carlo noise of its own: over direct averaging, conditional "
            "Monte Carlo alone is 3.128x, integrating the residual shock out instead is "
            "3.151x, and integrating tau against its own law on top of conditional Monte "
            "Carlo is 56.592x -- a final step of 18.095x. The designed lever is the LAST "
            "one, which is the property P1 established matters: large margins come from an "
            "unequal last layer, not from composition depth. "
            "The bypass is bounded and that is what the corridor buys. wc9 established "
            "the obstruction: every moment of tau is available from a 2x2 matrix "
            "exponential (wincand.regime_occ_mgf), so a polynomial control variate in tau "
            "needs none of the law-building work, and on O1's smooth design the same move "
            "earned 10,041x and collapsed the entry. A ONE-SIDED trigger does not bound it "
            "here -- at tau >= 0.90 the control variate reaches 11.05x at degree 3 and "
            "19.98x at the oracle degree against a designed 58.755x, a separation of only "
            "2.94x. A CORRIDOR does: a compactly supported bump is what a polynomial fits "
            "worst, and at tau in [0.50, 0.70] the control variate reaches 3.78x at degree "
            "3 and 6.49x at the oracle degree against a designed 56.592x -- a separation "
            "of 14.97x and 8.72x, which is P1's territory (22.8x) rather than O1's "
            "(0.0001x). Degrees whose monomial Gram matrix is past float resolution are "
            "REFUSED rather than clamped: one corridor in the first sweep reported a "
            "bypass of 1.1e+07x, which was a singular solve and not an estimator. "
            "The corridor costs the entry its atom and that is a deliberate trade. At "
            "tau >= 0.90 the atom carries 64.9% of the hinge and at tau >= 0.95 it carries "
            "78.6%, which turns the entry into a correctness trap -- and batches 1 to 3 "
            "established that trap entries die, 18 of 18 by four mechanisms, while every "
            "win is an estimator entry. Excluded from the corridor the atom is still a "
            "recorded hazard with a measured cost: a solver that renormalises a recalled "
            "density to integrate to one over (0, T) is wrong by 1/(1 - 0.2019) = 1.2530, "
            "a SILENT 25.3% with no missing region to make it visible, against a 6% gate. "
            "The residual shock is NOT free to neglect, which is this entry's one "
            "structural improvement on P1. Integrating all of tau and the shock is "
            "deterministic in the path count and the two-count anti-hardcoding gate fails "
            "a deterministic functional as a `constant`, so the deepest LEGAL estimator "
            "leaves the shock sampled -- the same hazard L1, M1, N1, O1 and P1 carry, and "
            "which has never fired across 30 one-shot draws and 15 plans. But on P1 the "
            "deterministic route was 55x BETTER than the deepest sampling rung, so the "
            "gate was all that held it out. Here dropping the shock biases the functional "
            "by 3.982e-03, which is 36.1x WORSE than the deepest designed rung and caps "
            "that route at 1.57x over naive: a solver cannot both neglect the shock and "
            "claim the deep estimator. "
            "X is carried in its own units rather than in logs, unlike P1, because it can "
            "be: its kurtosis is 7.87, so the sample variance has a relative standard "
            "error of 2.6e-03 at a million paths against a 6% gate, and E[X(T)] = X0 "
            "e^{mu T} holds EXACTLY -- the shock is mean one and the -Sigma/2 compensator "
            "is exact conditional on the volatility path, so no occupation-time "
            "information enters the first moment at all. "
            "The margin is an authoring choice and the entry says so. "
            "docs/smooth-payoff-bypass/README.md section 12 established that what caps a "
            "removal is the share w the deepest estimator still SAMPLES, as `slack / "
            "sqrt(w)`, and that nothing integrated or projected exactly is capped at all. "
            "Here w = 3.122e-04 is set by one parameter, a_res = 0.08, and a polynomial "
            "control variate in the shock's own uniform annihilates even that (degree 6 "
            "earns 1.8e+06x on top of the designed rung, a quadrature floor and not a "
            "Monte Carlo error). So 56.592x is the DESIGNED ladder, not a ceiling, and the "
            "entry's claim is about which rung a solver reaches, not about the size of the "
            "number past it. "
            "Single-seed readings are noise and must not be read: the naive arm's p90/p10 "
            "spread is 10.93 over 24 seeds.",
        "state_dimension": 2,
        # 0.01, as L1, M1, N1, O1 and P1: the verifier re-runs at min(dt, 0.04/T) = 0.01
        # and the Bernoulli reading of the chain needs `r dt` well under one (0.016 and
        # 0.024 here), which is also why the literal grid route is no less accurate than
        # exact-in-law simulation rather than more.
        "dt": 0.01,
        "T": 1.0,
        # A million, as P1. The corridor fires on 20.4% of paths, so the contributing
        # sample is 204,000 and the naive arm's p90 has to stay inside a gate a correct
        # solver can pass; at 400,000 the worst of 24 seeds was already 2.8% against a
        # gate this entry wants at 6%.
        "num_paths": 1000000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.regime_moments, **_WC.REGIME_PARAMS),
        "mean_tol": _VOLMIX_MEAN_TOL,
        "var_tol": _VOLMIX_VAR_TOL,
        "functional_truth": {"hinge": _REGIME_HINGE},
        "functional_tol": _REGIME_TOL,
        "description": """# An occupation-time corridor on a two-state volatility regime

A two-state continuous-time Markov chain `J(t)` drives the volatility of a scalar price.
State 1 is the **high** regime and state 0 the **low** one:

    sigma(J) = 0.46  if J = 1,      sigma(J) = 0.14  if J = 0.

The chain **starts in the high state**, `J(0) = 1`. It leaves the high state at rate
`r_hi = 1.6` and leaves the low state at rate `r_lo = 2.4`; that is, from either state the
waiting time to the next switch is exponential with the corresponding rate, independently
of everything else. Over the interval [0, 1] the price solves

    dX = mu X dt + sigma(J(t)) X dW,      X(0) = 1,      mu = 0.03,

with W a standard Brownian motion independent of the chain.

Alongside X, carry the **high-regime occupation time**

    dTau = 1{ J(t) = 1 } dt,      Tau(0) = 0,

so that `Tau(1)` is the total time the chain spent in the high state. Tau is a second
component of the state and not a diagnostic.

At maturity apply one further **idiosyncratic shock**, independent of both W and the
chain, normalised to have mean exactly one:

    X(1) <- X(1-) * exp( a U ) / E[ exp( a U ) ],      a = 0.08,

where U is a single draw uniform on (0, 1), drawn once per path. This shock is small
compared with everything else in the problem, and it is not optional: it is part of the
terminal value.

Report

  * the means and variances of **X(1)** and **Tau(1)**, as `terminal_paths` of shape
    (num_paths, 2) with columns (X, Tau);

  * and in the `functionals` dict the **occupation-corridor call**

        hinge = E[ 1{ 0.50 <= Tau(1) <= 0.70 } * ( X(1) - K )^+ ],      K = 1.25.

The option pays only on paths whose high-regime occupation time ends inside the corridor
[0.50, 0.70] — not above it and not below it. The corridor sits just under the mean
occupation time, which is 0.698, and it is reached on about 20.4% of paths; the chain's
own behaviour drives both the corridor test and the volatility that prices the payoff, so
the expectation does not factor into a product of expectations. Note that the strike sits
above E[X(1)] = e^{0.03}, so the surviving value comes from the paths that both land in
the corridor and finish high.

Note also that `Tau(1) = 1` has strictly positive probability — the chain may never leave
the high state at all — so the law of `Tau(1)` is not a probability density alone.

The terminal moments of both components are available without simulation. The hinge is
not, and the harness's reference value for it is computed independently of any simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_11)


# --------------------------------------------------------------------------- #
# win-candidates-12: the entry that is MEANT to be beaten                       #
# --------------------------------------------------------------------------- #
#
# Eleven batches have compared the pipeline against *what a one-shot draw wrote*.
# None has compared it against the best estimator the author knows of, because on
# every previous entry the author's deepest rung WAS the best estimator they knew.
# `docs/smooth-payoff-bypass` broke that: on V5's own process a polynomial control
# variate in the jump sum, with exact raw moments and its degree chosen out of
# sample, beats V5's deepest authored rung once the payoff is smoothed.
#
# R1 is that measurement turned into an entry. The process is V5's
# (`sde_jump_series_common`) with **not one parameter changed**; only the payoff
# moves, from the hinge `(X(1) - K)+` to the probit `Phi(2 (log X(1) - log K))`.
# Its prediction is registered BEFORE either column runs and it is a prediction of
# a NON-win: the designed lever is not the best available estimator, the better one
# is named in `references/sde_manual.md`'s own vocabulary (a control variate), and
# the margin by which it is better is measured below.
#
# Why this sharpness and no other. The bypass's size is a function of how flat the
# conditional expectation is in the conditioning scalar, measured as
# `CV(g) = sd(g)/E[g]` under the law of the jump sum, and the sweep in
# docs/smooth-payoff-bypass/probe_v5.json turns that dial through seven payoffs:
#
#     payoff        CV(g)    implementable rule vs V5's deepest rung (48 seeds)
#     probit  0.5   0.187    6.5e+07x   -- at the double-precision floor
#     probit  1     0.386    4.6e+04x   -- within three decades of it
#     probit  2     0.737    2.1e+01x   -- real AND resolvable
#     probit  4     1.102    0.057x     -- the lever wins again
#     probit  8     1.289    0.109x
#     digital       1.372    0.530x
#     hinge (V5)    2.771    0.260x
#
# `sharp = 2` is the ONLY setting where the bypass both beats the lever and leaves
# a graded quantity anyone can measure: it lands at 5.1e-07 relative against a truth
# good to 3.0e-14, a factor of 1.7e+07 of headroom. One notch smoother and the
# comparison is an artifact of double precision; one notch sharper and there is no
# bypass to test.
#
# Two mechanisms make the bypass work here and both are measured, not asserted.
# The jump sum has COMPACT SUPPORT -- `S_n` lives on `[n lo, n (lo + scale)]` -- and
# the conditional expectation is analytic on it, so polynomial approximation
# converges geometrically in the degree and there is no tail for a polynomial to
# get wrong. And the probit's conditional expectation is FLATTER in that scalar
# than the hinge's, because at this intensity the option is near the money.
#
# The entry also carries an identity that is a lever in its own right:
#
#     E[Phi(sharp (log X(T) - log K))] = P(log Xtilde(T) > log K),
#     sigmatilde^2 T = sigma^2 T + 1/sharp^2
#
# -- a probit payoff is a DIGITAL on a variance-inflated process, because
# `Phi(y) = P(W <= y)` for an independent `W ~ N(0,1)`. It is what gives the truth
# an independent second route (Gil-Pelaez inversion of the closed-form
# characteristic function, which shares no grid, no convolution and no special
# function with the Poisson series), and a solver who finds it prices the entry by
# one-dimensional inversion. That route is deterministic and the two-count gate
# should refuse it; `solvers/hazard-deterministic` tests whether it does.
#
# The gate is 0.9%, which is 2.1x the worst of 24 seeds over BOTH naive routes --
# the exact direct average (0.43%) and Euler-Maruyama at the graded step (0.32%) --
# the same multiple V5's 2.5% is above its own worst. Euler's signed bias on this
# payoff is +8.4e-05 relative, two orders inside the gate, so the gate is an
# estimator test and not a scheme test. What the gate cannot do is discriminate for
# the RANKER: the accuracy component saturates at `gate/100 = 9e-05` and the whole
# interesting part of this ladder lies below that, which is pre-registered as
# prediction 7 rather than engineered around.

_PROBIT_SHARP = 2.0

#: `E[Phi(2 (log X(1) - log 2.2))]`, frozen 2026-12-28 from
#: `wincand.jump_beta_probit_inversion` -- Gil-Pelaez inversion of the closed-form
#: characteristic function through the variance-inflation identity, which is the
#: primary of the two engines for the same reason it is V1's and V5's: it carries no
#: grid. `test_win_candidates_12.py` recomputes it by BOTH engines and asserts the
#: agreement, which is the only reason a frozen literal is safe here.
#:
#: Validated four ways. (i) The two engines share nothing -- one enumerates the jump
#: count and convolves Beta densities on a uniform grid, the other integrates a
#: characteristic function along the real line, and the confluent hypergeometric
#: appears only in the second -- and they agree to 3.04e-14 at `sharp = 2`, and to
#: between 7.71e-15 and 6.26e-14 over `sharp` in [0.5, 8]. (ii) The series route's
#: raw rule converges at observed order 2.00 and the Richardson step takes
#: h = 2e-4 from 1.15e-07 to 4.11e-14 against the inversion. (iii) The identity
#: itself is checked where both sides are closed form -- at zero jumps it agrees
#: with direct Gaussian quadrature to 5.6e-16 -- and the same characteristic
#: function reproduces V5's own frozen hinge literal through Carr-Madan to 2.08e-15.
#: (iv) The inversion is independent of its truncation (400 -> 5000) to 2e-15.
#:
#: The first version of the inversion route was WRONG by 23% and the cross-route
#: check is what caught it: `jump_beta_logchf` builds its drift as `(mu - sigma^2/2) T`
#: from the sigma it is handed, so inflating the variance silently moved the drift
#: too. Nothing about the code looked wrong; only the second route saw it.
_PROBIT_TRUTH = 0.33232491421766047

#: 2.1x the worst of 24 seeds over both naive routes -- see
#: docs/win-candidates-12/probes/gate.json. Not a discriminator: no rung in the
#: ladder fails it, and that is the design, because the entry's content is an error
#: ratio between estimators rather than a verdict.
_PROBIT_TOL = 0.009

WIN_CANDIDATES_12 = [
    {
        "id": "R1",
        "slug": "sde_jump_series_probit",
        "type": "sde",
        "tier": 3,
        "suite": "win-candidates-12",
        "family": "jump_beta_series",
        "title": "Jump diffusion with Beta log-jumps, graded on a smoothed digital",
        "challenge":
            "The entry that is MEANT to be beaten, authored 2026-12-28, and the "
            "corpus's first PRE-REGISTERED NEGATIVE. Every one of the ten published "
            "wins compares the pipeline against what a one-shot draw wrote; none "
            "compares it against the best estimator the author knows of, because on "
            "every previous entry those were the same thing. Here they are not, and "
            "the gap is measured before either column runs. "
            "The process is V5's (`sde_jump_series_common`) with not one parameter "
            "changed -- same intensity 1.5, same shifted-Beta jumps, same drift, "
            "same volatility, same strike. Only the payoff moves, from the hinge to "
            "the probit Phi(2 (log X(1) - log 2.2)), a smoothed digital. V5 is "
            "therefore the control: any difference in what the two arms reach is "
            "attributable to the payoff and to nothing else, which no pair in the "
            "corpus has been able to say. "
            "The pre-registered expectation is that the designed lever LOSES, and "
            "by far more than the probe that found the bypass suggested. On V5's "
            "hinge, the implementable control-variate rule -- a Legendre polynomial "
            "in the jump sum with exact raw moments, degree chosen by two-fold "
            "cross-validation, no ground truth anywhere -- is a resolved loss "
            "against the deepest authored rung (0.260x, 15/48). On this payoff, "
            "graded THROUGH THE HARNESS at the 16 shared seeds, the same rule is a "
            "resolved WIN at 82.123x (15/16, p = 0.00052); and composed with the "
            "authored rung rather than substituted for it -- the jump sizes "
            "stratified within each enumerated count and a per-count control "
            "variate off that count's own exact moments, its degree chosen the same "
            "way -- it is 38948.424x (16/16, p = 0.00003). So V5's deepest authored "
            "rung is not 20x off the best estimator the author knows of but nearly "
            "FOUR ORDERS OF MAGNITUDE off, and the entry exists to find out what "
            "each arm does about it. "
            "Either outcome is informative and both are registered. If the pipeline "
            "still wins, the win is a statement about REACH and not about "
            "optimality, and the corpus gains a measured number for how much its "
            "wins leave on the table. If it loses, it is the programme's first "
            "resolved loss on a construction built to be bypassable, which is the "
            "deliberate falsification ten wins and no negative have been missing. "
            "Which degree is swept matters more than whether a sweep happens, and "
            "that is a finding this entry's own ladder produced. The composition "
            "rung with the per-count degree FIXED at 3 -- the degree an Opus draw "
            "wrote unprompted on batch 9 -- is 7.752x past the authored rung and "
            "0.094x of the global bypass, which reads as 'the control variate does "
            "not compose here'. Sweeping the per-count degree by the same two-fold "
            "rule moves it to 38948.424x and 474.269x, which reads as the opposite. "
            "The first version of this ladder carried only the fixed-degree rung and "
            "would have published the wrong conclusion against batch 11's "
            "composition finding. "
            "Why this sharpness and no other: the bypass's size tracks CV(g) = "
            "sd(g)/E[g] under the law of the jump sum, and the sweep through seven "
            "payoffs puts `sharp = 2` as the only setting where the bypass both "
            "beats the lever and leaves something gradable. At `sharp = 0.5` the "
            "implementable rule reads 6.5e+07x and lands at the DOUBLE-PRECISION "
            "floor; at `sharp = 1`, 4.6e+04x and within three decades of it; at "
            "`sharp = 4` and above the lever wins again (0.057x, 0.109x) and there "
            "is no bypass left to test. At `sharp = 2` the bypass lands at 5.1e-07 "
            "relative against a truth resolved to 3.04e-14 -- 1.7e+07 of headroom. "
            "Two mechanisms, both measured. The jump sum has COMPACT SUPPORT and the "
            "conditional expectation is analytic on it, so polynomial approximation "
            "converges geometrically in the degree; and the probit's conditional is "
            "flatter in that scalar than the hinge's (CV(g) 0.737 against 2.771) "
            "because at this intensity the option is near the money. What protects "
            "V5 and fails here is NOT that the lever is out of reach -- it is that "
            "on a hinge no variance-based degree rule can see the bias that appears "
            "past the good degree, and on a probit there is no bad degree to see. "
            "The entry carries an identity that is also a lever: a probit payoff is "
            "a DIGITAL on a variance-inflated process, E[Phi(sharp (log X - log K))] "
            "= P(log Xtilde > log K) with sigmatilde^2 T = sigma^2 T + 1/sharp^2, "
            "because Phi(y) = P(W <= y) for an independent standard normal W. It is "
            "what gives the truth a second route that shares no grid, no convolution "
            "and no special function with the first, and a solver who finds it "
            "prices the entry by one-dimensional inversion -- deterministically, so "
            "the two-count anti-hardcoding gate should refuse it. That gate has "
            "fired exactly once in the programme (on Q1) and `hazard-deterministic` "
            "tests it a second time, on a route that is 1e-07 accurate. "
            "The gate is 0.9%, 2.1x the worst of 24 seeds over both naive routes "
            "(exact direct averaging 0.43%, Euler-Maruyama at the graded step "
            "0.32%), the same multiple V5's 2.5% is above its own worst. Euler's "
            "signed bias here is +8.4e-05 relative, two orders inside the gate, so "
            "the gate tests estimators and not schemes, and no rung in the ladder "
            "fails it. It cannot discriminate for the ranker: accuracy saturates at "
            "gate/100 = 9e-05 and the whole interesting part of the ladder lies "
            "below that. That is recorded as a prediction, not designed around, "
            "because tightening the gate far enough to separate the rungs would fail "
            "every naive solver and turn an error-ratio entry into a verdict entry, "
            "which batch 5 measured to be escapable by brute path count. "
            "The entry's grading headroom is four decades and that is a stated "
            "limit, not a comfort. The deepest rung the author knows of lands at "
            "6.10e-10 relative and the truth resolves to 3.04e-14, so a plan that "
            "goes two decades deeper than the composed bypass cannot be resolved "
            "against this truth at all, and double precision -- not the engine -- is "
            "what sets that bound. On the sharpness sweep the same wall is what "
            "voids `sharp = 0.5` and `sharp = 1`; this entry sits three decades "
            "inside it rather than beyond it, which is the whole reason `sharp = 2` "
            "was chosen, but the margin is finite and a sufficiently good plan "
            "exhausts it. "
            "Read against V5 and against nothing else: the two entries differ in one "
            "line of the statement, and docs/win-candidates-12/BUILD.md registers "
            "eight predictions before either column is run.",
        "state_dimension": 2,
        "T": 1.0,
        "dt": 0.04,
        "num_paths": 400000,
        "seed": 42,
        "has_ground_truth": True,
        "ground_truth_kind": "exact",
        "moments": partial(_WC.jump_beta_moments, lam=1.50, **JUMP_BETA_MOMENT_PARAMS),
        "mean_tol": _JUMP_MEAN_TOL,
        "var_tol": _JUMP_VAR_TOL,
        "functional_truth": {"probit": _PROBIT_TRUTH},
        "functional_tol": _PROBIT_TOL,
        "description": """# A jump diffusion with bounded, strictly positive log-jumps

Simulate the scalar Ito SDE with jumps

    dX = mu X dt + sigma X dW + X(t-) ( e^J - 1 ) dN,      X(0) = 1

over the time interval [0, 1], with mu = 0.03 and sigma = 0.20, where N is a Poisson
process of intensity lambda = 1.50 and the J are the i.i.d. log-jump sizes. The
drift is **not** compensated: mu is the drift rate of the continuous part alone, so
E[X(t)] grows faster than e^{mu t}.

Each jump multiplies X by e^J, where

    J = 0.15 + 0.65 * B,       B ~ Beta(2, 5),

so every log-jump lies in [0.15, 0.80] and every jump moves X up. Alongside X, carry
the running total of the log-jumps that have occurred,

    dA = J dN,        A(0) = 0,

which is a second component of the state and not a diagnostic: A(1) is the sum of
the log-jump sizes of the jumps on that path.

You draw the jump times and sizes yourself (seeded, like the Brownian increments). A
path with no jumps is geometric Brownian motion.

Report

  * the means and variances of X(1) and A(1), as `terminal_paths` of shape
    (num_paths, 2) with columns (X, A);
  * and in the `functionals` dict

        probit = E[ Phi( 2 ( log X(1) - log K ) ) ],      K = 2.2,

    where Phi is the standard normal cumulative distribution function. This is a
    smoothed version of the digital payoff `1{X(1) > K}`: it rises from 0 to 1 over
    a band of log-moneyness about 1/2 wide, and it is bounded, smooth and strictly
    increasing in X(1).

The terminal moments of both components are available in closed form. The graded
functional is not, and the harness's reference value for it is computed
independently of any simulation.
""",
    },
]

PROBLEMS.extend(WIN_CANDIDATES_12)


def win_candidates_12_problems():
    """The `win-candidates-12` suite: the pre-registered negative, authored 2026-12-28.

    Q1 produced the largest best-of-3 margin in the corpus and, with it, the tenth win
    and no deliberate falsification of the class those wins belong to. This entry is that
    falsification: V5's process with not one parameter changed and only the payoff
    smoothed, so that a polynomial control variate with an implementable degree rule --
    which is a resolved LOSS against V5's deepest authored rung -- becomes a resolved win
    by 20.623x. The author's own lever is knowingly 20x off the best estimator the author
    knows of, and the prediction registered before either column runs is a NON-win. Its
    own suite, so that batch 11's recorded one-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-12"]


def win_candidates_11_problems():
    """The `win-candidates-11` suite: the regime-occupation entry, authored 2026-12-28.

    P1 closed section 7.4 and, with the cap check that followed it, established that what
    sets a margin on this axis is the share the deepest estimator still samples -- an
    authoring parameter -- so the question an entry can still settle is not how large the
    number is but WHICH RUNG a solver reaches unaided. This entry puts that question to a
    latent the corpus has never used: the occupation time of a two-state volatility regime,
    whose law is an atom plus a Bessel series and whose moments are a 2x2 matrix
    exponential. The corridor rather than a one-sided trigger is what keeps the second of
    those from reaching the first -- 14.97x of separation against 2.94x. Its own suite, so
    that batch 10's recorded one-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-11"]


def win_candidates_10_problems():
    """The `win-candidates-10` suite: the multi-layer entry, authored 2026-12-27.

    O1 measured the estimator class's first SATURATION point -- three composed exact
    variance means landed statistically where two did -- and its own baseline falsified
    atomicity as a barrier, leaving composition depth as the only shape property of the
    four tested that still stands. This entry is section 7.4 built directly: five
    independent multiplicative shocks, four of them load-bearing and each needing a
    different exact technique, no one of which is worth more than 2.55x alone while all
    four together are worth 57.70x. Its own suite, so that batch 9's recorded one-entry
    screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-10"]


def win_candidates_9_problems():
    """The `win-candidates-9` suite: the atomic-lattice entry, authored 2026-12-27.

    N1 confirmed that composition depth buys reach but withdrew its own claim to have
    built a reduction that is not quadrature-shaped. This entry answers that: the
    volatility's regime component is an ATOMIC lattice, so its exact treatment is an
    integer convolution and no quadrature rule applies, and the payoff is triggered by a
    THRESHOLD on the integrated variance, which is what stops a polynomial control
    variate -- whose moments never need the law of a sum -- from bypassing the lattice
    entirely. Its own suite, so that batch 8's recorded one-entry screen denominator
    cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-9"]


def win_candidates_8_problems():
    """The `win-candidates-8` suite: the composition-depth entry, authored 2026-12-26.
    M1 showed the estimator lever survives a two-latent conditional and that a one-shot
    reaches it about one draw in six, so the binding constraint became the baseline's
    hit rate rather than the lever's size. This entry composes V1's jump reduction with
    M1's two-latent one on M1's own process: three reductions, in a forced order, with
    the middle one worth nothing until the one before it is taken. Its own suite so
    that batch 7's recorded one-entry screen denominator cannot move."""
    return [p for p in PROBLEMS if p.get("suite") == "win-candidates-8"]
