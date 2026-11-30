"""Common random numbers, and the strong/weak order study built on them.

``verification_manual.md`` §18-19. Self-convergence in ``dt`` is only meaningful
when every refinement level is driven by the **same** Brownian path; the ``seed``
argument cannot deliver that, because ``standard_normal((M, Nt))`` and
``standard_normal((M, 2Nt))`` from one seed are unrelated draws and the coarse
increments are not sums of the fine ones. The contract therefore takes the
increments explicitly.

Two asymmetries from §19 are enforced here rather than left to the caller, because
treating the two orders as equally reliable fails correct solvers:

* **The strong order gates.** CRN makes ``X^dt - X^{dt/2}`` a pathwise difference,
  so its mean is measured with very little variance. Measured on GBM at 20 000
  paths: 0.488 for Euler-Maruyama, 1.006 for Milstein.
* **The weak order is a diagnostic.** It is a difference *of means*, so the MC
  error does not cancel, and for some (scheme, phi) pairs the leading weak-error
  term vanishes outright and ``log2(w0/w1)`` returns garbage -- measured, 4.18 on
  GBM with Euler-Maruyama and ``phi = tanh``, purely because ``w1`` had fallen
  below its own standard error. So the estimate is taken across several ``phi``,
  anything at the noise floor is discarded, and an indeterminate result is **not**
  a failure.
"""

from __future__ import annotations

import math

import numpy as np


def ladder_spec(num_paths, dt0, T, levels=3, seed=42, m=None):
    """``[{crn payload}, ...]`` coarse to fine, all coarsenings of one path.

    The payloads are seeds and shapes rather than arrays: the sandbox child
    rebuilds the increments deterministically, so the finest level's 160 MB never
    crosses a process boundary (manual §18's memory note).
    """
    Nt0 = max(1, round(float(T) / float(dt0)))
    fine = Nt0 * 2 ** (levels - 1)
    out = []
    for k in range(levels):
        out.append({"seed": int(seed), "num_paths": int(num_paths), "Nt_fine": int(fine),
                    "T": float(T), "aggregate": 2 ** (levels - 1 - k), "m": m,
                    "dt": float(T) / (Nt0 * 2 ** k)})
    return out


#: The largest fine increment array one solve may be handed when the spec declares
#: sub-increments. The child holds it once (``dW_sub`` is a view of it, ``dW`` its
#: small sum), so this bounds the extra memory a sub-step channel costs a solve. The
#: harness hands N01 a 1000 x 6400 x 2 grid, 0.1 GB; the kernel evaluates at more
#: paths than the harness grades at, and without a cap 50 000 paths at the same
#: resolution would be 5 GB per level.
SUB_INCREMENT_MAX_BYTES = 1024 ** 3


def with_sub_increments(payloads, sub_dt, *, max_bytes=None):
    """``(payloads, detail)``: the same levels, each also handed ``dW_sub``.

    ``sub_dt`` is the sub-step the spec declares (the graded ``dt`` divided by
    ``sub_increments_per_step``). It is held **fixed across every level**, which is
    what the harness does: its fine grid is one array and each coarser step is a
    larger block of the same sub-increments. A per-level ``S`` would refine the
    Brownian path along with the step, and the Levy area a scheme assembles from it
    would change resolution between the levels the order is read from.

    Every level shares one fine grid, so the sub-step count per step is the
    ladder's aggregate times one factor ``k``. ``k`` is the declared resolution,
    reduced until the fine array fits :data:`SUB_INCREMENT_MAX_BYTES`. Below two
    sub-steps on the finest level the channel is **withheld** rather than sent: a
    single sub-increment per step carries no area at all, and a scheme that builds
    the area as a left-point sum would read zero, which is worse than the
    conditional-mean fallback it takes when ``dW_sub`` is absent.
    """
    max_bytes = SUB_INCREMENT_MAX_BYTES if max_bytes is None else int(max_bytes)
    if not payloads or not sub_dt or float(sub_dt) <= 0.0:
        return payloads, None
    base = payloads[0]
    fine, T = int(base["Nt_fine"]), float(base["T"])
    paths, m = int(base["num_paths"]), max(int(base.get("m") or 1), 1)
    wanted = max(1, round((T / fine) / float(sub_dt)))
    fits = int(max_bytes // max(paths * fine * m * 8, 1))
    k = min(wanted, fits)
    finest_sub = min(int(p["aggregate"]) for p in payloads) * k
    detail = {"sub_dt_declared": float(sub_dt), "factor_declared": int(wanted),
              "factor": int(k), "sub_steps_finest_level": int(finest_sub),
              "fine_bytes": int(paths * fine * k * m * 8), "max_bytes": int(max_bytes)}
    if finest_sub < 2:
        detail["withheld"] = (
            f"{paths} paths x {fine} steps x {m} channel(s) leaves room for "
            f"{finest_sub} sub-step(s) per finest step under the "
            f"{max_bytes / 1024 ** 3:.1f} GiB cap; fewer than two carry no Levy area, "
            f"so dW_sub is not sent and the solver takes its dW_sub=None branch")
        return payloads, detail
    if k < wanted:
        detail["reduced"] = (
            f"declared {wanted} sub-steps per fine step reduced to {k} to fit the "
            f"{max_bytes / 1024 ** 3:.1f} GiB cap at {paths} paths")
    # `substeps` carries the **count** per step, which on this side is the level's
    # own aggregate: the kernel chooses its fine grid so that one step is exactly the
    # declared number of sub-increments. It was `True` until 2026-11-28, when the
    # harness's field became a declarable count that need not equal its aggregate
    # (plan-harden-notable.md §16f) -- and a payload that says `True` where the other
    # grader says `8` cannot be compared with it at all.
    out = [{**p, "Nt_fine": fine * k, "aggregate": int(p["aggregate"]) * k,
            "substeps": int(p["aggregate"]) * k} for p in payloads]
    return out, detail


def graded_payload(num_paths, dt, T, seed=42, m=None):
    """The one-level CRN payload for the graded call, at the graded ``dt``.

    The graded call normally passes no increments (the solver draws from ``seed``).
    On a spec with sub-increments it has to pass both, because the harness does:
    a solver whose Levy-area branch only runs when ``dW_sub`` is supplied would
    otherwise be graded by the kernel on its fallback and by the harness on its
    real scheme. Built through :func:`ladder_spec` so the shapes match a ladder
    level exactly.
    """
    return ladder_spec(num_paths, dt, T, levels=1, seed=seed, m=m)


#: The half-width of the band :func:`guards` judges the strong order against --
#: two-sided and one-sided alike. Named because the abstention rule is stated
#: *against the band*: an estimate whose own uncertainty admits more than the band
#: cannot decide the question the band asks, whichever side it is on.
STRONG_BAND = 0.4

#: The two values :func:`guards` reports as ``strong_band`` and ``driver`` publishes
#: as ``summary.order_band``. Both are **one-sided**: the gate charges a shortfall
#: and never an overshoot. They differ in the floor the shortfall is measured from --
#: the declared scheme's expected order, or the lowest order any of the spec's
#: declarations would allow when the plan did not state its family.
#:
#: ~~"two-sided"~~ was the declared label until §10k. It is gone because the gate no
#: longer has a second side to fail on, and leaving the word in place would have
#: described the flag as if it were still the verdict.
BAND_DECLARED = "one-sided below the declared floor (an overshoot is flagged, not failed)"
BAND_UNDECLARED = "one-sided (scheme family undeclared in the plan)"

#: A pathwise difference below this fraction of the terminal values is the
#: arithmetic, not the scheme.
#:
#: This is the floor the *strong* order needs, and it is not the one ``weak_order``
#: uses. ``s0`` and ``s1`` are means of **absolute** differences, so they are
#: strictly positive and their own standard error is ~``1/sqrt(M)`` of themselves
#: however tiny they are: on ``sde_bm_with_drift``, where Euler-Maruyama is pathwise
#: exact, ``s0 = 9.4e-15`` with ``se_s0/s0 ~ 0.007``, and ``log2(s0/s1)`` came back
#: 2.27 with an error bar of 0.014 -- a confident measurement of floating-point
#: noise, reported as ``orders_ok: True`` against a declared floor of 1.0. No error
#: bar can catch that, because the quantity really is that well determined; what it
#: is not is a discretization error. The scale it has to be compared against is the
#: terminal values themselves.
#:
#: 1e-12 rather than a few multiples of eps because the accumulation over ``Nt``
#: steps is itself eps-scaled and ``strong_order`` does not see ``Nt``. The
#: asymmetry licenses the slack: per plan §11 D8b an abstention costs nothing, so a
#: false abstention is free and a false *verdict* on roundoff is the bug being
#: fixed. No SDE scheme in this repo reaches a relative 1e-12 pathwise difference at
#: a practical ``dt`` without being exact.
ROUNDOFF_REL = 1e-12


def strong_order(terminals, component=0):
    """``(order, detail)`` from three coarse-to-fine terminal-path arrays.

    The detail carries the estimate's **own uncertainty**, which is what makes an
    abstention possible one level up. ``s0`` and ``s1`` are sample means, so the
    jackknife standard error of each *is* ``std(ddof=1)/sqrt(M)`` -- one pass, no
    resampling loop -- and the order is ``log2(s0) - log2(s1)``, so the delta method
    propagates them::

        var(order) = [var(d0)/(M s0^2) + var(d1)/(M s1^2) - 2 cov(d0,d1)/(M s0 s1)] / ln(2)^2

    The covariance term is not optional: ``d0`` and ``d1`` share the middle level's
    paths, so dropping it overstates the bar.

    Why this is needed, measured: ``sde_ginzburg_landau_s6/2-tamed-milstein``
    returns 0.220 and 2.730 for the same scheme against the same spec at 50 000
    paths -- a factor of 12.4 -- and ``orders_ok`` was ``True`` at both ends. At
    ``sigma = 6`` the pathwise differences are violently heavy-tailed, so ``s0`` and
    ``s1`` are sample means with enormous standard errors and ``log2(s0/s1)``
    inherits all of it. ``weak_order`` has had this discipline since it was written;
    the strong order, which is the one that *gates*, had none.

    A **median** absolute difference ships beside the mean as a diagnostic (plan
    §11 D8, part 3). It has bounded variance under the same tails and yields the
    same exponent whenever the tail index does not drift across the ladder, so it is
    the candidate for gating where the mean-based estimate can only abstain. It does
    not gate yet: promotion is conditional on it tracking the mean-based estimate on
    ``3-log-transform-euler``, where the log transform makes the noise additive and
    the mean-based estimate is already tight to 1.1x across 11 runs.
    """
    X = [_component(x, component) for x in terminals]
    d0, d1 = np.abs(X[0] - X[1]), np.abs(X[1] - X[2])
    count = int(len(d0))
    s0, s1 = float(np.mean(d0)), float(np.mean(d1))
    # The scale the differences are roundoff *relative to*: the terminal values at
    # the finest level, which is what any of these differences is a difference of.
    scale = float(np.mean(np.abs(X[-1])))
    detail = {"s0": s0, "s1": s1, "terminal_scale": scale,
              "roundoff_floor": ROUNDOFF_REL * scale, "count": count,
              **_median_order(d0, d1)}
    if count > 1:
        detail["se_s0"] = float(np.std(d0, ddof=1) / np.sqrt(count))
        detail["se_s1"] = float(np.std(d1, ddof=1) / np.sqrt(count))
    if s0 <= 0.0 or s1 <= 0.0:
        return None, {**detail, "reason": "a pathwise difference of exactly zero"}
    if count > 1:
        cov = float(np.cov(d0, d1, ddof=1)[0, 1]) / count
        variance = (detail["se_s0"] ** 2 / s0 ** 2 + detail["se_s1"] ** 2 / s1 ** 2
                    - 2.0 * cov / (s0 * s1)) / np.log(2.0) ** 2
        detail["se_order"] = float(np.sqrt(max(variance, 0.0)))
    return float(np.log2(s0 / s1)), detail


def _component(x, component=0):
    """One state component of a terminal-path array, as a flat ``(M,)`` vector."""
    flat = np.asarray(x, dtype=float).reshape(len(x), -1)
    return flat[:, min(int(component), flat.shape[1] - 1)]


def _median_order(d0, d1):
    """The same exponent off the **median** absolute difference. Diagnostic only."""
    m0, m1 = float(np.median(d0)), float(np.median(d1))
    out = {"median_s0": m0, "median_s1": m1, "median_order": None}
    if m0 > 0.0 and m1 > 0.0:
        out["median_order"] = float(np.log2(m0 / m1))
    return out


#: How many standard errors wide the interval is that has to fit inside the band.
#: 2.0, which is this repo's ``ci_mult`` everywhere else, so "the error bar admits
#: more than the band" is the same sentence in the same units as every other SDE
#: comparison: the estimate's two-standard-error interval must fit inside the band
#: it would be judged against, or it cannot decide what the band asks.
#:
#: Measured, on three configurations that must come out differently: a correct
#: additive-noise Euler-Maruyama at order 0.993 has ``se_order = 0.0069``, 29x
#: inside the bar; a solver that ignores the supplied increments has 0.0096 and
#: stays a **failure**, which is the one verdict that must survive; a multiplicative
#: scheme at ``sigma = 6`` has 0.265 and abstains.
ORDER_CI_MULT = 2.0


#: The abstention a plan earns by declaring ``exact_sampling_components`` (F18).
#: Stated once because it is also what the metrics block carries, so a reader sees
#: the same sentence the kernel acted on.
EXACT_SAMPLING_REASON = (
    "the plan declares this component's transition to be sampled exactly, so it "
    "draws from the exact conditional law instead of consuming the supplied "
    "Brownian increment: the CRN levels decorrelate, the pathwise differences do "
    "not shrink, and the ratio measures the auxiliary randomness rather than a "
    "discretization that is not there")


#: Families whose step generates its own auxiliary randomness instead of consuming the
#: supplied Brownian increments, so a near-zero strong order is the expected reading
#: rather than a defect.
#:
#: Keyed on **non-consumption, not exactness**, and that distinction is the whole
#: finding. `quadratic-exponential` is in the set although QE is explicitly *not*
#: exact sampling -- its variance leg is a moment-matched approximation to the
#: non-central chi-squared transition -- because it draws `Z_V` and `U` fresh each
#: step and therefore cannot consume the increments either way. B03's QE plan read
#: `sde_manual.md`, correctly concluded it was not doing exact sampling, and declined
#: the declaration on that basis; the field's name and the manual's old wording both
#: pointed at exactness while the kernel's use of it was always about consumption.
#:
#: This set does **not** grant the abstention -- :func:`abstention` still requires the
#: plan's own ``exact_sampling_components``, because "ignores the supplied increments"
#: is a real defect on every other family and the kernel cannot tell the two apart by
#: measurement. What the set does is make the missing declaration *sayable*: when the
#: family implies exact sampling, nothing is declared, and the order comes back near
#: zero, :func:`undeclared_exact_sampling` produces the sentence the plan needs to act
#: on, and the evaluator reports it instead of the bare "erratic in dt".
#:
#: Measured on `sde_heston_call_feller` (B03, Sonnet, 2026-10-31): a correct Andersen-QE
#: plan declared `scheme_family: quadratic-exponential`, read a strong order of -0.0021,
#: and was scored **3** for "the estimator is erratic in dt". Its three prices were all
#: inside their gates -- the harness passed it 10/10 -- and the 3 cost it the selection
#: to a plain Euler plan that could not allocate at grading scale. The plan had found
#: the field and written "do **not** declare `exact_sampling_components` for this plan"
#: in its own SOLUTION.md, reasoning from the manual that QE is not literal exact
#: sampling. It was right about that and wrong about the rule, which is why the fix is
#: the wording in three places and not a new mechanism.
EXACT_SAMPLING_FAMILIES = frozenset({"exact-transition", "quadratic-exponential"})

#: How close to zero the strong order has to read before the missing declaration is
#: worth raising. Wide, because the point is to prompt a declaration the plan either
#: makes or refuses, not to decide anything: `guards` still fails the plan.
NEAR_ZERO_ORDER = 0.25


def undeclared_exact_sampling(family, strong, exact_sampling):
    """The hint for a plan whose family implies exact sampling but declares none.

    ``None`` when the question does not arise: a family outside
    :data:`EXACT_SAMPLING_FAMILIES`, a declaration already present, or a strong order
    far enough from zero that the ladder plainly measured something.
    """
    if exact_sampling:
        return None
    if str(family or "").strip().lower() not in EXACT_SAMPLING_FAMILIES:
        return None
    if strong is None or not np.isfinite(strong):
        pass
    elif abs(float(strong)) > NEAR_ZERO_ORDER:
        return None
    reading = ('non-finite' if strong is None or not np.isfinite(strong)
               else f'{float(strong):.4g}')
    return (f"the plan declares scheme_family {family!r}, whose step generates its "
            f"own randomness rather than consuming the supplied Brownian increments, "
            f"and the strong order reads {reading} -- the reading the CRN ladder "
            f"gives in exactly that case. The test for "
            f"`exact_sampling_components` is **non-consumption, not exactness**: if "
            f"this component draws its own normals or uniforms each step, declare "
            f"its index in SOLUTION.md's frontmatter as "
            f"`exact_sampling_components: <i>, <j>` and the order study will abstain "
            f"on it instead of failing it. That holds for a moment-matched "
            f"approximation such as Andersen QE just as it does for a literally "
            f"exact draw -- QE is not exact sampling and still qualifies, because it "
            f"cannot consume the increments either way. An abstention is not a pass: "
            f"it forfeits the order check's evidence rather than charging a penalty. "
            f"If instead this component *was* stepped with the supplied increments, "
            f"the near-zero order is a real defect and declaring it would hide it: "
            f"fix the solver")


def at_roundoff(detail):
    """True where both pathwise differences of a component sit at its roundoff floor.

    The one abstention that is evidence of something rather than its absence: every
    level returned the same terminal values to arithmetic precision, so the scheme
    integrates this component exactly (``dS = mu dt + dW2`` under any scheme that
    consumes ``dW``). :func:`abstention` reports it as its first measured reason; this
    is the same test, exposed so a caller can tell it apart from an estimate that was
    too noisy or too wide to read.
    """
    floor = float((detail or {}).get("roundoff_floor") or 0.0)
    if floor <= 0.0:
        return False
    smallest = min(float(detail.get("s0", 0.0)), float(detail.get("s1", 0.0)))
    return smallest <= floor


def abstention(strong, detail, *, floor_mult=2.0, band=STRONG_BAND,
               ci_mult=ORDER_CI_MULT, exact_sampling=False):
    """Why the strong order carries no verdict, or ``None`` when it does.

    Four reasons, and all four are "the estimator could not measure this", never
    "the solver is wrong". Plan §11 D8: ``"unavailable"`` is in
    :data:`..metrics.SKIPS`, so ``passed()`` and ``failed()`` both refuse it and the
    plan keeps the score it has -- an unmeasurable strong order on heavy-tailed
    multiplicative noise is a property of the kernel's estimator, and charging it to
    the solver is the false hard-fail on correct work this repo keeps rediscovering.

    ``exact_sampling`` is the fourth, and the only declared one. The three measured
    hatches all detect an unmeasurable order by the estimate being *small* or
    *uncertain*; an exactly-sampled transition fails every one of them, because its
    differences are large and its estimate is tight. Measured on
    ``sde_sabr_cev_call_i``: an exact Poisson-mixed BESQ(0) step reads
    ``-0.0251 +/- 0.0126``, a confident interval around a meaningless number, and
    ``score.rubric_sde`` drops the plan from 9 to 7 for "the solver does not consume
    the supplied Brownian increments". The plan had predicted exactly that penalty
    in its own SOLUTION.md before it was implemented, and nothing downstream could
    read the declaration. It is checked first, because the measured hatches cannot
    reach a case they were never able to see.
    """
    if exact_sampling:
        return EXACT_SAMPLING_REASON
    if strong is None or not np.isfinite(strong):
        return (detail.get("reason")
                or "the strong-order estimate is not a finite number")
    floor = float(detail.get("roundoff_floor") or 0.0)
    smallest = min(float(detail.get("s0", 0.0)), float(detail.get("s1", 0.0)))
    if floor > 0.0 and smallest <= floor:
        return (f"both pathwise differences are at the roundoff scale of the terminal "
                f"values ({smallest:.3g} against a floor of {floor:.3g}): the scheme "
                f"integrates this problem exactly, or near enough that the ratio "
                f"measures arithmetic rather than discretization")
    for key, se_key in (("s0", "se_s0"), ("s1", "se_s1")):
        value, se = detail.get(key), detail.get(se_key)
        if se is not None and float(value) <= floor_mult * float(se):
            return (f"{key} = {float(value):.3g} is within {floor_mult:g} standard "
                    f"errors of zero ({float(se):.3g}), so the ratio is noise")
    se_order = detail.get("se_order")
    if se_order is not None and float(ci_mult) * float(se_order) > float(band):
        return (f"the estimate is {strong:.3g} +/- {float(se_order):.3g}, so its "
                f"{ci_mult:g}-sigma interval is wider than the {float(band):g} band "
                f"it would be judged against and cannot decide whether the order "
                f"clears its floor")
    return None


#: Test functions the weak order is estimated across. One polynomial, one
#: quadratic, one bounded nonlinear -- §20's rationale, reused: a scheme right on
#: polynomials and wrong on a bounded function has a tail problem worth reporting.
WEAK_PHIS = (("x", lambda x: x), ("x2", lambda x: x ** 2),
             ("tanh", lambda x: np.tanh(x)))


def weak_order(terminals, phis=WEAK_PHIS, floor_mult=2.0, component=0):
    """``(median order or None, per-phi detail)``. ``None`` means indeterminate."""
    X = [_component(x, component) for x in terminals]
    orders, detail = [], {}
    for name, phi in phis:
        a, b, c = (phi(x) for x in X)
        w0, w1 = abs(float(np.mean(a) - np.mean(b))), abs(float(np.mean(b) - np.mean(c)))
        se = float(np.std(c - b, ddof=1) / np.sqrt(len(c)))
        if w1 < floor_mult * se or w1 <= 0.0 or w0 <= w1:
            detail[name] = {"w0": w0, "w1": w1, "se": se, "used": False,
                            "reason": "at the noise floor, or not shrinking"}
            continue
        order = float(np.log2(w0 / w1))
        detail[name] = {"w0": w0, "w1": w1, "se": se, "used": True, "order": order}
        orders.append(order)
    return (float(np.median(orders)) if orders else None), detail


#: The declared expected order this SDE family maps to. The **spec** declares the
#: values; the plan declares only which of them applies to it, so a plan cannot
#: lower its own bar -- the same rule §5a settles for ``p_design`` on the PDE side.
FAMILY_ORDER_KEY = {
    "milstein": "expected_strong_order_milstein",
    "tamed-milstein": "expected_strong_order_milstein",
}


def expected_orders(verification, scheme_family, *, declared=True):
    """``(expected_strong, candidates, declared)``.

    ``declared`` says whether ``scheme_family`` was *stated* by the plan-creator or
    *inferred* by the kernel from the free-text ``scheme:``. Only a stated one
    narrows the band to two-sided, because an inference must never make a test
    stricter -- a false hard-fail on a correct solver is invisible as a false
    positive, which is the rule this repo applies everywhere else.

    ``sde_ginzburg_landau_s6/3-log-transform-euler`` is why. Its ``scheme:`` reads
    ``euler-maruyama``, which infers strong order 0.5 -- but it is Euler-Maruyama on
    the *log transform*, where the noise becomes additive and the strong order is
    therefore **1**. It measures 1.019, correctly, and the inferred two-sided band
    at 0.5 +/- 0.4 failed it. The free-text field cannot express that; a declared
    ``scheme_family`` can.

    ``sde_ginzburg_landau_s6`` is why this is not a single field. Its spec declares
    ``expected_strong_order: 0.5`` *and* ``expected_strong_order_milstein: 1.0``,
    and its own note says in as many words: "do not fail a Milstein plan for
    measuring 1.0 against the 0.5 default". Which one applies is a property of the
    plan's scheme, and until the plan declares it the kernel cannot know.
    """
    candidates = []
    for key, value in (verification or {}).items():
        if str(key).startswith("expected_strong_order") and isinstance(value, (int, float)):
            candidates.append(float(value))
    default = float((verification or {}).get("expected_strong_order", 0.5))
    if not candidates:
        candidates = [default]
    key = FAMILY_ORDER_KEY.get((scheme_family or "").strip().lower())
    floor_declared = isinstance((verification or {}).get("expected_strong_order"),
                                (int, float))
    if key and isinstance((verification or {}).get(key), (int, float)):
        # Selecting *among the spec's declared values* is safe even on an inference:
        # every candidate came from the formulator, and the band stays two-sided
        # only when the plan actually stated its family.
        return float(verification[key]), candidates, bool(declared)
    if scheme_family and declared and floor_declared:
        return default, candidates, True
    # D2: **one-sided whenever the floor's source is `kernel_default`**, not only
    # when the family is undeclared. The default is 0.5, which is Euler-Maruyama's
    # order under *multiplicative* noise and wrong by a factor of two under additive
    # noise -- six of the stale specs are additive or noise-free, where the order is
    # 1. Measured on the OU canary with the family declared and the floor defaulted:
    # `orders_ok: False` at observed 0.9863 against a floor of 0.5, on a correct
    # solver. `expected_orders`' own rule is that an inference must never make a test
    # stricter, and a floor nobody declared is an inference.
    return default, candidates, False


def guards(strong, weak, expected_strong, expected_weak, detail, *,
           declared=True, candidates=(), exact_sampling=False):
    """§19's guards.

    ``orders_ok`` is **three-valued**: ``True``, ``False``, or the literal
    ``"unresolved"`` when :func:`abstention` says the estimator could not measure
    this. The third value is the fix for a guard that reported the wrong outcome --
    see the comment at the abstention call.

    [REV 59]: that third value was ``"unavailable"``, which ``_orders`` also
    returns when **a CRN level crashed**. One token for both put a property of
    the estimator and a property of the code under the same label, and
    ``score.ceiling`` credited the union of them: ``is_skip(order_ok)`` was true
    for a crashed ladder, so a plan whose ladder never produced a number could
    collect D8b's abstention credit and reach a circularity-break 9. ``m13``'s
    ``IndexError`` was recorded under exactly this token. ``"unresolved"`` is the
    word the rest of the kernel already uses for "the check, not the solver, is
    the limit" (``residual.OUTCOMES``, ``constraints.py``, ``dynkin.check``), and
    it is what earns the credit; ``"unavailable"`` keeps the crash and earns
    nothing.

    ``weak_ok`` is **true when the estimate is unavailable**: an indeterminate weak
    order is not evidence of a defect.

    The strong gate is **one-sided on both branches** (§10k). ~~When the plan does
    not declare its scheme family, or the floor it would be judged against came from
    the kernel default rather than the spec, the band widens and becomes
    one-sided.~~ What the declaration now decides is the *floor*, not the side: a
    declared family is held to its own expected order, and an undeclared one only to
    the lowest order any of the spec's declarations would allow. §19's asymmetry --
    "an order far *above* the theoretical one is noise, not a bonus" -- applies
    whether or not the plan declared anything, so an overshoot sets
    ``strong_order_above_band`` and leaves ``orders_ok`` alone.

    Measured: all three Ginzburg-Landau plans land between 0.95 and 1.52 against a
    0.5 default, and failing them for a missing declaration would be a false positive
    on three correct solvers; under the two-sided branch, declaring the family would
    have failed them instead.
    """
    candidates = [float(c) for c in (candidates or [expected_strong])]
    shrinking = detail.get("s1", 1.0) < detail.get("s0", 0.0)
    # The abstention comes first, and it is the one thing `guards` could not reach
    # before. `strong_order` returning `None` landed here as `finite = False` ->
    # `s_ok = False` -> `orders_ok: False`, a verdict of *failure*: the `is None`
    # forgiveness one line below belongs to the **weak** order and nothing mirrored
    # it for the strong one. So an exactly-integrating scheme was failed rather than
    # excused, which is live today on `dX = dW`.
    abstained = abstention(strong, detail, exact_sampling=exact_sampling)
    if strong is None or not np.isfinite(strong):
        # The band arithmetic below needs a number. Before the exact-sampling hatch
        # the only way to reach `abstained` with a non-finite estimate was the first
        # hatch, which the `shrinking` comparison tolerated; a declared exemption can
        # now abstain on a `None`, so the verdict is settled here instead.
        return _abstained(strong, weak, expected_strong, expected_weak,
                          candidates, declared, abstained)
    # §10k: **one side, unconditionally.** The declared branch read
    # `abs(strong - expected) < STRONG_BAND`, so a plan measuring *faster* than its
    # floor was failed -- and this module's own §19 rule, quoted three times in the
    # docstrings above and below, is that "an order far above the theoretical one is
    # noise, not a bonus". Noise is not a penalty either, which is the sentence
    # `ranking.order` was already corrected on; the gate had not been.
    #
    # Every consequence the two-sided branch is recorded as having had across this
    # repo is a *false failure on a correct solver*, and each was patched by widening
    # the floor rather than by fixing the side: the Ginzburg-Landau log transform
    # (order 1 against an inferred 0.5), `FAMILY_ORDER_KEY` and schema criterion 7's
    # per-family floor (a correct Milstein at 1.0 against 0.5), and D2's
    # `kernel_default` hatch. The one true positive the strong gate has -- the
    # `sde_milstein_no_correction` canary -- is a *shortfall*, 0.504 against 1.0, so
    # it is caught here unchanged.
    #
    # Measured on the nine SciML problems: two plans failed, both overshoots, both
    # graded correct by every other check. `sde_sciml_linear_ito/3-heun-srk` at 0.983
    # against a floor of 0.5 was capped at 8 while the two plans it beats by 2.1x
    # scored 10, and `rank_key` reads `score` before quality, so the pool shipped the
    # worse plan.
    floor = float(expected_strong) if declared else min(candidates)
    s_ok = shrinking and strong >= floor - STRONG_BAND
    # Not discarded, just not fatal -- `weak_order_out_of_band`'s rule for the other
    # order. A declared family measuring materially above its own expectation is a
    # real disagreement between the plan's declaration and its behaviour; it is
    # simply not the solver converging too slowly, which is the only thing
    # `orders_ok` is allowed to mean. Undeclared, there is no expectation to be above.
    above = bool(declared and strong > float(expected_strong) + STRONG_BAND)
    s_ok = "unresolved" if abstained else bool(s_ok)
    w_ok = weak is None or (0.5 * float(expected_weak) <= weak
                            <= float(expected_weak) + 0.75)
    # §19's own heading: "The strong order is the gate; the weak order is a
    # diagnostic." An order *above* the theoretical one is noise, not a bonus --
    # the section says so -- and an indeterminate one is explicitly not evidence of
    # a defect, so an above-band weak order is the same noise the `is None` branch
    # already forgives. Measured: a correct tamed Euler-Maruyama plan on
    # sde_ginzburg_landau_s6 lands at 1.7514 against an upper limit of 1.75 and was
    # failed for 0.0014. `orders_ok` therefore gates on the strong order alone; the
    # weak order is reported, and an out-of-band one is flagged rather than fatal.
    out = {"strong_ok": s_ok, "weak_ok": bool(w_ok),
           "weak_order_out_of_band": bool(weak is not None and not w_ok),
           "strong_order_above_band": above,
           # Which of the gate's two conjuncts held, so a reason string does not have
           # to infer the cause from the number alone: `s_ok` is False either because
           # the order fell short or because the pathwise differences never shrank,
           # and those want opposite feedback.
           "strong_order_shrinking": bool(shrinking),
           "strong_order_gate_floor": float(floor),
           "strong_order": strong, "weak_order": weak,
           "expected_strong_order": float(expected_strong),
           "expected_strong_candidates": candidates,
           "strong_band": BAND_DECLARED if declared else BAND_UNDECLARED,
           "band_half_width": float(STRONG_BAND),
           "expected_weak_order": float(expected_weak),
           "orders_ok": s_ok}
    if abstained:
        out["abstained"] = abstained
    if exact_sampling:
        out["exact_sampling"] = True
    return out


def _abstained(strong, weak, expected_strong, expected_weak, candidates, declared,
               reason):
    """``guards``' return for an estimate there is no band arithmetic to do on."""
    w_ok = weak is None or (0.5 * float(expected_weak) <= weak
                            <= float(expected_weak) + 0.75)
    return {"strong_ok": "unresolved", "weak_ok": bool(w_ok),
            "weak_order_out_of_band": bool(weak is not None and not w_ok),
            "strong_order": strong, "weak_order": weak,
            "expected_strong_order": float(expected_strong),
            "expected_strong_candidates": [float(c) for c in candidates],
            "strong_band": BAND_DECLARED if declared else BAND_UNDECLARED,
            "band_half_width": float(STRONG_BAND),
            "expected_weak_order": float(expected_weak),
            "orders_ok": "unresolved", "abstained": reason}


def _as_statistic(x, statistic):
    """The per-path quantity whose mean is ``statistic``.

    Richardson needs a per-path array, not a summary, because the extrapolation's
    error bar is the *paired* one across levels (see this function's caller). The
    mean is already of that form. The variance is too, once written as the mean of
    the centred squares: ``Var(ddof=1) = mean((x - xbar)^2) * n / (n - 1)``, so the
    same extrapolation and the same paired standard error apply to it unchanged.
    """
    x = np.asarray(x, dtype=float).ravel()
    if statistic == "mean":
        return x
    if statistic == "variance":
        n = x.size
        scale = n / (n - 1.0) if n > 1 else 1.0
        return (x - float(np.mean(x))) ** 2 * scale
    raise ValueError(f"unknown statistic {statistic!r}")


def richardson_moment(terminals, weak, component=0, *, ci_mult=2.0, statistic="mean"):
    """The weak-order Richardson extrapolation of a terminal moment (§19).

    ``stable`` is the verdict: the extrapolated value sits within 5% of the finest
    level's, so the ladder is somewhere the extrapolation means something.

    ``statistic`` selects the moment. **The default is the mean, and for most of
    this module's life it was the only option — which was a hole, because it is
    routinely not the moment the plan is scored on.** Measured 2026-11-18 on the two
    plans whose accuracy the external harness faults worst on the notable suite:

    ====================================  ==================  ==================
    plan                                  scored error         mean's shift
    ====================================  ==================  ==================
    ``sde_sis_epidemic`` 1                2.23% (variance)     0.005%, ``stable``
    ``sde_wright_fisher_mutation`` 1      3.60% (variance)     0.06%,  ``stable``
    ====================================  ==================  ==================

    Both carry an ``O(dt)`` bias in the variance that a higher-order noise step
    removes — the SIS winner's own self-check recorded the variance moving 38.91 ->
    39.28 -> 39.71 against a reference of 39.80 as ``dt`` halved — and in both cases
    the only moment extrapolated was the one with no bias in it. The check reported
    ``stable: true`` and nothing else looked.

    ``shift_in_se`` is [REV 68], and it is **report-only**. A relative shift on its
    own cannot be read: 8.5% is a real bias on one plan and pure Monte Carlo noise
    on another, and the denominator is a mean that several specs put near zero.
    The two levels are a coarsening of *one* Brownian path, so the difference is
    paired and its standard error is the paired one -- an order of magnitude below
    either mean's own, which is the whole reason the ladder uses common random
    numbers. Dividing by it says how many standard errors the shift is.

    Measured on ``sde_multichannel_stiff_m13``, which is the plan that raised the
    question (its ``richardson_stable`` went ``"unavailable"`` to ``False`` when
    the ladder started running there, and nothing said whether that was signal):

        component 0   shift 1.07e-2 (9.07% relative)   se_shift 3.21e-4   **33.2 se**
        component 1   shift 2.30e-3 (1.55% relative)   se_shift 2.39e-4      9.6 se

    So the ``False`` is correct and the mean really does move: an explicit
    Euler-Maruyama on a stiff 13-channel system at ``dt0 = 0.04`` carries an
    ``O(dt)`` bias 33 standard errors wide, not a resolution problem. The
    verdict is deliberately left on the relative shift alone -- ``stable`` is a
    statement about the *ladder*, and at 50000 paths almost any real shift clears
    the noise, so gating on standard errors would make it fire on correct plans.
    """
    X = [_as_statistic(_component(x, component), statistic) for x in terminals]
    p = max(float(weak) if weak is not None else 0.5, 0.5)
    m1, m2 = float(np.mean(X[-2])), float(np.mean(X[-1]))
    star = m2 + (m2 - m1) / (2.0 ** p - 1.0)
    shift = abs(star - m2)
    spread = shift / (abs(star) + 1e-14)
    paired = (np.asarray(X[-1], dtype=float).ravel()
              - np.asarray(X[-2], dtype=float).ravel())
    if len(paired) > 1:
        se_shift = float(np.std(paired, ddof=1) / np.sqrt(len(paired))) / (2.0 ** p - 1.0)
    else:
        se_shift = None
    if se_shift is None:
        in_se, within = None, None
    elif se_shift == 0.0:
        # A pathwise-constant difference: every path moved by the same amount, so
        # there is no scatter for noise to hide a bias in. Zero standard errors
        # when the shift is zero too, and unbounded when it is not -- which is the
        # honest reading of a perfectly resolved difference, not a division to dodge.
        in_se = 0.0 if shift == 0.0 else float("inf")
        within = shift == 0.0
    else:
        in_se, within = shift / se_shift, bool(shift <= float(ci_mult) * se_shift)
    # The **graded** step's own distance to the limit, which is a different number
    # from `shift` and usually the one worth reading. The ladder refines *downward*
    # from the graded `dt`, so `X[-1]` is `dt/4` and `shift` is the bias left at
    # dt/4 -- four times smaller than the bias the plan's reported moment actually
    # carries. Measured on `sde_sis_epidemic` plan 1: `shift` is 0.44% of the
    # variance where the graded step carries 2.45%, against a true error of 2.23%.
    #
    # Per path, then averaged, for the same reason `dynkin.check` extrapolates per
    # path: the bar on `graded - star` is the paired standard error, and every level
    # is a coarsening of one Brownian path.
    pp_star = (np.asarray(X[-1], dtype=float).ravel()
               + (np.asarray(X[-1], dtype=float).ravel()
                  - np.asarray(X[-2], dtype=float).ravel()) / (2.0 ** p - 1.0))
    pp_graded = np.asarray(X[0], dtype=float).ravel()
    gd = pp_graded - pp_star
    g_shift = float(np.mean(gd))
    g_se = (float(np.std(gd, ddof=1) / np.sqrt(gd.size)) if gd.size > 1 else None)
    g_rel = abs(g_shift) / (abs(star) + 1e-14)
    out = {"value_star": star, "value_finest": m2, "statistic": statistic,
           "relative_shift": spread,
           "shift": shift, "se_shift": se_shift, "shift_in_se": in_se,
           "shift_within_noise": within,
           "value_graded": float(np.mean(pp_graded)),
           "graded_shift": g_shift, "graded_relative_shift": g_rel,
           "se_graded_shift": g_se,
           "graded_shift_in_se": (abs(g_shift) / g_se) if g_se else None,
           "graded_shift_within_noise": (None if g_se is None else
                                         bool(abs(g_shift) <= float(ci_mult) * g_se)),
           "stable": bool(spread < 0.05), "p_used": p}
    if statistic == "mean":
        # Kept under their original names as well: `richardson_stable`, the metrics
        # blocks already on disk and the frozen tests all read `mean_star` /
        # `mean_finest`, and a rename would make this change a migration.
        out["mean_star"], out["mean_finest"] = star, m2
    return out


#: The smallest fitted strong order :func:`strong_error` will inflate with. Below it
#: the Richardson factor ``1 / (1 - 2**-p)`` is both large and badly conditioned --
#: it passes 5 at p = 0.26 and diverges at p = 0 -- so the estimate stops being a
#: measurement of the error and becomes a measurement of the fit's own wobble. A
#: scheme reading below this is one whose levels barely separate, and the honest
#: output there is no estimate rather than a big one.
STRONG_ERROR_MIN_ORDER = 0.2

#: The widest ``se_s0 / s0`` that still supports an estimate. ``s0`` is a sample mean
#: of absolute pathwise differences, and :func:`strong_order`'s own note records what
#: heavy tails do to it: ``sde_ginzburg_landau_s6/2-tamed-milstein`` returns 0.220 and
#: 2.730 for the same scheme against the same spec, a factor of 12.4, because at
#: ``sigma = 6`` the differences are violently heavy-tailed. An error built on that
#: mean inherits all of it, so the estimate abstains where the mean is not tight.
#: 0.25 is loose enough that every N01 plan passes it at 0.017 and tight enough that
#: the Ginzburg-Landau case cannot.
STRONG_ERROR_MAX_SE_FRAC = 0.25


#: The smallest standard error the fitted order is ever credited with, in orders.
#:
#: `graded_error_bound`'s inequality is exact; what it estimates is ``r = 2^-p``, and
#: the allowance for getting that wrong is ``ci_mult * se_order``. On an additive-noise
#: scheme the two ladder differences are so nearly proportional that the delta method
#: returns ``se_order`` of 0.000 -- correctly, as a statement about sampling -- and the
#: allowance vanishes with it. What does not vanish is that ``e(dt) = C dt^p`` is
#: itself only the leading term: the true ``||e1||/||e0||`` differs from ``2^-p`` by
#: the next one.
#:
#: Measured 2026-11-28: with no floor the bound came out **7e-5 short** of the true
#: graded error on the three `sde_sciml_additive` plans, the three where it is attained
#: exactly and nothing else is left over. 0.001 is 20x the shortfall and widens the
#: bound by 0.14% at ``p = 1``, which is nothing beside the 1.26x median conservatism
#: it already carries. A gate may not rest on "short by less than we care about".
SE_ORDER_FLOOR = 0.001


def _rms(v):
    """Root-mean-square over every entry: the norm ``verify._rel_l2_over_paths``
    grades in. Pooled over paths **and** state components, because that function
    takes ``np.mean`` over the whole ``(paths, d)`` array rather than per component."""
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.mean(v ** 2)))


def graded_error_bound(terminals, *, ci_mult=ORDER_CI_MULT,
                       min_order=STRONG_ERROR_MIN_ORDER):
    """An **upper bound** on the pathwise error the harness grades. This one gates.

    ``{"rel_err": float, ...}`` or ``{"rel_err": None, "reason": ...}``. The number is
    one-sided: below the tolerance it certifies a pass, and above it decides nothing
    (see `score.certify`). `strong_error` above is the companion point estimate, kept
    for ranking.

    **Why a bound exists at all**, which is the thing the shipped point estimate was
    registered as not having. Write the error at the coarsest level ``e0 = X0 - truth``
    and at the next ``e1``. Then by the reverse triangle inequality::

        ||X0 - X1|| = ||e0 - e1|| >= ||e0|| - ||e1|| = ||e0|| (1 - r)

    with ``r = ||e1||/||e0|| = 2^-p``, so ``||e0|| <= ||X0 - X1|| / (1 - 2^-p)``. That
    is the same ``1/(1 - 2^-p)`` factor `strong_error` applies -- the factor is not a
    biased approximation of the error, it is its **upper bound**, and it needs no
    assumption about how the two levels' errors are correlated. It is attained with
    equality exactly when they are parallel.

    Measured 2026-11-28 over all 30 plans of the ten pathwise-graded problems (nine of
    which carry an **exact** pathwise truth), `benchmark/strong_error_study.py`:

    * the bound holds on **30 of 30**, ratio to the true graded error 1.000 to 3.29,
      median 1.25;
    * it is **attained** on the additive-noise schemes, where the correlation between
      the two levels' errors is 1.000 to three decimals and the ratio is 1.000. Those
      are the cases where ``e(dt) = C dt^p`` with a deterministic ``C`` is literally
      true;
    * the correlation is 0.65 to 0.86 on every multiplicative-noise scheme, and that
      -- not the norm, not the tails -- is the whole of the old "2.1x to 4.2x bias".
      Inverting the exact relation ``||e0-e1||^2 = ||e0||^2 (1 + r^2 - 2 rho r)`` with
      the measured ``rho`` lands within 1% of the truth on 30 of 30, which is what
      identifies the mechanism. ``rho`` is not available without a truth, so the bound
      is what remains.

    **The CI widening is not optional.** At the fitted order's point value the bound
    is violated by up to 0.9% on four plans -- all four cases where it is tight, where
    the Monte-Carlo error of the bound itself is the only thing left. Taking ``p`` at
    ``ci_mult`` standard errors **low** (a smaller ``p`` is a larger ``r`` is a looser
    bound) restores it, worst case 1.0004. So the order's own standard error
    is part of the bound and not a diagnostic beside it.

    **Three things it abstains on**, each measured rather than assumed:

    * ``p_lo < min_order``: the factor diverges as ``p -> 0``. One plan of the 30 --
      Euler-Maruyama on geometric Brownian motion, whose order fits at 0.141 +/- 0.179
      -- would otherwise report a bound 9e8 times its own error.
    * a difference at the roundoff floor: the component is integrated exactly and
      there is no discretization error to bound.
    * a bound so large that the finest level can no longer stand in for the truth in
      the denominator (it would admit a scale of zero).
    * fewer than three levels, or a zero scale.

    **The scale is the finest level, not the truth**, which the kernel does not have,
    and that substitution is bounded rather than assumed away. The finest level's RMS
    runs 0.999 to 1.002 of the truth's over the 30, and left uncorrected it put the
    bound 1e-4 *below* the true error on the three plans where it is attained exactly
    -- the denominator being the only slack left there. So the relative bound divides
    by ``||X2|| - ||e2||``, with ``||e2||`` bounded by the same power law. A bound that
    is short by 1e-4 is not a bound.
    """
    out = {"rel_err": None,
           "source": "reverse-triangle bound at dt0, in the graded norm"}
    levels = list(terminals or ())
    if len(levels) < 3:
        return {**out, "reason": "the bound needs three CRN levels"}
    X = [np.asarray(x, dtype=float).reshape(len(x), -1) for x in levels]
    if len({x.shape for x in X}) != 1:
        return {**out, "reason": f"the levels disagree in shape: "
                                 f"{[x.shape for x in X]}"}
    scale = _rms(X[-1])
    if not np.isfinite(scale) or scale <= 0.0:
        return {**out, "reason": "the finest level's terminal states are zero, so "
                                 "there is no relative error to bound"}
    q01 = ((X[0] - X[1]) ** 2).ravel()
    q12 = ((X[1] - X[2]) ** 2).ravel()
    m01, m12 = float(np.mean(q01)), float(np.mean(q12))
    d01, d12 = math.sqrt(max(m01, 0.0)), math.sqrt(max(m12, 0.0))
    if d01 <= ROUNDOFF_REL * scale:
        return {**out, "reason": "the coarsest ladder difference is at the roundoff "
                                 "floor: this problem is integrated exactly, so there "
                                 "is no discretization error to bound"}
    if m12 <= 0.0:
        return {**out, "reason": "the finer ladder difference is exactly zero, so the "
                                 "order has no second point to fit"}
    p = math.log2(d01 / d12)
    # var(log2 ||d||) for an RMS norm: ||d||^2 is a sample mean, so the delta method
    # on that mean carries through the square root and the log, giving the 1/(2 ln 2).
    # The covariance term is kept for the reason `strong_order` keeps its own: the two
    # differences share the middle level's paths, and dropping it understates the bar.
    n = len(q01)
    se_p = None
    if n > 1:
        cov = np.cov(q01, q12, ddof=1) / n
        var = (float(cov[0, 0]) / m01 ** 2 + float(cov[1, 1]) / m12 ** 2
               - 2.0 * float(cov[0, 1]) / (m01 * m12)) / (2.0 * math.log(2.0)) ** 2
        se_p = float(math.sqrt(max(var, 0.0)))
    out.update({"d01_rel": d01 / scale, "d12_rel": d12 / scale, "scale": scale,
                "order_fitted": p, "se_order": se_p, "count": int(n),
                "ci_mult": float(ci_mult)})
    se_eff = max(se_p if se_p is not None else 0.0, SE_ORDER_FLOOR)
    out["se_order_used"] = se_eff
    p_lo = p - float(ci_mult) * se_eff
    out["order_used"] = p_lo
    if p_lo < float(min_order):
        return {**out, "reason": (
            f"the order's lower confidence end is {p_lo:.3g}, below {min_order:g}, "
            f"where 1/(1 - 2^-p) stops being conditioned: the bound exists but is "
            f"too loose to say anything (fitted {p:.3g}"
            + (f" +/- {se_p:.3g}" if se_p is not None else "") + ")")}
    inflation = 1.0 / (1.0 - 2.0 ** -p_lo)
    # The absolute bound is exact; the **relative** one has to bound the denominator
    # too. The harness divides by ``||truth||`` and the kernel has only ``||X2||``,
    # and ``||X2|| <= ||truth|| + ||e2||``, so ``||truth|| >= ||X2|| - ||e2||`` and the
    # relative bound must divide by that. ``||e2|| <= r^2 ||e0||`` from the same power
    # law, taken at ``p_lo`` for the same reason -- a larger r is the conservative end.
    #
    # Not cosmetic, and measured: without this the bound came out 0.99990 of the true
    # error on the three additive-noise plans, where it is attained exactly and the
    # denominator is the only slack left. A bound that is 1e-4 short is not a bound,
    # and a gate may not rest on "short by less than we care about". With it the
    # measured worst case over the 30 plans is 1.0000.
    absolute = d01 * inflation
    e2_ceiling = absolute * 2.0 ** (-2.0 * p_lo)
    denom = scale - e2_ceiling
    if denom <= 0.0:
        return {**out, "reason": (
            f"the bound on the error ({absolute / scale:.3g} relative) is too large "
            f"for the finest level to stand in for the truth in the denominator: it "
            f"admits a scale of zero, so there is no relative bound")}
    out.update({"rel_err": absolute / denom, "inflation": inflation,
                "denominator_relative": denom / scale,
                "point_estimate": (d01 / scale) / (1.0 - 2.0 ** -p)})
    return out


def strong_error(detail, order, *, ci_mult=ORDER_CI_MULT):
    """The relative strong error at the ladder's **coarsest** step, by self-convergence.

    ``{"rel_err": float, "se_rel": float, ...}``, or ``{"rel_err": None, "reason": ...}``.

    The ladder starts at the graded ``dt``, so ``s0 = mean|X(dt) - X(dt/2)|`` is a
    difference taken at the step the problem is graded on, under common random
    numbers. If the scheme converges as ``e(dt) ~ C dt^p`` then that difference is
    ``C dt^p (1 - 2^-p)``, so the error itself is the difference divided by
    ``1 - 2^-p``: Richardson's argument, in pathwise space rather than on a moment.
    Relative is against ``mean|X|`` at the finest level, matching the norm ``s0`` is
    already a mean of.

    **This is a ranking statistic, not a gate.** Measured against the harness's true
    graded error on N01's three plans (2026-11-22) it comes out 2.86x, 2.12x and
    4.16x high -- the ordering is right and the separation is far outside the bar
    (``se_s0/s0`` is 1.7% on all three), but the level is biased and the bias is not
    uniform, and it grows as ``p`` falls. Ranking is scale-free so a shared bias
    costs nothing there; a gate would be decided by it. Three things have to be
    settled before this number may certify: the norm against the harness's RMS, the
    Richardson factor's validity for a strong error at low ``p``, and the heavy-tail
    behaviour of ``s0``. Until then :func:`verifylib.kernel.score.certify` keeps
    capping a declared-but-unevaluated pathwise gate.

    ``order`` is the fitted strong order, i.e. ``strong_order``'s first return. The
    ``bracket`` carries the estimate re-inflated at ``p -/+ ci_mult * se_order``, so
    the sensitivity to the exponent is visible rather than implied.
    """
    out = {"rel_err": None, "se_rel": None, "source": "self-convergence at dt0"}
    detail = detail or {}
    s0 = detail.get("s0")
    scale = detail.get("terminal_scale")
    se_s0 = detail.get("se_s0")
    p = None if isinstance(order, bool) else order
    if not isinstance(p, (int, float)) or p != p:
        return {**out, "reason": "the strong order did not fit, so there is no "
                                 "exponent to invert the ladder difference with"}
    if at_roundoff(detail):
        # Not a failure and not an error of zero: the component is integrated
        # exactly, the difference is arithmetic, and the caller takes the worst
        # component anyway -- so abstaining here cannot hide a real error elsewhere.
        return {**out, "reason": "the ladder differences are at the roundoff floor: "
                                 "this component is integrated exactly, so there is "
                                 "no discretization error to estimate"}
    if not isinstance(s0, (int, float)) or s0 <= 0.0:
        return {**out, "reason": "no pathwise difference at the coarsest level"}
    if not isinstance(scale, (int, float)) or scale <= 0.0:
        return {**out, "reason": "the terminal scale is zero, so there is no relative "
                                 "error to report"}
    if p < STRONG_ERROR_MIN_ORDER:
        return {**out, "reason": f"the fitted strong order {p:.3g} is below "
                                 f"{STRONG_ERROR_MIN_ORDER:g}, where the Richardson "
                                 f"factor stops being conditioned"}
    se_frac = (float(se_s0) / float(s0)
               if isinstance(se_s0, (int, float)) and se_s0 >= 0.0 else None)
    if se_frac is None:
        return {**out, "reason": "the ladder difference carries no standard error"}
    if se_frac > STRONG_ERROR_MAX_SE_FRAC:
        return {**out, "reason": f"the ladder difference's own standard error is "
                                 f"{se_frac:.1%} of it, above "
                                 f"{STRONG_ERROR_MAX_SE_FRAC:.0%}: heavy tails, and "
                                 f"the mean is not tight enough to build an error on"}
    inflation = 1.0 / (1.0 - 2.0 ** -float(p))
    rel = (float(s0) / float(scale)) * inflation
    out.update({"rel_err": rel, "se_rel": (float(se_s0) / float(scale)) * inflation,
                "order_used": float(p), "inflation": inflation,
                "s0_rel": float(s0) / float(scale), "se_frac": se_frac})
    se_order = detail.get("se_order")
    if isinstance(se_order, (int, float)) and se_order > 0.0:
        lo_p, hi_p = float(p) - ci_mult * se_order, float(p) + ci_mult * se_order
        bracket = [(float(s0) / float(scale)) / (1.0 - 2.0 ** -q)
                   for q in (hi_p, lo_p) if q >= STRONG_ERROR_MIN_ORDER]
        if len(bracket) == 2:
            out["bracket"] = bracket
    return out
