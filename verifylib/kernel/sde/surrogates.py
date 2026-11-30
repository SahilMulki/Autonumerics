"""Tier A': the three deterministic references an SDE with no closed form can have.

``verification_manual.md`` §15-17. The formulator's ``null`` is not the end of the
inquiry: reaching the Path-B rubric at all means all three of these were attempted
and all three failed, and if a surrogate *was* available and the spec simply did
not declare it, that is a formulator defect to report rather than absorb.

Each carries its own trust guard, and a surrogate that fails its guard is demoted
rather than reported: an untrustworthy surrogate presented as ground truth is
worse than no surrogate at all.
"""

from __future__ import annotations

import math

import numpy as np

from ...operator import evaluate

#: What to say when ``mean_from``/``variance_from`` arrive as lists. Named because
#: the evaluator agent acts on this string: it has to name the field, the shape, and
#: the scalar form that replaces it, or the re-dispatch guesses.
MOMENT_ODE_LIST_REASON = (
    "the moment ODE declares {keys} as a list, and this route produces one marginal "
    "reference rather than one per state component. Give a scalar expression string "
    "and name the component it describes with "
    "verification.moment_ode.applies_to_component (0-based), e.g. "
    '"mean_from": "m_S", "variance_from": "m_SS - m_S**2", "applies_to_component": 0'
)


def moment_ode(spec):
    """§15. Exact for polynomial diffusions, and only when ``closes_exactly``.

    A moment-closure *approximation* is not ground truth; where the formulator
    marks ``closes_exactly: false`` the result is a sanity band (Tier D), never a
    reference.
    """
    from scipy.integrate import solve_ivp

    mo = (spec.get("verification") or {}).get("moment_ode") or {}
    if not mo.get("closes_exactly"):
        return None, {"reason": "no moment ODE, or it does not close exactly"}
    state, rhs, initial = mo.get("state") or [], mo.get("rhs") or [], mo.get("initial") or []
    if not state or len(state) != len(rhs) or len(initial) != len(state):
        return None, {"reason": f"the moment ODE shape is incomplete (state {state})"}

    params = dict(spec.get("parameters") or {})
    T = float((spec.get("time_interval") or {}).get("T", params.get("T", 1.0)))
    y0 = [float(evaluate(e, params)) for e in initial]

    def fn(t, y):
        ns = {**params, "t": t, **dict(zip(state, y, strict=True))}
        return [float(evaluate(r, ns)) for r in rhs]

    sol = solve_ivp(fn, (0.0, T), y0, rtol=1e-12, atol=1e-14, method="Radau",
                    dense_output=True)
    if not sol.success:
        return None, {"reason": f"the moment ODE integration failed: {sol.message}"}
    ns = {**params, "t": T, **dict(zip(state, sol.y[:, -1], strict=True))}
    out = {}
    # A list here is the natural thing to write on a multi-component state -- one
    # expression per component -- and it is not the contract: this route produces
    # ONE marginal reference, chosen by `applies_to_component` (see
    # `component_of`), so the selector has to be a scalar string.
    #
    # It used to be rejected by silence. `isinstance(..., str)` simply skipped a
    # list, and with both keys listed `out` came back empty and the reason read
    # "declares no mean_from or variance_from" -- of a spec that declares both.
    # Measured on `sde_sabr_cev_call_i` (B01, Sonnet, 2026-11-05): the formulator
    # wrote `mean_from: ["m_S", "m_sig"]`, every plan in the pool scored 2 for want
    # of a surrogate, and the run spent its first 31 minutes and a whole evaluate
    # cycle on it before a re-dispatch with this finding fixed it in one minute.
    # The shape is reported as itself so the next one costs a re-dispatch, not a
    # cycle.
    listed = [k for k in ("mean_from", "variance_from")
              if isinstance(mo.get(k), (list, tuple))]
    for key, target in (("mean_from", "mean"), ("variance_from", "variance")):
        if isinstance(mo.get(key), str):
            out[target] = float(evaluate(mo[key], ns))
    if not out:
        if listed:
            return None, {"reason": MOMENT_ODE_LIST_REASON.format(keys=", ".join(listed)),
                          "moment_ode_listed_selectors": listed}
        return None, {"reason": "the moment ODE declares no mean_from or variance_from"}
    if listed:
        # One of the two is usable, so this is not fatal -- but the listed one was
        # dropped, and a half-read surrogate must not look like a whole one.
        return out, {"route": "moment_ode", "T": T,
                     "moment_ode_listed_selectors": listed,
                     "moment_ode_listed_warning":
                         MOMENT_ODE_LIST_REASON.format(keys=", ".join(listed)),
                     "state": dict(zip(state, sol.y[:, -1].tolist(), strict=True))}
    return out, {"route": "moment_ode", "T": T, "state": dict(zip(state, sol.y[:, -1].tolist(),
                                                                 strict=True))}


def kolmogorov(spec, *, widen=1.5):
    """§16. The moments of an SDE solve a deterministic PDE, so the PDE machinery
    produces a noise-free reference -- and the truncation guard is mandatory.

    The far-field boundary is artificial, so the answer has to be shown insensitive
    to it. Where it is not, the caller demotes the provenance to
    ``self_convergence`` and says so.

    **Which** boundary is artificial is a property of the spec, not of the interval
    (plan §11 D7). A boundary coinciding with a support the spec *gates* on is the
    state space's own edge, and widening across it measures a different problem.
    :func:`declared_support` reads those, and :func:`_widen` holds them.

    The **scale** the widening happens on is likewise a property of the declared state
    space: on a positive half-line it is geometric, so a 1.5x widening cannot leave the
    domain. `_widen` records which it used in ``widen_geometry``.
    """
    kol = (spec.get("verification") or {}).get("kolmogorov") or {}
    bounds = kol.get("bounds")
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
        return None, {"reason": "no kolmogorov.bounds declared"}
    if any(isinstance(b, (list, tuple)) for b in bounds):
        # A per-dimension `[[0, 400], [0, 1.5]]` passes the length check -- two
        # entries -- and then every scalar consumer downstream floats them.
        # B03's 2-D block was caught by the dimension check below only by
        # ordering; `_widen` raised `TypeError: float() argument must be ... not
        # 'list'` the moment anything reached it directly. The shape is checked
        # where it is assumed, not left to a neighbouring guard.
        return None, {"reason": f"kolmogorov.bounds is per-dimension ({bounds!r}); the "
                                f"route is scalar and takes a single [lo, hi]"}
    if int(spec.get("state_dimension", 1) or 1) != 1:
        return None, {"reason": "the Kolmogorov route is 1-D here; the formulator should "
                                "not propose it above 2 state dimensions"}
    params = dict(spec.get("parameters") or {})
    T = float((spec.get("time_interval") or {}).get("T", 1.0))
    x0 = params.get("X_0", params.get("x0"))
    if x0 is None:
        return None, {"reason": "no X_0 to evaluate the solution at"}

    payoffs = kol.get("payoffs") or ["x", "x**2"]
    Nx, Nt = int(kol.get("Nx", 4001)), int(kol.get("Nt", 4000))
    support = declared_support(spec)
    wide, pinned, geometry = _widen(bounds, widen, support)
    got = {}
    for label, span in (("base", bounds), ("wide", wide)):
        got[label] = [_solve_backward(spec, params, T, span, Nx, Nt, phi, float(x0))
                      for phi in payoffs]
        if any(v is None for v in got[label]):
            # Which span failed decides what the formulator should do, so the two are
            # not one message. The base span failing means the reference itself is out
            # of reach. The **widened** span failing means the reference is fine and
            # the mandatory guard cannot be run on it -- almost always because the
            # 1.5x widening crossed a singularity the declared domain excluded, which
            # is `sde_aitsahalia_rate` (`X**-1` drift, `[0.05, 10]` widened through
            # `X = 0`). That one is fixable in the spec, and the message says how.
            if label == "wide":
                return None, {
                    "reason": f"the truncation guard could not be run: the base span "
                              f"{list(bounds)} solved, but the {widen:g}x widened span "
                              f"{list(wide)} gave a non-finite answer, so the widened "
                              f"domain is not the same problem. Declare the state "
                              f"space in `verification.declared_support` so the "
                              f"widening is pinned at the real boundary.",
                    "bounds": list(bounds), "widened": wide, "pinned": pinned,
                    "widen_geometry": geometry, "declared_support": list(support)}
            return None, {"reason": f"the backward Kolmogorov solve failed on the "
                                    f"base span {list(bounds)}",
                          "bounds": list(bounds)}

    shifts = [abs(a - b) / (abs(a) + 1e-14) for a, b in zip(got["base"], got["wide"],
                                                            strict=True)]
    m1, m2 = got["base"][0], got["base"][1] if len(got["base"]) > 1 else None
    out = {"mean": m1}
    if m2 is not None:
        out["variance"] = m2 - m1 * m1
    detail = {"route": "kolmogorov", "truncation_shift": shifts,
              "bounds": list(bounds), "widened": wide, "pinned": pinned,
              "widen_geometry": geometry, "declared_support": list(support)}
    if len(pinned) == 2:
        # Nothing artificial was widened, so the guard measured nothing. It passes
        # -- correctly, there is no truncation to be insensitive to -- and says so,
        # because a guard that reads as evidence without having run is the shape
        # §6's `not_reported` rule exists to refuse.
        detail["truncation_guard"] = ("vacuous: both boundaries are a support the spec "
                                      "gates on, so neither is artificial")
    return out, detail


#: How close a declared boundary has to be to count as the same boundary. Relative,
#: because the quantity is a state value: a spec gating ``X >= 0`` and bounds of
#: ``[0, 24]`` is the case this exists for, and an exact match is the only one that
#: occurs -- the tolerance is here so that ``[1e-16, 24]`` is not read as a
#: different boundary than ``[0, 24]``.
PIN_RTOL = 1e-9


def declared_support(spec):
    """``(lower, upper)`` the spec fixes through a **gated** constraint; ``None``
    on a side nothing declares.

    Read from the registry names only -- ``positivity`` (lower bound 0) and
    ``support`` (its declared ``bounds`` / ``lower`` / ``upper``) -- never inferred
    from an ``expr`` or from ``x0``. Two reasons, both plan §11 D7's:

    * **A gate is a claim the formulator made and the kernel enforces.** An ungated
      ``support`` entry is a diagnostic ("reported, not gated" in
      ``sde_ginzburg_landau_s6``'s own words) and does not fix the state space.
      ``sde_ornstein_uhlenbeck``'s ``|X| < 12`` is exactly that, and reading it
      would re-measure a guard that works today.
    * **Inferring would re-measure three working specs.** The rejected alternative
      -- widen away from ``x0`` only -- is spec-independent and moves the widened
      domain on ``sde_bm_with_drift`` (``[-4, 7]``, ``X_0 = 0``), where the current
      rule is fine. A spec needing a support no gated constraint declares should
      declare it, which is plan §4b's declared-and-never-read rule applied rather
      than excepted.

    Measured across the four live specs declaring ``kolmogorov.bounds``: this pins
    exactly ``sde_ginzburg_landau_s6``'s ``lo = 0`` (gated ``positivity``), and
    ``sde_double_well_langevin``'s gated ``support`` of ``[-8, 8]`` pins nothing,
    because its bounds are ``[-3, 3]`` and neither end coincides.
    """
    v = spec.get("verification") or {}
    lo = hi = None
    for entry in [*(v.get("constraints") or []), *(v.get("invariants") or [])]:
        if not (isinstance(entry, dict) and entry.get("gate")):
            continue
        if entry.get("name") == "positivity":
            lo = 0.0 if lo is None else max(lo, 0.0)
        elif entry.get("name") == "support":
            fallback = entry.get("bounds") or [None, None]
            low, high = entry.get("lower", fallback[0]), entry.get("upper", fallback[1])
            if isinstance(low, (int, float)):
                lo = float(low) if lo is None else max(lo, float(low))
            if isinstance(high, (int, float)):
                hi = float(high) if hi is None else min(hi, float(high))
    return lo, hi


def _widen(bounds, factor, support=(None, None)):
    """``(widened bounds, names of the sides held, geometry)``.

    The *span* grows by ``factor`` every way. What changes is the anchor and the
    scale:

    * with a boundary **pinned** by a declared support the span grows away from that
      boundary, which is the far-field widening a formulator checking a one-sided
      domain would do by hand. Measured on ``sde_ginzburg_landau_s6``: ``[0, 24]`` at
      1.5x becomes ``[0, 36]``, reproducing the spec's own recorded 0.36% shift to
      three figures, where symmetric widening produced ``[-6, 30]`` -- an artificial
      boundary at ``x = -6``, across the point where ``g(x) = sigma*x`` degenerates,
      over a region the process never visits;
    * on a **strictly positive domain** whose declared support is bounded below by
      zero, the widening is **geometric** -- the span grows by ``factor`` in ``log x``
      -- so the widened domain stays inside the state space by construction;
    * otherwise it is arithmetic about the midpoint, as before.

    **Why the geometric branch exists** (2026-11-28). ``sde_aitsahalia_rate`` declares
    ``[0.05, 10]`` on a process living on ``X > 0`` whose drift carries ``a_m1 / X``.
    Neither bound coincides with the support, so nothing pins, and the arithmetic
    widening is ``[-2.4375, 12.4875]`` -- straight through the singularity at zero and
    out of the equation's domain, which returns a non-finite answer. Its own spec says
    so in prose: *"a widening that extends the lower edge to X <= 0 leaves the
    equation's domain and is not a meaningful sensitivity test"*, and records that
    declaring the support edge at 0.0 instead pins the bound but makes the base
    reference NaN, since the coefficient is evaluated at the grid's first point.

    So the fix is not a side the spec may exempt -- it is the scale the widening is
    performed on, which a positive multiplicative process picks out on its own. It is
    **not gameable**: a spec cannot choose which boundary to skip, and the geometric
    widening moves *both* edges (``[0.05, 10]`` becomes ``[0.0133, 37.6]``), so it is a
    strictly stronger test than the upward-only study the formulator ran by hand. Both
    spans solve, and the measured shift is 1.3e-07.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    span = (hi - lo) * float(factor)
    pinned = [name for name, edge, declared in (("lower", lo, support[0]),
                                                ("upper", hi, support[1]))
              if isinstance(declared, (int, float))
              and abs(edge - float(declared)) <= PIN_RTOL * max(1.0, abs(float(declared)))]
    if len(pinned) == 2:
        return [lo, hi], pinned, "held"
    if pinned == ["lower"]:
        return [lo, lo + span], pinned, "arithmetic"
    if pinned == ["upper"]:
        return [hi - span, hi], pinned, "arithmetic"
    # A declared lower support of zero or above, on bounds that are themselves
    # strictly positive: the state space is a positive half-line and `log x` is the
    # scale the far field lives on. `lo > 0` is required and not merely implied --
    # `sde_ginzburg_landau_s6`'s `[0, 24]` has a declared support of 0 and a bound
    # *at* it, which the pin above has already handled, and `log 0` is not a number.
    low_support = support[0]
    if (isinstance(low_support, (int, float)) and not isinstance(low_support, bool)
            and float(low_support) >= 0.0 and lo > 0.0 and hi > 0.0):
        centre = 0.5 * (math.log(lo) + math.log(hi))
        half = 0.5 * float(factor) * math.log(hi / lo)
        return [math.exp(centre - half), math.exp(centre + half)], pinned, "geometric"
    mid, half = 0.5 * (lo + hi), 0.5 * span
    return [mid - half, mid + half], pinned, "arithmetic"


def _solve_backward(spec, params, T, bounds, Nx, Nt, phi, x0):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    a, b = float(bounds[0]), float(bounds[1])
    x = np.linspace(a, b, Nx)
    dx, dtau = x[1] - x[0], T / Nt

    def ev(expr):
        return np.asarray(evaluate(expr, {**params, "X": x}), dtype=float) * np.ones_like(x)

    try:
        f = ev(spec["drift_expression"])
        g2 = ev(spec["diffusion_expression"]) ** 2
        u = np.asarray(evaluate(phi, {**params, "x": x, "X": x}), dtype=float) * np.ones_like(x)
    except Exception:  # noqa: BLE001 -- a matrix-valued coefficient is prose, not a formula
        return None
    # A singular coefficient does not raise: it evaluates to inf or nan on the grid
    # node that hits the singularity, and the solve then returns nan. A drift of
    # `a_m1/X + ...` on a span that includes `X = 0` is the case -- which is exactly
    # what the mandatory 1.5x widening *creates* on a one-sided domain, so the guard
    # was the thing producing the nan it then failed to notice (see `best`).
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g2))
            and np.all(np.isfinite(u))):
        return None

    lo = 0.5 * g2 / dx ** 2 - f / (2 * dx)
    di = -g2 / dx ** 2
    up = 0.5 * g2 / dx ** 2 + f / (2 * dx)
    L = sp.diags([lo[1:], di, up[:-1]], [-1, 0, 1], format="lil")
    L[0, :] = 0
    L[-1, :] = 0
    identity = sp.identity(Nx, format="csc")
    lu = spla.splu((identity - 0.5 * dtau * L.tocsc()).tocsc())
    B = (identity + 0.5 * dtau * L.tocsc()).tocsc()
    for _ in range(Nt):
        u = lu.solve(B @ u)
        u[0] = 2 * u[1] - u[2]      # u_xx = 0 at the truncation boundary
        u[-1] = 2 * u[-2] - u[-3]
    value = float(np.interp(x0, x, u))
    # And the march itself can diverge on coefficients that were finite to begin
    # with. `None` is the module's "this route produced nothing", which is the honest
    # reading of a non-finite answer and is already handled by every caller.
    return value if np.isfinite(value) else None


def stationary(spec):
    """§17. For an ergodic scalar SDE the invariant density has a closed form
    essentially always, even when the transient dynamics have none."""
    stat = (spec.get("verification") or {}).get("stationary_density") or {}
    if not stat.get("ergodic"):
        return None, {"reason": "the spec does not declare the process ergodic"}
    # This route integrates `drift_expression` and `diffusion_expression` in the
    # single variable `X`, which on a multi-component spec is the *system's*
    # coefficients and not the component's. Where the spec scopes the density to one
    # component of several, the scalar coefficients it would need are not separately
    # declared, so the honest answer is to decline. B03's spec declares
    # `applies_to_component: 1` on a 2-D state, and this route reached the
    # `evaluate` call and survived only because that spec's drift happens to be
    # prose; an evaluable one would have produced a confident wrong number.
    dim = int(spec.get("state_dimension", 1) or 1)
    if dim > 1:
        return None, {"reason": f"the stationary route is scalar; this spec declares "
                                f"{dim} state components and no per-component drift "
                                f"and diffusion expression to integrate"}
    support = stat.get("support")
    if not (isinstance(support, (list, tuple)) and len(support) == 2):
        return None, {"reason": "no normalizable support declared"}
    params = dict(spec.get("parameters") or {})
    x = np.linspace(float(support[0]), float(support[1]), int(stat.get("Nx", 20001)))
    try:
        f = np.asarray(evaluate(spec["drift_expression"], {**params, "X": x}),
                       dtype=float) * np.ones_like(x)
        g2 = (np.asarray(evaluate(spec["diffusion_expression"], {**params, "X": x}),
                         dtype=float) * np.ones_like(x)) ** 2
    except Exception as exc:  # noqa: BLE001
        return None, {"reason": f"the coefficients are not evaluable: {exc}"}
    with np.errstate(all="ignore"):
        phi = 2 * np.concatenate([[0.0], np.cumsum(
            0.5 * (f[1:] / g2[1:] + f[:-1] / g2[:-1]) * np.diff(x))])
        logp = phi - np.log(g2)
        p = np.exp(logp - np.nanmax(logp))
    if not np.all(np.isfinite(p)) or np.trapezoid(p, x) <= 0:
        return None, {"reason": "the stationary density is not normalizable on the "
                                "declared support"}
    p = p / np.trapezoid(p, x)
    mean = float(np.trapezoid(x * p, x))
    return ({"mean": mean, "variance": float(np.trapezoid(x * x * p, x) - mean * mean)},
            {"route": "stationary_density", "T_stat": stat.get("T_stat"),
             "support": [float(support[0]), float(support[1])]})


def applies_to(spec, route):
    """Which state component this route's reference describes. ``(index, detail)``.

    A Path-B surrogate produces **one** marginal reference, not one per state
    component, and on a multi-component problem the component it describes is a
    property of the spec rather than of the list it comes back in. The formulator
    says which: ``verification.<route>.applies_to_component``, alongside an
    ``applies_to_name`` for the reader. Absent, the answer is component 0, which is
    the whole state on the scalar problems this route was written for.

    Measured on ``sde_heston_call_feller`` (2026-11-01). The spec declared
    ``moment_ode.applies_to_component: 1`` with a note saying in as many words
    "Covers ONLY the V column of terminal_paths (index 1)", and nothing in the
    kernel or the harness read the field. The reference ``(0.0484, 0.0102)`` -- V's
    exact CIR moments -- was then compared positionally against component 0, which
    is ``S``, whose empirical moments are ``(100.17, 603.59)``. That reported
    ``mean_rel_err: 2069.4452`` and ``variance_rel_err: 5.910e+04`` on three plans
    whose V moments all sat inside tolerance, capped every one of them at 6, held
    ``resolved`` false, and triggered the mandated unresolved-retry on all three at
    once. The run exhausted its usage window grading ``S`` against ``V``'s answer
    key.
    """
    block = (spec.get("verification") or {}).get(route) or {}
    declared = block.get("applies_to_component")
    if declared is None:
        return 0, {}
    try:
        index = int(declared)
    except (TypeError, ValueError):
        return 0, {"applies_to_component_ignored":
                   f"{declared!r} is not a state component index"}
    dim = int(spec.get("state_dimension", 1) or 1)
    if not 0 <= index < dim:
        # Out of range is a formulator defect and the reference is not usable: a
        # silent clamp to 0 is exactly the mispairing this function exists to end.
        return None, {"applies_to_component_invalid":
                      f"{route} declares applies_to_component {index}, outside the "
                      f"{dim} state component(s) the spec declares"}
    detail = {"applies_to_component": index}
    if isinstance(block.get("applies_to_name"), str):
        detail["applies_to_name"] = block["applies_to_name"]
    return index, detail


#: In the order §13 says to exhaust them.
ROUTES = (("moment_ode", moment_ode), ("kolmogorov", kolmogorov),
          ("stationary_density", stationary))


def best(spec, *, trust_tol=None):
    """The strongest surrogate available. ``(reference, detail)`` or ``(None, why)``."""
    tried = {}
    for name, fn in ROUTES:
        try:
            got, detail = fn(spec)
        except Exception as exc:  # noqa: BLE001 -- a failed surrogate is not a crash
            tried[name] = f"{type(exc).__name__}: {exc}"
            continue
        if got is None:
            tried[name] = detail.get("reason")
            continue
        if name == "kolmogorov" and trust_tol is not None:
            shifts = detail.get("truncation_shift") or [0.0]
            # **Fail closed on a shift that is not a number.** `nan >= x` is False,
            # so a guard spelled "fail if the shift exceeds the tolerance" passed
            # *everything* the moment a shift came back nan -- and the widening
            # itself is what produced the nan, by crossing a singularity the base
            # domain excluded. Measured on `sde_aitsahalia_rate`, whose drift carries
            # `X**-1` terms and whose `[0.05, 10]` becomes a span through `X = 0` at
            # 1.5x. Its own formulator wrote the finding into the spec's ambiguity
            # ledger -- "the guard is effectively not run and surrogate trust rests
            # on the formulator's study" -- and two of the frozen notable run's five
            # verified passes are certified through it.
            #
            # A guard that could not be evaluated is not evidence of insensitivity.
            # The two cases are kept apart in the message because they need different
            # fixes: a large shift means the domain is too small, while a non-finite
            # one means the widened domain is not the same problem.
            if not all(np.isfinite(s) for s in shifts):
                tried[name] = ("the truncation guard could not be evaluated: widening "
                               "the domain gave a non-finite answer, so the widened "
                               "span is not the same problem -- declare the state "
                               "space in `verification.declared_support` so the "
                               "widening is pinned at the real boundary")
                continue
            if max(shifts) >= 0.1 * float(trust_tol):
                tried[name] = (f"the truncation guard failed: widening the domain moved "
                               f"the answer by {max(shifts):.2e}")
                continue
        component, where = applies_to(spec, name)
        if component is None:
            # An unusable component index demotes the route rather than the whole
            # inquiry -- the next route may be fine, and §13's order is about
            # strength, not about this one failure.
            tried[name] = next(iter(where.values()))
            continue
        return got, {**detail, **where, "component": component, "attempted": tried}
    return None, {"reason": "no surrogate route produced a reference", "attempted": tried}
