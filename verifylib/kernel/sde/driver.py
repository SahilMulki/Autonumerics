"""The SDE driver. ``verification_manual.md`` Part II, run rather than re-derived.

Two things separate this from the PDE side and both are structural. Monte Carlo
error sits on top of discretization error, so every comparison is made against a
confidence interval and every check returns pass / fail / **inconclusive** (§14).
And a real reference is more often recoverable than it looks -- §15-17 produce
genuine Tier-A' ground truth for SDEs with no closed-form solution, so all three
are exhausted before anything falls back to self-convergence.
"""

from __future__ import annotations

import os
import time

import numpy as np

from ...operator import evaluate
from .. import agreement, functionals, metrics, plan_meta, sandbox
from ..invariants import SdeContext, run_declared
from ..score import certify
from . import constraints as C
from . import crn, dynkin, laws, surrogates


def evaluate_sde(spec, plan_dir, agent):
    started = time.monotonic()
    thresholds = spec.get("evaluation_thresholds") or {}
    verification = spec.get("verification") or {}
    moments = spec.get("analytic_moments") or {}
    cfg = metrics.Config()

    path = "A" if moments.get("has_analytic_solution") else "B"
    num_paths = int(cfg.pick("num_paths", agent, thresholds.get("num_paths"), 50000))
    seed = int(cfg.pick("seed", agent, thresholds.get("seed"), 42))
    T = float(cfg.pick("T", agent, (spec.get("time_interval") or {}).get("T"),
                       thresholds.get("T", 1.0)))
    dt = float(cfg.pick("dt", agent, thresholds.get("dt"), 1e-3))
    dt0 = float(cfg.pick("dt0", agent, thresholds.get("dt0"), max(dt, 4 * dt)))
    levels = int(cfg.pick("conv_levels", agent, thresholds.get("conv_levels"), 3))
    conv_paths = int(cfg.pick("conv_num_paths", agent, thresholds.get("conv_num_paths"),
                              min(num_paths, 20000)))
    ci_mult = float(cfg.pick("ci_mult", agent, thresholds.get("ci_mult"), 2.0))
    var_tol = float(cfg.pick("variance_rel_err_max", agent,
                             thresholds.get("variance_rel_err_max"), 0.1))
    mean_tol = float(cfg.pick("mean_rel_err_max", agent,
                              thresholds.get("mean_rel_err_max"), 0.05))
    near_zero = float(cfg.pick("near_zero_mean_threshold", agent,
                               thresholds.get("near_zero_mean_threshold"), 0.01))
    # The pathwise strong-error gate, and the whole reason this key exists.
    #
    # `sde_clark_cameron`'s formulator recorded the problem's gate as requirement R21
    # and marked it **ambiguous**, with the right diagnosis: "no SDE-side key that
    # carries a *pathwise strong-error* tolerance ... the SDE kernel's accuracy keys
    # are all moment- or solver-reported-scalar space, and the strong error is
    # neither". It mapped the 2% to `expected_strong_order` -- an order, not an error
    # -- and the kernel then certified on moments. A Euler-Maruyama control whose own
    # SOLUTION.md says "it must not win a tie" scored 10 with a mean error at 7% of
    # its gate and a variance error at 16% of its gate, while missing the harness's
    # pathwise gate by 2.6x: an OVERCLAIM on 2026-11-22 (and again on the re-run).
    #
    # Declaring it here is what makes it exist. `cli.py spec-vocabulary` scans the
    # kernel for the keys something reads, so a threshold the kernel never picks is a
    # threshold the formulator is told not to set -- which is precisely why R21 had
    # nowhere to go. The kernel cannot *measure* this error (the exact path reference
    # is the harness's, not its own), and that is the point: a declared gate it cannot
    # evaluate must cap the plan rather than be omitted from the evidence. See
    # `score.py`'s `strong_gate_not_measured` cap.
    strong_tol = cfg.pick("strong_rel_err_max", agent,
                          thresholds.get("strong_rel_err_max"), None)
    strong_tol = float(strong_tol) if strong_tol is not None else None
    m_plan = plan_meta.read(plan_dir)
    expected_strong, strong_candidates, family_declared = crn.expected_orders(
        verification, m_plan.get("scheme_family"),
        declared=m_plan.get("scheme_family_source") == "declared")
    cfg.set("expected_strong_order", expected_strong,
            "spec" if verification.get("expected_strong_order") is not None
            else "kernel_default")
    cfg.set("scheme_family", m_plan.get("scheme_family"),
            {"declared": "plan", "inferred": "inferred"}.get(
                m_plan.get("scheme_family_source"), "kernel_default"))
    expected_weak = float(cfg.pick("expected_weak_order", agent,
                                   verification.get("expected_weak_order"), 1.0))
    # Phase 2a. `sandbox._crn_increments` has honoured this since it was written --
    # `(paths, fine)` for one channel, `(paths, fine, m)` for m -- and `ladder_spec`
    # has always taken it. Neither caller passed it, so every multi-noise plan got a
    # rank-2 array against `solver-sde.md`'s rank-3 contract and raised IndexError,
    # which the kernel reported as "the CRN level at dt=0.02 crashed". Declared, never
    # inferred: `schema.check_noise_dimension` requires it above one state component
    # because it is not derivable from the state dimension in either direction.
    noise_dim = spec.get("noise_dimension")
    noise_dim = int(noise_dim) if isinstance(noise_dim, int) and not isinstance(
        noise_dim, bool) and noise_dim > 1 else None
    cfg.set("noise_dimension", noise_dim,
            "spec" if spec.get("noise_dimension") is not None else "kernel_default")
    # Sub-increments (plan-notable-sde.md H-N1, carried into the kernel). On a spec
    # that declares them the harness hands the solver `dW_sub` -- the finer Brownian
    # increments inside each step -- beside `dW`, and a Levy-area scheme is only that
    # scheme when it gets them. The kernel used to pass neither on the graded call and
    # only `dW` on its ladders, so it graded every such plan on its `dW_sub=None`
    # fallback: on N01 (2026-11-15) four plans, three of them a correct order-1
    # Milstein the harness passed at 0.45%, measured as one order-1/2 scheme and tied,
    # and the tie crowned the Euler control. The sub-step is held fixed at the graded
    # `dt / sub_increments_per_step` on every solve, as the harness holds it.
    sub_per_step = _sub_increments_per_step(spec)
    cfg.set("sub_increments_per_step", sub_per_step,
            "spec" if sub_per_step is not None else "kernel_default")
    sub_dt = dt / sub_per_step if sub_per_step else None
    timeout_s = int(cfg.pick("timeout_s", agent, None, sandbox.DEFAULT_TIMEOUT_S))

    m = metrics.new_metrics("sde", path, cfg)
    m["summary"] = {}
    m["plan"] = m_plan
    from ..driver import solver_sha256
    m["solver_sha256"] = solver_sha256(plan_dir)

    # The peak over *every* solve this plan performs -- the graded call, each CRN
    # level, the Dynkin replicates. Each entry is measured inside its own child
    # (`sandbox._self_peak_mb`), so this is a max over exact per-solve figures rather
    # than the parent's cross-plan high-water mark, which is the distinction that
    # made the first cut cap unrelated plans under pytest.
    peaks: list[float] = []

    def solve(call, **kw):
        # `timeout_scale` lets a caller that knowingly asks for more work than the
        # graded solve get a budget in proportion to it. `timeout_s` is calibrated as
        # 4.2x the slowest *graded* solve over the 34 live workspaces; a Dynkin ladder
        # level that integrates 2^k times the graded step count is that many times the
        # work by construction, so holding it to the graded budget is not the same
        # guard -- it is a different, tighter one that nothing calibrated.
        #
        # Measured on `sde_sabr_cev_call_i` (B01, 2026-11-05): the finest level takes
        # 299.9 s of a 300 s budget on an idle machine, so whether `dynkin_ok` came
        # back `clean` or `unavailable` turned on what else happened to be resident.
        # Two of three plans lost the check, and the kernel capped them at
        # `A_prime`/uncertified for a reason that was really a stopwatch.
        #
        # Never scaled *down*: a scale below 1 would tighten the runaway guard on a
        # call that asked for less, which is not this function's business.
        out = sandbox.run(plan_dir, "sde", call,
                          timeout_s=_scaled_timeout(timeout_s,
                                                    kw.pop("timeout_scale", 1.0)),
                          **kw)
        peak = out.get("peak_mem_mb")
        if isinstance(peak, (int, float)) and peak > 0.0:
            peaks.append(float(peak))
        return out

    base_call = {"num_paths": num_paths, "dt": dt, "T": T, "seed": seed}
    graded_crn = None
    if sub_dt:
        graded, sub_detail = crn.with_sub_increments(
            crn.graded_payload(num_paths, dt, T, seed=seed, m=noise_dim), sub_dt)
        m["summary"]["sub_increments_graded"] = sub_detail
        if graded[0].get("substeps"):
            graded_crn = graded[0]
    got = solve(base_call, crn=graded_crn) if graded_crn else solve(base_call)
    if got["status"] != "ok":
        return _crashed(m, got, started)
    # The graded run's own cost, apart from `wall_time_s` (the whole evaluation:
    # the CRN ladder, the Dynkin ladder and the surrogate solve on top). For an SDE
    # the graded call is a single solve at the declared (num_paths, dt, T, seed), so
    # this is exactly the work-precision cost at the point the error is quoted.
    # F4: CPU time where the sandbox could measure it, wall time otherwise -- and
    # `cost_source` says which, because the two are not comparable and a pool that
    # mixes them is ranking on the measurement rather than on the solver. Until
    # this landed the SDE path set `solve_time_s` from `wall_s` outright, which
    # contradicts `ranking.cost`'s own docstring and is contaminated by the
    # `parallelism = 3` contention between a pool's own plans.
    cpu, wall = got.get("cpu_s"), got.get("wall_s")
    if isinstance(cpu, (int, float)) and cpu > 0.0:
        m["summary"]["solve_time_s"] = round(float(cpu), 3)
        m["summary"]["cost_source"] = "cpu"
    elif isinstance(wall, (int, float)):
        m["summary"]["solve_time_s"] = round(float(wall), 3)
        m["summary"]["cost_source"] = "wall"
    if isinstance(wall, (int, float)):
        m["summary"]["solve_wall_s"] = round(float(wall), 3)
    # **The graded call's own peak, and the cap reads only this one.** The kernel's CRN
    # ladder refines to 2^(levels-1) times as many steps, so its finest level needs
    # several times the graded solve's memory -- that is the kernel's own cost choice
    # and not something the grader asks of the solver. Capping on a max over every
    # solve charged a plan for the ladder: the frozen `sde_ignores_crn` canary, whose
    # graded call is comfortable, peaks at 4.6 GB on the finest level and was dropped
    # from 8 to 4 by a memory finding that has nothing to do with what it tests.
    #
    # `peak_mem_mb` below is the max over every solve and stays *reported*, because a
    # plan whose ladder cannot run is worth seeing even though it is not a finding.
    graded_peak = got.get("peak_mem_mb")
    limit = got.get("mem_mb_limit")
    if isinstance(graded_peak, (int, float)) and isinstance(limit, (int, float)) \
            and limit > 0:
        m["summary"]["graded_peak_mem_mb"] = float(graded_peak)
        m["summary"]["mem_mb_limit"] = float(limit)
        m["summary"]["mem_fraction_used"] = round(float(graded_peak) / float(limit), 3)
    if m_plan.get("scheme_family"):
        m["summary"]["scheme_family"] = m_plan["scheme_family"]
    # F18, declared and never inferred, and carried into the metrics so a reader
    # sees which components the order study was excused on and can disagree.
    exact_sampling = tuple(m_plan.get("exact_sampling_components") or ())
    if exact_sampling:
        m["summary"]["exact_sampling_components"] = list(exact_sampling)
    result = got["result"]
    X = np.asarray(result["terminal_paths"], dtype=float)
    if not np.all(np.isfinite(X)):
        metrics.record(m, "constraints_ok", False, reason="non-finite terminal paths")
        return _crashed(m, {"reason": "exception",
                            "error": "terminal_paths contains NaN or Inf"}, started)
    stats = [C.moment_stats(col) for col in X.reshape(len(X), -1).T]
    m["moments"] = stats
    reported = _reported_moments(result, stats)
    if reported is not None:
        # 5c / Finding 12. `_dump_sde` marshals `empirical_mean` and
        # `empirical_variance` and `_reconstruct` rebuilds them, and no consumer
        # existed -- the fifth instance of plan §4b's declared-and-never-read
        # pattern. The kernel recomputes both from `terminal_paths`, which is the
        # right call for *grading*; what was missing is that the numbers a solver
        # prints into SOLUTION.md's Results section then had no kernel counterpart,
        # so `np.var(X)` reported as a `ddof=1` variance was invisible. A diagnostic,
        # never a gate: the kernel's own numbers are what grade.
        m["summary"]["reported_moment_agreement"] = reported["worst_rel_diff"]
        metrics.record(m, "reported_moments_agree", reported["agrees"], **reported)

    # --- the reference: exact moments on Path A, a surrogate on Path B ------
    reference, ref_detail, surrogate_ok = _reference(spec, path, var_tol)
    m["reference"] = {"values": reference, **ref_detail}
    metrics.record(m, "surrogate_ok", surrogate_ok,
                   route=ref_detail.get("route"), **{
                       k: v for k, v in ref_detail.items() if k != "route"})

    if reference and reference.get("variance"):
        # Paired by the component each reference value describes, never positionally.
        # `zip(stats, reference["variance"], strict=False)` silently paired
        # component 0 with a reference scoped to component 1 on every multi-component
        # Path-B spec; see `surrogates.applies_to` for what that measured.
        pairs = _paired(stats, reference, "variance", ref_detail.get("components"))
        per = [{"component": i, **C.resolution(st, ref, var_tol, ci_mult)}
               for i, st, ref in pairs]
        resolved_detail = {"resolved": all(p["resolved"] for p in per),
                           "per_component": per}
        if not per:
            # A reference scoped to a component the solver did not return is no
            # reference at all. `"unavailable"` and not `False`: nothing was
            # measured, which is the distinction §14 turns on.
            resolved_detail = {"resolved": False,
                               "reason": "no reference variance could be paired with a "
                                         "state component the solver returned"}
            metrics.record(m, "resolved", "unavailable", **resolved_detail)
        else:
            metrics.record(m, "resolved", bool(resolved_detail["resolved"]),
                           **resolved_detail)
    else:
        resolved_detail = {"resolved": False,
                           "reason": "no reference variance to resolve against"}
        metrics.record(m, "resolved", "unavailable", **resolved_detail)
    m["summary"]["mc_se_rel"] = max(
        st["se_variance"] / (abs(st["variance"]) + 1e-14) for st in stats)
    m["summary"]["resolved"] = bool(resolved_detail["resolved"])

    agree = (agreement.for_plan(plan_dir, sha_of=solver_sha256) if path == "B"
             else {"agreement": None, "disagreement": None, "entries": [], "stale": []})
    m["agreement"] = agree
    metrics.record(m, "cross_plan_agreement",
                   True if agree["agreement"] else (
                       False if agree["disagreement"] else "unavailable"),
                   entries=agree["entries"], stale=len(agree["stale"]))

    # 5a per D5: where the spec declares a stability criterion, that criterion
    # **replaces** moment scoring rather than layering on top of it.
    # `project_manual.md` says so -- "the moment tolerances do not apply; the
    # criterion is evaluation_thresholds.stability_check" -- and
    # `benchmark/verify.py:verify_sde_stability` implements it that way, so the
    # kernel layering it as an extra gate would have graded a different problem than
    # the oracle. Finding 9: it was declared by the schema and implemented in the
    # kernel nowhere at all, which is the fails-open shape a gate nobody evaluates
    # always has.
    stability = _stability(thresholds.get("stability_check"), X)
    if stability is not None:
        metrics.record(m, "stability_ok", stability[0], **stability[1])
        m["summary"]["stability_check"] = stability[1].get("type")
        if stability[1].get("max_abs") is not None:
            m["summary"]["max_abs_terminal"] = stability[1]["max_abs"]
    cross = _cross_moments(spec, X, T, ci_mult)
    shape = _distribution(verification, X, stats, T, spec.get("parameters"), ci_mult)
    martingales = _undeclared_ci_martingales(verification)
    moments_ok, moment_detail = _compare(reference, stats, mean_tol, var_tol, near_zero,
                                         ci_mult, cross=cross, shape=shape,
                                         components=ref_detail.get("components"),
                                         extra_tests=len(martingales))
    metrics.record(m, "moments_ok", moments_ok, **moment_detail)
    if cross is not None:
        metrics.record(m, "cross_moment_ok", cross[0], **cross[1])
        for key in ("correlation", "covariance", "cross_moment"):
            if isinstance((cross[1].get("measured") or {}).get(key), float):
                m["summary"][f"terminal_{key}"] = cross[1]["measured"][key]
    # 3b tier 1: the shape statistics the first two moments cannot see, reported
    # **always** and graded only where a `terminal_law` supplies a target (D11).
    # Finding 4's three defect classes -- a wrong increment law, a dropped
    # correction, a clipped state -- all corrupt the third and fourth moments while
    # leaving the first two inside tolerance, and nothing in the kernel computed
    # them: `grep -rni 'kurtosis|skewness'` over verifylib/ returned zero hits.
    for key in ("skewness", "excess_kurtosis"):
        values = [st[key] for st in stats if isinstance(st.get(key), float)]
        if values:
            m["summary"][f"terminal_{key}"] = max(values, key=abs)
            m["summary"][f"terminal_{key}_se"] = max(
                st[f"se_{key}"] for st in stats if isinstance(st.get(key), float))
    # 3b's richer tier, and what promotes tier 1 from reported to graded: a declared
    # `terminal_law` supplies the standardized targets for moments 3 and 4 *and* the
    # CDF the KS statistic is measured against (D4, D11). One declaration, both
    # tiers; separate skewness/kurtosis fields would be a second source of truth for
    # the same fact.
    if shape is not None:
        metrics.record(m, "terminal_law_ok", shape[0], **shape[1])
        for key in ("ks_statistic", "ks_critical"):
            if isinstance(shape[1].get(key), float):
                m["summary"][key] = shape[1][key]
    metrics.record(m, "variance_ok", moment_detail.get("variance_ok", "unavailable"))
    e_fine = moment_detail.get("worst_rel_error")
    m["summary"]["estimated_rel_error"] = e_fine
    m["summary"]["error_is_estimate"] = path != "A"
    # The accuracy seed study, fired on the same principle as `_dynkin_replicated`'s
    # margin: spend the seeds only where they change the answer. Here that is exactly
    # when the graded error sits inside its own sampling bar, because that is the
    # condition under which `ranking.accuracy` returns None and 0.35 of the quality
    # index orders nothing. A resolved plan needs no study and does not get one, and
    # the decision is recorded either way -- "this plan's accuracy was already
    # resolved" is evidence and silence is not.
    seed_study_k = int(cfg.pick("accuracy_seeds", agent,
                                thresholds.get("accuracy_seeds"),
                                _accuracy_seeds_default()))
    bar = m["summary"]["mc_se_rel"] * ci_mult
    if not seed_study_k:
        study = {"ran": False, "reason": "not requested (accuracy_seeds is 0)"}
    elif e_fine is None:
        study = {"ran": False, "reason": "no graded error to study"}
    elif e_fine >= bar:
        study = {"ran": False, "reason": "the graded error is already resolved against "
                                         f"its own bar ({e_fine:.4g} >= {bar:.4g})"}
    else:
        def _regrade(sd):
            got_s = solve({"num_paths": num_paths, "dt": dt, "T": T, "seed": int(sd)})
            if got_s["status"] != "ok":
                return None
            Xs = np.asarray(got_s["result"]["terminal_paths"], dtype=float)
            stats_s = [C.moment_stats(col) for col in Xs.reshape(len(Xs), -1).T]
            _, det = _compare(reference, stats_s, mean_tol, var_tol, near_zero,
                              ci_mult, components=ref_detail.get("components"))
            return det.get("worst_rel_error")

        study = _accuracy_seed_study(_regrade, k=seed_study_k)
    m["summary"]["accuracy_seed_study"] = study
    if study.get("ran"):
        m["summary"]["accuracy_seeds"] = study["k"]
        m["summary"]["accuracy_seed_median_rel_error"] = study["median_rel_error"]
        m["summary"]["accuracy_seed_median_se_rel"] = study["median_se_rel"]

    # The same condition, the other resolution: a larger sample rather than more
    # seeds. The seed study answers "is this plan at its floor" and this answers "is
    # this plan more accurate than that one", which is the question the ranker asks
    # and the one nothing here answered -- see `_accuracy_refine`. Reporting only:
    # `ranking.accuracy_is_resolved` reads it, no gate and no rubric row does, and
    # the graded run stays the thing that was graded.
    def _regrade_at(n):
        got_n = solve({"num_paths": int(n), "dt": dt, "T": T, "seed": seed})
        if got_n["status"] != "ok":
            return None
        Xn = np.asarray(got_n["result"]["terminal_paths"], dtype=float)
        stats_n = [C.moment_stats(col) for col in Xn.reshape(len(Xn), -1).T]
        _, det_n = _compare(reference, stats_n, mean_tol, var_tol, near_zero,
                            ci_mult, components=ref_detail.get("components"))
        # The bar at the refined sample, by the same formula line 256 uses on the
        # graded one -- `_compare` does not carry it, and reusing the graded bar
        # here would report the refinement as free, which is the whole point of
        # the measurement reversed.
        se_n = max(st["se_variance"] / (abs(st["variance"]) + 1e-14)
                   for st in stats_n) * ci_mult
        return det_n.get("worst_rel_error"), se_n

    refine = _accuracy_refine(
        _regrade_at, num_paths=num_paths, e_fine=e_fine, bar=bar,
        max_factor=int(cfg.pick("accuracy_refine", agent,
                                thresholds.get("accuracy_refine"),
                                _accuracy_refine_default())),
        memory_factor=_refine_memory_factor(got))
    m["summary"]["accuracy_refine"] = refine
    if refine.get("ran"):
        m["summary"]["accuracy_refined_num_paths"] = refine["num_paths"]
        m["summary"]["accuracy_refined_rel_error"] = refine["rel_error"]
        m["summary"]["accuracy_refined_se_rel"] = refine["mc_se_rel"]
    for name in ("mean", "variance"):
        if moment_detail.get(f"{name}_rel_err") is not None:
            m["summary"][f"{name}_rel_err"] = moment_detail[f"{name}_rel_err"]

    # --- §21 constraints and invariants -------------------------------------
    ctx = SdeContext(X, params=spec.get("parameters"), num_paths=num_paths,
                     x0=(spec.get("parameters") or {}).get("X_0"),
                     path_integrals=result.get("path_integrals"), T=T)
    # The martingale invariants are held at the same family-wise multiplier as the
    # absolute-mode moment test (`compare_moment`), unless the spec set one itself.
    # Measured on N01 (2026-11-16): the formulator declared `E[U_T] = 0` as a
    # non-gate martingale -- the moment check's own zero-mean test a second time --
    # and once the moment check stopped false-failing at 2.3 sigma, this one did,
    # dropping both plans from 8 to 5 for "a structural property ... is not" right.
    verification = _with_family_ci(
        verification, moment_detail.get("family_wise", {}).get("multiplier"),
        martingales)
    d2 = run_declared(verification, ctx)
    m["d2"] = d2
    if d2.get("not_reported"):
        m["summary"]["invariants_not_reported"] = list(d2["not_reported"])
    metrics.record(m, "constraints_ok", not d2["gate_failed"], **d2)
    metrics.record(m, "invariants_ok", d2["invariants_ok"])
    m["summary"]["constraints_ok"] = not d2["gate_failed"]
    m["summary"]["invariants_ok"] = d2["invariants_ok"]
    if d2.get("max_drift") is not None:
        m["summary"]["invariant_max_drift"] = d2["max_drift"]
    if d2.get("worst_headroom") is not None:
        m["summary"]["invariant_worst_headroom"] = d2["worst_headroom"]

    # --- Stage 2 (§24): each gate for its own reason -------------------------
    provisional = 10 if (metrics.passed(moments_ok) and resolved_detail["resolved"]
                         and not d2["gate_failed"]) else 6
    would_certify = provisional >= (10 if path == "A" else 9)
    # §10l. `would_certify` is false for three distinguishable reasons, and the two
    # skips below treated them alike. Two of the three are *findings about the
    # solver*: the moments failed, which `run_orders` already runs the ladder for,
    # or a declared constraint gate failed, which caps the score on that finding and
    # so decides the rank by `score` without either study. The third is not about
    # the solver at all -- `resolved` is false when the Monte-Carlo half-width admits
    # more than the accuracy bar, and `rubric_sde_analytic`'s own reason for the 6
    # says so in as many words: "the error bars are too wide to decide. Raise num_paths -- this
    # is not a solver bug".
    #
    # In that third case the skip's stated justification is false. Nothing has been
    # settled, and these two studies are the only checks left that could settle
    # anything. So a skip taken on a *scoring* argument removes two of the quality
    # index's four components -- `observed_order` feeds `ranking.order` and
    # `dynkin_z` feeds `ranking.consistency` -- and §10b's whole-pool rule means one
    # plan's skip removes them for every plan on the problem.
    #
    # The score cannot move either way, and that is the point rather than a
    # limitation: `rubric_sde_analytic` is Path A's rubric and its
    # `failed(resolved) -> 6` row sits above every row that reads `orders_ok` or
    # `dynkin_ok`, so an unresolved Path-A plan is a 6 whatever the two studies
    # return. (`rubric_sde` *does* place a clean-orders 9 above its own `resolved`
    # row, but that is Path B, which runs both studies unconditionally, so no plan
    # reaches it through this skip.) Running them therefore buys ranking inputs at
    # no risk of changing a verdict: nothing here can lift a 6 or cap a 10.
    #
    # Measured on M05 `sde_sciml_nltest`: all three plans unresolved at
    # `ci_width_rel` 0.0905 against a 0.05 bar, both studies skipped,
    # `comparable_keys` left with `('structure',)` alone, and that one component
    # anti-correlated with quality -- the pool shipped a plan **622x** worse than one
    # it had already written. What it costs to run them is three ladders on one
    # problem: across the **68** SDE `<metrics>` blocks on disk `order_check:
    # not_run` appears on exactly those three, because Path B runs both studies
    # unconditionally and every other Path A pool resolved. §24's saving has never
    # applied anywhere else -- `audit_plan_claims._not_run_census` keeps that a
    # standing claim rather than an observation.
    #
    # `metrics.passed(moments_ok)` and not merely "not failed": one asymmetry is
    # recorded here rather than fixed. `run_crn_ladder` carries `not
    # passed(moments_ok)` and `run_dynkin` does not, so a Path-A plan whose moments
    # *failed* gets the ladder and not the generator check -- and that is the plan
    # where Dynkin would say which of the two it is ("the wrong equation integrated
    # correctly, a sign or a coefficient, not too few paths"). Running it there is
    # not free the way this is: `failed(dynkin_ok)` is the top row of both SDE
    # rubrics, so it would move scores and needs its own measurement first. No pool
    # on disk is in that state.
    inconclusive_only = bool(metrics.passed(moments_ok)
                             and not resolved_detail["resolved"]
                             and not d2["gate_failed"])
    # 1c: the `expected_strong >= 1.0` conjunct is gone. Measuring a floor of 0.5
    # and getting 0.0 is exactly how a solver that ignores `dW` is caught, and that
    # condition exempted every Euler-Maruyama plan in the set from the only check
    # that would catch it -- §24's own argument concedes half of this one paragraph
    # earlier ("Euler-Maruyama and Milstein have the same weak order, so the moment
    # comparison cannot tell them apart") and then stops at the strong order.
    #
    # Safe now and not before, because three things landed first: D2's one-sided band
    # on a defaulted floor, step 0's abstention (so an unmeasurable order is not a
    # failure), and D8b (so an abstention costs nothing). Without them this
    # false-failed a correct additive-noise solver on about six of the 23 problems.
    run_orders = cfg.set("run_crn_ladder",
                         bool(path == "B" or not metrics.passed(moments_ok)
                              or would_certify or inconclusive_only),
                         "kernel_default")
    # 1b: Dynkin on Path A too, once, at certification. §24 argues it "adds nothing
    # on Path A that exact moments do not already do better", and the fabrication
    # canary is the counterexample: exact *terminal moments* do not establish that
    # the paths came from the SDE, and Dynkin is the only check in the manual that
    # does. A solver that draws from the exact terminal law and never integrates
    # anything scored 10, certified, provenance analytic.
    #
    # `would_certify` rather than unconditionally, so the ~7x cost lands only where
    # a 10 is actually in play -- and after step 5, so a seed-driven z cannot cap a
    # correct solver without the median rule seeing it first.
    #
    # ~~`would_certify` alone~~ **§10l: `or inconclusive_only`.** A 10 not being
    # in play is the argument for paying the cost, not against it: where the moment
    # comparison was inconclusive this is the only evidence left about the plan, and
    # `dynkin_z` is `ranking.consistency`'s sole input. Measured on M05 the three
    # z-values come back 0.2054 / 0.2038 / 0.2035 against a 2.428 bar -- clean on
    # all three and ~~discriminating~~ **inert**, which is recorded in §10l rather
    # than tuned: `cbrt(X)` has `L phi = b/3 = 2` exactly and all three schemes
    # integrate the right generator, so the probe agrees with them all.
    run_dynkin = cfg.set("run_dynkin",
                         bool(path == "B" or would_certify or inconclusive_only),
                         "kernel_default")
    dynkin_levels = int(cfg.pick("dynkin_levels", agent,
                                 thresholds.get("dynkin_levels"), 3))

    if run_orders:
        orders, order_detail, ladder = _orders(
            plan_dir, solve, conv_paths, dt0, T, levels, seed,
            expected_strong, expected_weak, declared=family_declared,
            candidates=strong_candidates, m=noise_dim, components=len(stats),
            exact_sampling=exact_sampling, sub_dt=sub_dt)
    else:
        ladder = []
        # ~~"the moments match an exact reference and the scheme's strong order is
        # below 1, so the order study cannot distinguish anything the moment
        # comparison has not already settled"~~ -- false in two ways on the only
        # three plans that ever read it (§10l). It names the `expected_strong >= 1.0`
        # conjunct that 1c above had already removed, so the clause was stale on any
        # plan with a floor of 1.0 (M05's `2-milstein` read it at exactly 1.0); and
        # it asserts the moment comparison had settled something when the comparison
        # was `resolved: false`. Same class as `_moments_fail_reason` and
        # `_orders_fail_reason` -- a reason string that cannot be true in the case it
        # is emitted in. Now that `inconclusive_only` runs the study, the one
        # remaining skip is a failed constraint gate, and the text says that.
        orders, order_detail = "not_run", {
            "reason": "a declared constraint gate failed, so the score is capped on "
                      "that finding and no order study can lift it -- the one case "
                      "§24's cost skip still covers"}
    # F18's discovery gap. `guards` can only abstain on a declaration the plan made,
    # and a plan that does not know the field exists reads the bare "erratic in dt"
    # and has nowhere to go -- measured on B03, where it cost a correct QE plan the
    # selection. The hint names the field; it changes no verdict.
    hint = crn.undeclared_exact_sampling(
        m_plan.get("scheme_family"), order_detail.get("strong_order"), exact_sampling)
    if hint is not None:
        order_detail = {**order_detail, "undeclared_exact_sampling": hint}
        m["summary"]["undeclared_exact_sampling"] = hint
    metrics.record(m, "orders_ok", orders, **order_detail)
    richardson = order_detail.get("richardson") if isinstance(
        order_detail.get("richardson"), dict) else None
    metrics.record(m, "richardson_stable",
                   richardson["stable"] if richardson else "unavailable")
    bias = moment_bias(order_detail, mean_tol, var_tol)
    if bias is not None:
        m["summary"]["moment_bias"] = bias
        if bias.get("binding"):
            # Named in the summary so the conductor's retry branch can read it
            # without parsing the nested record, the same way it reads
            # `functional_limited_by`.
            m["summary"]["moment_bias_binding"] = bias["binding"]
            m["summary"]["moment_bias_frac_tol"] = bias["bias_frac_tol"]
            m["summary"]["moment_bias_actionable"] = bias["actionable"]
    m["summary"]["observed_order"] = order_detail.get("strong_order")
    m["summary"]["order_floor"] = expected_strong
    # The pathwise error, where the ladder could estimate one. It is published
    # unconditionally -- not only where the spec declares `strong_rel_err_max` --
    # because it is a measurement of the plan either way, and `ranking` decides
    # whether the pool can be compared on it. The gate is a separate question and
    # `score.certify` still refuses it; see `crn.strong_error` for why.
    if order_detail.get("strong_rel_err") is not None:
        m["summary"]["strong_rel_err"] = order_detail["strong_rel_err"]
        m["summary"]["strong_rel_err_se"] = order_detail.get("strong_rel_err_se")
        m["summary"]["strong_rel_err_component"] = order_detail.get(
            "strong_rel_err_component")
    bound = order_detail.get("graded_error_bound") or {}
    if bound.get("rel_err") is not None:
        m["summary"]["strong_rel_err_bound"] = bound["rel_err"]
        m["summary"]["strong_rel_err_bound_order_used"] = bound.get("order_used")
    elif bound.get("reason"):
        m["summary"]["strong_rel_err_bound_reason"] = bound["reason"]
    if strong_tol is not None:
        m["summary"]["strong_rel_err_tol"] = strong_tol
    # F17. `ranking.order` needs a *design* rate to measure the observed one
    # against, and `kernel/driver.py` sets `design_order` from the plan's declared
    # `spatial_order` on the PDE path only. Nothing set it here, so across all 88
    # metrics blocks on disk -- 23 SDE and 65 PDE -- `ranking.order` returned None
    # for every one, and a quarter of the quality index has never once fired.
    #
    # The SDE counterpart of a declared spatial order is the expected *strong*
    # order, and the same declared-never-inferred rule applies: it is published only
    # where the spec stated `expected_strong_order` or the plan stated its
    # `scheme_family`. The kernel's 0.5 default is not a design rate -- it is a
    # floor the kernel chose, and ranking a plan against it would be ranking it
    # against the kernel's own guess.
    if family_declared or isinstance(verification.get("expected_strong_order"),
                                     (int, float)):
        m["summary"]["design_order"] = expected_strong
    # The estimate's own bar, and the state that says whether it carries a verdict.
    # `ranking.order` reads the second one: scoring a plan's rank on an estimate the
    # kernel just declined to gate on would reintroduce the defect one layer up,
    # where no acceptance criterion can see it (plan §11 D12).
    strong_detail = order_detail.get("strong_detail") or {}
    if strong_detail.get("se_order") is not None:
        m["summary"]["observed_order_se"] = strong_detail["se_order"]
    if strong_detail.get("median_order") is not None:
        # Diagnostic (D8, part 3): the median absolute pathwise difference has
        # bounded variance under the tails that make the mean-based estimate
        # abstain. Reported beside it, never gating, until it is shown to track the
        # mean-based estimate on a plan where that estimate is already tight.
        m["summary"]["observed_order_median"] = strong_detail["median_order"]
    # `"true"` here means **a verdict was produced**, not that the order passed. The
    # field is the gate *state* -- `ranking.order` reads it only to decide whether the
    # estimate may be read at all, and its PDE counterpart `_order_verdict` returns
    # the same "true" / "waived_spec" / "waived_chaotic" vocabulary with no false
    # state either. So `order_check: "true"` beside `checks.orders_ok: False` is this
    # field working, not two fields disagreeing: the first says the study ran and is
    # readable, the second carries the verdict.
    #
    # §10k: recorded because the pairing reads as a contradiction and was taken for
    # one. The real defect on those plans was in the verdict (a two-sided band failing
    # an overshoot), not here -- but a name that invites the misreading is worth one
    # comment, since the two fields are adjacent in every evaluation.json.
    m["summary"]["order_check"] = (orders if metrics.is_skip(orders) else "true")
    if order_detail.get("strong_band"):
        # The band `guards` actually applied, carried so `ranking.order` reads the
        # one rule rather than re-deriving it (plan §11 D12).
        m["summary"]["order_band"] = order_detail["strong_band"]
    if order_detail.get("abstained"):
        m["summary"]["order_abstained"] = order_detail["abstained"]
    if order_detail.get("strong_order_above_band"):
        # §10k. Reported, never gating -- `weak_order_out_of_band`'s own rule
        # ("flagged rather than fatal") applied to the order the gate *does* read.
        # A declared family measuring materially above its own expected order is a
        # real disagreement between what the plan says it implements and what it
        # does, and it is worth a reader's attention; it is not the solver
        # converging too slowly, which is the only claim `orders_ok` carries.
        m["summary"]["strong_order_above_band"] = True
    if order_detail.get("weak_order_out_of_band"):
        # [REV 46]: `guards` has computed this since it was written and no code read
        # it -- the metrics-side instance of the declared-and-never-read pattern. Its
        # own docstring says an out-of-band weak order is "flagged rather than fatal";
        # it was flagged to nobody, so the weak order was entirely decorative.
        m["summary"]["weak_order_out_of_band"] = True
        m["summary"]["weak_order"] = order_detail.get("weak_order")
    if e_fine is None and richardson:
        # With no reference at all, Tier C for an SDE is the CRN ladder, and the
        # Richardson-extrapolated moment's own relative shift is its error estimate --
        # the direct analogue of the GCI on the PDE side.
        e_fine = richardson["relative_shift"]
        m["summary"]["estimated_rel_error"] = e_fine

    # --- F2: the declared quantities of interest, on this path too -----------
    # `functionals.run_declared` has existed since the PDE side needed it and was
    # called from `evaluate_pde` alone -- M1, and the reason nine BENCHOP prices sit
    # in live specs read by nothing. The ladder here is the CRN dt ladder: num_paths
    # is held at `conv_paths` and dt halves, which is the one-axis refinement
    # `estimate_error` assumes, and because every level is a coarsening of one
    # Brownian path the sampling error largely cancels, so the level-to-level
    # difference is the discretization bias rather than noise.
    #
    # Three things this is deliberately *not*. It is a pass/fail gate, never a
    # continuous accuracy statistic: the ladder runs at 8k-20k paths against graded
    # counts up to 1e6, so an error inferred across it is not the graded error (F3
    # takes a different route). It is a no-op where nothing is declared or the
    # ladder did not run. And it cannot be read as "this price is right" -- only as
    # "this price has stopped moving with dt".
    #
    # Two things the ladder is given about the plan, both declared and neither
    # inferred. `design_order` sets the floor the inferred order must clear before
    # the Richardson denominator is trusted, and `exact_sampling` makes the bias term
    # abstain where there is no discretization to measure -- the same declaration
    # `crn.abstention` has honoured since F18 and that this call did not pass on, so
    # the ladder went on charging a bias to the schemes least able to have one.
    fn = functionals.run_declared(
        thresholds, [{"result": r} for r in ladder],
        design_order=m["summary"].get("design_order"),
        exact_sampling=exact_sampling,
        state_dimension=spec.get("state_dimension"))
    m["functionals"] = fn
    metrics.record(m, "functionals_ok", fn["functionals_ok"],
                   outcomes=fn["outcomes"], errors=fn["errors"], values=fn["values"],
                   gate_failed=fn["gate_failed"], not_reported=fn["not_reported"],
                   ladder_num_paths=conv_paths, ladder_dts=order_detail.get("dts"))
    if fn["not_reported"]:
        m["summary"]["functionals_not_reported"] = list(fn["not_reported"])
    _graded_functionals(m, thresholds, result, fn)
    # The declared ordering between functionals, which is a different claim from any
    # one of their tolerances: three prices from one set of paths can each sit inside
    # their own gate while being out of order, and that is a mis-wired strike or a
    # payoff read at the wrong spot. Reported, not scored -- like
    # `reported_moments_agree`, it is a diagnostic whose absence says nothing and whose
    # failure is specific enough to act on. `verification.expected_cross_check` was
    # declared in a live spec and read by nothing until 2026-11-05.
    cross_outcome, cross_detail = functionals.cross_check(
        verification.get("expected_cross_check"),
        (result or {}).get("functionals") or {})
    metrics.record(m, "cross_check_ok", cross_outcome, **cross_detail)
    if cross_detail["violations"]:
        m["summary"]["cross_check_violations"] = list(cross_detail["violations"])

    replicates = int(cfg.pick("seed_replicates", agent, thresholds.get("seed_replicates"),
                              DYNKIN_REPLICATES))
    margin = float(cfg.pick("dynkin_replicate_margin", agent,
                            thresholds.get("dynkin_replicate_margin"),
                            DYNKIN_MARGIN))
    if run_dynkin:
        outcome, detail = _dynkin_replicated(
            spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult,
            levels=dynkin_levels, m=noise_dim, replicates=replicates, margin=margin,
            sub_dt=sub_dt)
    else:
        # ~~"the plan is not in reach of certification on this path, so the
        # generator check cannot change the outcome"~~ -- true of the *score* and
        # false of the outcome (§10l). `dynkin_z` is `ranking.consistency`'s only
        # input, so on an unresolved plan the check still decides which plan the
        # pool ships; and `failed(dynkin_ok)` sits above every row in both SDE
        # rubrics, so a skip here also declines to look for the one finding that
        # outranks everything else. `inconclusive_only` now runs it, and what
        # remains is a failed gate, where the cap is already a finding of its own.
        # Two findings reach this branch, and the reason names the one that did:
        # it used to say "a declared constraint gate failed" on N01, whose
        # constraints all passed and whose moments had failed.
        cause = ("a declared constraint gate failed" if d2["gate_failed"]
                 else "the moments failed against the exact reference")
        outcome, detail = "not_run", {
            "reason": f"{cause}, so the score is capped on that finding and the "
                      f"generator check cannot lift it (manual §24's cost rule); it "
                      f"runs on every other plan, both paths"}
    metrics.record(m, "dynkin_ok", outcome, **detail)
    # How far the extrapolated generator residual sits from zero, in its own standard
    # errors. `dynkin_ok` is that distance against the family-wise bar; the distance
    # itself is what separates two plans that both clear it, and manual §20 already
    # asks for it in the review ("Report `z` in the metrics"). The worst test
    # function decides, the same way the pass does.
    zs = [abs(float(z)) for z in (detail.get("z") or [])
          if isinstance(z, (int, float)) and z == z]
    if zs:
        m["summary"]["dynkin_z"] = max(zs)
        # The bar it is measured against, Bonferroni-corrected for the number of test
        # functions (§20's third correction). Without it `dynkin_z` is a distance
        # with no scale: 2.3 is a pass at K=3 and a failure at K=1.
        m["summary"]["dynkin_bar"] = float(detail.get("family_wise_multiplier") or 0.0) \
            or None
    replication = detail.get("replication")
    if isinstance(replication, dict):
        # D9: "this plan was not marginal" is evidence; silence is not. A plan graded
        # on one seed says so, and one graded on three says which seeds and what the
        # pooled estimate would have said.
        m["summary"]["dynkin_seeds"] = len(replication.get("seeds") or [])
        m["summary"]["dynkin_replicated"] = bool(replication.get("replicated"))
        if replication.get("median_z") is not None:
            m["summary"]["dynkin_median_z"] = replication["median_z"]
    m["summary"]["ci_mult"] = ci_mult

    # --- the score ----------------------------------------------------------
    from ..driver import _headroom_decades, _headroom_fraction, _quality
    # The peak over the whole plan -- ladder levels and replicates included -- as a
    # *diagnostic*. `mem_fraction_used`, which `score.certify` caps on, keeps the
    # graded call's figure that `_measure` wrote; see the note there for why the
    # ladder's own refinement must not count against the plan.
    final_peak = max(peaks) if peaks else None
    if isinstance(final_peak, (int, float)) and m["summary"].get("mem_mb_limit"):
        limit = float(m["summary"]["mem_mb_limit"])
        m["summary"]["peak_mem_mb"] = float(final_peak)
        m["summary"]["ladder_mem_fraction"] = round(float(final_peak) / limit, 3)
        # The remaining half of the B03 memory finding. The measured overrun catches a
        # solver already over the ceiling at the path count the *spec* declares; it
        # cannot catch one that fits at 500k and needs 12 GB at the 2M it is graded
        # on, which is the same defect one factor of four earlier. `graded_num_paths`
        # is the count the problem states it is scored at, and the projection is
        # linear in it -- true for a pre-allocated (num_paths, Nt, m) block and for
        # per-step state arrays alike, since both scale with the path count.
        #
        # **Reported, never capped.** The projection scales the whole peak, interpreter
        # and numpy overhead included, so it over-estimates -- and this repo's standing
        # rule is that an inference must never make a test stricter. The measured
        # overrun is what caps (`score.certify`'s `memory` entry); this is the warning
        # that arrives while the plan can still act on it.
        graded_paths = thresholds.get("graded_num_paths")
        declared_paths = m["summary"].get("num_paths") or thresholds.get("num_paths")
        try:
            ratio = float(graded_paths) / float(declared_paths)
        except (TypeError, ValueError, ZeroDivisionError):
            ratio = None
        if ratio is not None and ratio > 1.0:
            graded_peak = float(m["summary"].get("graded_peak_mem_mb") or final_peak)
            projected = graded_peak * ratio
            m["summary"]["graded_num_paths"] = int(float(graded_paths))
            m["summary"]["projected_peak_mem_mb"] = round(projected, 1)
            if projected > limit:
                m["summary"]["projected_mem_over_ceiling"] = (
                    f"peak memory was {graded_peak:.0f} MB at num_paths="
                    f"{int(float(declared_paths))}, which scales to about "
                    f"{projected:.0f} MB at the graded num_paths="
                    f"{int(float(graded_paths))} -- past the {limit:.0f} MB ceiling "
                    f"the solver is graded under. The projection scales in proportion and "
                    f"over-estimates, so it is a warning and not a finding, but a "
                    f"solver that pre-allocates its noise block will hit this exactly. "
                    f"Draw the Brownian increments per step instead")

    evidence = {
        "kind": "sde", "path": path, "crashed": False,
        "has_reference": path == "A",
        "reference_outcome": _reference_outcome(spec) if path == "A" else None,
        "surrogate_ok": m["checks"]["surrogate_ok"],
        "tier_b": "unavailable",
        "d1_outcome": m["checks"]["dynkin_ok"] if isinstance(
            m["checks"]["dynkin_ok"], str) else ("clean" if m["checks"]["dynkin_ok"]
                                                 else "stalled"),
        # Dynkin is D1's SDE counterpart (§4b): the generator is built from the
        # spec's own drift and diffusion and applied to the *produced* paths, so a
        # clean Dynkin is one circularity break and §4c prices it at 9. Hard-coding
        # False here made manual §23's "orders + Dynkin + constraints -> 9" row
        # unreachable (findings §7.6). The limitation is the same as D1's: a drift
        # mis-transcribed from problem.md fools both, and only the ledger reaches
        # outside the spec.
        "operator_validated": not metrics.is_skip(m["checks"]["dynkin_ok"]),
        "operator_validation_route": ("spec_generator"
                                      if not metrics.is_skip(m["checks"]["dynkin_ok"])
                                      else "none"),
        # 1a's no-reference row needs a field that says whether a reference existed
        # at all: `moments_ok: "unavailable"` is reached both by "nothing was
        # evaluable" and by "the CI was wider than the tolerance", and they are a 2
        # and a 6.
        "reference_evaluable": (reference is not None) if path == "A" else None,
        # D5: non-null `stability_check` replaces moment scoring. Carried as its own
        # field so the rubric can say which criterion it applied rather than the
        # reader inferring it from a tolerance that was never consulted.
        "stability_ok": m["checks"].get("stability_ok", "unavailable"),
        "observed_order": m["summary"].get("observed_order"),
        "order_floor": m["summary"].get("order_floor"),
        "peak_mem_mb": m["summary"].get("peak_mem_mb"),
        "mem_mb_limit": m["summary"].get("mem_mb_limit"),
        "mem_fraction_used": m["summary"].get("mem_fraction_used"),
        "moments_ok": m["checks"]["moments_ok"],
        # `moments_ok` is a four-way conjunction (`_compare`: mean, variance, a
        # declared cross moment, a declared terminal law) and the rubric's fallback
        # row could see only the conjunction, so it named the mean for all four.
        # These are what let `_moments_fail_reason` say which one missed.
        "mean_ok": moment_detail.get("mean_ok", "unavailable"),
        "terminal_law_ok": m["checks"].get("terminal_law_ok", "unavailable"),
        "cross_moment_ok": m["checks"].get("cross_moment_ok", "unavailable"),
        "ks_statistic": m["summary"].get("ks_statistic"),
        "ks_critical": m["summary"].get("ks_critical"),
        "variance_ok": m["checks"]["variance_ok"],
        "resolved": m["checks"]["resolved"],
        "orders_ok": m["checks"]["orders_ok"],
        "dynkin_ok": m["checks"]["dynkin_ok"],
        "richardson_stable": m["checks"]["richardson_stable"],
        "constraints_ok": m["checks"]["constraints_ok"],
        "invariants_ok": m["checks"]["invariants_ok"],
        # F2: a *gated* functional that has not converged to its own tolerance makes
        # the run not converged, on this path as on the PDE path. The problem is
        # scored on that number, so "converged" cannot mean the moments alone. An
        # `unavailable` or absent declaration folds in as a no-op.
        "converged": (False if metrics.failed(m["checks"]["functionals_ok"])
                      else (m["checks"]["moments_ok"] if reference
                            else m["checks"]["richardson_stable"])),
        "functionals_ok": m["checks"]["functionals_ok"],
        "not_reported_functionals": fn["not_reported_gated"],
        # Tier C on the SDE side is the CRN ladder plus the strong/weak orders
        # (plan §4a), so an order study that ran is a measurement even when no
        # reference exists. Reading only the moment comparison here reported "no
        # test in the manual could be run" on a Ginzburg-Landau plan whose whole
        # 150-second order study had just succeeded.
        "converged_measurable": (e_fine is not None
                                 or not metrics.is_skip(m["checks"]["orders_ok"])),
        "order_ok": m["checks"]["orders_ok"],
        "temporal_ok": "unavailable",
        "gate_violation": bool(d2["gate_failed"]),
        "not_reported_invariants": d2["not_reported_gated"],
        "any_test_ran": (reference is not None
                         or not metrics.is_skip(m["checks"]["orders_ok"])
                         or not metrics.is_skip(m["checks"]["dynkin_ok"])),
        "e_fine": e_fine, "rel_err_tol": var_tol,
        # The declared gate, the two numbers the ladder produces, and -- separately
        # -- whether either may decide the gate.
        #
        # `strong_rel_err` may not, and that has not changed: `crn.strong_error` is a
        # per-component point estimate in the wrong norm, good enough to order a pool
        # and not good enough to certify one. It still reaches `ranking` through the
        # summary.
        #
        # `strong_rel_err_bound` may, and this is where the calibration work landed
        # (2026-11-28, `docs/plan-harden-notable.md` §15e). It is an upper bound in
        # the norm the harness grades, so **one-sided**: below the tolerance it
        # certifies the gate was cleared; above it, it decides nothing and the cap
        # stays. Measured over 30 plans it never certified a plan that fails -- it
        # refused one that passes, at 3.3x conservatism, which is the price of a
        # bound.
        "strong_rel_err_tol": strong_tol,
        "strong_rel_err": (m["summary"] or {}).get("strong_rel_err"),
        "strong_rel_err_bound": (m["summary"] or {}).get("strong_rel_err_bound"),
        "strong_rel_err_gated": _strong_gate_cleared(m["summary"], strong_tol),
        # The one PDE-side gate with no SDE counterpart: there is no declared
        # initial *field* to check the solver reproduces at t0.
        "ic_consistent": None,
        # F2, as `cli.py compare`'s moment-space path records it. Path B only: on
        # Path A the closed form settles it. Until 2026-09-26 both of these were
        # hard-coded to None, so no SDE could earn a break from agreement -- and
        # `compare` could not run on an SDE at all, so nothing was lost by it.
        "cross_plan_agreement": agree["agreement"],
        "cross_plan_disagreement": agree["disagreement"],
        "agent_cap": _agent_cap(agent),
        "milstein_claim": _milstein_claim(spec, m_plan),
    }
    # The SDE accuracy statistic is the worst moment error, graded against the
    # variance tolerance -- the wider of the two gates, and the one `mc_se_rel`
    # resolves against.
    evidence["quality"] = _quality(m["summary"], var_tol)
    evidence["headroom_decades"] = _headroom_decades(m["summary"], var_tol)
    evidence["headroom_fraction"] = _headroom_fraction(m["summary"], var_tol)
    m["evidence"] = {k: v for k, v in evidence.items() if k != "agent_cap"}
    verdict = certify(evidence)
    m.update({k: verdict[k] for k in ("score", "provenance", "certified")})
    m["certification"] = verdict
    m["agent_cap"] = evidence["agent_cap"]
    expected_provenance = verification.get("expected_provenance")
    if isinstance(expected_provenance, str):
        # The formulator's prediction, reported and never graded against: a spec that
        # could set its own expected provenance could lower its own bar, which is the
        # asymmetry `Config.pick` exists to preserve. A mismatch is a formulator-side
        # signal worth seeing -- it is how `sde_ginzburg_landau_s6`'s lost surrogate
        # would have surfaced as `surrogate` declared against `self_convergence`
        # achieved.
        m["summary"]["expected_provenance"] = expected_provenance
        metrics.record(m, "provenance_as_expected",
                       verdict["provenance"] == expected_provenance,
                       expected=expected_provenance, achieved=verdict["provenance"])
    m["summary"].update({"score": verdict["score"], "provenance": verdict["provenance"],
                         "reference_outcome": evidence["reference_outcome"],
                         "resolution_evidence": "not_used_as_accuracy_evidence",
                         "wall_time_s": round(time.monotonic() - started, 2)})
    return metrics.finalize(m, cfg)


# --- helpers ------------------------------------------------------------------

def _strong_gate_cleared(summary, strong_tol):
    """Whether the pathwise gate was **evaluated and cleared**, for `score.certify`.

    One-sided on purpose, and this is the whole semantics of the flag. The number it
    reads is `crn.graded_error_bound`'s upper bound on the graded error, so:

    * ``bound <= tol`` proves the graded error is below the tolerance. The gate is
      cleared and the cap lifts.
    * ``bound > tol`` proves **nothing**. A bound above the line is consistent with a
      true error well below it -- measured, one plan of 30 had a bound of 0.143
      against a 0.11 gate and a true error of 0.043 -- so this is not a failure, it is
      an undecided gate, and the cap stays at 9 exactly as it did before this flag
      could ever be True.
    * no bound at all (the ladder abstained) is the same undecided case.

    So flipping this flag can only ever *raise* a score, never lower one, which is
    what made it safe to turn on without re-registering every verdict that depends on
    it.
    """
    if strong_tol is None:
        return False
    bound = (summary or {}).get("strong_rel_err_bound")
    if not isinstance(bound, (int, float)) or isinstance(bound, bool):
        return False
    return bool(bound == bound and float(bound) <= float(strong_tol))


def _scaled_timeout(timeout_s, scale):
    """The wall-clock budget for a call that asks for ``scale`` times the graded work.

    Never below ``timeout_s``: a scale under 1 would *tighten* the runaway guard on a
    call that asked for less, which is not this function's business, and a missing or
    unusable scale has to behave exactly like the graded call.
    """
    try:
        factor = float(scale)
    except (TypeError, ValueError):
        factor = 1.0
    if factor != factor or factor < 1.0:          # NaN, None-ish, or a shrink
        factor = 1.0
    return max(1, int(round(float(timeout_s) * factor)))


def _crashed(m, got, started):
    metrics.record(m, "crashed", True)
    m["crash"] = {"reason": got.get("reason"), "error": got.get("error")}
    verdict = certify({"kind": "sde", "path": m["path"], "crashed": True,
                       "any_test_ran": False})
    m.update({k: verdict[k] for k in ("score", "provenance", "certified")})
    m["certification"] = verdict
    m["summary"] = {"score": verdict["score"], "provenance": verdict["provenance"],
                    "wall_time_s": round(time.monotonic() - started, 2)}
    return m


def _claimed_pairs(moments, kind):
    """``[(component, expression), ...]`` for one moment kind, or ``None``.

    The four shapes in use across ``workspace/`` are all real: a bare string
    (scalar), a list of per-component strings, the ``mean_X`` / ``mean_Y``
    spelling, and a ``{kind}_value_at_T`` **literal**. Reading only the first of
    those made a correct 2-D solver report "no test in the manual could be run"
    and score 2.

    This returns the component index **with** each expression rather than a bare
    list, because the index is the part that was being lost. The ``X`` / ``Y`` /
    ``Z`` spelling is positional and a missing slot is a *hole*, not an absence:
    compacting ``[None, variance_Y]`` to ``[variance_Y]`` turns component 1's
    reference into component 0's.

    Measured on ``sde_heston_call_feller`` (2026-11-01, the third run). The spec
    declares ``variance_X: null`` -- there is no closed form for ``Var[S_T]`` --
    beside an exact ``variance_Y``. The compaction handed V's CIR variance
    (0.010213) to component 0, which is ``S``, whose empirical variance is 606.84,
    and the kernel reported ``variance_rel_err: 5.942e+04`` on all three plans,
    held ``resolved`` false, and capped every plan at 6 on a problem the harness
    then graded a pass at 0.408 of tolerance. All three evaluators diagnosed it
    correctly, including the arithmetic behind ``ci_width_rel``, and were overruled
    by their own grader. This is the same defect class as
    ``surrogates.applies_to`` -- "which component does this reference describe" --
    reached by the other path.

    The most *complete* spelling wins, not the first one found. ``sde_multichannel_stiff_m13``
    declares a bare ``mean_expression`` **and** ``mean_X`` / ``mean_Y``, and the
    bare string -- a duplicate of ``mean_X`` -- was shadowing the pair, so
    component 1's reference was discarded and only half that spec was ever graded.
    Expressions still beat the ``value_at_T`` literal at equal coverage, because an
    expression is checkable at every ``t``, which is what
    ``check_moment_ode_consistency`` does with it; but a literal that covers two
    components beats a string that covers one.
    """
    candidates = []

    expr = moments.get(f"{kind}_expression")
    if isinstance(expr, str):
        candidates.append((1, 1, [(0, expr)]))
    elif isinstance(expr, list) and expr:
        candidates.append((len(expr), 1, list(enumerate(expr))))

    per_component = [moments.get(f"{kind}_{c}") or moments.get(f"{kind}_{c}_expression")
                     for c in ("X", "Y", "Z")]
    found = [(i, e) for i, e in enumerate(per_component)
             if isinstance(e, (str, int, float))]
    if found:
        candidates.append((len(found), 1, found))

    literal = _value_at_T(moments, kind)
    if literal is not None:
        candidates.append((len(literal), 0, list(enumerate(literal))))

    if not candidates:
        return None
    # Widest coverage first, then expression over literal. `max` is stable, so the
    # declaration order above breaks a remaining tie.
    return max(candidates, key=lambda c: (c[0], c[1]))[2]


def _claimed(moments, kind):
    """The claimed moment as a plain **list**, one entry per *declared* component.

    A thin reader over :func:`_claimed_pairs` that drops the component indices.
    It is kept because the four-shapes contract is worth asserting on its own, but
    anything that *pairs* a reference against an empirical moment wants the pairs:
    this list cannot say whether a one-entry variance describes component 0 or
    component 1, and assuming the former is the bug ``_claimed_pairs`` records.
    """
    pairs = _claimed_pairs(moments, kind)
    return None if pairs is None else [e for _, e in pairs]


def _value_at_T(moments, kind):
    """``[literal, ...]`` from ``{kind}_value_at_T``, or ``None``.

    Declared and never read until now -- Finding 6, and the sixth instance of
    plan §4b's declared-and-never-read pattern. ``sde_quintic_random_ic`` carries
    ``variance_value_at_T: 0.09248275891171216`` beside a variance *expression*
    that is a ``scipy.integrate.quad(...)`` call, which ``operator.evaluate``
    refuses by design: the quadrature is the only way to state that variance in
    closed form, so the literal is the reference and the expression is its
    derivation.
    """
    value = moments.get(f"{kind}_value_at_T")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [value]
    if isinstance(value, list) and value:
        return list(value)
    return None


def _slotted(moments, kind):
    """Does any spelling for ``kind`` say *which* component it describes?

    True for the ``{kind}_X`` / ``{kind}_Y`` / ``{kind}_Z`` spelling and for a
    list-valued ``{kind}_expression`` or ``{kind}_value_at_T``, all of which are
    positional. False for a bare string or a scalar literal, which on a
    one-component spec is unambiguous and on a multi-component spec is a reference
    with no stated owner. :func:`_reference` abstains on the latter rather than
    assuming component 0.
    """
    if any(isinstance(moments.get(f"{kind}_{c}")
                      or moments.get(f"{kind}_{c}_expression"), (str, int, float))
           for c in ("X", "Y", "Z")):
        return True
    return any(isinstance(moments.get(f"{kind}_{suffix}"), list)
               for suffix in ("expression", "value_at_T"))


def _reference(spec, path, var_tol):
    """``(values, detail, surrogate_ok)``. Path A takes the exact moments; Path B
    exhausts §15-17 before anything falls back to self-convergence.

    ``values`` is ``{"mean": [...], "variance": [...]}`` -- lists, one entry per
    *graded* component, on both paths. Which component each entry describes is
    ``detail["components"]``, a ``{kind: [index, ...]}`` mapping parallel to those
    lists: it stays out of ``values`` because ``values`` is a moment-name-to-numbers
    mapping that callers iterate and float. It is keyed **by kind** because the two
    kinds need not cover the same components -- a spec with an exact variance for
    one component and no closed form for the other is the common case, not an edge
    one. A Path-B surrogate produces one marginal for one component and the spec
    says which. **Either moment key may be absent**: the two moments are
    evaluated independently, so one non-evaluable expression no longer discards the
    other. It used to return ``None`` for both, which made every downstream check
    ``"unavailable"`` and landed the plan at tier ``A_unavailable`` with the reason
    "the variance check fails, though the code ran cleanly" -- on a spec where no
    variance check had run.
    """
    if path == "A":
        moments = spec.get("analytic_moments") or {}
        params = dict(spec.get("parameters") or {})
        T = float((spec.get("time_interval") or {}).get("T", 1.0))
        dim = int(spec.get("state_dimension", 1) or 1)
        out, comps, reasons, fallbacks = {}, {}, {}, {}
        for kind in ("mean", "variance"):
            claimed = _claimed_pairs(moments, kind)
            if claimed is None:
                reasons[kind] = f"analytic_moments declares no {kind}"
                continue
            if dim > 1 and len(claimed) == 1 and not _slotted(moments, kind):
                # One reference value, several state components, and no spelling
                # that says which component it describes. The identity is a *guess*,
                # and a wrong guess here does not read as a missing check -- it reads
                # as a confident four-figure relative error, which is what capped
                # every plan on `sde_heston_call_feller`. Abstaining on this kind
                # leaves the other kind, and every structural check, standing.
                reasons[kind] = (
                    f"analytic_moments states one {kind} for a {dim}-component state "
                    f"without saying which component it describes; declare "
                    f"{kind}_X / {kind}_Y or a {kind}_expression list, one entry per "
                    f"component, using null for a component with no closed form")
                continue
            try:
                out[kind] = [float(evaluate(e, {**params, "t": T}))
                             if isinstance(e, str) else float(e) for _, e in claimed]
                comps[kind] = [c for c, _ in claimed]
                continue
            except Exception as exc:  # noqa: BLE001
                reasons[kind] = f"the claimed {kind} is not evaluable: {exc}"
            # An expression that will not evaluate is not the end of the inquiry
            # either: the same spec often states the number outright. The literal is
            # tried *after* the expression, so a spec with both is still graded
            # against the checkable one.
            literal = _value_at_T(moments, kind)
            if literal is None:
                continue
            try:
                out[kind] = [float(v) for v in literal]
                comps[kind] = list(range(len(out[kind])))
                fallbacks[kind] = f"{kind}_value_at_T"
            except Exception as exc:  # noqa: BLE001
                reasons[kind] = f"{reasons[kind]}; nor is {kind}_value_at_T: {exc}"
        if not out:
            # One moment missing is weaker evidence; both missing is *no* reference,
            # and the two must not share a message. "the variance check fails" on a
            # spec where no variance was ever evaluated is the reason, not the score,
            # that was wrong.
            return None, {"reason": "no reference was evaluable: " + "; ".join(
                reasons.get(k, "") for k in ("mean", "variance") if reasons.get(k)),
                "per_moment": reasons}, "unavailable"
        # Which component each reference value describes, **per moment kind**. It
        # used to be one list shared by both, computed as `range(max(len(v)))`, so a
        # one-entry variance inherited a two-entry mean's pairing and V's variance
        # was read against S. The kinds are evaluated independently and they are
        # paired independently.
        detail = {"route": "analytic_moments", "moments_evaluated": sorted(out),
                  "components": comps}
        if reasons:
            # A reference with one usable moment is weaker evidence than one with two
            # and much stronger than none, so the *reason* the other is missing is
            # carried rather than dropped.
            detail["per_moment"] = reasons
        if fallbacks:
            detail["read_from"] = fallbacks
        return out, detail, "unavailable"

    got, detail = surrogates.best(spec, trust_tol=var_tol)
    if got is None:
        return None, detail, "unavailable"
    # One marginal reference, for **one** state component -- which one is the
    # spec's to say, and `surrogates.applies_to` reads it.
    return ({k: [v] for k, v in got.items()},
            {**detail, "components": {k: [detail["component"]] for k in got}}, True)


def _paired(stats, reference, name, components=None):
    """``[(component, stats[component], value)]`` for one moment kind.

    The single place the kernel decides which empirical moment answers which
    reference value. ``components`` is parallel to ``reference[name]`` and comes
    from ``_reference``'s detail; ``None`` means the identity, which is what a
    caller with no pairing information should assume. A component the solver did
    not return is dropped rather than mispaired, which is the whole point -- the
    predecessor was ``zip(stats, reference[name], strict=False)``, and positional
    pairing on a spec whose reference covers component 1 reads component 0's
    moments against it.
    """
    values = reference.get(name) or []
    if isinstance(components, dict):
        # `_reference` hands over one list per moment kind; a caller that passes a
        # bare list for a single kind still works, and that is what the Path-B
        # tests exercise directly.
        components = components.get(name)
    if components is None:
        components = list(range(len(values)))
    out = []
    for value, component in zip(values, components, strict=False):
        if 0 <= int(component) < len(stats):
            out.append((int(component), stats[int(component)], value))
    return out


def _compare(reference, stats, mean_tol, var_tol, near_zero, ci_mult, cross=None,
             shape=None, components=None, extra_tests=0):
    """Every declared moment of every component, against its own confidence
    interval. The worst outcome wins -- ``required_components`` narrows the set the
    spec cares about, but a moment that is declared is a moment that is checked.

    ``cross`` and ``shape`` are :func:`_cross_moments`' and :func:`_distribution`'s
    results and fold into the same verdict. That is the whole of 3a and 3b, and both
    are deliberately **not** routed through ``constraints_ok``: a moment outside
    tolerance is an accuracy miss, not a structural violation, and the gate
    vocabulary is reserved for negative paths and support breaches. Through
    ``moments_ok`` a miss lands on ``rubric_sde_analytic``'s ``variance_ok`` row at
    **8** and the honest plan keeps its 10, which is acceptance criterion 4 exactly.
    Through ``gate_failed`` it would cap at 4 by rubric and 3 by ceiling, and
    double-count a check already graded.

    The shape check folds in only where a ``terminal_law`` is declared, which is
    plan §11 D11's rule: tier 1 reports until a reference exists and grades once it
    does. Measured before enabling it, correct Euler-Maruyama on GBM across five
    ``(dt, sigma)`` configurations and three seeds each: the standardized statistic
    lands at **0.47-0.57x** the critical value, never above 0.6x, while Rademacher
    increments on the same problem land at **2.9x** it. A ~5x separation, which is
    what makes gating safe where [REV 23] measured the *un*-standardized test
    rejecting correct solvers outright.
    """
    if not reference:
        # A spec can declare a cross moment or a terminal law and no evaluable
        # marginal reference; those checks still ran, so their verdicts are not
        # discarded. Worst wins, as everywhere else here.
        standalone = [f for f in (cross, shape) if f is not None and f[0] is not True]
        if standalone:
            worst = min(standalone, key=lambda f: 0 if f[0] is False else 1)
            return worst[0], {"reason": "no marginal reference to compare against",
                              **({"cross_moment": cross[1]} if cross else {}),
                              **({"terminal_law": shape[1]} if shape else {})}
        return "unavailable", {"reason": "no reference to compare against"}
    detail, outcomes, worst = {}, [], None
    # The family the absolute-mode test belongs to: every moment comparison this plan
    # is graded on, since all of them have to pass. See `compare_moment`.
    # `extra_tests` is the declared martingale invariants, which are the same kind of
    # pure significance test on a mean and are judged in the same family.
    n_tests = sum(len(list(_paired(stats, reference, name, components)))
                  for name in ("mean", "variance") if reference.get(name))
    abs_ci = dynkin.family_wise_multiplier(ci_mult, max(n_tests + int(extra_tests), 1))
    detail["family_wise"] = {"tests": int(n_tests + int(extra_tests)),
                             "ci_mult": float(ci_mult), "multiplier": float(abs_ci)}
    for name, tol in (("mean", mean_tol), ("variance", var_tol)):
        values = reference.get(name)
        if not values:
            continue
        per, kind_outcomes = [], []
        for i, st, ref in _paired(stats, reference, name, components):
            outcome, sub = C.compare_moment(
                st[name], st[f"se_{name}"], ref, tol,
                near_zero=near_zero if name == "mean" else None, ci_mult=ci_mult,
                abs_ci_mult=abs_ci)
            per.append({"component": i, "outcome": outcome, **sub})
            kind_outcomes.append(outcome)
            if isinstance(sub.get("rel_error"), float):
                worst = sub["rel_error"] if worst is None else max(worst, sub["rel_error"])
        if not kind_outcomes:
            continue
        detail[name] = per
        detail[f"{name}_ok"] = ("unavailable" if any(o == "unresolved" for o in kind_outcomes)
                                else all(o is True for o in kind_outcomes))
        outcomes.extend(kind_outcomes)
    detail["worst_rel_error"] = worst
    # Per kind, worst over components. `worst_rel_error` is the max over *both*
    # kinds and is what the score reads, but it does not say which kind it came
    # from -- so a reader of the <metrics> block cannot tell a 9.6e-03 mean error
    # from a 9.6e-03 variance error, and an evaluator that correctly reports both
    # numbers writes one that the block cannot corroborate (`review.py` then flags
    # it as untraceable: measured on all three sde_double_well_langevin reviews).
    # Reporting only; the score still reads `worst_rel_error`.
    for name in ("mean", "variance"):
        per_kind = [e.get("rel_error") for e in detail.get(name, [])
                    if isinstance(e.get("rel_error"), float)]
        if per_kind:
            detail[f"{name}_rel_err"] = max(per_kind)
    for name, folded in (("cross_moment", cross), ("terminal_law", shape)):
        if folded is None:
            continue
        detail[name] = folded[1]
        outcomes.append(True if folded[0] is True
                        else (False if folded[0] is False else "unresolved"))
    if not outcomes:
        return "unavailable", detail
    if any(o == "unresolved" for o in outcomes):
        return "unavailable", detail
    return all(o is True for o in outcomes), detail


#: What a declared ``cross_moment`` can be compared against, and how each target is
#: spelled. ``expression`` is the raw ``E[XY]`` while ``cross_from`` in the moment
#: ODE is the *covariance* -- pairing those two by name reports a 1.0 mismatch on a
#: perfectly consistent spec, which is why each quantity names its own fields.
_CROSS_TARGETS = (("cross_moment", "expression", "value_at_T"),
                  ("covariance", None, "covariance_value_at_T"),
                  ("correlation", "correlation_of_terminal", "correlation_value_at_T"))


def _cross_moments(spec, X, T, ci_mult):
    """``(outcome, detail)`` for ``verification.cross_moment``, or ``None``.

    Finding 3. The spec surface already exists, already carries a ``tol``, and was
    read by no code path at all -- the second instance of plan §4b's
    declared-and-never-read pattern. ``sde_gbm_2d_high_corr``'s note states the
    consequence: a solver using one increment for both components passes both
    per-component moment checks, and ``corr(X_T, Y_T)`` is the only terminal
    statistic ``rho`` appears in.

    ``gate`` stays whatever the spec says and is not read here ([REV 22]): the
    three-way moment outcome carries the verdict.
    """
    entry = (spec.get("verification") or {}).get("cross_moment")
    if not isinstance(entry, dict):
        return None
    columns = np.asarray(X, dtype=float).reshape(len(X), -1)
    if columns.shape[1] < 2:
        return "unavailable", {"reason": "a cross moment needs two state components"}
    params = {**dict(spec.get("parameters") or {}), "t": T, "T": T}
    tol = float(entry.get("tol") or 0.05)
    measured = C.cross_moment_stats(columns[:, 0], columns[:, 1])
    detail, outcomes = {"measured": measured, "tol": tol, "pair": [0, 1]}, []
    for name, expr_key, literal_key in _CROSS_TARGETS:
        if measured.get(name) is None:
            continue
        reference, source = None, None
        expr = entry.get(expr_key) if expr_key else None
        if isinstance(expr, str):
            try:
                reference, source = float(evaluate(expr, params)), expr_key
            except Exception as exc:  # noqa: BLE001
                detail[f"{name}_reason"] = f"{expr_key} is not evaluable: {exc}"
        if reference is None and isinstance(entry.get(literal_key), (int, float)):
            reference, source = float(entry[literal_key]), literal_key
        if reference is None:
            continue
        outcome, sub = C.compare_moment(measured[name], measured[f"se_{name}"],
                                        reference, tol, ci_mult=ci_mult)
        detail[name] = {"outcome": outcome, "source": source, **sub}
        outcomes.append(outcome)
    if not outcomes:
        return "unavailable", {**detail,
                               "reason": "cross_moment declares no evaluable target"}
    if any(o == "unresolved" for o in outcomes):
        return "unavailable", detail
    return all(o is True for o in outcomes), detail


def _stability(declared, X):
    """``(outcome, detail)`` for a declared ``stability_check``, or ``None``.

    Two types, matching ``project_manual.md`` and the oracle exactly:
    ``{"type": "finite"}`` is every terminal state finite, and
    ``{"type": "domain", "abs_bound": b}`` additionally requires ``max|X| < b``.
    """
    if declared is None:
        return None
    if not isinstance(declared, dict):
        # D5: a non-dict value is a *schema* error, caught at
        # `schema.check_stability_check`. Reaching here means the spec bypassed the
        # gate, so it is reported rather than silently ignored -- the prose form
        # failing open is exactly Finding 9.
        return "not_reported", {"reason": f"stability_check is "
                                          f"{type(declared).__name__}, not an object "
                                          f"with a 'type'"}
    kind = declared.get("type", "finite")
    values = np.asarray(X, dtype=float)
    finite = np.isfinite(values)
    detail = {"type": kind, "finite_fraction": float(finite.mean()),
              "all_finite": bool(finite.all())}
    if finite.any():
        detail["max_abs"] = float(np.max(np.abs(values[finite])))
    if not detail["all_finite"]:
        return False, {**detail, "reason": "a terminal state is not finite"}
    if kind == "domain":
        bound = float(declared.get("abs_bound", 1.0))
        detail["abs_bound"] = bound
        if detail.get("max_abs", float("inf")) >= bound:
            return False, {**detail, "reason": f"max|X| = {detail['max_abs']:.6g} is "
                                               f"not below the declared {bound:g}"}
    elif kind != "finite":
        return "not_reported", {**detail,
                                "reason": f"stability_check.type {kind!r} is not one "
                                          f"the kernel implements "
                                          f"(known: 'finite', 'domain')"}
    return True, detail


def _distribution(verification, X, stats, T, parameters, ci_mult):
    """``(outcome, detail)`` for a declared ``terminal_law``, or ``None``.

    Finding 4: there was no distributional evidence of any kind, so three defect
    classes passed everything -- a wrong increment law, a dropped correction whose
    first two moments happen to land, and a clipped state that moves mass to a point.
    Two statistics, both in **shape** only, because the mean and the variance keep
    their own checks in :func:`_compare` and grading them twice would demote one
    shortfall twice:

    * the standardized one-sample KS statistic, which **grades** (3b tier 2, per D4);
    * the third and fourth standardized central moments against the law's exact
      ones with their own standard errors, **reported and not graded** -- see the
      comment at the loop for the measurement that decided it.

    Returns ``None`` where no law is declared, which is every live spec that does not
    state one -- the statistics are still *reported* from
    :func:`..constraints.moment_stats` either way.
    """
    declared = (verification or {}).get("terminal_law")
    if not declared:
        return None
    entries = declared if isinstance(declared, list) else [declared]
    columns = np.asarray(X, dtype=float).reshape(len(X), -1)
    params = {**dict(parameters or {}), "t": float(T), "T": float(T)}
    per, outcomes, worst_d, crit = [], [], None, None
    for i, entry in enumerate(entries):
        if i >= columns.shape[1]:
            break
        law, why = laws.build(entry, params)
        if law is None:
            per.append({"component": i, "outcome": "unavailable", "reason": why})
            outcomes.append("unresolved")
            continue
        sub = {"component": i, "law": law.name}
        d, bar, detail = laws.ks_standardized(columns[:, i], law)
        sub.update(detail)
        if d is None:
            outcomes.append("unresolved")
        else:
            sub.update(ks_statistic=d, ks_critical=bar, ks_ok=bool(d < bar))
            outcomes.append(bool(d < bar))
            worst_d = d if worst_d is None else max(worst_d, d)
            crit = bar
        # Moments 3 and 4 against the law's exact standardized values -- **reported,
        # never graded**, which is D11's default and the half of D11 a measurement
        # contradicts. D11 expected tier 1 to gate "once the law exists, at which
        # point it is the same three-way outcome as every other moment comparison";
        # it is not, because every other moment comparison carries a *tolerance* and
        # these two have no bar that works.
        #
        # Measured on the honest 2-D GBM control, 20 000 paths, dt = 0.004, where the
        # KS statistic passes both components at 0.0050 and 0.0057 against 0.0096:
        #
        #   component 0:  skewness 0.892 vs 0.950 exact, se 0.026  -> 2.2 se
        #   component 1:  skewness 0.905 vs 0.950 exact, se 0.027  -> 1.6 se
        #   component 0:  kurtosis 1.319 vs 1.645 exact, se 0.120  -> 2.7 se
        #   component 1:  kurtosis 1.377 vs 1.645 exact, se 0.128  -> 2.1 se
        #
        # Both components' kurtosis is low by ~20% *consistently*, which is the
        # scheme's own O(dt) shape error rather than noise -- so a `ci_mult * se` bar
        # resolves the discretization it is not supposed to be judging, which is
        # [REV 23]'s finding one moment up. A relative tolerance does not rescue it
        # either: on a correct solver the excess kurtosis runs to **27%** off at
        # these path counts, so any tolerance loose enough to pass it is too loose to
        # catch anything. And unlike the KS test there is no standardization left to
        # apply -- the statistic already is the standardized moment.
        #
        # So the KS statistic is the gate and these are the diagnostics beside it.
        # That is what they are worth: they are what a reviewer reads, and they are
        # the data that would calibrate a bar later.
        for key, target in (("skewness", law.skewness),
                            ("excess_kurtosis", law.excess_kurtosis)):
            value, se = stats[i].get(key), stats[i].get(f"se_{key}")
            if value is None or se is None:
                continue
            sub[key] = {"empirical": float(value), "reference": float(target),
                        "se": float(se), "ci_mult_sigma": (
                            abs(float(value) - float(target)) / float(se)
                            if se else None),
                        "outcome": None, "graded": False}
        per.append(sub)
    detail = {"per_component": per, "ks_statistic": worst_d, "ks_critical": crit,
              "standardized": True, "ci_mult": float(ci_mult)}
    if not outcomes:
        return "unavailable", {**detail, "reason": "no component had an evaluable law"}
    if any(o == "unresolved" for o in outcomes):
        return "unavailable", detail
    return all(o is True for o in outcomes), detail


def _orders(plan_dir, solve, num_paths, dt0, T, levels, seed, expected_strong,
            expected_weak, *, declared=True, candidates=(), m=None, components=1,
            exact_sampling=(), sub_dt=None):
    """The CRN ladder. Every level is a coarsening of one Brownian path.

    ``m`` is the declared noise dimension and decides the *shape* of the increments
    the sandbox child rebuilds. ``components`` is the state dimension and decides
    how many of them the order study reads: worst component wins, as ``_compare``
    already does for the moments. Reducing to component 0 left component 1 of every
    two-component system out of every order estimate and out of every Richardson
    error estimate (Finding 11).

    Returns ``(orders_ok, detail, ladder)``. The third value is each level's full
    solver result, coarse to fine, which is the dt ladder ``functionals.run_declared``
    reads (F2). It is returned even on a crashed level, so a partial ladder reports
    ``unavailable`` rather than losing the levels that did run.
    """
    payloads = crn.ladder_spec(num_paths, dt0, T, levels=levels, seed=seed, m=m)
    payloads, sub_detail = crn.with_sub_increments(payloads, sub_dt)
    runs, ladder = [], []
    for payload in payloads:
        got = solve({"num_paths": num_paths, "dt": payload["dt"], "T": T, "seed": seed},
                    crn=payload)
        if got["status"] != "ok":
            return "unavailable", {"reason": f"the CRN level at dt={payload['dt']:.3g} "
                                             f"crashed: {got.get('reason')}: "
                                             f"{got.get('error')}"}, ladder
        ladder.append(got["result"])
        runs.append(got["result"]["terminal_paths"])
    if len(runs) < 3:
        return "unavailable", {"reason": "the CRN ladder needs three levels"}, ladder
    per = []
    for component in range(max(int(components), 1)):
        strong, strong_detail = crn.strong_order(runs, component)
        weak, weak_detail = crn.weak_order(runs, component=component)
        checks = crn.guards(strong, weak, expected_strong, expected_weak, strong_detail,
                            declared=declared, candidates=candidates,
                            exact_sampling=component in exact_sampling)
        per.append({**checks, "component": component, "strong_detail": strong_detail,
                    "weak_detail": weak_detail,
                    # The pathwise error this component's ladder implies, which on a
                    # pathwise-graded problem is the quantity the problem is scored
                    # on and the moment error is only a proxy for. Ranking reads it;
                    # certification still does not. See `crn.strong_error`.
                    "strong_error": crn.strong_error(strong_detail, strong),
                    "richardson": crn.richardson_moment(runs, weak, component),
                    # The variance's own extrapolation, which is new (2026-11-18) and
                    # is the one the graded moment usually needs: `richardson_moment`
                    # defaulted to the mean, and on the two plans the harness faults
                    # worst for accuracy the mean is the moment with no bias in it.
                    "richardson_variance": crn.richardson_moment(
                        runs, weak, component, statistic="variance")})
    # **A component integrated exactly does not veto the ones that were measured.**
    # Its ladder differences sit at roundoff, so `crn.abstention` abstains on it --
    # correctly, there is no rate to read -- and `_worst_component` ranks an
    # abstention above any measured verdict, so the whole plan's `orders_ok` became
    # "unresolved" and the ranker dropped the order (`ranking.order` skips any
    # abstained check). Measured on N01 (2026-11-16): S = 1 + mu t + W2 is exact under
    # every scheme, U carried the whole question, and its 0.49 against 1.01 never
    # reached the ranker, which tied the pool and crowned the Euler control.
    #
    # Only the roundoff abstention is excused, and only when another component was
    # measured. An abstention for noise or a wide interval still binds -- that
    # component's order is unknown, not known to be fine -- and a plan whose every
    # component sits at roundoff still abstains as a whole, which is the degenerate
    # case the harness's ladder flags.
    # A component *declared* exactly sampled is not excused: it draws its own
    # randomness, so its abstention means the study has no evidence about it -- the
    # case `test_an_abstaining_component_does_not_publish_its_noise_as_the_order`
    # pins -- not that it consumed `dW` and came out exact.
    exact = [e for e in per if e.get("abstained") and e["component"] not in exact_sampling
             and crn.at_roundoff(e["strong_detail"])]
    others = [e for e in per if e not in exact]
    if exact and others and not any(e.get("abstained") for e in others):
        binding = _worst_component(others, expected_strong)
    else:
        binding = _worst_component(per, expected_strong)
    detail = {**binding, "dts": [p["dt"] for p in payloads]}
    # **Worst component, not the binding one.** `binding` is chosen by how far the
    # measured order sits from the expected one, which is a different question from
    # which component carries the most error -- and the component that abstains at
    # roundoff carries none at all. Taking the max over the components that produced
    # an estimate is `_compare`'s rule for the moments, applied to the pathwise axis.
    # Measured on N01: S is exact under every scheme and abstains, U carries the whole
    # question, and the max is U's.
    estimates = [(e["strong_error"]["rel_err"], e) for e in per
                 if (e.get("strong_error") or {}).get("rel_err") is not None]
    if estimates:
        worst_rel, worst = max(estimates, key=lambda pair: pair[0])
        detail["strong_rel_err"] = worst_rel
        detail["strong_rel_err_se"] = worst["strong_error"].get("se_rel")
        detail["strong_rel_err_component"] = worst["component"]
        detail["strong_rel_err_detail"] = worst["strong_error"]
    else:
        detail["strong_rel_err"] = None
        detail["strong_rel_err_reason"] = (
            (per[0].get("strong_error") or {}).get("reason") if per else
            "the ladder produced no components")
    # And the **bound**, which is a different statistic from the worst component's
    # point estimate above and is the only one of the two that may certify. It is
    # computed from the whole ladder at once rather than per component, because the
    # quantity the harness grades is pooled over paths and components together
    # (`verify._rel_l2_over_paths` takes `np.mean` over the whole array) -- so a
    # worst-of-components reduction is not a conservative version of it, it is a
    # different number. Measured on N01, the two differ by 1.8x in the direction that
    # matters: the per-component estimate on U alone reads 0.0593 where the pooled
    # error is 0.0360, because S is integrated exactly and dilutes the pool.
    detail["graded_error_bound"] = crn.graded_error_bound(runs)
    if exact and binding not in exact:
        detail["exact_components"] = [e["component"] for e in exact]
        detail["exact_components_note"] = (
            "integrated exactly (ladder differences at roundoff); the order verdict "
            "binds to the measured components")
    if sub_detail is not None:
        detail["sub_increments"] = sub_detail
    if binding.get("abstained"):
        # The verdict binds to the abstaining component, which is right -- a
        # component the estimator could not read is not evidence that the others are
        # fine. The *scalar* must not. Measured on `sde_heston_call_feller`: the
        # exact lognormal volatility leg abstains at the roundoff floor and the
        # number carried into the metrics block was its `-1.0772`, which is roundoff
        # noise, not an order -- published as if it were a measurement, and
        # identical to four decimals on a second plan with a different scheme, which
        # is what gives it away. The S component's real 0.235 +/- 0.1305 was in the
        # review prose and nowhere a machine could read it.
        measured = [e for e in per if not e.get("abstained")
                    and _num_or_none(e.get("strong_order")) is not None]
        detail["strong_order"] = (
            _worst_component(measured, expected_strong)["strong_order"]
            if measured else None)
        detail["strong_order_source"] = (
            f"component {_worst_component(measured, expected_strong)['component']}"
            if measured else "none: every component abstained")
        detail["abstaining_component_order"] = binding.get("strong_order")
    if len(per) > 1:
        detail["per_component"] = per
        detail["components"] = len(per)
    return binding["orders_ok"], detail, ladder


def _num_or_none(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and abs(value) != float("inf") else None


#: Worst first. A verdict of failure beats an abstention beats a pass, which is
#: ``_compare``'s rule for the moments stated for a three-valued check: a component
#: that failed is the measurement, and one the estimator could not read is not
#: evidence that the others are fine.
#:
#: [REV 59]: both skip tokens are listed explicitly rather than left to the
#: ``.get`` default, so adding a third never silently ranks as a failure.
_VERDICT_RANK = {False: 0, "unavailable": 1, "unresolved": 1, True: 2}


def _worst_component(per, expected_strong):
    """The component whose verdict decides, and whose numbers are reported.

    Finding 11: ``strong_order``, ``weak_order`` and ``richardson_moment`` each
    opened with ``reshape(len(x), -1)[:, 0]``, so component 1 of a two-component
    system appeared in no order estimate and in no Richardson error estimate. The
    pattern to follow was in the same file -- ``_compare`` grades every declared
    moment of every component and the worst outcome wins.
    """
    def rank(entry):
        verdict = _VERDICT_RANK.get(entry["orders_ok"], 1)
        strong = entry.get("strong_order")
        # §10k: signed, not `-abs(...)`. `min` picks the smallest, so the old form
        # picked the component furthest from the floor *on either side* and reported
        # an overshooting component as the worst one -- the same two-sided reading
        # `guards` has now dropped. Ranking by `strong - expected` ascending puts the
        # lowest order first, which is what "worst" means for a convergence rate, and
        # still reports the most marginal component among a set that all passed.
        shortfall = (float(strong) - float(expected_strong)
                     if isinstance(strong, (int, float)) else 0.0)
        return (verdict, shortfall)

    return min(per, key=rank)


#: Seeds the Dynkin check is replicated over **when it is replicated at all**.
#: Three, which is the smallest count a median is a median of.
DYNKIN_REPLICATES = 3

#: How close to the bar a single seed has to land before replication is worth its
#: cost, in units of ``z``. ~2 standard deviations at the sd = 0.33-0.37 measured
#: across 11 runs at full path count, so ~0.7.
#:
#: The trigger is what makes 4a affordable. [REV 30] prices the Dynkin ladder at ~7x
#: a graded solve and [REV 42] multiplies that by the replicate count: replicating
#: unconditionally is ~21x per certifying Path-A plan, against measured
#: ``ginzburg_landau`` solves of ~10 minutes each. Replicating only inside the margin
#: returns the cost to ~1x on the current pool -- the two failing plans sit at
#: z ~ 3.2 and the passing one at z ~ 1.3 against a bar of 2.43, so no group is near
#: it -- and rises to 3x only on genuinely undecided plans, which is where the
#: compute belongs. The plans 4a exists to protect are the marginal ones by
#: definition, and those are exactly the ones inside the margin.
DYNKIN_MARGIN = 0.7


def _dynkin_replicated(spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult, *,
                       levels=3, m=None, replicates=DYNKIN_REPLICATES,
                       margin=DYNKIN_MARGIN, sub_dt=None):
    """Dynkin once, and again on more seeds only if the first one landed near the bar.

    **The median z decides** (plan §11 D9). ``dynkin.py``'s own docstring records a
    surviving false-failure rate -- "between 0.2 and 3.2 standard errors of zero...
    a property of the seed rather than of the scheme" -- and 1b routes this check
    into ``gates_clean``, i.e. a hard 3. Replication is what tells a failure from a
    seed.

    Why the median and not the alternatives:

    * **Not all-must-pass.** It is *stricter* than one seed -- any seed can fail the
      plan -- which inverts the purpose. The replication exists to stop a
      seed-driven z from capping a correct solver, not to hand it ``k`` chances.
    * **Not pooling.** Averaging across independent seeds genuinely reduces the
      martingale-mean term and is the better *estimator*, which is both the argument
      for it and, here, against it: it makes the test ~``sqrt(k)`` more powerful and
      would fail plans that pass today, with no measurement of what it fails. The
      pooled z is **recorded alongside** as a diagnostic, and if the two ever
      disagree on a live plan that is the signal to revisit.

    The margin decision is recorded either way, because "this plan was not marginal"
    is evidence and silence is not.
    """
    outcome, detail = _dynkin(spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult,
                              levels=levels, m=m, sub_dt=sub_dt)
    worst, bar = _worst_z(detail), detail.get("family_wise_multiplier")
    record = {"seeds": [int(seed)], "worst_z": [worst], "replicated": False,
              "margin": float(margin), "rule": "median z over seeds (D9)"}
    if (not isinstance(outcome, bool) or worst is None or bar is None or replicates < 2
            or abs(worst - float(bar)) > float(margin)):
        # A skip is not a verdict, so there is nothing for more seeds to stabilize:
        # `dynkin.check`'s `"unresolved"` says the extrapolation cannot reach the
        # limit at *any* seed, and the median rule would silently cast it to a bool.
        record["decision"] = (
            "not replicated: " + ("the outcome is not a verdict but "
                                  f"{outcome!r}, which more seeds cannot change"
                                  if not isinstance(outcome, bool)
                                  else "no z was measured"
                                  if worst is None or bar is None
                                  else f"|z - bar| = {abs(worst - float(bar)):.3f} is "
                                       f"outside the {float(margin):g} margin, so the "
                                       f"verdict is not seed-sensitive"))
        return outcome, {**detail, "replication": record}

    extra = [int(s) for s in np.random.SeedSequence(int(seed)).generate_state(
        replicates - 1, dtype=np.uint32)]
    outcomes, details = [outcome], [detail]
    for other in extra:
        got, sub = _dynkin(spec, plan_dir, solve, num_paths, dt, T, other, ci_mult,
                           levels=levels, m=m, sub_dt=sub_dt)
        outcomes.append(got)
        details.append(sub)
        record["seeds"].append(other)
        record["worst_z"].append(_worst_z(sub))
    measured = [z for z in record["worst_z"] if isinstance(z, float)]
    record.update(replicated=True,
                  median_z=float(np.median(measured)) if measured else None,
                  decision=f"replicated to {len(record['seeds'])} seeds: the first "
                           f"landed {abs(worst - float(bar)):.3f} from the bar")
    if measured:
        # The pooled z, recorded and not acted on: k independent estimates of the
        # same residual shrink its standard error by sqrt(k).
        record["pooled_z"] = float(np.mean(measured) * np.sqrt(len(measured)))
        record["pooled_agrees"] = bool((record["pooled_z"] <= float(bar))
                                       == (record["median_z"] <= float(bar)))
    if record.get("median_z") is None:
        return outcome, {**detail, "replication": record}
    verdict = bool(record["median_z"] <= float(bar))
    # Keep the graded seed's detail -- it is the run the moments were graded on --
    # and let the median decide the verdict.
    return verdict, {**detail, "replication": record}


def _worst_z(detail):
    """The largest ``|z|`` over the test functions, which is what the verdict reads."""
    zs = [abs(float(z)) for z in (detail.get("z") or [])
          if isinstance(z, (int, float)) and z == z]
    return max(zs) if zs else None


#: How large the Dynkin ladder's finest increment array may be, in bytes.
#:
#: Measured across the seven live specs, ``num_paths * Nt_fine * m * 8``:
#:
#: ========================  =========  ==========  ====  ==========
#: spec                      num_paths  ``Nt_fine``  m     per level
#: ========================  =========  ==========  ====  ==========
#: ``bm_with_drift``             50 000         400     1     0.16 GB
#: ``cir_feller_violated``       50 000         800     1     0.32 GB
#: ``double_well_langevin``     200 000         400     1     0.64 GB
#: ``gbm_2d_high_corr``          50 000         800     2     0.64 GB
#: ``ornstein_uhlenbeck``        50 000       4 000     1     1.60 GB
#: ``ginzburg_landau_s6``        50 000      20 000     1     8.00 GB
#: ``multichannel_stiff_m13``    50 000       8 000    13  **41.60 GB**
#: ========================  =========  ==========  ====  ==========
#:
#: The ladder refines **downward** from the graded ``dt`` and ``Nt_fine`` is
#: ``2**(levels-1)`` times the graded step count, so the footprint is set by the
#: spec's own ``dt`` and path count rather than by anything the kernel chooses.
#: ``sde_ginzburg_landau_s6`` has been allocating 8 GB per level since Dynkin was
#: written -- it is why those three plans take ~10 minutes each -- and it works, so
#: the budget is set above it rather than below.
#:
#: m13 is the case this exists for, and it only became reachable when the noise
#: dimension started being threaded (step 2) and Dynkin started running on Path A
#: (step 8). It does not certify today, so the ladder is not run there; the guard
#: is here because "it does not certify" is luck rather than design.
#:
#: Refused rather than silently reduced. Cutting ``num_paths`` to fit would widen
#: the residual's confidence interval, which is strictly *more* permissive and so
#: cannot cause a false failure -- but it would also have dropped
#: ``ginzburg_landau_s6``'s measured z from ~3.2 to below the bar and turned a real,
#: seed-independent generator inconsistency into a pass. A check that cannot be run
#: at the resolution the spec asks for reports ``"unavailable"``; it does not quietly
#: run a weaker one.
DYNKIN_MAX_BYTES = 12 * 1000 ** 3


def _dynkin_footprint(num_paths, dt, T, levels, m):
    """``(bytes, {detail})`` for the ladder's finest increment array."""
    steps = max(1, round(float(T) / float(dt))) * 2 ** (max(int(levels), 1) - 1)
    size = int(num_paths) * steps * max(int(m or 1), 1) * 8
    return size, {"num_paths": int(num_paths), "steps_finest": steps,
                  "noise_dimension": max(int(m or 1), 1),
                  "increment_bytes_finest": size}


#: Levels the asymptotic self-consistency test needs: ``dynkin.check`` extrapolates
#: two overlapping three-level windows and asks whether they reach the same limit, so
#: the shortest ladder that can test its own asymptoticity has four.
DYNKIN_CONFIRM_LEVELS = 4


def _dynkin(spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult, levels=3, m=None,
            max_bytes=None, sub_dt=None):
    """:func:`_dynkin_once`, plus one escalation: a **failure** measured on a ladder
    too short to test its own asymptoticity is re-run on a longer one before it is
    believed.

    Only a ``False`` escalates, for the asymmetry :func:`dynkin.windows_agree`
    documents — and because the cost falls where the evidence is wanted. A ladder of
    ``L`` levels costs ``2^L - 1`` graded-step-units, so a passing plan keeps paying 7
    and only a failing one pays the extra 15. Measured 2026-11-18: three of the four
    Dynkin failures on the notable suite were plans the harness passes, and all three
    came from reading a limit off levels that were not yet in one asymptotic regime.

    The escalated run **replaces** the short one rather than being compared with it.
    ``crn.ladder_spec`` draws one fine path at ``Nt0 * 2^(levels-1)`` and coarsens it,
    so a four-level ladder is a different realization at every level, not the
    three-level one with a level appended; there is nothing to pool.
    """
    outcome, detail = _dynkin_once(spec, plan_dir, solve, num_paths, dt, T, seed,
                                   ci_mult, levels=levels, m=m, max_bytes=max_bytes,
                                   sub_dt=sub_dt)
    if outcome is not False or int(levels) >= DYNKIN_CONFIRM_LEVELS:
        return outcome, detail
    want = DYNKIN_CONFIRM_LEVELS
    size, _ = _dynkin_footprint(num_paths, dt, T, want, m)
    budget = DYNKIN_MAX_BYTES if max_bytes is None else max_bytes
    if size > int(budget):
        # The one case where a failure stands on an untested ladder. Recorded rather
        # than silently downgraded: "the verdict could not be confirmed" is a
        # different statement from "the verdict was confirmed", and a reader of the
        # metrics block has to be able to tell them apart.
        return outcome, {**detail, "confirmation": {
            "ran": False, "levels_attempted": want, "levels": int(levels),
            "reason": f"the failure could not be confirmed on a {want}-level ladder: "
                      f"its finest level needs {size / 1000 ** 3:.1f} GB against the "
                      f"{int(budget) / 1000 ** 3:.0f} GB budget, so this verdict rests "
                      f"on {int(levels)} levels and its asymptoticity is untested"}}
    got, sub = _dynkin_once(spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult,
                            levels=want, m=m, max_bytes=max_bytes, sub_dt=sub_dt)
    return got, {**sub, "confirmation": {
        "ran": True, "levels_attempted": want, "levels_short": int(levels),
        "verdict_on_short_ladder": outcome,
        "note": f"a failure on {int(levels)} levels was re-measured on {want}; the "
                f"four-level ladder is a different CRN realization and its verdict "
                f"is the one reported"}}


def _dynkin_once(spec, plan_dir, solve, num_paths, dt, T, seed, ci_mult, levels=3,
                 m=None, max_bytes=None, sub_dt=None):
    # [REV 60]: resolved here rather than as a default argument. A default is
    # evaluated once at import, so `DYNKIN_MAX_BYTES` was captured and the module
    # attribute could not be overridden by anything -- which is why the budget
    # refusal had no end-to-end test: there was no way to reach it without a spec
    # big enough to actually need 12 GB.
    max_bytes = DYNKIN_MAX_BYTES if max_bytes is None else max_bytes
    phis = dynkin.test_functions(spec)
    payload, why = dynkin.observables_payload(spec, phis)
    if payload is None:
        return "unavailable", {"reason": f"the generator cannot be built: {why}"}
    size, cost = _dynkin_footprint(num_paths, dt, T, levels, m)
    if size > int(max_bytes):
        return "unavailable", {
            **cost, "max_bytes": int(max_bytes),
            "reason": f"the ladder's finest level needs a "
                      f"{size / 1000 ** 3:.1f} GB increment array "
                      f"({cost['num_paths']} paths x {cost['steps_finest']} steps x "
                      f"{cost['noise_dimension']} channel(s)), above the "
                      f"{int(max_bytes) / 1000 ** 3:.0f} GB budget. Reduce the spec's "
                      f"num_paths or dynkin_levels, or raise dt: running it at fewer "
                      f"paths would widen the residual's interval and could turn a "
                      f"real generator inconsistency into a pass"}
    # Every level is a coarsening of one Brownian path: §18's rule applies to any
    # dt-refinement comparison, and a Richardson extrapolation across independent
    # draws is mostly noise.
    #
    # Three levels, not two: measuring the residual's convergence order and
    # extrapolating with it need separate information, and with two levels the two
    # steps collapse into an identity that passes everything
    # (`dynkin.residual_order`).
    #
    # The ladder refines **downward** from the graded `dt` -- dt, dt/2, dt/4 -- and
    # not upward from it. That is not a free choice. Richardson needs every level
    # inside the asymptotic range, and the coarse end is exactly where that fails:
    # with the ladder anchored at the graded dt as its *finest* level (dt*4, dt*2,
    # dt), the double-well plans' coarsest residual came back with the opposite sign
    # and 20x the magnitude, no single power law fit the three points, and the
    # measured order was junk (0.73 on one test function, sign-inconsistent
    # differences on another) -- so the fix did not fire and the correct plans stayed
    # capped. Refining downward, the same plans measure 1.9-2.3 consistently across
    # all three test functions and come out clean. The strong-order study already
    # refines below the graded dt for the same reason; the graded dt itself is where
    # the *moments* are compared, which is a separate check.
    #
    # `dynkin_levels` is the spec lever -- the ladder used to be hard-wired at
    # `2*dt`, so a scheme mis-diagnosed by the assumed order had no `dt` it could
    # choose to escape. Cost: the dt/4 level is 4x the steps, ~30 s per plan here.
    payloads = crn.ladder_spec(num_paths, dt, T, levels=levels, seed=seed, m=m)
    payloads, _ = crn.with_sub_increments(payloads, sub_dt)
    runs = []
    # Formed **before** the ladder runs. `initial_moments` reads the spec and the
    # test functions and nothing else -- no solve feeds it -- yet it used to be
    # evaluated after every level had been integrated, so a spec that cannot supply
    # `E[phi(X_0)]` paid for the whole ladder before saying so.
    #
    # Measured on `sde_hhw_call_corr` (B06, 2026-11-06). Its finest level is 50 000
    # paths x 10 000 steps x 3 channels = 12.0 GB, exactly at `DYNKIN_MAX_BYTES`, so
    # the footprint guard admits it by zero bytes. Two of three plans ran all three
    # levels -- 1337 s and 1339 s of a 7200 s problem budget -- and were then told
    # "no deterministic initial value is declared", a verdict available before the
    # first level. 44 minutes of a run that went on to hit its two-hour ceiling.
    phi0, phi0_detail = dynkin.initial_moments(spec, phis)
    if phi0 is None:
        return "unavailable", {**cost, **phi0_detail}

    graded_steps = max(1, round(float(T) / float(dt)))
    for level in payloads:
        # This level's step count against the graded one: 1, 2, 4 ... for a ladder
        # that refines downward from `dt`. The work scales with it, so the budget does.
        level_steps = max(1, round(float(T) / float(level["dt"])))
        got = solve({"num_paths": num_paths, "dt": level["dt"], "T": T, "seed": seed},
                    crn=level, observables=payload,
                    timeout_scale=level_steps / graded_steps)
        if got["status"] != "ok":
            return "unavailable", {"reason": f"the observables run crashed: "
                                             f"{got.get('reason')}: {got.get('error')}"}
        runs.append(got)
    outcome, detail = dynkin.check(spec, phis, runs, phi0, ci_mult=ci_mult)
    return outcome, {**detail, "initial_state": phi0_detail, "cost": cost}


#: How far a solver's own reported moment may sit from the kernel's recomputation
#: before it is worth saying so. Monte Carlo is not the issue -- both numbers come
#: from the *same* terminal paths, so they should agree to roundoff. A relative
#: 1e-6 is far above roundoff and far below the 1/(M-1) vs 1/M difference a `ddof`
#: slip produces at the path counts in use (2e-5 at 50 000), which is the defect
#: this exists to see.
REPORTED_MOMENT_RTOL = 1e-6


#: How much of a moment's own tolerance the graded step's discretization bias has to
#: be worth before the retry instruction is worth issuing. Below a tenth, removing
#: *all* of the bias cannot change whether the plan passes and barely moves its
#: headroom, so the instruction would be noise on every explicit scheme -- at the
#: path counts in use almost any real bias clears its standard error, which is the
#: same reason ``richardson_moment``'s own ``stable`` verdict is left on a relative
#: shift rather than on standard errors.
#:
#: The two plans this diagnostic was built for sit at 0.216 and 0.280 — a factor of
#: two to three above the line rather than against it, which is the check that the
#: line was not drawn around them.
MOMENT_BIAS_WORTH_SAYING = 0.1


#: How many seeds the accuracy seed study runs when it fires, and the first of them.
#: The seed set is **fixed and shared with the harness** (`benchmark/verify.py`'s
#: ``SEED_STUDY_BASE`` / ``seed_study_seeds``) so that the kernel's median and the
#: harness's are the same statistic on the same sample, not two medians over two
#: seed sets that happen to have the same size. 16 is where
#: `docs/plan-notable-sde.md` §8g measured this suite's medians to stop moving.
ACCURACY_SEEDS = 16
ACCURACY_SEED_BASE = 1000


def _accuracy_seeds_default():
    """The kernel default for ``accuracy_seeds``: 0 unless an operator asks.

    Read from the environment because the study has to be switchable for a whole
    **run**, and the two places `cfg.pick` already looks cannot do that: the spec is
    rewritten by the formulator on every run (so an edit there does not survive
    `--fresh`), and the agent config is the plan choosing for itself, which is the
    wrong authority for a measurement the operator is commissioning.

    It sits at the **default** level deliberately, the lowest of the three. A spec
    that declares ``accuracy_seeds`` still wins, so this can switch the study on
    where nobody has an opinion and can never override a problem that has one --
    which is `cfg.pick`'s own rule ("an agent that could override the spec would be
    able to relax a threshold the formulator set").
    """
    raw = os.environ.get("AUTONUMERICS_ACCURACY_SEEDS", "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


#: The largest factor :func:`_accuracy_refine` will multiply ``num_paths`` by. The
#: cost is linear in it and the bar only falls as its square root, so the factor
#: that would resolve a 339x-inside-its-bar estimate against *itself* does not exist
#: at any budget -- on the wc3 G03 plan 2 it is about 10^11. What this has to buy is
#: something else and much cheaper: the **gap between two plans**, i.e. a bar below
#: the *other* plan's estimate, which on that pool is a factor of about 70. 256
#: clears it with a margin, costs a solver that runs in 0.2-0.8 s a few minutes, and
#: is bounded a second time by the measured memory headroom
#: (``mem_mb_limit / peak_mem_mb``) so it cannot turn a comfortable graded call into
#: an allocation failure. Where neither bound is enough the record says so and
#: :func:`verifylib.ranking.accuracy_is_resolved` keeps reading the estimate as
#: unmeasured -- which is the outcome that leaves a cap in charge, deliberately.
ACCURACY_REFINE_MAX_FACTOR = 256

#: The seed the refined re-estimate runs at. The graded seed, deliberately: this is
#: the same measurement at a larger sample, not a different draw, so the only thing
#: that moves between the graded number and this one is the path count.
ACCURACY_REFINE_SEED = None


def _accuracy_refine_default():
    """The kernel default for ``accuracy_refine``: on, bounded by the cap above.

    The opposite default to :func:`_accuracy_seeds_default`, and for a stated
    reason. The seed study is a *new* statistic -- a median over k draws, which
    changes what ``accuracy`` means -- so it waits to be commissioned. This is the
    same statistic the kernel already reports, at a sample size where it means
    something, and an estimate inside its own standard error is not a cheaper
    measurement than a refined one but no measurement at all. ``cli.py rank``
    already prints a warning when it sees one; a warning nobody can act on inside
    the run is the defect, not the remedy.

    Set ``AUTONUMERICS_ACCURACY_REFINE=0`` to switch it off, or to an integer to
    cap the factor below :data:`ACCURACY_REFINE_MAX_FACTOR`.
    """
    raw = os.environ.get("AUTONUMERICS_ACCURACY_REFINE", "").strip()
    if not raw:
        return ACCURACY_REFINE_MAX_FACTOR
    try:
        return max(0, min(int(raw), ACCURACY_REFINE_MAX_FACTOR))
    except ValueError:
        return ACCURACY_REFINE_MAX_FACTOR


def _refine_memory_factor(got, *, margin=0.5):
    """How many times the graded sample the measured memory headroom admits, or None.

    ``peak_mem_mb / mem_mb_limit`` is already recorded for the graded call and the
    projection at line 786 already scales it in proportion, so this is that
    arithmetic turned around: the largest factor whose projected peak stays inside
    ``margin`` of the ceiling the solver is graded under. Half, because the
    projection scales the whole peak -- interpreter and numpy overhead included --
    and so under-estimates the *factor* a solver can take; a diagnostic that turns a
    comfortable graded call into an allocation failure has cost the run the
    measurement it was spending the paths on.

    None where the harness reported no peak or no limit, which leaves
    :func:`_accuracy_refine` on its own cap alone.
    """
    peak, limit = got.get("peak_mem_mb"), got.get("mem_mb_limit")
    if not isinstance(peak, (int, float)) or not isinstance(limit, (int, float)):
        return None
    if peak <= 0.0 or limit <= 0.0:
        return None
    return max(1.0, (float(limit) * margin) / float(peak))


def _accuracy_refine(regrade_at, *, num_paths, e_fine, bar, max_factor,
                     memory_factor=None):
    """Re-measure the graded error at more paths, where the graded one measures
    nothing.

    ``regrade_at(n)`` returns ``(worst_rel_error, mc_se_rel)`` at ``n`` paths, or
    ``None``. Returns the record written to ``summary["accuracy_refine"]``.

    **Why this is not the seed study.** Both fire on the same condition -- the
    graded error sits inside its own sampling bar -- and they resolve different
    things. ``k`` seeds shrink the bar on the *median* by ``sqrt(k)`` and leave each
    draw where it was, which resolves "is this plan at its floor". A larger sample
    shrinks the bar on *this* estimate, which is what resolves "is this plan more
    accurate than that one". The second question is the one the ranker asks, and
    until now nothing in the kernel answered it: measured on the wc3
    `sde_localised_stiff_rational` pool (2026-12-06), the two best plans reported
    5.54e-04 and 6.82e-06 against a common ``mc_se_rel`` of 0.00231 -- 4x and 339x
    their own estimates -- the seed study resolved both medians to the component's
    ceiling, and ``accuracy`` read 0.963 against 1.000 on numbers that measured
    nothing. ``ranking.ranked_score`` will not overrule a cap on a reading like
    that, by design, so this is the measurement that rule stands on.

    **The factor targets the bar, not perfection.** ``(bar / e_fine)**2`` is the
    sample size at which the bar first falls under the estimate, rounded up to a
    power of two and capped. Where the cap binds, the record says so and
    ``accuracy_refined_*`` is still written: a bar 8x smaller than the graded one is
    a better comparison than the graded one even when it is not yet a resolution,
    and ``ranking.accuracy_is_resolved`` applies the same test to it that it applies
    to the graded pair.

    This never touches the score. It writes reporting fields that
    ``ranking.accuracy_is_resolved`` reads, and the gates, the rubric and
    ``certified`` all keep reading the graded run -- raising the sample under a
    solver after it has been graded would be grading a different call than the
    problem specifies.
    """
    if not max_factor or e_fine is None or bar is None:
        return {"ran": False, "reason": "not requested (accuracy_refine is 0)"
                if not max_factor else "no graded error and bar to refine"}
    if e_fine <= 0.0:
        return {"ran": False, "reason": "the graded error is zero -- a larger sample "
                                        "cannot make an unmeasured quantity measured"}
    if e_fine >= bar:
        return {"ran": False, "reason": "the graded error is already resolved against "
                                        f"its own bar ({e_fine:.4g} >= {bar:.4g})"}
    want = (bar / e_fine) ** 2
    factor = 1
    while factor < want and factor < max_factor:
        factor *= 2
    if factor <= 1:
        return {"ran": False, "reason": f"a factor of {want:.3g} rounds to 1"}
    if memory_factor is not None and factor > memory_factor:
        factor = int(memory_factor)
        if factor <= 1:
            return {"ran": False, "reason": "the memory budget admits no larger sample"}
    got = regrade_at(int(num_paths) * factor)
    if got is None:
        return {"ran": False, "factor": factor,
                "reason": f"the solver did not return at {int(num_paths) * factor} paths"}
    refined, refined_se = got
    if refined is None or refined_se is None:
        return {"ran": False, "factor": factor,
                "reason": "the re-graded run produced no error estimate"}
    return {"ran": True, "factor": factor, "num_paths": int(num_paths) * factor,
            "rel_error": float(refined), "mc_se_rel": float(refined_se),
            "graded_rel_error": float(e_fine), "graded_mc_se_rel": float(bar),
            "wanted_factor": float(want),
            "capped": bool(want > max_factor),
            "resolved": bool(refined > 0.0 and refined_se <= refined),
            "reason": (f"re-measured at {factor}x the graded paths: "
                       f"{refined:.4g} +/- {refined_se:.4g}, against the graded "
                       f"{e_fine:.4g} +/- {bar:.4g}")}


def _accuracy_seed_study(recompute, *, k=ACCURACY_SEEDS, base=ACCURACY_SEED_BASE):
    """Re-grade the solver at ``k`` fresh seeds and return the median error with the
    **between-seed** standard error of that median, or a record saying why not.

    ``recompute(seed)`` returns that seed's worst graded relative error, or ``None``.

    This exists because of what one seed cannot decide. A single graded run reports
    ``bias + noise`` with an error bar measuring only the noise, so on an SDE the two
    are routinely the same size, ``ranking.noise_limited`` is True, and
    ``ranking.accuracy`` correctly returns ``None`` -- at which point **0.35 of the
    quality index orders nothing** and the pool is decided by the components that
    remain. Measured on `sde_sis_epidemic` rep 2, which shipped under
    ``decided_by: sqi (accuracy did not resolve pool-wide)``. Averaging over seeds
    leaves the bias and shrinks the sampling term as ``1/sqrt(k)``, so the median is
    an estimate of the quantity that actually separates two schemes.

    **The median, and the median's own standard error.** The median rather than the
    mean for the reason `_dynkin_replicated` gives: one unlucky seed must not decide,
    and §8g measured seed 42 to be the worst of 120 draws on one of these entries.
    Its standard error is taken as ``1.253 * sd / sqrt(k)`` -- the asymptotic
    efficiency of a median against a mean for a roughly normal sample -- which is
    conservative here and is the one factor in this function that is theory rather
    than measurement.

    **It gates nothing.** The pass/fail verdict, ``certified`` and the moment gates
    all stay on the declared contract seed; this changes only what the *ranker* can
    resolve, and only where it would otherwise have been handed nothing.
    """
    seeds, errs, failures = list(range(base, base + int(k))), [], []
    for sd in seeds:
        try:
            e = recompute(sd)
        except Exception as exc:                      # noqa: BLE001 - a study must not
            failures.append({"seed": sd, "error": str(exc)[:200]})   # fail an evaluation
            continue
        if e is None or not np.isfinite(e):
            failures.append({"seed": sd, "error": "no graded error at this seed"})
            continue
        errs.append(float(e))
    if len(errs) < 2:
        return {"ran": False, "reason": "fewer than two seeds produced a graded error",
                "failures": failures, "seeds_requested": int(k)}
    a = np.asarray(errs, dtype=float)
    med = float(np.median(a))
    se = float(1.253 * np.std(a, ddof=1) / np.sqrt(len(a)))
    return {"ran": True, "k": len(a), "seeds": seeds[:len(a)],
            "median_rel_error": med, "median_se_rel": se,
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)),
            "per_seed": errs, "failures": failures,
            "rule": "median over fixed seeds; se = 1.253*sd/sqrt(k) (D9's median rule)"}


def moment_bias(order_detail, mean_tol, var_tol):
    """``{detail}`` or ``None``: how much of each graded moment's error is ``dt`` bias,
    priced against that moment's own tolerance.

    The Richardson extrapolations say where each moment is heading as ``dt -> 0``;
    the distance from the finest level to that limit is the discretization bias the
    graded step is carrying. Dividing by the tolerance makes the two moments
    comparable and makes the number mean something on its own: ``0.22`` is "the
    variance's ``dt`` bias is 22% of the variance's gate".

    **Why this is reported and gates nothing.** Added after the fact on a suite whose
    verdicts are already measured (2026-11-18), so making it a gate would be moving
    one after seeing the schemes it judges. What it is for is the branch that already
    exists: F19's retry reads ``limited_by`` and tells a *bias*-limited plan to cut
    ``dt`` or move to a scheme carrying less bias, and that branch could only be
    reached through the unresolved path — so a plan that was resolved, certified and
    bias-dominated, which is exactly `sde_sis_epidemic` plan 1 at 2.2% of a 10% gate,
    never saw it.

    ``real`` is the honest qualifier: a shift inside its own paired standard error is
    not a measured bias, and must not be reported as one.
    """
    out, worst, worst_frac = {}, None, None
    for name, key, tol in (("mean", "richardson", mean_tol),
                           ("variance", "richardson_variance", var_tol)):
        r = order_detail.get(key)
        if not isinstance(r, dict) or r.get("graded_relative_shift") is None:
            continue
        # The *graded* step's bias, not the finest ladder level's: the plan is scored
        # on the number it reports at the graded `dt`, and on an O(dt) scheme the
        # ladder's dt/4 level understates that bias fourfold.
        bias = float(r["graded_relative_shift"])
        tol = float(tol) if tol else None
        frac = (bias / tol) if tol else None
        real = r.get("graded_shift_within_noise") is False
        out[name] = {"bias_rel": bias, "tol": tol, "bias_frac_tol": frac,
                     "real": bool(real), "value_graded": r.get("value_graded"),
                     "value_extrapolated": r.get("value_star"),
                     "shift_in_se": r.get("graded_shift_in_se")}
        if real and frac is not None and (worst_frac is None or frac > worst_frac):
            worst, worst_frac = name, frac
    if not out:
        return None
    return {"moments": out, "binding": worst, "bias_frac_tol": worst_frac,
            "actionable": bool(worst is not None
                               and worst_frac >= MOMENT_BIAS_WORTH_SAYING),
            "note": ("the graded step's discretization bias in each moment, as a "
                     "fraction of that moment's own tolerance; report-only")}


#: How many times one term of the functional error has to exceed the other before the
#: error is called *limited* by it. Three, because the two terms add: at 3x, removing
#: the whole of the smaller one buys 25% of the total, which is not the fix. Checked
#: against the splits on disk -- `sde_hhw_call_corr` plan 1 at 3.36e-05 bias against
#: 8.76e-04 sampling is 26x and sampling-limited; its plan 2 at 1.61e-03 / 1.38e-03 and
#: `sde_heston_call_feller` plan 1 at 1.2524e-03 / 1.2504e-03 are both balanced, and
#: the second is the plan whose path count went 500k -> 2M and whose error got *worse*.
FUNCTIONAL_DOMINANCE = 3.0


def _limited_by(bias, se_rel, abstained):
    """Which half of the functional error binds: the closed vocabulary F19's retry
    instruction branches on.

    ``"sampling"`` means more paths (or variance reduction) is the fix, ``"bias"``
    means a smaller ``dt`` or a scheme that carries less of it, ``"both"`` means
    neither alone gets under the gate. The distinction is not cosmetic: F19's retry
    told the solver to raise ``num_paths`` unconditionally, and on a bias-dominated
    plan more paths tighten the term that is not binding -- measured on
    `sde_heston_call_feller`, where 500k to 2M paths moved the error from 0.003647 to
    0.004019, the wrong way.

    ``"unavailable"`` where only one term was measured and the other is merely
    missing, which is not the same as being small. The exception is an abstained bias:
    an exactly-sampled transition has no discretization error to measure at any ``dt``
    (F18), so sampling is not just the only term measured, it is the only term there
    is.
    """
    if bias is None and abstained and se_rel is not None:
        return "sampling"
    if bias is None or se_rel is None:
        return "unavailable"
    if se_rel >= FUNCTIONAL_DOMINANCE * bias:
        return "sampling"
    if bias >= FUNCTIONAL_DOMINANCE * se_rel:
        return "bias"
    return "both"


def _graded_functionals(m, thresholds, result, fn):
    """Publish the graded run's own functional values, error bars and binding gate.

    `run_declared` grades the *ladder*, at `conv_paths`. What ranking and the report
    need is the number the problem is actually scored on: the value the graded call
    returned, its reported Monte-Carlo standard error (F12), and the declared
    tolerance it is measured against. Those three are what `ranking.accuracy` reads
    on an SDE once a functional is declared (F3); without them it falls back to the
    moment error, which is the behaviour on every problem that declares none.

    The binding functional is the worst `rel_se / rel_tol` among the **gated** ones,
    which is the same worst-ratio rule `_functional_tols` uses on the harness side.
    A declared functional the solver returned no standard error for is reported
    without one -- a measurement, not a crash.
    """
    decl = functionals.declared(thresholds)
    if not decl:
        return
    values = (result or {}).get("functionals")
    ses = (result or {}).get("functional_se")
    values = values if isinstance(values, dict) else {}
    ses = ses if isinstance(ses, dict) else {}
    if values:
        m["summary"]["functional_values"] = {k: float(v) for k, v in values.items()
                                             if k in decl}
    binding, worst = None, None
    for name, cfg in sorted(decl.items()):
        if not bool(cfg.get("gate", False)) or name not in values:
            continue
        try:
            tol = float(cfg.get("rel_tol"))
        except (TypeError, ValueError):
            continue
        scale = abs(float(values[name]))
        if not scale or tol <= 0.0:
            continue
        # The bias term the ladder measured, and the sampling term the solver
        # reported, both relative and both in the same units as `rel_tol`. They add:
        # one is what dt costs and the other is what the path count costs, and a
        # plan is only as accurate as their sum (F3).
        bias = fn["errors"].get(name)
        se_rel = abs(float(ses[name])) / scale if name in ses else None
        err = (bias or 0.0) + (se_rel or 0.0)
        if bias is None and se_rel is None:
            continue
        if worst is None or err / tol > worst:
            worst, binding = err / tol, (name, tol, err, bias, se_rel)
    if binding is None:
        return
    name, tol, err, bias, se_rel = binding
    m["summary"]["functional_name"] = name
    m["summary"]["functional_rel_tol"] = tol
    m["summary"]["functional_rel_error"] = err
    if bias is not None:
        m["summary"]["functional_bias_rel"] = bias
    if se_rel is not None:
        m["summary"]["functional_se_rel"] = se_rel
    # One verdict, computed once. The split is two numbers and the instruction that
    # follows from it is one word; deriving the word at each reader -- the conductor's
    # retry, the evaluator's feedback, REPORT.md -- is how a rule with three call sites
    # drifts, which this repo has now measured twice.
    abstained = "bias_abstained" in (fn["detail"].get(name) or {})
    m["summary"]["functional_limited_by"] = _limited_by(bias, se_rel, abstained)


def _reported_moments(result, stats):
    """``{...}`` comparing the solver's own moments against the kernel's, or ``None``.

    Reported rather than gated, and the asymmetry is the point: a mismatch means the
    *solver's* arithmetic differs from the kernel's on one set of paths, which is a
    `ddof` error or a mis-transcribed Results section -- not a reason to doubt the
    paths. Catching it costs one comparison.
    """
    per, worst = {}, None
    for key, stat_key in (("empirical_mean", "mean"), ("empirical_variance", "variance")):
        value = result.get(key)
        if value is None:
            continue
        claimed = [float(v) for v in np.ravel(value)]
        got = [float(st[stat_key]) for st in stats]
        if len(claimed) != len(got):
            per[key] = {"reason": f"the solver reported {len(claimed)} value(s) for "
                                  f"{len(got)} state component(s)"}
            continue
        diffs = [abs(c - g) / (abs(g) + 1e-14) for c, g in zip(claimed, got, strict=True)]
        per[key] = {"reported": claimed, "kernel": got, "rel_diff": diffs}
        worst = max(diffs) if worst is None else max(worst, max(diffs))
    if not per:
        return None
    if worst is None:
        return {"agrees": "not_reported", "per_moment": per, "worst_rel_diff": None}
    return {"agrees": bool(worst < REPORTED_MOMENT_RTOL), "per_moment": per,
            "worst_rel_diff": worst, "rtol": REPORTED_MOMENT_RTOL}


#: The reason a spec can give for ``milstein_eligible: false`` that makes a Milstein
#: plan a *claim defect* rather than a harmless no-op.
MILSTEIN_LEVY_REASON = "levy_area"


def _undeclared_ci_martingales(verification):
    """Indices of the declared ``martingale`` invariants that set no ``ci_mult``."""
    out = []
    for i, entry in enumerate((verification or {}).get("invariants") or []):
        if (isinstance(entry, dict) and entry.get("name") == "martingale"
                and entry.get("ci_mult") is None):
            out.append(i)
    return out


def _with_family_ci(verification, multiplier, indices):
    """A copy of ``verification`` with ``multiplier`` as those invariants' ``ci_mult``.

    A copy, so the spec dict the caller holds is not mutated and a ``ci_mult`` the
    spec declared is never overwritten -- only the ones it left to the default.
    """
    if not indices or multiplier is None:
        return verification
    out = dict(verification)
    invariants = list(out.get("invariants") or [])
    for i in indices:
        invariants[i] = {**invariants[i], "ci_mult": float(multiplier)}
    out["invariants"] = invariants
    return out


def _sub_increments_per_step(spec):
    """The spec's ``sub_increments_per_step`` as an int of at least 2, else None.

    ``schema.check_sub_increments`` refuses any other value at Phase 1, so this is a
    reader, not a validator: an unusable value here means the schema check did not
    run, and the kernel then evaluates as if nothing were declared rather than
    guessing a resolution.
    """
    value = spec.get("sub_increments_per_step")
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        return None
    return int(value)


def _milstein_claim(spec, m_plan):
    """``{...}`` when a plan claims Milstein on a spec that says it is impossible.

    2d per [REV 21]: **read ``milstein_eligible``** rather than re-deriving a weaker
    version of it from ``noise_dimension > 1``. The spec already states the answer in
    four places and nothing read it (Finding 14), and the declared field covers the
    Levy-area case *and* any future reason a formulator records.

    The inverse false positive is why the *reason* matters and not just the flag.
    ``milstein_eligible: false`` on ``sde_bm_with_drift``,
    ``sde_ornstein_uhlenbeck`` and ``sde_double_well_langevin`` means ``dg/dX = 0``:
    the correction vanishes identically, so a "Milstein" plan there is bit-identical
    to Euler-Maruyama and is **correct**. Capping it would be a false hard-fail on
    three live specs. The cap belongs on the Levy-area reason alone, which is what
    the spec now says explicitly rather than leaving the field to mean two things.
    """
    if spec.get("milstein_eligible", True) is not False:
        return None
    if spec.get("milstein_ineligible_reason") != MILSTEIN_LEVY_REASON:
        return None
    family = str(m_plan.get("scheme_family") or "").strip().lower()
    if "milstein" not in family:
        return None
    if (spec.get("verification") or {}).get("levy_area_treatment") or \
            m_plan.get("levy_area_treatment"):
        # A plan that declares how it handles the Levy area has answered the
        # objection; the kernel does not grade the treatment, it grades that the
        # claim was not made silently.
        return None
    return {"family": family, "reason": MILSTEIN_LEVY_REASON,
            "note": str(spec.get("milstein_ineligible_note") or "")}


def _agent_cap(agent):
    cap = (agent or {}).get("agent_cap")
    if not isinstance(cap, dict) or cap.get("score") is None:
        return None
    return {"score": int(cap["score"]), "reason": str(cap.get("reason") or "")}


def _reference_outcome(spec):
    """A bare token from ``reference.OUTCOMES``; a check that raised is
    ``unavailable`` (§7.5: ``tier_of`` matches the exact string only)."""
    try:
        from ...reference import check_reference
        return check_reference(spec)[0]
    except Exception:  # noqa: BLE001
        return "unavailable"
