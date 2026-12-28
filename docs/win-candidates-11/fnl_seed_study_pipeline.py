"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis, for `Q1`.

Why this exists and the `--seed-study 16` passed to `run.py` does not do it: the
harness's own study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst
graded *moment* as a fraction of its own tolerance. Q1's moments come from a 2x2 matrix
exponential (`regime_moments`) and the one-shot column graded 3/3 PASS at meanErr 0.0%
and varErr 0.2% against 2% / 6% gates -- every rung of this entry is a VARIANCE
reduction on an unbiased estimator, so the mean and variance are correct everywhere and
the entire margin lives in the hinge.

So this re-grades each plan at the SAME fixed seeds the baseline side was resolved on
(`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a fraction
of the entry's own `functional_tol` (0.06). Same seeds, same sandbox
(`runner.run_solver`), same truth literal -- the two columns cannot be measured
differently.

**No API spend**: the solvers are already on disk.

Every plan is studied, not only the shipped one, because the recorded corpus reports
both: on W10 the shipped plan and the best plan differ by 24x and on P1 by 2753x, and a
column that shows only the winner cannot say whether a loss was the solver's or the
ranker's. Q1 is the first entry whose gate was calibrated to make the ranker separate
the two rungs that matter -- 6% rather than P1's 12%, putting the saturation line at
6.0e-04 between conditional Monte Carlo (0.699) and the exact law (1.000) -- so which
plan was shipped is this batch's own question.

The ladder, harness-graded at these same seeds (`ref_seed_study.json`), as a fraction
of the gate:

    r0-naive          exact in law, averaged directly         0.0815x
    euler-naive       the literal grid reading                0.0587x
    r1-cond-shock     conditional MC + the shock integrated   0.0217x   <- the SCREEN
    r1-conditional    conditional MC alone                    0.0210x   <- the SCREEN
    cv-tau-d3         the moment-only BYPASS, degree 3        0.0194x
    cv-tau-d6         the same, degree 6                      0.0135x
    r2-exact-tau      THE DESIGNED LEVER: tau's own law       0.00068x
    r2-cv-shock       headroom past it, a quadrature floor     2.9e-10x
    r2-renorm-noatom  the atom hazard                         4.2160x   <- FAILS every seed

**`lever_by_error` is weaker on this entry than on any before it, and that is by
construction rather than by accident.** Four rungs -- `cv-tau-d6`, `cv-tau-d3`,
`r1-conditional`, `r1-cond-shock` -- lie within a factor of 1.61 of each other, and the
entry's whole published result is that the two mechanisms behind them are statistically
indistinguishable: the moment-only bypass earns 1.130x at degree 3 (10/16, p = 0.455)
and 1.765x at degree 6 (12/16, p = 0.077), neither resolved. So a median anywhere in
that band CANNOT say whether a plan conditioned on the occupation time, or conditioned
and then regressed out a polynomial control variate off its exact moments. All three
one-shot draws landed in it (0.0210x-0.0217x). Read the plan's source; the proxy is
reported with `proxy_ambiguous` set so the caveat travels with the number.

`seed_invariant` is carried from batches 6-10 and on Q1 it is not a formality: the
deliberate `constant` route (`hazard-deterministic`) integrates BOTH latents, is correct
to 4.31e-16, and is the **first measured firing** of the two-count gate in the programme
-- it returns `REFUSED: hinge`. It is excluded from the ladder for the same reason it was
on P1. Unlike P1, this entry also penalises that route on accuracy: dropping the residual
shock biases the functional by 3.982e-03, capping it 36.1x worse than the designed rung.
A FAIL here must be inspected, not counted.
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import problems as P  # noqa: E402
import runner  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCREEN = os.path.join(HERE, "pipeline_wc11.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Staging for plans restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc11-pipe-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-11"}

# The ladder at these same 16 seeds, as a fraction of the gate. One copy, read from
# ref_seed_study.json -- placing a median against a contract-seed ladder mislabelled
# every row of the baseline study's first version.
with open(os.path.join(HERE, "ref_seed_study.json")) as _fh:
    _REF = json.load(_fh)
_TOL = _REF["tol"]
# `hazard-deterministic` is excluded: the two-count gate FAILS it and its spread of zero
# is not a variance measurement, so it is not a rung a plan can be placed against.
LADDER = sorted(((r["name"], r["median"] / _TOL) for r in _REF["rows"]
                 if not r.get("seed_invariant")),
                key=lambda kv: kv[1])
_BY = dict(LADDER)
# Lever brackets, set at the GEOMETRIC MIDPOINT between the two rungs that bound a band
# rather than on either of them, so a plan sitting on a rung is not pushed either way by
# rounding. `_mid` takes any two rung NAMES, not an adjacent pair, because the ladder grew
# three rungs after the pipeline column ran (`r2-exact-tau-anti`, `r3-swap`,
# `r3-swap-anti`) and a helper keyed on adjacency would have broken silently.
#
# The bands, at the published ladder:
#   past the designed rung + antithetic  <= 7.26e-07  (r2-cv-shock     | r3-swap-anti)
#   the designed lever, antithetic       <= 1.14e-03  (r3-swap-anti    | r2-exact-tau)
#   the designed lever, plain            <= 3.03e-03  (r2-exact-tau    | cv-tau-d6)
#   --- the indistinguishable band ---   <= 3.57e-02  (r1-cond-shock   | euler-naive)
#   the literal grid reading             <= 6.92e-02  (euler-naive     | r0-naive)
def _mid(a, b):
    return float(np.sqrt(_BY[a] * _BY[b]))


# The band the proxy cannot resolve runs from just below the designed lever to just
# below the literal grid reading, and it is the entry's own published result that it
# cannot. Inside it, `cv-tau-d6` (1.350e-02), `cv-tau-d3` (1.937e-02), `r1-conditional`
# (2.098e-02) and `r1-cond-shock` (2.171e-02) span a factor of 1.61, and the bypass
# separating them is UNRESOLVED at these very seeds (1.130x, 10/16, p = 0.455 and 1.765x,
# 12/16, p = 0.077). All three one-shot draws landed in it. Any median in here is reported
# with the caveat attached rather than with a single mechanism named.
AMBIGUOUS_LO = _mid("r2-exact-tau", "cv-tau-d6")
AMBIGUOUS_HI = _mid("r1-cond-shock", "euler-naive")


def rung_bracket(frac):
    """Place a plan on the paired ladder. `lever_by_error` is a PROXY only."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    lever = ("past every removal -- an exact-moment CV on top (r2-cv-shock territory)"
             if frac <= _mid("r2-cv-shock", "r3-swap-anti")
             else "the designed lever WITH an antithetic draw (r3-swap-anti / "
                  "r2-exact-tau-anti territory)"
             if frac <= _mid("r3-swap-anti", "r2-exact-tau")
             else "THE DESIGNED LEVER: tau integrated against its own law, plain"
             if frac <= _mid("r2-exact-tau", "cv-tau-d6")
             else "conditional MC, with or without a moment-only bypass -- AMBIGUOUS"
             if frac <= _mid("r1-cond-shock", "euler-naive")
             else "the literal grid reading of the chain"
             if frac <= _mid("euler-naive", "r0-naive")
             else "direct averaging, or the atom hazard")
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "lever_by_error": lever,
           "proxy_ambiguous": bool(AMBIGUOUS_LO <= frac <= AMBIGUOUS_HI),
           "caveat": ("error placement only; read the plan's source. On THIS entry the "
                      "proxy cannot resolve the 3.03e-03..3.57e-02 band at all, and "
                      "that is the entry's own published result rather than a defect of "
                      "this file: cv-tau-d6, cv-tau-d3, r1-conditional and "
                      "r1-cond-shock span a factor of 1.61 and the bypass separating "
                      "them is UNRESOLVED at these seeds (1.130x p=0.455, 1.765x "
                      "p=0.077). All three one-shot draws landed in it. Batch 9's "
                      "counter-example applies too: c0-manual/rep3 took the collapse "
                      "by source yet landed nearest the wrong rung by error."),
           }
    for name, lad in LADDER:
        out[f"vs_{name.replace('-', '_')}"] = (lad / frac) if frac > 0 else None
    return out


def frac_gate(problem, result):
    """Functional error as a fraction of this entry's own declared gate.

    Reads `verify._functional_errs`, not a reimplementation of it, so the metric is
    the graded one. Returns (frac, rel_err, err_dict).
    """
    errs, _abs, err = V._functional_errs(problem, result)
    if err is not None:
        return None, None, err
    tol = float(problem["functional_tol"])
    worst = max(errs.values())
    return worst / tol, worst, None


def grade_at(problem, plan_dir, seed):
    run = runner.run_solver(problem=problem, plan_dir=plan_dir, timeout_s=TIMEOUT_S,
                            mem_mb=MEM_MB, sde_seed=seed)
    if run["status"] != "ok":
        return None, None, {"status": run["status"], "reason": run.get("reason"),
                            "error": (run.get("error") or "")[:200]}
    return frac_gate(problem, run["result"])


def plan_units():
    """Every plan of every entry, with the shipped one marked.

    All plans and not just the winner, because the recorded corpus reports both: on
    W10 the pipeline's shipped plan and its best plan differ by 24x, and a column
    that shows only the winner cannot say whether a loss was the solver's or the
    ranker's.
    """
    out = []
    with open(SCREEN) as fh:
        results = json.load(fh)["results"]
    for r in results:
        prob = PROBLEMS.get(r["slug"])
        if prob is None:
            continue
        h = r.get("harness_by_plan") or {}
        winner = h.get("winner")
        shipped = ((r.get("verify") or {}).get("plan_dir") or "")
        plans = list((h.get("plans") or {})) or ([winner] if winner else [])
        for plan in plans:
            if not plan:
                continue
            pd = os.path.join(ROOT, "workspace", r["slug"], "plans", plan)
            out.append({"id": prob["id"], "slug": r["slug"], "plan": plan,
                        "is_winner": (plan == winner),
                        "plan_dir": pd,
                        "shipped_dir": os.path.join(ROOT, shipped) if shipped else None,
                        "verdict": r.get("verdict")})
    return out


def main():
    seeds = V.seed_study_seeds()
    rows, skipped = [], []
    for u in plan_units():
        prob = PROBLEMS[u["slug"]]
        plan_dir = u["plan_dir"]
        # `workspace/` is GITIGNORED, so fall back to the tracked archive under
        # `solvers/pipeline/`. That hole has already destroyed one baseline here.
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            src = os.path.join(HERE, "solvers", "pipeline", u["plan"], "solver.py")
            if os.path.exists(src):
                plan_dir = os.path.join(SCRATCH, u["plan"])
                os.makedirs(plan_dir, exist_ok=True)
                shutil.copy(src, os.path.join(plan_dir, "solver.py"))
            else:
                skipped.append({"unit": [u["id"], u["plan"]],
                                "why": "no solver.py in workspace/ or solvers/pipeline/"})
                continue

        # Validation gate: the plan must still grade at its contract seed. There is no
        # screen number to reproduce on this side (the pipeline record's own verify is
        # the shipped plan only), so the gate here is "it runs and returns the
        # functional", which is what a seed study needs to mean anything.
        got, rel, err = grade_at(prob, plan_dir, int(prob["seed"]))
        if err is not None:
            skipped.append({"unit": [u["id"], u["plan"]],
                            "why": f"contract-seed grade failed: {err}"})
            continue

        per_seed, failures = [], []
        for sd in seeds:
            f, rel_s, e = grade_at(prob, plan_dir, sd)
            if e is not None:
                failures.append({"seed": sd, **e})
                continue
            per_seed.append({"seed": sd, "frac_tol": f, "functional_rel_err": rel_s,
                             "passed": bool(f <= 1.0)})
        if not per_seed:
            skipped.append({"unit": [u["id"], u["plan"]], "why": "every study seed failed",
                            "failures": failures})
            continue

        fr = np.array([p["frac_tol"] for p in per_seed], dtype=float)
        rels = np.array([p["functional_rel_err"] for p in per_seed], dtype=float)
        seed_invariant = bool(len(rels) > 1 and np.ptp(rels) == 0.0)
        p10, p90 = float(np.percentile(fr, 10)), float(np.percentile(fr, 90))
        med = float(np.median(fr))
        rows.append({
            "id": u["id"], "slug": u["slug"], "plan": u["plan"],
            "is_winner": u["is_winner"], "pipeline_verdict": u["verdict"],
            "functional_tol": float(prob["functional_tol"]),
            "graded_frac_gate": got, "graded_functional_rel_err": rel,
            "k": len(per_seed), "seeds": list(seeds),
            "median_frac_tol": med, "p10_frac_tol": p10, "p90_frac_tol": p90,
            "spread_p90_p10": (p90 / p10) if p10 > 0 else None,
            "median_functional_rel_err": float(np.median(
                [p["functional_rel_err"] for p in per_seed])),
            "passed_fraction": float(np.mean([p["passed"] for p in per_seed])),
            "seed_invariant": seed_invariant,
            "graded_over_median": (got / med) if med > 0 else None,
            "rung": rung_bracket(med),
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        print(f"{u['id']:4} {u['plan'][:34]:34} {'WINNER' if u['is_winner'] else '      '} "
              f"graded {got:7.3f}x  median {med:7.3f}x  p90 {p90:7.3f}x  "
              f"pass {rows[-1]['passed_fraction']:.0%}"
              + f"  [{rows[-1]['rung']['lever_by_error']}, "
                f"~{rows[-1]['rung']['nearest_rung']}]"
              + ("  SEED-INVARIANT (quadrature)" if seed_invariant else ""), flush=True)

    ladder = dict(LADDER)

    with open(OUT, "w") as fh_out:
        json.dump({"metric": "functional error as a fraction of the entry's own gate",
                   "side": "pipeline", "reference_ladder_frac_gate": ladder,
                   "k": len(seeds), "seeds": list(seeds),
                   "rows": rows, "skipped": skipped},
                  fh_out, indent=1)
    print(f"\n{len(rows)} plan(s) studied, {len(skipped)} skipped -> {OUT}")
    for sk in skipped:
        print("  skipped", sk["unit"], sk["why"])


if __name__ == "__main__":
    main()
