"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis, for `P1`.

Why this exists and the `--seed-study 16` passed to `run.py` does not do it: the
harness's own study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst
graded *moment* as a fraction of its own tolerance. P1's moments are closed form
(`cascade_moments`) and the one-shot column graded 6/6 PASS with the moment axis
resolving nothing -- every layer of this entry is a VARIANCE reduction on an unbiased
estimator, so the mean and variance are correct at every rung and the entire margin
lives in the hinge.

So this re-grades each plan at the SAME fixed seeds the baseline side was resolved on
(`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a fraction
of the entry's own `functional_tol` (0.12). Same seeds, same sandbox
(`runner.run_solver`), same truth literal -- the two columns cannot be measured
differently.

**No API spend**: the solvers are already on disk.

Every plan is studied, not only the shipped one, because the recorded corpus reports
both: on W10 the shipped plan and the best plan differ by 24x, and a column that shows
only the winner cannot say whether a loss was the solver's or the ranker's.

What this entry needs, and the bar it has to clear. P1 composes FOUR exact-mean
removals (lattice, Poisson, uniform shocks, normal) behind a threshold, and the
corrected ladder -- harness-graded at these same seeds, `ref_seed_study.json` -- is:

    r1-conditional       R1 only                        0.0639x of gate
    r4-uniforms          + uniform alone                0.0542x
    r2-lattice           + lattice alone                0.0415x
    r3-poisson           + Poisson alone                0.0333x
    r5-normal            + normal alone                 0.0295x
    r6-two               two layers                     0.0197x
    cv-poly              polynomial CV, NO layers       0.0151x
    r7-three             three layers                   0.0150x
    r9-three-nrm         three layers, swapped set      0.0119x
    r8-four              ALL FOUR layers                0.00078x
    r10-three-nrm-cv     three layers + exponential CV  0.000118x
    r11-four-cv          four layers + exponential CV   0.00000090x

**The bar, and why it is the highest in the corpus.** The baseline's
`c0-manual/rep3` took three layers AND an exponential control variate unaided, landing
at `r10-three-nrm-cv` -- it BEAT the entry's deepest published rung `r8-four` by 11.1x
(15/16, p = 0.00052), the first time in this programme a one-shot draw cleared an
author's ceiling rather than reaching it. So `manual-best3` sits at 4.848e-05x of gate
and leaves just 0.71x of headroom to `r10` (p = 0.077, unresolved) against the naked
arm's 576x. A plan that reaches `r10` TIES the strongest baseline; only `r11-four-cv`
(54.84x past it) beats it. See `headroom.py`.

`lever_by_error` brackets a plan by its median and is named for what it is: a PROXY.
On this entry it is weaker than on any previous one, for a reason worth stating:
**`cv-poly` (0.0151x, a control variate and NO layers at all) and `r7-three` (0.0150x,
three composed layers) are the same number to three digits.** Error placement in that
band cannot tell composition depth from a bypass -- the two routes are
indistinguishable by accuracy and completely different by mechanism. Batch 7's standing
counter-example and batch 9's (`c0-manual/rep3` nearest the wrong rung by error) both
apply too. Read the plan's source.

`seed_invariant` is carried from batches 6-9, and P1 is the MOST exposed entry in the
corpus to it. Integrating all five shocks deterministically is legal arithmetic, the
two-count gate fails it as a `constant` while it is correct, and -- unlike O1 -- this
entry does not penalise that route on accuracy: `hazard-quadrature` (1.444e-05x) is
16x BETTER than the deepest removal rung. The gate is the only thing separating it from
a legal estimator. It has not fired in 24 one-shot draws or 12 plans, but a FAIL here
must be inspected, not counted.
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
SCREEN = os.path.join(HERE, "pipeline_wc10.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Staging for plans restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc10-pipe-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-10"}

# The ladder at these same 16 seeds, as a fraction of the gate. One copy, read from
# ref_seed_study.json -- placing a median against a contract-seed ladder mislabelled
# every row of the baseline study's first version.
with open(os.path.join(HERE, "ref_seed_study.json")) as _fh:
    _REF = json.load(_fh)
_TOL = _REF["tol"]
# `hazard-quadrature` is excluded: the two-count gate FAILS it and its spread of zero
# is not a variance measurement, so it is not a rung a plan can be placed against.
LADDER = sorted(((r["name"], r["median"] / _TOL) for r in _REF["rows"]
                 if not r.get("seed_invariant")),
                key=lambda kv: kv[1])
_BY = dict(LADDER)
# Lever brackets, set at the GEOMETRIC MIDPOINT between adjacent measured rungs rather
# than on them, so a plan sitting on a rung is not pushed either way by rounding:
#   four + CV      <= 1.032e-05  (geo-mid of r11 9.03e-07 and r10 1.179e-04)
#   three + CV     <= 3.039e-04  (geo-mid of r10 1.179e-04 and r8  7.832e-04)
#   four layers    <= 3.050e-03  (geo-mid of r8  7.832e-04 and r9  1.188e-02)
#   three layers   <= 1.721e-02  (geo-mid of r7  1.501e-02 and r6  1.972e-02)
#   two layers     <= 2.411e-02  (geo-mid of r6  1.972e-02 and r5  2.949e-02)
# Above that a plan sits at a single-layer rung or at R1, which is where all three
# naked one-shot draws landed.
FOUR_CV_CEILING = 1.032e-05
THREE_CV_CEILING = 3.039e-04
FOUR_CEILING = 3.050e-03
THREE_CEILING = 1.721e-02
TWO_CEILING = 2.411e-02

# The band the proxy cannot resolve: `cv-poly` (a polynomial CV and NO layers) and
# `r7-three` (three composed layers) are 1.507e-02 and 1.501e-02 -- the same number to
# three digits. Any median in here is reported with both readings.
AMBIGUOUS_LO, AMBIGUOUS_HI = 1.100e-02, 1.721e-02


def rung_bracket(frac):
    """Place a plan on the paired ladder. `lever_by_error` is a PROXY only."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    lever = ("four layers + CV (r11 territory)" if frac <= FOUR_CV_CEILING
             else "three layers + CV (r10 territory)" if frac <= THREE_CV_CEILING
             else "four layers (r8 territory)" if frac <= FOUR_CEILING
             else "three layers OR a CV bypass -- AMBIGUOUS" if frac <= THREE_CEILING
             else "two layers" if frac <= TWO_CEILING
             else "one layer or none (R1 territory)")
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "lever_by_error": lever,
           "proxy_ambiguous": bool(AMBIGUOUS_LO <= frac <= AMBIGUOUS_HI),
           "caveat": ("error placement only; read the plan's source. On THIS entry the "
                      "proxy is weakest in the 1.1e-02..1.7e-02 band, where cv-poly "
                      "(a CV and NO layers, 1.507e-02) and r7-three (three composed "
                      "layers, 1.501e-02) agree to three digits -- indistinguishable "
                      "by accuracy, opposite in mechanism. Batch 9's counter-example "
                      "applies too: c0-manual/rep3 took the collapse by source yet "
                      "landed nearest the wrong rung by error."),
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
