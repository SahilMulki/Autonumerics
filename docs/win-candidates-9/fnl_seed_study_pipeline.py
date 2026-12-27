"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis, for `O1`.

Why this exists and the `--seed-study 16` passed to `run.py` does not do it: the
harness's own study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst
graded *moment* as a fraction of its own tolerance. O1's moments are closed form
(`latvol_moments`) and every one-shot unit graded at 0.0% mean error and <= 0.8%
variance error against 2% / 6% gates -- so the moment axis resolves nothing at all. The
entire margin of this entry lives in the hinge.

So this re-grades each plan at the SAME fixed seeds the baseline side was resolved on
(`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a fraction
of the entry's own `functional_tol`. Same seeds, same sandbox (`runner.run_solver`),
same truth literal -- the two columns cannot be measured differently.

**No API spend**: the solvers are already on disk.

Every plan is studied, not only the shipped one, because the recorded corpus reports
both: on W10 the shipped plan and the best plan differ by 24x, and a column that shows
only the winner cannot say whether a loss was the solver's or the ranker's.

What this entry needs, and the bar it has to clear. O1's two levers are the 253-atom
lattice COLLAPSE and a polynomial control variate (CV) in the surviving continuous
latent. Harness-graded at these same seeds (`ref_seed_study.json`):

    r1-conditional      R1                        0.01202x of gate
    r3-cv-only          R1+CV      (CV alone)     0.00409x    -- 4.53x, resolved
    r2-latticecollapse  R1+COLLAPSE               0.00065x    -- 14.02x
    r4-collapse-cv      R1+COLLAPSE+CV            0.0000896x  -- 167.13x
    r5-collapse-strat   + stratified theta        0.0000644x  -- 195.64x

**The bar is unusual and the reason is the baseline, not the design.** O1's one-shot
column already reached the top of this ladder: `c0-manual/rep2` collapsed the lattice
AND regressed out a cubic with exact moments, landing statistically AT `r4-collapse-cv`
(0.88x, 10/16, p = 0.45) and AT `r5-collapse-strat` (1.03x, 11/16, p = 0.21). So the
`manual-best3` reduction leaves ~1.03x of headroom where the naked arm leaves 195.64x,
and a plan that merely reaches `r5` ties the strongest baseline rather than beating it.
See `headroom.py`, which compares every plan against all four baseline reductions.

`lever_by_error` brackets a plan by its median and is named for what it is: a PROXY.
Two recorded reasons to distrust it. Batch 7's standing counter-example -- error says
how well a lever was executed, only the source says which lever it was. And this entry's
own baseline produced a second: `c0-manual/rep3` takes the COLLAPSE by source yet lands
nearest `r3-cv-only` by error and is only 1.93x past `r2-latticecollapse` (12/16,
p = 0.077, unresolved). Read the plan's source.

`seed_invariant` is carried from batches 6, 7 and 8. O1 inherits the exposure to a
deterministic quadrature in the latents, and BUILD.md section 8 shows the authored
`hazard-quadrature` rung being FAILED as a `constant` by the two-count gate while being
correct -- though on this entry it is also 4.2x-5.8x LESS accurate than the sampled
estimators, so a solver has no accuracy reason to take it. Six one-shot draws did not.
Three plans with an evaluator loop get more chances, and a FAIL here must be inspected
before it is counted.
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
SCREEN = os.path.join(HERE, "pipeline_wc9.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Staging for plans restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc9-pipe-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-9"}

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
#   both levers   <= 2.41e-04  (geo-mid of r4 8.96e-05 and r2 6.48e-04)
#   collapse only <= 1.63e-03  (geo-mid of r2 6.48e-04 and r3 4.09e-03)
#   CV only       <= 7.01e-03  (geo-mid of r3 4.09e-03 and r1 1.202e-02)
# A plan above that sits at the R1 rung or worse, which is where four of six one-shot
# draws landed.
BOTH_CEILING = 2.41e-04
COLLAPSE_CEILING = 1.63e-03
CV_CEILING = 7.01e-03


def rung_bracket(frac):
    """Place a plan on the paired ladder. `lever_by_error` is a PROXY only."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    lever = ("COLLAPSE+CV or better" if frac <= BOTH_CEILING
             else "COLLAPSE only" if frac <= COLLAPSE_CEILING
             else "CV only" if frac <= CV_CEILING else "R1 or none")
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "lever_by_error": lever,
           "caveat": ("error placement only; read the plan's source. On this entry the "
                      "baseline produced the counter-example: c0-manual/rep3 takes the "
                      "COLLAPSE by source yet lands nearest r3-cv-only by error and is "
                      "only 1.93x past r2-latticecollapse (12/16, p=0.077)."),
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
