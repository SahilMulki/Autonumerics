"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis, for `N1`.

Why this exists and the `--seed-study 16` passed to `run.py` does not do it: the
harness's own study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst
graded *moment* as a fraction of its own tolerance. N1 carries M1's moment engine with
two closed-form jump factors applied, and BUILD.md section 5 measured a direct exact
sampler at worst 0.0015 / 0.0118 against the 0.02 / 0.06 gates -- so every correct
solver clears the moment axis by more than an order of magnitude. The entire margin of
this entry lives in the hinge.

So this re-grades each plan at the SAME fixed seeds the baseline side was resolved on
(`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a fraction
of the entry's own `functional_tol`. Same seeds, same sandbox (`runner.run_solver`),
same truth literal -- the two columns cannot be measured differently.

**No API spend**: the solvers are already on disk.

Every plan is studied, not only the shipped one, because the recorded corpus reports
both: on W10 the shipped plan and the best plan differ by 24x, and a column that shows
only the winner cannot say whether a loss was the solver's or the ranker's.

What this entry needs that batch 7's version did not. N1's question is COMPOSITION
DEPTH -- not how far down the ladder a plan got, but *which* reductions it composed --
and the paired ladder is deliberately NOT monotone in the obvious way:

    r1-conditional    R1                        0.0326x of gate
    r3-half2d-nojump  R1+R3   (R3 ALONE)        0.0428x    -- 0.55x, a NULL
    r2a-countonly     R1+R2(count)              0.0090x
    r2-jumpexact      R1+R2                     0.0039x
    r4-full-depth3    R1+R2+R3                  0.00044x   -- R3 given R2: 9.78x
    r5-grid2d-depth3  + a jittered 2-D grid     0.000021x

So a plan near `r3` has taken a reduction worth nothing and a plan near `r4` has taken
the same reduction for 9.78x. `depth_by_error` brackets a plan by its median, and it is
named for what it is: a PROXY. The baseline column produced two reasons to distrust it.
First, batch 7's standing counter-example -- error says how well, only the source says
in how many dimensions. Second, and specific to this entry, `c0-manual/rep3` took only
the COUNT half of R2 and is nonetheless indistinguishable from the full R2 reference
(1.24x, 10/16, p = 0.455), so an error near `r2-jumpexact` does not even settle which
half of R2 a plan performed. Read the plan's source.

`seed_invariant` is carried from batches 6 and 7. N1 inherits the exposure to a
deterministic quadrature in the latents, and BUILD.md section 6 shows one correct to
2.8e-12 being FAILED as a `constant` by the two-count gate. The one-shot column did not
find that route in six draws; three plans with an evaluator loop get more chances, and
a FAIL here must be inspected before it is counted.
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
SCREEN = os.path.join(HERE, "pipeline_wc8.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Staging for plans restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc8-pipe-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-8"}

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
# Depth brackets, set BETWEEN the measured rungs rather than on them. depth 3 begins
# below 1.5e-03 of gate (r4 is 4.35e-04, r2-jumpexact 3.91e-03: ~3x clear either way);
# depth "2" below 2.0e-02 (r2a is 8.99e-03, r1 is 3.26e-02). A plan at or above that is
# at the R1 rung or worse, which is where five of six one-shot draws landed.
DEPTH3_CEILING = 1.5e-03
DEPTH2_CEILING = 2.0e-02


def rung_bracket(frac):
    """Place a plan on the paired ladder. `depth_by_error` is a PROXY only."""
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    depth = ("3+" if frac <= DEPTH3_CEILING
             else "2" if frac <= DEPTH2_CEILING else "1 or none")
    out = {"nearest_rung": nearest[0],
           "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
           "depth_by_error": depth,
           "caveat": ("error placement only; read the plan's source. On this entry the "
                      "error cannot even separate R2's count half from R2 whole -- "
                      "c0-manual/rep3 took only the count and is 1.24x, p=0.455, from "
                      "the full R2 reference."),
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
              + f"  [depth~{rows[-1]['rung']['depth_by_error']}, "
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
