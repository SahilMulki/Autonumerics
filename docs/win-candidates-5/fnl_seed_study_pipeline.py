"""Seed-resolve the PIPELINE's plans on the FUNCTIONAL axis.

Why this exists and `oneshot.py --seed-study K` does not do it: the harness's own
study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst graded *moment*
as a fraction of its own tolerance. On `win-candidates-5` that is the axis nobody
loses on -- every branch measured in BUILD.md clears the 2%/6% moment gates, because
the terminal law is exactly samplable and the moments are closed form. The whole
margin of this batch lives in the hinge functional, and `moment_frac_tol` returns
None for a problem graded only on one.

So this re-grades each archived solver at the SAME fixed seeds the pipeline side
uses (`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a
fraction of the entry's own `functional_tol`. Same seeds, same sandbox
(`runner.run_solver`), same truth literals -- the two columns cannot be measured
differently.

**No API spend**: the solvers are already on disk.

Validation gate, borrowed from `win-candidates-4/baseline_seed_study.py`: every
solver is first re-graded at its *contract* seed and must reproduce the functional
error the screen recorded for it. A solver that does not reproduce voids its own
study, and nothing is reported for it.

Why this matters more here than it did on batch 3: V1's reference margin is 35.7x at
the median over 24 seeds but only 1.17x on seed 42 alone, because on that one draw
the direct average happened to land 9x better than its own median. A single-seed
read of this column would be meaningless in either direction.
"""
import json
import os
import sys

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np               # noqa: E402
import problems as P             # noqa: E402
import runner                    # noqa: E402
import verify as V               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCREEN = os.path.join(HERE, "pipeline_wc5.json")
OUT = os.path.join(HERE, "fnl_seed_study_pipeline.json")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-5"}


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
    for r in json.load(open(SCREEN))["results"]:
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
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            skipped.append({"unit": [u["id"], u["plan"]], "why": "no solver.py on disk"})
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
            "graded_over_median": (got / med) if med > 0 else None,
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        print(f"{u['id']:4} {u['plan'][:34]:34} {'WINNER' if u['is_winner'] else '      '} "
              f"graded {got:7.3f}x  median {med:7.3f}x  p90 {p90:7.3f}x  "
              f"pass {rows[-1]['passed_fraction']:.0%}", flush=True)

    json.dump({"metric": "functional error as a fraction of the entry's own gate",
               "side": "pipeline", "k": len(seeds), "seeds": list(seeds),
               "rows": rows, "skipped": skipped},
              open(OUT, "w"), indent=1)
    print(f"\n{len(rows)} plan(s) studied, {len(skipped)} skipped -> {OUT}")
    for sk in skipped:
        print("  skipped", sk["unit"], sk["why"])


if __name__ == "__main__":
    main()
