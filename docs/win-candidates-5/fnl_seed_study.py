"""Seed-resolve the archived one-shot solvers on the FUNCTIONAL axis.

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
SCREEN = os.path.join(HERE, "oneshot_wc5_screen_opus.json")
OUT = os.path.join(HERE, "fnl_seed_study.json")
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


def recorded_frac():
    """{unit_key: fraction-of-gate} as the screen itself recorded it."""
    out = {}
    for r in json.load(open(SCREEN))["results"]:
        prob = PROBLEMS.get(r["slug"])
        ver = r.get("verify") or {}
        fe = (ver.get("functional_rel_errs") or ver.get("functional_errs") or {})
        if prob and fe:
            out[(r["slug"], r["condition"], r["manuals"], r["rep"])] = (
                max(float(v) for v in fe.values()) / float(prob["functional_tol"]))
    return out


def main():
    seeds = V.seed_study_seeds()
    rec = recorded_frac()
    rows, skipped = [], []
    for r in json.load(open(SCREEN))["results"]:
        slug, cond, man, rep = r["slug"], r["condition"], r["manuals"], r["rep"]
        prob = PROBLEMS.get(slug)
        if prob is None:
            continue
        # The record carries its own plan_dir -- read it rather than rebuilding the
        # path, so an arm tag or a model tag cannot be silently dropped here (the
        # `_arm_tag` hole oneshot.py:440 documents was exactly that).
        plan_dir = os.path.join(ROOT, r["plan_dir"])
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            skipped.append({"unit": [slug, cond, man, rep], "why": "no solver.py on disk"})
            continue

        # --- validation gate: reproduce the screen's own number first.
        got, rel, err = grade_at(prob, plan_dir, int(prob["seed"]))
        want = rec.get((slug, cond, man, rep))
        if err is not None:
            skipped.append({"unit": [slug, cond, man, rep],
                            "why": f"contract-seed re-grade failed: {err}"})
            continue
        if want is not None and abs(got - want) > REPRO_TOL * max(1.0, want):
            skipped.append({"unit": [slug, cond, man, rep],
                            "why": f"does not reproduce the screen: {got:.4f} vs {want:.4f}"})
            continue

        per_seed, failures = [], []
        for sd in seeds:
            f, rel_s, e = grade_at(prob, plan_dir, sd)
            if e is not None:
                failures.append({"seed": sd, **e})
                continue
            per_seed.append({"seed": sd, "frac_gate": f, "functional_rel_err": rel_s,
                             "passed": bool(f <= 1.0)})
        if not per_seed:
            skipped.append({"unit": [slug, cond, man, rep], "why": "every study seed failed",
                            "failures": failures})
            continue

        fr = np.array([p["frac_gate"] for p in per_seed], dtype=float)
        p10, p90 = float(np.percentile(fr, 10)), float(np.percentile(fr, 90))
        rows.append({
            "id": prob["id"], "slug": slug, "condition": cond, "manuals": man, "rep": rep,
            "functional_tol": float(prob["functional_tol"]),
            "graded_frac_gate": got, "graded_functional_rel_err": rel,
            "k": len(per_seed), "seeds": list(seeds),
            "median_frac_gate": float(np.median(fr)),
            "p10_frac_gate": p10, "p90_frac_gate": p90,
            "spread_p90_p10": (p90 / p10) if p10 > 0 else None,
            "median_functional_rel_err": float(np.median(
                [p["functional_rel_err"] for p in per_seed])),
            "passed_fraction": float(np.mean([p["passed"] for p in per_seed])),
            "graded_over_median": (got / float(np.median(fr))) if np.median(fr) > 0 else None,
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        last = rows[-1]
        print(f"{prob['id']:4s} {cond}-{man:6s} rep{rep}  graded {got:7.3f}x gate  "
              f"median {last['median_frac_gate']:7.3f}x  p90 {p90:7.3f}x  "
              f"pass {last['passed_fraction']:.0%}", flush=True)

    json.dump({"metric": "functional error as a fraction of the entry's own gate",
               "k": len(seeds), "seeds": list(seeds), "rows": rows, "skipped": skipped},
              open(OUT, "w"), indent=1)
    print(f"\n{len(rows)} unit(s) studied, {len(skipped)} skipped -> {OUT}")
    for s in skipped:
        print("  skipped", s["unit"], s["why"])


if __name__ == "__main__":
    main()
