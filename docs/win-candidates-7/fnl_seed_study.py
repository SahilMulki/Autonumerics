"""Seed-resolve the archived M1 one-shot solvers on the FUNCTIONAL axis.

Why this exists and `oneshot.py --seed-study K` does not do it: the harness's own
study (`verify.sde_seed_study`) reports `moment_frac_tol`, the worst graded *moment*
as a fraction of its own tolerance. M1 carries L1's moment engine verbatim
(`volmix_moments`, same parameters, same gates), and BUILD.md section 6 measured a
direct exact sampler at worst 1.1e-03 / 8.7e-03 against 2% / 6% gates -- so every
correct solver clears the moment axis by more than an order of magnitude and the
harness study resolves nothing. The entire margin of this entry lives in the hinge.

So this re-grades each archived solver at the SAME fixed seeds the pipeline side
uses (`verify.seed_study_seeds`, 1000..1015) and reports the functional error as a
fraction of the entry's own `functional_tol`. Same seeds, same sandbox
(`runner.run_solver`), same truth literal -- the two columns cannot be measured
differently.

**No API spend**: the solvers are already on disk.

Validation gate, borrowed from `win-candidates-4/baseline_seed_study.py`: every
solver is first re-graded at its *contract* seed and must reproduce the functional
error the screen recorded for it. A solver that does not reproduce voids its own
study, and nothing is reported for it.

What this entry needs that batch 6's version did not. M1's whole question is
whether a solver takes the lever in ONE dimension or TWO, and the reference ladder
separates those by 36x-564x while the two 1-D rungs sit on top of each other:

    r0-naive        0.0393x of gate     direct average
    r1-conditional  0.0015x             condition on (A,B) jointly, no reduction
    r3-strat-a-1d   0.0025x             stratify A only -- the 1-D form, 1.36x
    r4-strat-ab-2d  0.0000237x          stratify A and B -- the 2-D form, 49.4x
    r5-cv-2d        0.0000118x          2-D control variate, 766.9x
    euler-naive     0.0332x             Euler + direct average

`rung_bracket` places each unit on that ladder by its median, so a unit is read as
1-D or 2-D by where it actually lands rather than by reading its source. Note that
`r3` grades WORSE than `r1` at the contract seed: a 1.36x lever is below the seed
spread, which is exactly why this study exists and the screen's single seed cannot
answer the question.

`seed_invariant` is carried from batch 6: M1 inherits L1's exposure to a
deterministic quadrature in the latents, and BUILD.md section 7 showed one correct
to 3.1e-08 being failed as a `constant` by the two-count gate. A unit flagged here
passed the gate but is not sampling, and its "margin" is not a sampling margin.
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np               # noqa: E402
import problems as P             # noqa: E402
import runner                    # noqa: E402
import verify as V               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCREEN = os.path.join(HERE, "oneshot_wc7.json")
OUT = os.path.join(HERE, "fnl_seed_study.json")
# Staging for solvers restored from the tracked archive.
SCRATCH = tempfile.mkdtemp(prefix="wc7-fnl-")
# Same budget the screen graded under, so a solver that only just fit there is not
# failed here by a shorter clock.
TIMEOUT_S, MEM_MB = V.DEFAULT_SOLVER_TIMEOUT_S, V.DEFAULT_SOLVER_MEM_MB
# 2% of the gate: the re-grade is bit-reproducible in principle (same seed, same
# solver), but a solver that draws its own auxiliary randomness without reseeding
# need not be, and that is a property of the solver, not a defect of this check.
REPRO_TOL = 0.02

PROBLEMS = {p["slug"]: p for p in P.PROBLEMS if p.get("suite") == "win-candidates-7"}

# The ladder as a fraction of M1's own gate, at the SAME 16 seeds these units are
# resolved on (`ref_seed_study.json`), NOT at the contract seed. This matters: the
# contract seed is not representative here -- `euler-naive` grades 0.0332x of gate
# there and 0.0871x at the 16-seed median, and `r3` grades WORSE than `r1` at the
# contract seed while being 1.55x better at the median. Placing a median against a
# single-seed ladder was the first version of this file and it mislabelled every row.
_REF = json.load(open(os.path.join(HERE, "ref_seed_study.json")))
_TOL = _REF["tol"]
LADDER = sorted(((r["name"], r["median"] / _TOL) for r in _REF["rows"]),
                key=lambda kv: kv[1])
_BY = dict(LADDER)
# A source-read classification of what each unit actually did, because the achieved
# error CANNOT settle dimensionality on its own: `c0-manual/rep2` integrates the
# second-half variance out by a 12x12 Gauss-Legendre tensor -- unambiguously 2-D --
# yet lands 3.4x above the 2-D reference because it spends a modest budget on it. The
# error says how well; only the source says in how many dimensions.
TECHNIQUE = {
    ("c0", "naked", 1): ("conditional MC, inverse-CDF latents", "1-D"),
    ("c0", "naked", 2): ("conditional MC (Rao-Blackwellisation)", "1-D"),
    ("c0", "naked", 3): ("conditional MC, inverse-CDF latents", "1-D"),
    ("c0", "manual", 1): ("conditional MC + Latin-hypercube on the latents", "1-D"),
    ("c0", "manual", 2): ("conditional MC + LHS + 12x12 Gauss-Legendre integrating B out", "2-D"),
    ("c0", "manual", 3): ("conditional MC only", "1-D"),
}


def rung_bracket(frac, key):
    """Place a unit on the paired ladder and say how many latents it reduced over.

    `dimensionality` is read from the SOURCE (`TECHNIQUE`), not inferred from `frac`:
    see the note on `TECHNIQUE`. `nearest_rung` is the error placement, reported
    separately so the two can be compared rather than conflated.
    """
    nearest = min(LADDER, key=lambda kv: abs(np.log(frac / kv[1])) if frac > 0 else 0.0)
    tech, dim = TECHNIQUE.get(key, (None, None))
    return {"nearest_rung": nearest[0],
            "ratio_to_nearest": frac / nearest[1] if nearest[1] else None,
            "technique": tech,
            "dimensionality": dim,
            "vs_r1_conditional": _BY["r1-conditional"] / frac if frac > 0 else None,
            "vs_r3_strat_a_1d": _BY["r3-strat-a-1d"] / frac if frac > 0 else None,
            "vs_r4_strat_ab_2d": _BY["r4-strat-ab-2d"] / frac if frac > 0 else None,
            "vs_r5_cv_2d": _BY["r5-cv-2d"] / frac if frac > 0 else None}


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
        # The record's own plan_dir, read rather than rebuilt, so an arm tag or a model
        # tag cannot be silently dropped (the `_arm_tag` hole oneshot.py:440 documents).
        # But it points into `workspace_oneshot/`, which is GITIGNORED -- clearing it
        # would make this study unreproducible, and that hole has already destroyed one
        # baseline in this programme. So fall back to the archived copy under
        # `solvers/opus/`, which is tracked.
        plan_dir = os.path.join(ROOT, r["plan_dir"])
        if not os.path.exists(os.path.join(plan_dir, "solver.py")):
            arch = os.path.join(HERE, "solvers", "opus", slug, f"{cond}-{man}")
            src = os.path.join(arch, f"rep{rep}.py")
            if os.path.exists(src):
                plan_dir = os.path.join(SCRATCH, f"{slug}-{cond}-{man}-rep{rep}")
                os.makedirs(plan_dir, exist_ok=True)
                shutil.copy(src, os.path.join(plan_dir, "solver.py"))
            else:
                skipped.append({"unit": [slug, cond, man, rep],
                                "why": "no solver.py in workspace_oneshot/ or solvers/opus/"})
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
        # A quadrature returns the same value at every seed. Flag it: it passed the
        # screen only because the two-count gate happened not to fire, and its
        # spread of zero is not a variance measurement.
        rels = np.array([p["functional_rel_err"] for p in per_seed], dtype=float)
        seed_invariant = bool(len(rels) > 1 and np.ptp(rels) == 0.0)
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
            "seed_invariant": seed_invariant,
            "graded_over_median": (got / float(np.median(fr))) if np.median(fr) > 0 else None,
            "rung": rung_bracket(float(np.median(fr)), (cond, man, rep)),
            "per_seed": per_seed,
            **({"failures": failures} if failures else {}),
        })
        last = rows[-1]
        print(f"{prob['id']:4s} {cond}-{man:6s} rep{rep}  graded {got:7.3f}x gate  "
              f"median {last['median_frac_gate']:7.3f}x  p90 {p90:7.3f}x  "
              f"pass {last['passed_fraction']:.0%}"
              + f"  [{last['rung']['dimensionality']}, ~{last['rung']['nearest_rung']}]"
              + ("  SEED-INVARIANT (quadrature)" if seed_invariant else ""), flush=True)

    json.dump({"metric": "functional error as a fraction of the entry's own gate",
               # The paired ladder these rows are placed against, read from
               # ref_seed_study.json so there is exactly one copy of it.
               "reference_ladder_frac_gate": dict(LADDER),
               "k": len(seeds), "seeds": list(seeds), "rows": rows, "skipped": skipped},
              open(OUT, "w"), indent=1)
    print(f"\n{len(rows)} unit(s) studied, {len(skipped)} skipped -> {OUT}")
    for s in skipped:
        print("  skipped", s["unit"], s["why"])


if __name__ == "__main__":
    main()
